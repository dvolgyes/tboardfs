mod live;
mod tree;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fuser::{
    Config, Errno, FileAttr, FileHandle, Filesystem, FopenFlags, INodeNo, InitFlags, KernelConfig,
    LockOwner, MountOption, OpenAccMode, OpenFlags, ReplyAttr, ReplyData, ReplyDirectory,
    ReplyDirectoryPlus, ReplyEmpty, ReplyEntry, ReplyOpen, Request,
};

pub(crate) use live::Refresh;
use live::{Indexer, Pending, State};
use tree::{Data, Node};

use crate::disk_index::DiskIndex;
use crate::source::Root;
use crate::view::{self, Content, Npy, NpyBody, Span};

const TTL: Duration = Duration::from_secs(60);
const FUSE_THREADS: usize = if cfg!(target_os = "linux") { 4 } else { 1 };

struct Mount {
    state: Mutex<State>,
    indexer: Arc<Indexer>,
    ttl: Duration,
    ordinary_handles: Mutex<HashMap<u64, Arc<File>>>,
    next_ordinary: AtomicU64,
    uid: u32,
    gid: u32,
}

impl Mount {
    fn entry_ttl(&self, node: &Node) -> Duration {
        match &node.data {
            Data::Dir(dir) if dir.local.as_deref().is_some_and(live::Local::cold) => Duration::ZERO,
            _ => self.ttl,
        }
    }

    fn attr(&self, ino: INodeNo, node: &Node) -> FileAttr {
        let (size, perm, nlink) = match &node.data {
            Data::Dir(_) => (0, 0o555, 2),
            Data::File(content) => (content.len(), 0o444, 1),
            Data::Physical(file) => (file.len, 0o444, 1),
        };
        FileAttr {
            ino,
            size,
            blocks: size.div_ceil(512),
            atime: node.modified,
            mtime: node.modified,
            ctime: node.modified,
            crtime: node.modified,
            kind: node.kind(),
            perm,
            nlink,
            uid: self.uid,
            gid: self.gid,
            rdev: 0,
            blksize: 4096,
            flags: 0,
        }
    }

    fn entries(
        &self,
        ino: INodeNo,
        handle: FileHandle,
        offset: u64,
        plus: bool,
        mut add: impl FnMut(INodeNo, u64, &str, &Node) -> bool,
    ) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        let tree = &mut state.tree;
        let parent = tree.get(ino)?.parent;
        let entries = tree.listing(handle)?;
        let offset = usize::try_from(offset).unwrap_or(usize::MAX);
        for (i, (target, name)) in [(ino, "."), (parent, "..")]
            .into_iter()
            .enumerate()
            .skip(offset)
        {
            if add(target, (i + 1) as u64, name, tree.get(target)?) {
                return Ok(());
            }
        }
        let entries = entries.as_deref().map(Vec::as_slice).unwrap_or_default();
        for (i, (name, target)) in entries.iter().enumerate().skip(offset.saturating_sub(2)) {
            if add(*target, (i + 3) as u64, name, tree.get(*target)?) {
                break;
            }
            if plus {
                tree.lookup(*target);
            }
        }
        Ok(())
    }

    fn read_span(
        ino: INodeNo,
        span: &Span,
        offset: u64,
        size: usize,
        prefix: &[u8],
        reply: ReplyData,
    ) {
        with_read_space(size, |output| {
            output[..prefix.len()].copy_from_slice(prefix);
            match span
                .source
                .read(&mut output[prefix.len()..], span.offset + offset)
            {
                Ok(()) => reply.data(output),
                Err(err) => read_error(ino, err, reply),
            }
        });
    }

    fn read_npy(ino: INodeNo, file: &Npy, offset: usize, size: usize, reply: ReplyData) {
        let tail = offset.saturating_sub(file.header.len());
        let prefix = file.header.get(offset..).unwrap_or_default();
        let prefix = &prefix[..prefix.len().min(size)];
        match &file.body {
            NpyBody::Span(span) if prefix.len() == size => match span.source.check() {
                Ok(()) => reply.data(prefix),
                Err(err) => read_error(ino, err, reply),
            },
            NpyBody::Span(span) => Self::read_span(ino, span, tail as u64, size, prefix, reply),
            NpyBody::Bytes(data) => {
                let data = &data[tail..][..size - prefix.len()];
                if prefix.is_empty() {
                    reply.data(data);
                } else if data.is_empty() {
                    reply.data(prefix);
                } else {
                    with_read_space(size, |output| {
                        output[..prefix.len()].copy_from_slice(prefix);
                        output[prefix.len()..].copy_from_slice(data);
                        reply.data(output);
                    });
                }
            }
        }
    }
}

fn with_read_space(size: usize, read: impl FnOnce(&mut [u8])) {
    thread_local! {
        static READ_BUFFER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    READ_BUFFER.with_borrow_mut(|buffer| {
        if buffer.len() < size {
            buffer.resize(size, 0);
        }
        read(&mut buffer[..size]);
    });
}

fn read_error(ino: INodeNo, err: io::Error, reply: ReplyData) {
    log::error!("reading inode {}: {err}", ino.0);
    reply.error(Errno::EIO);
}

impl Filesystem for Mount {
    fn init(&mut self, _: &Request, config: &mut KernelConfig) -> io::Result<()> {
        let _ = config.add_capabilities(InitFlags::FUSE_DO_READDIRPLUS);
        Ok(())
    }

    fn lookup(&self, _: &Request, parent: INodeNo, name: &OsStr, reply: ReplyEntry) {
        let result = State::touch(&self.state, parent, &self.indexer);
        let mut state = self.state.lock().unwrap();
        let result = result.and_then(|()| {
            let node = state.tree.visible(parent)?;
            let ino = match name.as_encoded_bytes() {
                b"." => parent,
                b".." => node.parent,
                _ => node.folder()?.child(name).ok_or(Errno::ENOENT)?,
            };
            let node = state.tree.get(ino)?;
            Ok((
                ino,
                self.attr(ino, node),
                node.generation,
                self.entry_ttl(node),
            ))
        });
        match result {
            Ok((ino, attr, generation, ttl)) => {
                state.tree.lookup(ino);
                reply.entry(&ttl, &attr, generation);
            }
            Err(err) => reply.error(err),
        }
    }

    fn forget(&self, _: &Request, ino: INodeNo, count: u64) {
        self.state.lock().unwrap().tree.forget(ino, count);
    }

    fn getattr(&self, _: &Request, ino: INodeNo, handle: Option<FileHandle>, reply: ReplyAttr) {
        if handle.is_some() {
            let state = self.state.lock().unwrap();
            match state.tree.get(ino) {
                Ok(node) => reply.attr(&self.entry_ttl(node), &self.attr(ino, node)),
                Err(err) => reply.error(err),
            }
            return;
        }
        let result = State::touch(&self.state, ino, &self.indexer);
        let state = self.state.lock().unwrap();
        let result = result.and_then(|()| state.tree.visible(ino));
        match result {
            Ok(node) => reply.attr(&self.entry_ttl(node), &self.attr(ino, node)),
            Err(err) => reply.error(err),
        }
    }

    fn opendir(&self, _: &Request, ino: INodeNo, _: OpenFlags, reply: ReplyOpen) {
        let result = State::touch(&self.state, ino, &self.indexer);
        let mut state = self.state.lock().unwrap();
        match result.and_then(|()| {
            state.tree.visible(ino)?;
            state.tree.opendir(ino)
        }) {
            Ok(handle) => reply.opened(handle, FopenFlags::empty()),
            Err(err) => reply.error(err),
        }
    }

    fn releasedir(
        &self,
        _: &Request,
        ino: INodeNo,
        handle: FileHandle,
        _: OpenFlags,
        reply: ReplyEmpty,
    ) {
        self.state.lock().unwrap().tree.releasedir(ino, handle);
        reply.ok();
    }

    fn readdir(
        &self,
        _: &Request,
        ino: INodeNo,
        handle: FileHandle,
        offset: u64,
        mut reply: ReplyDirectory,
    ) {
        match self.entries(ino, handle, offset, false, |target, next, name, node| {
            reply.add(target, next, node.kind(), name)
        }) {
            Ok(()) => reply.ok(),
            Err(err) => reply.error(err),
        }
    }

    fn readdirplus(
        &self,
        _: &Request,
        ino: INodeNo,
        handle: FileHandle,
        offset: u64,
        mut reply: ReplyDirectoryPlus,
    ) {
        match self.entries(ino, handle, offset, true, |target, next, name, node| {
            reply.add(
                target,
                next,
                name,
                &self.entry_ttl(node),
                &self.attr(target, node),
                node.generation,
            )
        }) {
            Ok(()) => reply.ok(),
            Err(err) => reply.error(err),
        }
    }

    fn open(&self, _: &Request, ino: INodeNo, flags: OpenFlags, _: bool, reply: ReplyOpen) {
        if flags.acc_mode() != OpenAccMode::O_RDONLY {
            return reply.error(Errno::EROFS);
        }
        let physical = {
            let mut state = self.state.lock().unwrap();
            let physical = match state.tree.visible(ino).map(|node| &node.data) {
                Ok(Data::Physical(file)) => Some(file.clone()),
                Ok(Data::Dir(_)) => return reply.error(Errno::EISDIR),
                Ok(Data::File(_)) => None,
                Err(err) => return reply.error(err),
            };
            state.tree.hold(ino);
            physical
        };
        let handle = if let Some(file) = physical {
            match self.indexer.root.open_ordinary(&file) {
                Ok(file) => {
                    let handle = self.next_ordinary.fetch_add(1, Ordering::Relaxed);
                    self.ordinary_handles
                        .lock()
                        .unwrap()
                        .insert(handle, Arc::new(file));
                    handle
                }
                Err(_) => {
                    self.state.lock().unwrap().tree.release(ino);
                    return reply.error(Errno::EIO);
                }
            }
        } else {
            ino.0
        };
        reply.opened(FileHandle(handle), FopenFlags::FOPEN_DIRECT_IO);
    }

    fn release(
        &self,
        _: &Request,
        ino: INodeNo,
        handle: FileHandle,
        _: OpenFlags,
        _: Option<LockOwner>,
        _: bool,
        reply: ReplyEmpty,
    ) {
        if handle.0 != ino.0 {
            self.ordinary_handles.lock().unwrap().remove(&handle.0);
        }
        self.state.lock().unwrap().tree.release(ino);
        reply.ok();
    }

    fn read(
        &self,
        _: &Request,
        ino: INodeNo,
        handle: FileHandle,
        offset: u64,
        size: u32,
        _: OpenFlags,
        _: Option<LockOwner>,
        reply: ReplyData,
    ) {
        let _activity = self.indexer.activity();
        let content = {
            let state = self.state.lock().unwrap();
            state.tree.get(ino).and_then(|node| match &node.data {
                Data::File(content) => Ok(Some(content.clone())),
                Data::Physical(_) => Ok(None),
                Data::Dir(_) => Err(Errno::EISDIR),
            })
        };
        let content = match content {
            Ok(Some(content)) => content,
            Ok(None) => {
                let file = self
                    .ordinary_handles
                    .lock()
                    .unwrap()
                    .get(&handle.0)
                    .cloned();
                let Some(file) = file else {
                    return reply.error(Errno::EIO);
                };
                return with_read_space(size as usize, |output| {
                    match file.read_at(output, offset) {
                        Ok(count) => reply.data(&output[..count]),
                        Err(err) => read_error(ino, err, reply),
                    }
                });
            }
            Err(err) => return reply.error(err),
        };
        let size = content.len().saturating_sub(offset).min(size.into()) as usize;
        if size == 0 {
            return reply.data(&[]);
        }
        match &content {
            Content::Bytes(data) => reply.data(&data[offset as usize..][..size]),
            Content::Static(data) => reply.data(&data[offset as usize..][..size]),
            Content::Derived(source, data) => {
                if source.check().is_err() {
                    return reply.error(Errno::EIO);
                }
                reply.data(&data[offset as usize..][..size]);
            }
            Content::Span(span) => Self::read_span(ino, span, offset, size, &[], reply),
            Content::Npy(file) => Self::read_npy(ino, file, offset as usize, size, reply),
        }
    }
}

/// How the mount presents and refreshes its tree.
pub(crate) struct Settings {
    pub workers: usize,
    pub options: view::Options,
    pub refresh: Refresh,
    pub passthrough: bool,
    pub owner: (u32, u32),
}

/// Mounts the tree and serves requests until the mount ends.
///
/// `ready` runs once the kernel mount exists and before the mount serves requests.
pub(crate) fn mount(
    root: Root,
    mountpoint: &Path,
    settings: Settings,
    disk_index: Option<DiskIndex>,
    ready: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    let Settings {
        workers,
        options,
        refresh,
        passthrough,
        owner: (uid, gid),
    } = settings;
    let runs = root.discover(Path::new(""), passthrough)?;
    let mut queue = Vec::new();
    let preload = if disk_index.is_some() {
        queue = live::newest(runs.values().flat_map(|run| &run.events));
        None
    } else {
        runs.iter()
            .filter(|(_, run)| !run.events.is_empty())
            .max_by_key(|(_, run)| run.events.iter().map(|shard| shard.modified).max())
            .map(|(path, run)| Pending::new(path.clone(), run.events.clone()))
    };
    let ttl = TTL.min(refresh.check).min(refresh.scan.unwrap_or(TTL));
    let state = State::new(runs, Instant::now(), passthrough);
    let indexer = Arc::new(Indexer {
        root,
        pool: rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(io::Error::other)?,
        options,
        refresh,
        preload,
        disk_index,
        activity: Default::default(),
    });
    let fs = Mount {
        state: Mutex::new(state),
        indexer: indexer.clone(),
        ttl,
        ordinary_handles: Mutex::new(HashMap::new()),
        next_ordinary: AtomicU64::new(1 << 63),
        uid,
        gid,
    };
    let mut options = Config::default();
    options.n_threads = Some(FUSE_THREADS);
    options.mount_options = vec![
        MountOption::FSName("tboardfs-rust".into()),
        MountOption::RO,
        MountOption::NoDev,
        MountOption::NoSuid,
        MountOption::NoExec,
        MountOption::DefaultPermissions,
    ];
    let session = fuser::Session::new(fs, mountpoint, &options)?;
    indexer.root.mounted(mountpoint)?;
    ready()?;
    let prefetch = if indexer.preload.is_some() || !queue.is_empty() {
        let worker = indexer.clone();
        Some(
            std::thread::Builder::new()
                .name("tboardfs-prefetch".into())
                .spawn(move || worker.prefetch(queue))?,
        )
    } else {
        None
    };
    let result = session.run();
    indexer.stop();
    if let Some(worker) = prefetch.filter(|_| indexer.disk_index.is_some()) {
        let joined = worker
            .join()
            .map_err(|_| io::Error::other("prefetch thread panicked"));
        return result.and(joined);
    }
    result
}
