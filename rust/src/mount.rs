mod live;
mod tree;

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

use crate::source::Root;
use crate::view::{self, Content, Npy, NpyBody, Span};

const TTL: Duration = Duration::from_secs(60);

struct Mount {
    state: Mutex<State>,
    indexer: Arc<Indexer>,
    ttl: Duration,
    read_buf: Mutex<Vec<u8>>,
    ordinary_handles: Mutex<HashMap<u64, Arc<File>>>,
    next_ordinary: AtomicU64,
    uid: u32,
    gid: u32,
}

impl Mount {
    fn touch(&self, state: &mut State, ino: INodeNo) -> Result<(), Errno> {
        state.touch(ino, &self.indexer)
    }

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
            Data::Physical(_, size) => (*size, 0o444, 1),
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
        &self,
        ino: INodeNo,
        span: &Span,
        offset: u64,
        size: usize,
        prefix: &[u8],
        reply: ReplyData,
    ) {
        let mut buffer = self.read_buf.lock().unwrap();
        let output = read_space(&mut buffer, size);
        output[..prefix.len()].copy_from_slice(prefix);
        match span
            .source
            .read(&mut output[prefix.len()..], span.offset + offset)
        {
            Ok(()) => reply.data(output),
            Err(err) => read_error(ino, err, reply),
        }
    }

    fn read_npy(&self, ino: INodeNo, file: &Npy, offset: usize, size: usize, reply: ReplyData) {
        let tail = offset.saturating_sub(file.header.len());
        let prefix = file.header.get(offset..).unwrap_or_default();
        let prefix = &prefix[..prefix.len().min(size)];
        match &file.body {
            NpyBody::Span(span) if prefix.len() == size => match span.source.check() {
                Ok(()) => reply.data(prefix),
                Err(err) => read_error(ino, err, reply),
            },
            NpyBody::Span(span) => self.read_span(ino, span, tail as u64, size, prefix, reply),
            NpyBody::Bytes(data) => {
                let data = &data[tail..][..size - prefix.len()];
                if prefix.is_empty() {
                    reply.data(data);
                } else if data.is_empty() {
                    reply.data(prefix);
                } else {
                    let mut buffer = self.read_buf.lock().unwrap();
                    let output = read_space(&mut buffer, size);
                    output[..prefix.len()].copy_from_slice(prefix);
                    output[prefix.len()..].copy_from_slice(data);
                    reply.data(output);
                }
            }
        }
    }
}

fn read_space(buffer: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if buffer.len() < size {
        buffer.resize(size, 0);
    }
    &mut buffer[..size]
}

fn read_error(ino: INodeNo, err: io::Error, reply: ReplyData) {
    eprintln!("tboardfs-rust: reading inode {}: {err}", ino.0);
    reply.error(Errno::EIO);
}

impl Filesystem for Mount {
    fn init(&mut self, _: &Request, config: &mut KernelConfig) -> io::Result<()> {
        let _ = config.add_capabilities(InitFlags::FUSE_DO_READDIRPLUS);
        Ok(())
    }

    fn lookup(&self, _: &Request, parent: INodeNo, name: &OsStr, reply: ReplyEntry) {
        let mut state = self.state.lock().unwrap();
        let result = self.touch(&mut state, parent).and_then(|()| {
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
        let mut state = self.state.lock().unwrap();
        let result = self
            .touch(&mut state, ino)
            .and_then(|()| state.tree.visible(ino));
        match result {
            Ok(node) => reply.attr(&self.entry_ttl(node), &self.attr(ino, node)),
            Err(err) => reply.error(err),
        }
    }

    fn opendir(&self, _: &Request, ino: INodeNo, _: OpenFlags, reply: ReplyOpen) {
        let mut state = self.state.lock().unwrap();
        match self.touch(&mut state, ino).and_then(|()| {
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
        let path = {
            let mut state = self.state.lock().unwrap();
            let path = match state.tree.visible(ino).map(|node| &node.data) {
                Ok(Data::Physical(path, _)) => Some(path.clone()),
                Ok(Data::Dir(_)) => return reply.error(Errno::EISDIR),
                Ok(Data::File(_)) => None,
                Err(err) => return reply.error(err),
            };
            state.tree.hold(ino);
            path
        };
        let handle = if let Some(path) = path {
            match self.indexer.root.open_ordinary(&path) {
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
        let state = self.state.lock().unwrap();
        let node = match state.tree.get(ino) {
            Ok(node) => node,
            Err(err) => return reply.error(err),
        };
        if matches!(node.data, Data::Physical(_, _)) {
            drop(state);
            let file = match self
                .ordinary_handles
                .lock()
                .unwrap()
                .get(&handle.0)
                .cloned()
            {
                Some(file) => file,
                None => return reply.error(Errno::EIO),
            };
            let mut buffer = self.read_buf.lock().unwrap();
            let output = read_space(&mut buffer, size as usize);
            return match file.read_at(output, offset) {
                Ok(count) => reply.data(&output[..count]),
                Err(err) => read_error(ino, err, reply),
            };
        }
        let content = match &node.data {
            Data::File(content) => content,
            Data::Dir(_) => return reply.error(Errno::EISDIR),
            Data::Physical(_, _) => unreachable!(),
        };
        let size = content.len().saturating_sub(offset).min(size.into()) as usize;
        if size == 0 {
            return reply.data(&[]);
        }
        match content.base() {
            Content::Bytes(data) => reply.data(&data[offset as usize..][..size]),
            Content::Static(data) => reply.data(&data[offset as usize..][..size]),
            Content::Derived(source, data) => {
                if source.check().is_err() {
                    return reply.error(Errno::EIO);
                }
                reply.data(&data[offset as usize..][..size]);
            }
            Content::Span(span) => self.read_span(ino, span, offset, size, &[], reply),
            Content::Npy(file) => self.read_npy(ino, file, offset as usize, size, reply),
            Content::Shared(_) => unreachable!("resolved content"),
        }
    }
}

pub(crate) fn mount(
    root: Root,
    mountpoint: &Path,
    workers: usize,
    options: view::Options,
    refresh: Refresh,
    passthrough: bool,
) -> io::Result<()> {
    let runs = root.discover(Path::new(""), passthrough)?;
    let newest = runs
        .iter()
        .max_by_key(|(_, discovered)| discovered.events.iter().map(|shard| shard.modified).max())
        .map(|(path, discovered)| (path.clone(), discovered.events.clone()));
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
        preload: newest.map(|(path, shards)| Pending::new(path, shards)),
    });
    let fs = Mount {
        state: Mutex::new(state),
        indexer: indexer.clone(),
        ttl,
        read_buf: Mutex::new(Vec::new()),
        ordinary_handles: Mutex::new(HashMap::new()),
        next_ordinary: AtomicU64::new(1 << 63),
        uid: rustix::process::geteuid().as_raw(),
        gid: rustix::process::getegid().as_raw(),
    };
    let mut options = Config::default();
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
    if indexer.preload.is_some() {
        std::thread::Builder::new()
            .name("tboardfs-prefetch".into())
            .spawn(move || indexer.prefetch())?;
    }
    session.run()
}
