use std::ffi::OsStr;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use fuser::{
    Config, Errno, FileAttr, FileHandle, FileType, Filesystem, FopenFlags, Generation, INodeNo,
    InitFlags, KernelConfig, LockOwner, MountOption, OpenAccMode, OpenFlags, ReplyAttr, ReplyData,
    ReplyDirectory, ReplyDirectoryPlus, ReplyEntry, ReplyOpen, Request,
};
use rayon::ThreadPool;

use crate::source::{Root, Shard};
use crate::view::{self, Content, Dir, Entry, Npy, NpyBody, Span};

const TTL: Duration = Duration::from_secs(60);

struct Indexer {
    root: Root,
    pool: ThreadPool,
    options: view::Options,
}

struct Run {
    indexer: Arc<Indexer>,
    shards: Vec<Shard>,
    index: OnceLock<Option<Mutex<Dir>>>,
}

impl Run {
    fn load(&self) -> Option<&Mutex<Dir>> {
        self.index
            .get_or_init(|| {
                let indexer = &self.indexer;
                match view::index(&indexer.root, &self.shards, &indexer.pool, &indexer.options) {
                    Ok(dir) => Some(Mutex::new(dir)),
                    Err(err) => {
                        eprintln!("tboardfs-rust: {err}");
                        None
                    }
                }
            })
            .as_ref()
    }
}

#[derive(Default)]
struct Folder {
    children: Vec<(String, INodeNo)>,
    run: Option<Arc<Run>>,
}

impl Folder {
    fn child(&self, name: &OsStr) -> Option<INodeNo> {
        let index = self
            .children
            .binary_search_by(|(candidate, _)| OsStr::new(candidate).cmp(name))
            .ok()?;
        Some(self.children[index].1)
    }
}

enum NodeData {
    Dir(Folder),
    File(Content),
}

struct Node {
    parent: INodeNo,
    data: NodeData,
}

impl Node {
    fn kind(&self) -> FileType {
        match self.data {
            NodeData::Dir(_) => FileType::Directory,
            NodeData::File(_) => FileType::RegularFile,
        }
    }

    fn folder(&self) -> Result<&Folder, Errno> {
        match &self.data {
            NodeData::Dir(folder) => Ok(folder),
            NodeData::File(_) => Err(Errno::ENOTDIR),
        }
    }
}

struct Tree(Vec<Node>);

impl Tree {
    fn new() -> Self {
        Self(vec![Node {
            parent: INodeNo::ROOT,
            data: NodeData::Dir(Folder::default()),
        }])
    }

    fn get(&self, ino: INodeNo) -> Result<&Node, Errno> {
        ino.0
            .checked_sub(1)
            .and_then(|index| self.0.get(index as usize))
            .ok_or(Errno::ENOENT)
    }

    fn folder(&mut self, ino: INodeNo) -> &mut Folder {
        match &mut self.0[ino.0 as usize - 1].data {
            NodeData::Dir(folder) => folder,
            NodeData::File(_) => unreachable!(),
        }
    }

    fn push(&mut self, parent: INodeNo, data: NodeData) -> INodeNo {
        self.0.push(Node { parent, data });
        INodeNo(self.0.len() as u64)
    }

    fn dir(&mut self, parent: INodeNo, name: String) -> INodeNo {
        let index = self
            .folder(parent)
            .children
            .binary_search_by(|(part, _)| part.cmp(&name));
        match index {
            Ok(index) => self.folder(parent).children[index].1,
            Err(index) => {
                let ino = self.push(parent, NodeData::Dir(Folder::default()));
                self.folder(parent).children.insert(index, (name, ino));
                ino
            }
        }
    }

    fn publish(&mut self, parent: INodeNo, dir: Dir) {
        let mut pending = vec![(parent, dir)];
        while let Some((parent, dir)) = pending.pop() {
            let mut children = std::mem::take(&mut self.folder(parent).children);
            children.reserve(dir.0.len());
            for (name, entry) in dir.0 {
                let ino = match entry {
                    Entry::Dir(dir) => {
                        let ino = self.push(parent, NodeData::Dir(Folder::default()));
                        pending.push((ino, dir));
                        ino
                    }
                    Entry::File(file) => self.push(parent, NodeData::File(file.content)),
                };
                children.push((name, ino));
            }
            children.sort_unstable_by(|left, right| left.0.cmp(&right.0));
            self.folder(parent).children = children;
        }
    }
}

struct Mount {
    tree: Mutex<Tree>,
    read_buf: Mutex<Vec<u8>>,
    uid: u32,
    gid: u32,
}

impl Mount {
    fn index(&self, ino: INodeNo) -> Result<(), Errno> {
        let run = self.tree.lock().unwrap().get(ino)?.folder()?.run.clone();
        if let Some(run) = run {
            let dir = run.load().ok_or(Errno::EIO)?;
            let mut tree = self.tree.lock().unwrap();
            if tree.folder(ino).run.take().is_some() {
                tree.publish(ino, std::mem::take(&mut *dir.lock().unwrap()));
            }
        }
        Ok(())
    }

    fn attr(&self, ino: INodeNo, node: &Node) -> FileAttr {
        let (size, perm, nlink) = match &node.data {
            NodeData::Dir(_) => (0, 0o555, 2),
            NodeData::File(content) => (content.len(), 0o444, 1),
        };
        FileAttr {
            ino,
            size,
            blocks: size.div_ceil(512),
            atime: UNIX_EPOCH,
            mtime: UNIX_EPOCH,
            ctime: UNIX_EPOCH,
            crtime: UNIX_EPOCH,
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

    fn lookup_attr(&self, parent: INodeNo, name: &OsStr) -> Result<Option<FileAttr>, Errno> {
        let tree = self.tree.lock().unwrap();
        let ino = tree.get(parent)?.folder()?.child(name);
        ino.map(|ino| tree.get(ino).map(|node| self.attr(ino, node)))
            .transpose()
    }

    fn entries(
        &self,
        ino: INodeNo,
        offset: u64,
        mut add: impl FnMut(INodeNo, u64, &str, &Node) -> bool,
    ) -> Result<(), Errno> {
        self.index(ino)?;
        let tree = self.tree.lock().unwrap();
        let node = tree.get(ino)?;
        let folder = node.folder()?;
        let offset = usize::try_from(offset).unwrap_or(usize::MAX);
        for (i, (target, name)) in [(ino, "."), (node.parent, "..")]
            .into_iter()
            .enumerate()
            .skip(offset)
        {
            if add(target, (i + 1) as u64, name, tree.get(target)?) {
                return Ok(());
            }
        }
        for (i, (name, target)) in folder
            .children
            .iter()
            .enumerate()
            .skip(offset.saturating_sub(2))
        {
            if add(*target, (i + 3) as u64, name, tree.get(*target)?) {
                break;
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
        let result = self.lookup_attr(parent, name).and_then(|result| {
            if result.is_some() {
                return Ok(result);
            }
            self.index(parent)?;
            self.lookup_attr(parent, name)
        });
        match result {
            Ok(Some(attr)) => reply.entry(&TTL, &attr, Generation(0)),
            Ok(None) => reply.error(Errno::ENOENT),
            Err(err) => reply.error(err),
        }
    }

    fn getattr(&self, _: &Request, ino: INodeNo, _: Option<FileHandle>, reply: ReplyAttr) {
        let tree = self.tree.lock().unwrap();
        match tree.get(ino) {
            Ok(node) => reply.attr(&TTL, &self.attr(ino, node)),
            Err(err) => reply.error(err),
        }
    }

    fn readdir(
        &self,
        _: &Request,
        ino: INodeNo,
        _: FileHandle,
        offset: u64,
        mut reply: ReplyDirectory,
    ) {
        match self.entries(ino, offset, |target, next, name, node| {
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
        _: FileHandle,
        offset: u64,
        mut reply: ReplyDirectoryPlus,
    ) {
        match self.entries(ino, offset, |target, next, name, node| {
            reply.add(
                target,
                next,
                name,
                &TTL,
                &self.attr(target, node),
                Generation(0),
            )
        }) {
            Ok(()) => reply.ok(),
            Err(err) => reply.error(err),
        }
    }

    fn open(&self, _: &Request, ino: INodeNo, flags: OpenFlags, _: bool, reply: ReplyOpen) {
        let tree = self.tree.lock().unwrap();
        match tree.get(ino).map(|node| &node.data) {
            Ok(NodeData::File(_)) if flags.acc_mode() == OpenAccMode::O_RDONLY => {
                reply.opened(FileHandle(0), FopenFlags::FOPEN_DIRECT_IO);
            }
            Ok(NodeData::File(_)) => reply.error(Errno::EROFS),
            Ok(NodeData::Dir(_)) => reply.error(Errno::EISDIR),
            Err(err) => reply.error(err),
        }
    }

    fn read(
        &self,
        _: &Request,
        ino: INodeNo,
        _: FileHandle,
        offset: u64,
        size: u32,
        _: OpenFlags,
        _: Option<LockOwner>,
        reply: ReplyData,
    ) {
        let tree = self.tree.lock().unwrap();
        let content = match tree.get(ino).map(|node| &node.data) {
            Ok(NodeData::File(content)) => content,
            Ok(NodeData::Dir(_)) => return reply.error(Errno::EISDIR),
            Err(err) => return reply.error(err),
        };
        let size = content.len().saturating_sub(offset).min(size.into()) as usize;
        if size == 0 {
            return reply.data(&[]);
        }
        match content.base() {
            Content::Bytes(data) => reply.data(&data[offset as usize..][..size]),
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
) -> io::Result<()> {
    let runs = root.discover()?;
    let indexer = Arc::new(Indexer {
        root,
        pool: rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(io::Error::other)?,
        options,
    });
    let mut tree = Tree::new();
    let mut newest: Option<(SystemTime, Arc<Run>)> = None;
    for (path, shards) in runs {
        let ino = view::run_name(&path).fold(INodeNo::ROOT, |parent, name| tree.dir(parent, name));
        let time = shards
            .iter()
            .map(|shard| shard.modified)
            .max()
            .expect("nonempty run");
        let run = Arc::new(Run {
            indexer: indexer.clone(),
            shards,
            index: OnceLock::new(),
        });
        if newest.as_ref().is_none_or(|(last, _)| time > *last) {
            newest = Some((time, run.clone()));
        }
        tree.folder(ino).run = Some(run);
    }
    let fs = Mount {
        tree: Mutex::new(tree),
        read_buf: Mutex::new(Vec::new()),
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
    if let Some((_, run)) = newest {
        std::thread::Builder::new()
            .name("tboardfs-prefetch".into())
            .spawn(move || {
                run.load();
            })?;
    }
    session.run()
}
