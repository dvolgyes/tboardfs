use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use fuser::{Errno, INodeNo};
use rayon::ThreadPool;

use super::tree::Tree;
use crate::name;
use crate::source::{Discovered, Ordinary, Root, Shard};
use crate::view::{self, Dir, LiveIndex};

pub(crate) struct Refresh {
    pub scan: Option<Duration>,
    pub check: Duration,
}

pub(super) struct Indexer {
    pub root: Root,
    pub pool: ThreadPool,
    pub options: view::Options,
    pub refresh: Refresh,
    pub preload: Option<Pending>,
}

pub(super) struct Pending {
    path: PathBuf,
    shards: Vec<Shard>,
    result: OnceLock<Mutex<Option<(LiveIndex, Dir)>>>,
}

impl Pending {
    pub(super) fn new(path: PathBuf, shards: Vec<Shard>) -> Self {
        Self {
            path,
            shards,
            result: OnceLock::new(),
        }
    }

    fn load(&self, indexer: &Indexer) -> &Mutex<Option<(LiveIndex, Dir)>> {
        self.result.get_or_init(|| {
            let mut index = LiveIndex::default();
            let result = match index.refresh(
                &indexer.root,
                &self.path,
                &self.shards,
                &indexer.pool,
                &indexer.options,
                true,
            ) {
                Ok(dir) => dir.map(|dir| (index, dir)),
                Err(err) => {
                    eprintln!("tboardfs-rust: prefetch {}: {err}", self.path.display());
                    None
                }
            };
            Mutex::new(result)
        })
    }
}

impl Indexer {
    pub(super) fn prefetch(&self) {
        if let Some(preload) = &self.preload {
            preload.load(self);
        }
    }

    fn take(&self, path: &Path, shards: &[Shard]) -> Option<(LiveIndex, Dir)> {
        let preload = self.preload.as_ref()?;
        if preload.path != path || preload.shards != shards {
            return None;
        }
        preload.load(self).lock().unwrap().take()
    }
}

pub(super) struct Local {
    path: PathBuf,
    pub(super) base: String,
    pub(super) shortened: bool,
    pub(super) shortened_children: usize,
    pub(super) names: name::Map,
    shards: Vec<Shard>,
    ordinary: Vec<Ordinary>,
    index: Option<Box<LiveIndex>>,
    scanned: Instant,
    checked: Instant,
    dirty: bool,
    ordinary_dirty: bool,
    passthrough: bool,
}

impl Local {
    #[cfg(test)]
    pub(super) fn new(path: PathBuf, now: Instant) -> Self {
        Self::with_passthrough(path, now, false)
    }

    pub(super) fn with_passthrough(path: PathBuf, now: Instant, passthrough: bool) -> Self {
        Self {
            path,
            base: String::new(),
            shortened: false,
            shortened_children: 0,
            names: name::Map::new(),
            shards: Vec::new(),
            ordinary: Vec::new(),
            index: None,
            scanned: now,
            checked: now,
            dirty: false,
            ordinary_dirty: false,
            passthrough,
        }
    }

    pub(super) fn cold(&self) -> bool {
        self.index.is_none() && !self.shards.is_empty()
    }

    pub(super) fn raw_name(&self) -> &std::ffi::OsStr {
        self.path.file_name().expect("non-root source directory")
    }
}

pub(super) struct State {
    pub tree: Tree,
    paths: BTreeMap<PathBuf, INodeNo>,
}

impl State {
    pub(super) fn new(
        runs: BTreeMap<PathBuf, Discovered>,
        now: Instant,
        passthrough: bool,
    ) -> Self {
        let mut state = Self {
            tree: Tree::new(Local::with_passthrough(PathBuf::new(), now, passthrough)),
            paths: BTreeMap::from([(PathBuf::new(), INodeNo::ROOT)]),
        };
        for (path, discovered) in runs {
            let ino = state.add(&path, now, passthrough);
            let local = state.tree.local(ino);
            local.shards = discovered.events;
            local.ordinary = discovered.ordinary;
            local.ordinary_dirty = !local.ordinary.is_empty();
            local.dirty = true;
        }
        state
    }

    fn add(&mut self, path: &Path, now: Instant, passthrough: bool) -> INodeNo {
        if let Some(&ino) = self.paths.get(path) {
            return ino;
        }
        let parent = self.add(path.parent().expect("non-root folder"), now, passthrough);
        let ino = self.tree.source_dir(
            parent,
            Local::with_passthrough(path.to_owned(), now, passthrough),
        );
        self.paths.insert(path.to_owned(), ino);
        ino
    }

    fn remove(&mut self, ino: INodeNo) {
        let path = self.tree.local(ino).path.clone();
        self.paths
            .retain(|candidate, _| !candidate.starts_with(&path));
        self.tree.remove(ino);
    }

    fn prune(&mut self, mut ino: INodeNo) {
        while ino != INodeNo::ROOT
            && self.tree.local(ino).shards.is_empty()
            && self.tree.folder(ino).entries().is_empty()
        {
            let parent = self.tree.node(ino).parent;
            self.remove(ino);
            ino = parent;
        }
    }

    fn due(&mut self, ino: INodeNo, indexer: &Indexer, now: Instant) -> bool {
        indexer
            .refresh
            .scan
            .is_some_and(|age| now.duration_since(self.tree.local(ino).scanned) >= age)
    }

    fn scan(&mut self, ino: INodeNo, indexer: &Indexer, now: Instant) -> io::Result<bool> {
        if !self.due(ino, indexer, now) {
            return Ok(false);
        }
        let path = self.tree.local(ino).path.clone();
        let passthrough = self.tree.local(ino).passthrough;
        let listing = match indexer.root.scan(&path, passthrough) {
            Ok(listing) => listing,
            Err(err) if err.kind() == io::ErrorKind::NotFound => Default::default(),
            Err(err) => return Err(err),
        };
        let old_dirs: Vec<_> = self
            .tree
            .get(ino)
            .expect("live source directory")
            .folder()
            .expect("source directory")
            .entries()
            .iter()
            .filter_map(|(_, child)| {
                let node = self.tree.get(*child).expect("live child");
                (node.owner == *child && matches!(node.data, super::tree::Data::Dir(_)))
                    .then_some(*child)
            })
            .collect();
        for child in old_dirs {
            if listing
                .dirs
                .binary_search(&self.tree.local(child).path)
                .is_err()
            {
                self.remove(child);
            }
        }
        for child in listing.dirs.iter() {
            if !self.paths.contains_key(child) {
                for (path, discovered) in indexer.root.discover(child, passthrough)? {
                    let child = self.add(&path, now, passthrough);
                    let local = self.tree.local(child);
                    local.shards = discovered.events;
                    local.ordinary = discovered.ordinary;
                    local.ordinary_dirty = !local.ordinary.is_empty();
                    local.dirty = true;
                }
            }
        }
        let local = self.tree.local(ino);
        local.scanned = now;
        local.checked = now;
        local.dirty |= local.shards != listing.events;
        local.ordinary_dirty |= local.ordinary != listing.ordinary;
        local.shards = listing.events;
        local.ordinary = listing.ordinary;
        Ok(true)
    }

    fn restat(&mut self, ino: INodeNo, indexer: &Indexer, now: Instant) -> io::Result<bool> {
        let local = self.tree.local(ino);
        if now.duration_since(local.checked) < indexer.refresh.check {
            return Ok(false);
        }
        let shards: Vec<_> = local
            .shards
            .iter()
            .map(|shard| indexer.root.restat(&shard.path))
            .filter_map(Result::transpose)
            .collect::<io::Result<_>>()?;
        local.checked = now;
        if local.shards != shards {
            local.shards = shards;
            local.dirty = true;
        }
        Ok(true)
    }

    fn refresh(
        &mut self,
        ino: INodeNo,
        indexer: &Indexer,
        scanned: bool,
        checked: bool,
    ) -> io::Result<()> {
        let local = self.tree.local(ino);
        let check_sidecars = checked && local.index.as_deref().is_some_and(LiveIndex::has_sidecars);
        if !local.dirty
            && !local.ordinary_dirty
            && (local.shards.is_empty() || !(scanned || check_sidecars))
        {
            return Ok(());
        }
        let dir = if local.shards.is_empty() {
            local.index = None;
            Some(Dir::default())
        } else if let Some((index, dir)) = (!scanned)
            .then(|| indexer.take(&local.path, &local.shards))
            .flatten()
        {
            local.index = Some(Box::new(index));
            Some(dir)
        } else {
            local.index.get_or_insert_with(Default::default).refresh(
                &indexer.root,
                &local.path,
                &local.shards,
                &indexer.pool,
                &indexer.options,
                scanned,
            )?
        };
        local.dirty = false;
        let publish_ordinary = std::mem::take(&mut local.ordinary_dirty)
            || (dir.is_some() && !local.ordinary.is_empty());
        if let Some(dir) = dir {
            self.tree.publish(ino, dir);
        }
        if publish_ordinary {
            let ordinary = std::mem::take(&mut self.tree.local(ino).ordinary);
            self.tree.publish_ordinary(ino, &ordinary);
            self.tree.local(ino).ordinary = ordinary;
        }
        Ok(())
    }

    pub(super) fn touch(&mut self, ino: INodeNo, indexer: &Indexer) -> Result<(), Errno> {
        let owner = self.tree.visible(ino)?.owner;
        let now = Instant::now();
        self.update(owner, indexer, now).map_err(|err| {
            eprintln!("tboardfs-rust: refreshing inode {}: {err}", owner.0);
            Errno::EIO
        })
    }

    fn update(&mut self, owner: INodeNo, indexer: &Indexer, now: Instant) -> io::Result<()> {
        let parent = self.tree.node(owner).parent;
        if parent != owner && self.due(owner, indexer, now) {
            self.scan(parent, indexer, now)?;
            if self.tree.visible(owner).is_err() {
                return Ok(());
            }
        }
        let scanned = self.scan(owner, indexer, now)?;
        let checked = !scanned && self.restat(owner, indexer, now)?;
        self.refresh(owner, indexer, scanned, checked)?;
        self.prune(owner);
        Ok(())
    }
}
