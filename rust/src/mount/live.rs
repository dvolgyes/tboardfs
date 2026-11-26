use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use fuser::{Errno, INodeNo};
use rayon::ThreadPool;
use rayon::prelude::*;

use super::tree::Tree;
use crate::disk_index::DiskIndex;
use crate::name;
use crate::source::{Discovered, Ordinary, Root, Shard, Source};
use crate::view::{self, Dir, LiveIndex};

const PREFETCH_FILES: usize = 8;

pub(super) fn newest<'a>(shards: impl Iterator<Item = &'a Shard>) -> Vec<Shard> {
    let mut selected: Vec<&Shard> = Vec::with_capacity(PREFETCH_FILES);
    let order = |a: &Shard, b: &Shard| {
        b.modified
            .cmp(&a.modified)
            .then_with(|| a.path.cmp(&b.path))
    };
    for shard in shards {
        if let Some(i) = selected
            .iter()
            .position(|seen| seen.identity() == shard.identity())
        {
            if order(selected[i], shard).is_le() {
                continue;
            }
            selected.remove(i);
        }
        let i = selected.partition_point(|seen| order(seen, shard).is_le());
        if i < PREFETCH_FILES {
            if selected.len() == PREFETCH_FILES {
                selected.pop();
            }
            selected.insert(i, shard);
        }
    }
    selected.into_iter().cloned().collect()
}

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
    pub disk_index: Option<DiskIndex>,
    pub activity: Activity,
}

#[derive(Default)]
pub(super) struct Activity {
    state: Mutex<ActivityState>,
    idle: Condvar,
}

#[derive(Default)]
struct ActivityState {
    foreground: usize,
    stopped: bool,
}

struct Foreground<'a>(Option<&'a Activity>);

impl Drop for Foreground<'_> {
    fn drop(&mut self) {
        let Some(activity) = self.0 else {
            return;
        };
        let mut state = activity.state.lock().unwrap();
        state.foreground -= 1;
        if state.foreground == 0 {
            activity.idle.notify_all();
        }
    }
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

    fn take(&self, indexer: &Indexer, path: &Path, shards: &[Shard]) -> Option<(LiveIndex, Dir)> {
        if self.path != path || self.shards != shards {
            return None;
        }
        self.load(indexer).lock().unwrap().take()
    }
}

impl Indexer {
    pub(super) fn activity(&self) -> impl Drop + '_ {
        let active = self.disk_index.as_ref().map(|_| &self.activity);
        if let Some(activity) = active {
            activity.state.lock().unwrap().foreground += 1;
        }
        Foreground(active)
    }

    pub(super) fn stop(&self) {
        self.activity.state.lock().unwrap().stopped = true;
        self.activity.idle.notify_all();
    }

    fn checkpoint(&self) -> io::Result<()> {
        let state = self.activity.state.lock().unwrap();
        let state = self
            .activity
            .idle
            .wait_while(state, |state| state.foreground != 0 && !state.stopped)
            .unwrap();
        if state.stopped {
            Err(io::ErrorKind::Interrupted.into())
        } else {
            Ok(())
        }
    }

    pub(super) fn prefetch(&self, shards: Vec<Shard>) {
        let Some(cache) = &self.disk_index else {
            if let Some(preload) = &self.preload {
                preload.load(self);
            }
            return;
        };
        let mut jobs = Vec::with_capacity(shards.len());
        for shard in &shards {
            if self.checkpoint().is_err() {
                return;
            }
            match self.root.source(shard) {
                Ok(source) if !matches!(cache.load(&source), Ok(Some(_))) => {
                    jobs.push((shard, source));
                }
                Ok(_) => {}
                Err(err) => eprintln!("tboardfs-rust: prefetch {}: {err}", shard.path.display()),
            }
        }
        if jobs.is_empty() || self.checkpoint().is_err() {
            return;
        }
        let build = match cache.begin() {
            Ok(Some(build)) => build,
            Ok(None) => return,
            Err(err) => {
                eprintln!("tboardfs-rust: opening prefetch writers: {err}");
                return;
            }
        };
        let warm =
            |(_, source): &(&Shard, Source)| view::warm_shard(source, &build, || self.checkpoint());
        let report = |shard: &Shard, result: io::Result<()>| {
            if let Err(err) = result {
                if err.kind() != io::ErrorKind::Interrupted
                    || !self.activity.state.lock().unwrap().stopped
                {
                    eprintln!("tboardfs-rust: prefetch {}: {err}", shard.path.display());
                }
            }
        };
        if jobs.len() == 1 {
            report(jobs[0].0, warm(&jobs[0]));
            return;
        }
        let pool = match rayon::ThreadPoolBuilder::new()
            .num_threads(jobs.len())
            .thread_name(|i| format!("tboardfs-warm-{i}"))
            .build()
        {
            Ok(pool) => pool,
            Err(err) => {
                eprintln!("tboardfs-rust: creating prefetch pool: {err}");
                return;
            }
        };
        let results: Vec<_> = pool.install(|| jobs.par_iter().map(warm).collect());
        for (job, result) in jobs.iter().zip(results) {
            let result = match result {
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => warm(job),
                result => result,
            };
            report(job.0, result);
        }
    }
}

pub(super) struct Local {
    path: PathBuf,
    pub(super) base: String,
    pub(super) shortened: bool,
    pub(super) shortened_children: usize,
    pub(super) names: name::Map,
    shards: Arc<Vec<Shard>>,
    ordinary: Vec<Ordinary>,
    index: Option<Box<LiveIndex>>,
    update_lock: Arc<Mutex<()>>,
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
            shards: Arc::default(),
            ordinary: Vec::new(),
            index: None,
            update_lock: Arc::default(),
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
            local.shards = Arc::new(discovered.events);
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
                    local.shards = Arc::new(discovered.events);
                    local.ordinary = discovered.ordinary;
                    local.ordinary_dirty = !local.ordinary.is_empty();
                    local.dirty = true;
                }
            }
        }
        let local = self.tree.local(ino);
        local.scanned = now;
        local.checked = now;
        if *local.shards != listing.events {
            local.shards = Arc::new(listing.events);
            local.dirty = true;
        }
        local.ordinary_dirty |= local.ordinary != listing.ordinary;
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
        if *local.shards != shards {
            local.shards = Arc::new(shards);
            local.dirty = true;
        }
        Ok(true)
    }

    pub(super) fn touch(
        state: &Mutex<State>,
        ino: INodeNo,
        indexer: &Indexer,
    ) -> Result<(), Errno> {
        let _activity = indexer.activity();
        loop {
            let (owner, owner_lock) = {
                let mut state = state.lock().unwrap();
                let owner = state.tree.visible(ino)?.owner;
                (owner, state.tree.local(owner).update_lock.clone())
            };
            let _local = owner_lock.lock().unwrap();
            let work = (|| -> io::Result<Option<_>> {
                let mut state = state.lock().unwrap();
                if state.tree.visible(ino).map(|node| node.owner) != Ok(owner)
                    || !Arc::ptr_eq(&owner_lock, &state.tree.local(owner).update_lock)
                {
                    return Ok(None);
                }
                let now = Instant::now();
                let parent = state.tree.node(owner).parent;
                if parent != owner && state.due(owner, indexer, now) {
                    state.scan(parent, indexer, now)?;
                    if state.tree.visible(ino).map(|node| node.owner) != Ok(owner) {
                        return Ok(None);
                    }
                }
                let scanned = state.scan(owner, indexer, now)?;
                let checked = !scanned && state.restat(owner, indexer, now)?;
                let local = state.tree.local(owner);
                let check_sidecars =
                    checked && local.index.as_deref().is_some_and(LiveIndex::has_sidecars);
                if !local.dirty
                    && !local.ordinary_dirty
                    && (local.shards.is_empty() || !(scanned || check_sidecars))
                {
                    state.prune(owner);
                    return Ok(None);
                }
                let path = local.path.clone();
                let shards = local.shards.clone();
                let ordinary_only = shards.is_empty();
                let index = local
                    .index
                    .take()
                    .filter(|_| !ordinary_only)
                    .map(|index| *index);
                Ok(Some((path, shards, index, scanned, ordinary_only)))
            })()
            .map_err(|err| {
                eprintln!("tboardfs-rust: refreshing inode {}: {err}", owner.0);
                Errno::EIO
            })?;
            let Some((path, shards, mut live_index, scanned, ordinary_only)) = work else {
                return Ok(());
            };
            let result = if ordinary_only {
                Ok(Some(Dir::default()))
            } else if let Some((index, dir)) = indexer
                .preload
                .as_ref()
                .filter(|_| !scanned && live_index.is_none())
                .and_then(|preload| preload.take(indexer, &path, &shards))
            {
                live_index = Some(index);
                Ok(Some(dir))
            } else {
                live_index
                    .get_or_insert_with(Default::default)
                    .refresh_cached(
                        &indexer.root,
                        &path,
                        &shards,
                        &indexer.pool,
                        &indexer.options,
                        scanned,
                        indexer.disk_index.as_ref(),
                    )
            };
            let mut state = state.lock().unwrap();
            if state.tree.visible(ino).map(|node| node.owner) != Ok(owner) {
                continue;
            }
            let local = state.tree.local(owner);
            if !Arc::ptr_eq(&owner_lock, &local.update_lock) {
                continue;
            }
            if local.path != path || !Arc::ptr_eq(&local.shards, &shards) {
                continue;
            }
            match result {
                Err(err) => {
                    if let Some(index) = live_index {
                        local.index = Some(Box::new(index));
                    }
                    eprintln!("tboardfs-rust: refreshing inode {}: {err}", owner.0);
                    return Err(Errno::EIO);
                }
                Ok(dir) => {
                    if let Some(index) = live_index {
                        local.index = Some(Box::new(index));
                    }
                    local.dirty = false;
                    let publish_ordinary = std::mem::take(&mut local.ordinary_dirty)
                        || (dir.is_some() && !local.ordinary.is_empty());
                    if let Some(dir) = dir {
                        state.tree.publish(owner, dir);
                    }
                    if publish_ordinary {
                        let ordinary = std::mem::take(&mut state.tree.local(owner).ordinary);
                        state.tree.publish_ordinary(owner, &ordinary);
                        state.tree.local(owner).ordinary = ordinary;
                    }
                    state.prune(owner);
                    return Ok(());
                }
            }
        }
    }
}
