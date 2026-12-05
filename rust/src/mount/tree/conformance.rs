//! Model-based conformance test of [`Tree`] against `rust/spec/FuseKernel.tla`.
//!
//! A seeded driver plays the kernel environment of the spec and the refresh
//! operations of `live.rs` against a real `Tree`, the same way the handlers in
//! `mount.rs` call it.  After every step it checks the spec's invariants on the
//! real tree.  Arc identity stands for the spec's listing identity, and a
//! generation recorded by the kernel side stands for a `<<slot, gen>>` pair.

use std::collections::BTreeMap;
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::time::Instant;

use super::*;
use crate::source::Ordinary;

const SEEDS: u64 = 100;
const STEPS: usize = 300;
const NAMES: [&str; 3] = ["a", "b", "c"];

/// SplitMix64, so that a failing seed replays without extra dependencies.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> Option<T> {
        (!items.is_empty()).then(|| items[self.below(items.len())])
    }
}

type Ref = (INodeNo, u64);

/// One driver step: its name and up to three numeric arguments.
struct Op(&'static str, [u64; 3]);

impl std::fmt::Display for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{:?}", self.0, self.1)
    }
}

/// Writes a run as `TraceData.tla` for `rust/spec/TraceFuse.tla`.
///
/// Each event carries the operation, its arguments and the observed tree
/// after it.  File handles are renamed to the smallest free number, because
/// the spec has a fixed handle set and may reuse any closed handle.
struct Tracer {
    path: PathBuf,
    events: Vec<String>,
    handles: BTreeMap<FileHandle, u64>,
    slots: usize,
    max_handle: u64,
}

impl Tracer {
    fn new(dir: &std::path::Path, seed: u64) -> Self {
        let path = dir.join(format!("seed-{seed}"));
        std::fs::create_dir_all(&path).expect("trace directory");
        Self {
            path: path.join("TraceData.tla"),
            events: Vec::new(),
            handles: BTreeMap::new(),
            slots: 1,
            max_handle: 1,
        }
    }

    fn record(&mut self, harness: &Harness, op: &Op) {
        let Op(kind, mut args) = *op;
        match kind {
            "opendir" => {
                let free = (1..).find(|h| !self.handles.values().any(|v| v == h));
                let handle = free.expect("free handle");
                self.max_handle = self.max_handle.max(handle);
                self.handles.insert(FileHandle(args[1]), handle);
                args[1] = handle;
            }
            "readdirplus" => args[0] = self.handles[&FileHandle(args[0])],
            "releasedir" => {
                args[1] = self
                    .handles
                    .remove(&FileHandle(args[1]))
                    .expect("open handle");
            }
            _ => {}
        }
        self.slots = self.slots.max(harness.tree.nodes.len());
        self.events.push(format!(
            "[op |-> \"{kind}\", a |-> {}, b |-> {}, c |-> {}, post |-> {}]",
            args[0],
            args[1],
            args[2],
            self.observe(harness)
        ));
    }

    fn kids(tree: &Tree, list: Option<&Arc<Listing>>) -> String {
        let kids: Vec<_> = list
            .into_iter()
            .flat_map(|l| l.iter())
            .map(|(_, c)| {
                format!(
                    "<<{}, {}>>",
                    c.0,
                    tree.get(*c).map_or(0, |n| n.generation.0)
                )
            })
            .collect();
        format!("{{{}}}", kids.join(", "))
    }

    fn observe(&self, harness: &Harness) -> String {
        let tree = &harness.tree;
        let nodes: Vec<_> = (1..=tree.nodes.len() as u64)
            .map(|ino| match tree.get(INodeNo(ino)) {
                Err(_) => "Empty".to_owned(),
                Ok(node) => {
                    let link = match node.link {
                        Link::Attached => "A",
                        Link::Detached => "D",
                        Link::Pruning => "P",
                    };
                    let list = node.folder().ok().and_then(|f| f.children.as_ref());
                    format!(
                        "[parent |-> {}, gen |-> {}, link |-> \"{link}\", dir |-> {}, \
                         lookups |-> {}, holds |-> {}, children |-> {}, kids |-> {}]",
                        node.parent.0,
                        node.generation.0,
                        if node.folder().is_ok() {
                            "TRUE"
                        } else {
                            "FALSE"
                        },
                        node.lookups,
                        node.holds,
                        node.children,
                        Self::kids(tree, list)
                    )
                }
            })
            .collect();
        let mut dirs = Vec::new();
        let mut share = Vec::new();
        for (handle, list) in &tree.dirs {
            let h = self.handles[handle];
            let ((ino, generation), _) = harness.kernel.dirs[handle];
            let owned = list.as_ref().is_some_and(|list| {
                tree.get(ino)
                    .ok()
                    .and_then(|n| n.folder().ok())
                    .and_then(|f| f.children.as_ref())
                    .is_some_and(|current| Arc::ptr_eq(current, list))
            });
            dirs.push(format!(
                "[h |-> {h}, ino |-> {}, gen |-> {generation}, kids |-> {}, owned |-> {}]",
                ino.0,
                Self::kids(tree, list.as_ref()),
                if owned { "TRUE" } else { "FALSE" }
            ));
            for (other, list2) in &tree.dirs {
                let g = self.handles[other];
                if let (Some(a), Some(b)) = (list, list2)
                    && h < g
                    && Arc::ptr_eq(a, b)
                {
                    share.push(format!("<<{h}, {g}>>"));
                }
            }
        }
        format!(
            "[node |-> <<{}>>, dirs |-> {{{}}}, share |-> {{{}}}]",
            nodes.join(", "),
            dirs.join(", "),
            share.join(", ")
        )
    }

    fn write(&self, harness: &Harness) {
        let root = harness.tree.get(INodeNo::ROOT).expect("root").generation.0;
        let text = format!(
            "---- MODULE TraceData ----\nG0 == {root}\nTN == {}\nTH == {}\n\
             Empty == [parent |-> 0, gen |-> 0, link |-> \"F\", dir |-> FALSE, \
             lookups |-> 0, holds |-> 0, children |-> 0, kids |-> {{}}]\n\
             Trace == <<\n{}\n>>\n====\n",
            self.slots,
            self.max_handle,
            self.events.join(",\n")
        );
        std::fs::write(&self.path, text).expect("trace file");
    }
}

/// Kernel state of `FuseKernel.tla`: `kref`, `reply`, `kopen` and the open
/// directory handles with the entries their snapshots named at `opendir`.
#[derive(Default)]
struct Kernel {
    refs: BTreeMap<INodeNo, (u64, u64)>,
    replies: Vec<Ref>,
    open: Vec<Ref>,
    dirs: BTreeMap<FileHandle, (Ref, Vec<Ref>)>,
}

impl Kernel {
    fn known(&self, ino: INodeNo) -> bool {
        ino == INodeNo::ROOT || self.refs.get(&ino).is_some_and(|r| r.1 > 0)
    }

    fn quiet(&self) -> bool {
        self.replies.is_empty()
            && self.open.is_empty()
            && self.dirs.is_empty()
            && self
                .refs
                .iter()
                .all(|(ino, r)| *ino == INodeNo::ROOT || r.1 == 0)
    }
}

struct Harness {
    tree: Tree,
    kernel: Kernel,
    rng: Rng,
    now: Instant,
    log: Vec<String>,
}

impl Harness {
    fn new(seed: u64) -> Self {
        let now = Instant::now();
        Self {
            tree: Tree::new(Local::new(PathBuf::new(), now)),
            kernel: Kernel::default(),
            rng: Rng(seed),
            now,
            log: Vec::new(),
        }
    }

    fn live(&self) -> Vec<INodeNo> {
        (1..=self.tree.nodes.len() as u64)
            .map(INodeNo)
            .filter(|ino| self.tree.get(*ino).is_ok())
            .collect()
    }

    fn gen_of(&self, ino: INodeNo) -> u64 {
        self.tree.get(ino).expect("live inode").generation.0
    }

    fn sources(&self) -> Vec<INodeNo> {
        self.live()
            .into_iter()
            .filter(|ino| {
                let node = self.tree.get(*ino).unwrap();
                node.link != Link::Pruning
                    && node.folder().is_ok_and(|folder| folder.local.is_some())
            })
            .collect()
    }

    fn known(&self) -> Vec<INodeNo> {
        self.live()
            .into_iter()
            .filter(|ino| self.kernel.known(*ino))
            .collect()
    }

    fn answer(&mut self, ino: INodeNo) {
        self.tree.lookup(ino);
        let reply = (ino, self.gen_of(ino));
        self.kernel.replies.push(reply);
    }

    fn lookup(&mut self) -> Option<Op> {
        let parent = self.rng.pick(&self.known())?;
        let node = self.tree.visible(parent).ok()?;
        let mut targets = vec![parent, node.parent];
        targets.extend(node.folder().ok()?.entries().iter().map(|e| e.1));
        let ino = self.rng.pick(&targets)?;
        self.answer(ino);
        Some(Op("lookup", [parent.0, ino.0, 0]))
    }

    fn receive(&mut self) -> Option<Op> {
        if self.kernel.replies.is_empty() {
            return None;
        }
        let (ino, generation) = self
            .kernel
            .replies
            .swap_remove(self.rng.below(self.kernel.replies.len()));
        let entry = self.kernel.refs.entry(ino).or_insert((generation, 0));
        if entry.0 != generation {
            *entry = (generation, 0);
        }
        entry.1 += 1;
        Some(Op("receive", [ino.0, 0, 0]))
    }

    fn forget(&mut self) -> Option<Op> {
        let held: Vec<_> = self
            .kernel
            .refs
            .iter()
            .filter(|(ino, r)| **ino != INodeNo::ROOT && r.1 > 0)
            .map(|(ino, _)| *ino)
            .collect();
        let ino = self.rng.pick(&held)?;
        let entry = self.kernel.refs.get_mut(&ino).unwrap();
        let count = 1 + self.rng.next() % entry.1;
        entry.1 -= count;
        self.tree.forget(ino, count);
        Some(Op("forget", [ino.0, count, 0]))
    }

    fn opendir(&mut self) -> Option<Op> {
        let ino = self.rng.pick(&self.known())?;
        self.tree.visible(ino).ok()?.folder().ok()?;
        let handle = self
            .tree
            .opendir(ino)
            .expect("opendir on a visible directory");
        let snapshot = self.tree.listing(handle).unwrap();
        let entries = snapshot
            .iter()
            .flat_map(|list| list.iter())
            .map(|(_, child)| (*child, self.gen_of(*child)))
            .collect();
        drop(snapshot);
        let dir = (ino, self.gen_of(ino));
        self.kernel.dirs.insert(handle, (dir, entries));
        Some(Op("opendir", [ino.0, handle.0, 0]))
    }

    fn readdirplus(&mut self) -> Option<Op> {
        let handles: Vec<_> = self.kernel.dirs.keys().copied().collect();
        let handle = self.rng.pick(&handles)?;
        let ((ino, _), _) = self.kernel.dirs[&handle];
        self.tree.get(ino).expect("directory of an open handle");
        let list = self.tree.listing(handle).expect("open handle");
        let targets: Vec<_> = list.iter().flat_map(|l| l.iter()).map(|e| e.1).collect();
        drop(list);
        let target = self.rng.pick(&targets)?;
        self.tree.get(target).ok()?;
        self.answer(target);
        Some(Op("readdirplus", [handle.0, target.0, self.gen_of(target)]))
    }

    fn releasedir(&mut self) -> Option<Op> {
        let handles: Vec<_> = self.kernel.dirs.keys().copied().collect();
        let handle = self.rng.pick(&handles)?;
        let ((ino, _), _) = self.kernel.dirs.remove(&handle).unwrap();
        self.tree.releasedir(ino, handle);
        Some(Op("releasedir", [ino.0, handle.0, 0]))
    }

    fn open(&mut self) -> Option<Op> {
        let ino = self.rng.pick(&self.known())?;
        let node = self.tree.visible(ino).ok()?;
        if node.folder().is_ok() || self.kernel.open.iter().any(|r| r.0 == ino) {
            return None;
        }
        self.tree.hold(ino);
        let opened = (ino, self.gen_of(ino));
        self.kernel.open.push(opened);
        Some(Op("open", [ino.0, 0, 0]))
    }

    fn release(&mut self) -> Option<Op> {
        if self.kernel.open.is_empty() {
            return None;
        }
        let (ino, _) = self
            .kernel
            .open
            .swap_remove(self.rng.below(self.kernel.open.len()));
        self.tree.release(ino);
        Some(Op("release", [ino.0, 0, 0]))
    }

    fn add_source(&mut self) -> Option<Op> {
        let parent = self.rng.pick(&self.sources())?;
        let name = if self.rng.below(8) == 0 {
            "x%".repeat(100)
        } else {
            NAMES[self.rng.below(NAMES.len())].to_owned()
        };
        let local = Local::new(PathBuf::from("/runs").join(&name), self.now);
        let ino = self.tree.source_dir(parent, local);
        Some(Op("source_dir", [parent.0, ino.0, name.len() as u64]))
    }

    fn remove_source(&mut self) -> Option<Op> {
        let candidates: Vec<_> = self
            .sources()
            .into_iter()
            .filter(|ino| {
                *ino != INodeNo::ROOT && self.tree.get(*ino).unwrap().link == Link::Attached
            })
            .collect();
        let ino = self.rng.pick(&candidates)?;
        self.tree.remove(ino);
        Some(Op("remove", [ino.0, 0, 0]))
    }

    fn publish_ordinary(&mut self) -> Option<Op> {
        let owner = self.rng.pick(&self.sources())?;
        let files: Vec<_> = NAMES
            .iter()
            .enumerate()
            .filter(|_| self.rng.below(2) == 0)
            .map(|(i, name)| Ordinary {
                path: PathBuf::from("/runs").join(name),
                dev: 1,
                ino: i as u64,
                len: 0,
                modified: UNIX_EPOCH,
            })
            .collect();
        self.tree.publish_ordinary(owner, &files);
        Some(Op("publish_ordinary", [owner.0, files.len() as u64, 0]))
    }

    fn dir(&mut self, depth: usize) -> Dir {
        let mut dir = Dir::default();
        for name in NAMES {
            if depth > 0 && self.rng.below(2) == 0 {
                let child = self.dir(depth - 1);
                dir.0.insert(name.to_owned(), Entry::Dir(child));
            }
        }
        dir
    }

    fn publish(&mut self) -> Option<Op> {
        let owner = self.rng.pick(&self.sources())?;
        let dir = self.dir(2);
        self.tree.publish(owner, dir);
        Some(Op("publish", [owner.0, 0, 0]))
    }

    fn step(&mut self) -> Option<Op> {
        match self.rng.below(14) {
            0 | 1 => self.lookup(),
            2 | 3 => self.receive(),
            4 => self.forget(),
            5 => self.opendir(),
            6 => self.readdirplus(),
            7 => self.releasedir(),
            8 => self.open(),
            9 => self.release(),
            10 => self.add_source(),
            11 => self.remove_source(),
            12 => self.publish_ordinary(),
            _ => self.publish(),
        }
    }

    fn valid(&self, (ino, generation): Ref) -> bool {
        self.tree
            .get(ino)
            .is_ok_and(|node| node.generation.0 == generation)
    }

    fn count(&self, refs: impl Iterator<Item = (Ref, u64)>, ino: INodeNo, generation: u64) -> u64 {
        refs.filter(|((i, g), _)| *i == ino && *g == generation)
            .map(|(_, n)| n)
            .sum()
    }

    fn retired(&self) -> Vec<&Arc<Listing>> {
        let mut retired: Vec<&Arc<Listing>> = Vec::new();
        for (handle, list) in &self.tree.dirs {
            let Some(list) = list else { continue };
            let ((ino, _), _) = self.kernel.dirs[handle];
            let owned = self
                .tree
                .get(ino)
                .ok()
                .and_then(|node| node.folder().ok())
                .and_then(|folder| folder.children.as_ref())
                .is_some_and(|current| Arc::ptr_eq(current, list));
            if !owned && !retired.iter().any(|seen| Arc::ptr_eq(seen, list)) {
                retired.push(list);
            }
        }
        retired
    }

    fn check_node(
        &self,
        ino: INodeNo,
        node: &Node,
        retired: &[&Arc<Listing>],
    ) -> Result<(), String> {
        let generation = node.generation.0;
        if self.tree.get(node.parent).is_err() {
            return Err(format!(
                "ParentsLive: parent {} of {}",
                node.parent.0, ino.0
            ));
        }
        let children = self
            .live()
            .into_iter()
            .filter(|c| *c != INodeNo::ROOT && self.tree.get(*c).unwrap().parent == ino)
            .count();
        if node.children != children {
            return Err(format!(
                "ChildCounts: {} has {} not {children}",
                ino.0, node.children
            ));
        }
        if let Data::Dir(folder) = &node.data {
            for (_, child) in folder.entries() {
                if self.tree.get(*child).map(|c| c.parent) != Ok(ino) {
                    return Err(format!("ListingsCurrent: {} lists {}", ino.0, child.0));
                }
            }
            if folder
                .children
                .as_ref()
                .is_some_and(|l| Arc::strong_count(l) > 1)
                && node.holds == 0
            {
                return Err(format!("SharedListingHeld: {}", ino.0));
            }
        }
        let refs = self.kernel.refs.iter().map(|(i, r)| ((*i, r.0), r.1));
        let pending = self.kernel.replies.iter().map(|r| (*r, 1));
        let covered = self.count(refs, ino, generation) + self.count(pending, ino, generation);
        if ino != INodeNo::ROOT && node.lookups < covered {
            return Err(format!(
                "LookupsCover: {} has {} < {covered}",
                ino.0, node.lookups
            ));
        }
        let holds = self.count(self.kernel.open.iter().map(|r| (*r, 1)), ino, generation) as usize
            + self
                .kernel
                .dirs
                .values()
                .filter(|(d, _)| d.0 == ino)
                .count()
            + retired
                .iter()
                .filter(|list| list.iter().any(|(_, c)| *c == ino))
                .count();
        if node.holds != holds {
            return Err(format!(
                "HoldsMatch: {} has {} not {holds}",
                ino.0, node.holds
            ));
        }
        if self.kernel.quiet()
            && (node.link != Link::Attached
                || node.holds != 0
                || (ino != INodeNo::ROOT && node.lookups != 0))
        {
            return Err(format!("NoLeak: {}", ino.0));
        }
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        let kernel = &self.kernel;
        let refs = kernel
            .refs
            .iter()
            .filter(|r| r.1.1 > 0)
            .map(|(ino, r)| (*ino, r.0));
        let dirs = kernel
            .dirs
            .values()
            .flat_map(|(dir, entries)| std::iter::once(dir).chain(entries));
        for r in refs
            .chain(kernel.replies.iter().copied())
            .chain(kernel.open.iter().copied())
        {
            if !self.valid(r) {
                return Err(format!("KernelRefsCurrent: {} gen {}", r.0.0, r.1));
            }
        }
        for r in dirs {
            if !self.valid(*r) {
                return Err(format!("SnapshotsCurrent: {} gen {}", r.0.0, r.1));
            }
        }
        let retired = self.retired();
        for ino in self.live() {
            self.check_node(ino, self.tree.get(ino).unwrap(), &retired)?;
        }
        Ok(())
    }
}

#[test]
fn tree_keeps_fuse_kernel_invariants() {
    let traces = std::env::var_os("TBOARDFS_TRACE").map(PathBuf::from);
    for seed in 0..SEEDS {
        let mut harness = Harness::new(seed);
        let mut tracer = traces.as_deref().map(|dir| Tracer::new(dir, seed));
        for step in 0..STEPS {
            let op = panic::catch_unwind(AssertUnwindSafe(|| harness.step()));
            let result = match op {
                Ok(op) => {
                    if let (Some(tracer), Some(op)) = (tracer.as_mut(), op.as_ref()) {
                        tracer.record(&harness, op);
                    }
                    harness.log.extend(op.map(|op| op.to_string()));
                    harness.check()
                }
                Err(cause) => Err(format!(
                    "panic: {}",
                    cause
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| cause.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("non-string payload")
                )),
            };
            if let Err(violation) = result {
                let tail = harness.log.len().saturating_sub(20);
                panic!(
                    "seed {seed} step {step}: {violation}\n{}",
                    harness.log[tail..].join("\n")
                );
            }
        }
        if let Some(tracer) = tracer {
            tracer.write(&harness);
        }
    }
}
