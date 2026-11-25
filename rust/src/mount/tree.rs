use std::collections::HashMap;
use std::ffi::OsStr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use fuser::{Errno, FileHandle, FileType, Generation, INodeNo};

use super::live::Local;
use crate::view::{Content, Dir, Entry};

type Listing = Vec<(String, INodeNo)>;

#[derive(Default)]
pub(super) struct Folder {
    children: Option<Arc<Listing>>,
    pub(super) local: Option<Box<Local>>,
}

impl Folder {
    pub(super) fn entries(&self) -> &[(String, INodeNo)] {
        self.children.as_deref().map_or(&[], Vec::as_slice)
    }

    pub(super) fn child(&self, name: &OsStr) -> Option<INodeNo> {
        let index = self
            .entries()
            .binary_search_by(|(candidate, _)| OsStr::new(candidate).cmp(name))
            .ok()?;
        Some(self.entries()[index].1)
    }
}

pub(super) enum Data {
    Dir(Folder),
    File(Content),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Link {
    Attached,
    Detached,
    Pruning,
}

pub(super) struct Node {
    pub(super) parent: INodeNo,
    pub(super) owner: INodeNo,
    pub(super) data: Data,
    pub(super) modified: SystemTime,
    pub(super) generation: Generation,
    link: Link,
    lookups: u64,
    holds: usize,
    children: usize,
}

impl Node {
    pub(super) fn kind(&self) -> FileType {
        match self.data {
            Data::Dir(_) => FileType::Directory,
            Data::File(_) => FileType::RegularFile,
        }
    }

    pub(super) fn folder(&self) -> Result<&Folder, Errno> {
        match &self.data {
            Data::Dir(folder) => Ok(folder),
            Data::File(_) => Err(Errno::ENOTDIR),
        }
    }
}

pub(super) struct Tree {
    nodes: Vec<Option<Node>>,
    free: Vec<INodeNo>,
    serial: u64,
    dirs: HashMap<FileHandle, Option<Arc<Listing>>>,
}

impl Tree {
    pub(super) fn new(local: Local) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            free: Vec::new(),
            serial: 1,
            dirs: HashMap::new(),
        };
        tree.push(
            INodeNo::ROOT,
            INodeNo::ROOT,
            Data::Dir(Folder {
                children: None,
                local: Some(Box::new(local)),
            }),
            UNIX_EPOCH,
        );
        tree
    }

    pub(super) fn get(&self, ino: INodeNo) -> Result<&Node, Errno> {
        let index = ino.0.checked_sub(1).ok_or(Errno::ENOENT)? as usize;
        self.nodes
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Errno::ENOENT)
    }

    pub(super) fn node(&mut self, ino: INodeNo) -> &mut Node {
        self.nodes[ino.0 as usize - 1].as_mut().expect("live inode")
    }

    pub(super) fn folder(&mut self, ino: INodeNo) -> &mut Folder {
        match &mut self.node(ino).data {
            Data::Dir(folder) => folder,
            Data::File(_) => unreachable!(),
        }
    }

    pub(super) fn local(&mut self, ino: INodeNo) -> &mut Local {
        self.folder(ino)
            .local
            .as_deref_mut()
            .expect("source directory")
    }

    pub(super) fn active(&self, ino: INodeNo) -> bool {
        self.get(ino).is_ok_and(|node| node.link == Link::Attached)
    }

    pub(super) fn visible(&self, mut ino: INodeNo) -> Result<&Node, Errno> {
        let target = self.get(ino)?;
        let mut node = target;
        loop {
            if node.link != Link::Attached {
                return Err(Errno::ENOENT);
            }
            if ino == INodeNo::ROOT {
                return Ok(target);
            }
            ino = node.parent;
            node = self.get(ino)?;
        }
    }

    fn push(
        &mut self,
        parent: INodeNo,
        owner: INodeNo,
        data: Data,
        modified: SystemTime,
    ) -> INodeNo {
        let node = Node {
            parent,
            owner,
            data,
            modified,
            generation: Generation(self.next()),
            link: Link::Attached,
            lookups: 0,
            holds: 0,
            children: 0,
        };
        let ino = if let Some(ino) = self.free.pop() {
            self.nodes[ino.0 as usize - 1] = Some(node);
            ino
        } else {
            self.nodes.push(Some(node));
            INodeNo(self.nodes.len() as u64)
        };
        if ino != INodeNo::ROOT {
            self.node(parent).children += 1;
        }
        ino
    }

    fn next(&mut self) -> u64 {
        let id = self.serial;
        self.serial += 1;
        id
    }

    fn replace(&mut self, ino: INodeNo) -> Listing {
        let Some(old) = self.folder(ino).children.take() else {
            return Vec::new();
        };
        if Arc::strong_count(&old) > 1 {
            for (_, child) in old.iter() {
                self.hold(*child);
            }
        }
        Arc::unwrap_or_clone(old)
    }

    pub(super) fn source_dir(&mut self, parent: INodeNo, name: String, local: Local) -> INodeNo {
        let ino = self.push(
            parent,
            parent,
            Data::Dir(Folder {
                children: None,
                local: Some(Box::new(local)),
            }),
            UNIX_EPOCH,
        );
        self.node(ino).owner = ino;
        let mut list = self.replace(parent);
        let name = vacant(name, &list);
        let pos = list
            .binary_search_by(|entry| entry.0.cmp(&name))
            .unwrap_err();
        list.insert(pos, (name, ino));
        self.folder(parent).children = Some(Arc::new(list));
        ino
    }

    pub(super) fn remove(&mut self, ino: INodeNo) {
        let parent = self.node(ino).parent;
        let mut list = self.replace(parent);
        list.retain(|(_, child)| *child != ino);
        self.folder(parent).children = (!list.is_empty()).then(|| Arc::new(list));
        self.detach(ino);
    }

    pub(super) fn publish(&mut self, owner: INodeNo, dir: Dir, modified: SystemTime) {
        let mut pending = vec![(owner, dir)];
        while let Some((parent, dir)) = pending.pop() {
            let old = self.replace(parent);
            let mut physical = Vec::new();
            let mut children = Vec::with_capacity(dir.0.len());
            let mut entries = dir.0.into_iter().peekable();
            self.node(parent).modified = modified;
            for (name, ino) in old {
                let node = self.get(ino).expect("live child");
                if node.owner == ino {
                    physical.push((name, ino));
                    continue;
                }
                while entries.peek().is_some_and(|(next, _)| *next < name) {
                    let (name, entry) = entries.next().expect("peeked entry");
                    let ino = self.entry(parent, owner, entry, modified, &mut pending);
                    children.push((name, ino));
                }
                if entries.peek().is_some_and(|(next, _)| *next == name) {
                    let (_, entry) = entries.next().expect("peeked entry");
                    let next = match entry {
                        Entry::Dir(dir) if matches!(self.node(ino).data, Data::Dir(_)) => {
                            pending.push((ino, dir));
                            children.push((name, ino));
                            continue;
                        }
                        entry => self.entry(parent, owner, entry, modified, &mut pending),
                    };
                    children.push((name, next));
                }
                self.detach(ino);
            }
            for (name, entry) in entries {
                let ino = self.entry(parent, owner, entry, modified, &mut pending);
                children.push((name, ino));
            }
            for (name, ino) in physical {
                let name = vacant(name, &children);
                let pos = children
                    .binary_search_by(|entry| entry.0.cmp(&name))
                    .unwrap_err();
                children.insert(pos, (name, ino));
            }
            self.folder(parent).children = (!children.is_empty()).then(|| Arc::new(children));
        }
    }

    fn entry(
        &mut self,
        parent: INodeNo,
        owner: INodeNo,
        entry: Entry,
        modified: SystemTime,
        pending: &mut Vec<(INodeNo, Dir)>,
    ) -> INodeNo {
        match entry {
            Entry::Dir(dir) => {
                let ino = self.push(parent, owner, Data::Dir(Folder::default()), modified);
                pending.push((ino, dir));
                ino
            }
            Entry::File(file) => self.push(parent, owner, Data::File(file.content), modified),
        }
    }

    fn detach(&mut self, ino: INodeNo) {
        self.node(ino).link = Link::Detached;
        self.collect(ino);
    }

    fn collect(&mut self, ino: INodeNo) {
        let node = self.node(ino);
        if node.link == Link::Attached || node.lookups != 0 || node.holds != 0 {
            return;
        }
        if node.link == Link::Detached {
            node.link = Link::Pruning;
            if let Data::Dir(folder) = &mut node.data {
                let children = folder.children.take();
                folder.local = None;
                if let Some(children) = children {
                    let children = Arc::into_inner(children).expect("no open directory snapshots");
                    for (_, child) in children {
                        self.detach(child);
                    }
                }
                if self.get(ino).is_err() {
                    return;
                }
            }
        }
        let node = self.node(ino);
        if node.children == 0 {
            let parent = node.parent;
            self.nodes[ino.0 as usize - 1] = None;
            self.free.push(ino);
            self.node(parent).children -= 1;
            self.collect(parent);
        }
    }

    pub(super) fn lookup(&mut self, ino: INodeNo) {
        self.node(ino).lookups += 1;
    }

    pub(super) fn forget(&mut self, ino: INodeNo, count: u64) {
        if ino != INodeNo::ROOT && self.get(ino).is_ok() {
            let node = self.node(ino);
            node.lookups = node.lookups.saturating_sub(count);
            self.collect(ino);
        }
    }

    pub(super) fn hold(&mut self, ino: INodeNo) {
        self.node(ino).holds += 1;
    }

    pub(super) fn release(&mut self, ino: INodeNo) {
        self.node(ino).holds -= 1;
        self.collect(ino);
    }

    pub(super) fn opendir(&mut self, ino: INodeNo) -> Result<FileHandle, Errno> {
        let list = self.get(ino)?.folder()?.children.clone();
        let handle = FileHandle(self.next());
        self.dirs.insert(handle, list);
        self.hold(ino);
        Ok(handle)
    }

    pub(super) fn listing(&self, handle: FileHandle) -> Result<Option<Arc<Listing>>, Errno> {
        self.dirs.get(&handle).cloned().ok_or(Errno::EBADF)
    }

    pub(super) fn releasedir(&mut self, ino: INodeNo, handle: FileHandle) {
        if let Some(list) = self.dirs.remove(&handle) {
            if let Some(list) = list.and_then(Arc::into_inner) {
                for (_, child) in list {
                    self.release(child);
                }
            }
            self.release(ino);
        }
    }
}

fn vacant(name: String, list: &Listing) -> String {
    let taken = |name: &str| {
        list.binary_search_by(|entry| entry.0.as_str().cmp(name))
            .is_ok()
    };
    if !taken(&name) {
        return name;
    }
    for n in 2.. {
        let next = format!("{name}~{n}");
        if !taken(&next) {
            return next;
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Instant;

    use super::*;

    #[test]
    fn removed_directory_stays_in_an_existing_listing_until_close() {
        let root = INodeNo::ROOT;
        let now = Instant::now();
        let mut tree = Tree::new(Local::new(PathBuf::new(), now));
        let old = tree.source_dir(root, "run".into(), Local::new("run".into(), now));
        let old_generation = tree.get(old).unwrap().generation;
        let handle = tree.opendir(root).unwrap();
        tree.remove(old);
        assert_eq!(tree.visible(old).err(), Some(Errno::ENOENT));
        assert_eq!(tree.folder(root).child(OsStr::new("run")), None);
        assert_eq!(
            *tree.listing(handle).unwrap().unwrap(),
            [("run".into(), old)]
        );

        let replacement = tree.source_dir(root, "run".into(), Local::new("run".into(), now));
        assert_ne!(replacement, old);
        tree.releasedir(root, handle);
        assert!(tree.get(old).is_err());
        let next = tree.source_dir(root, "another".into(), Local::new("another".into(), now));
        assert_eq!(next, old);
        assert_ne!(tree.get(next).unwrap().generation, old_generation);
    }
}
