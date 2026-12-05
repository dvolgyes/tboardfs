use std::collections::HashMap;
use std::ffi::OsStr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use fuser::{Errno, FileHandle, FileType, Generation, INodeNo};

use super::live::Local;
use crate::name;
use crate::source::Ordinary;
use crate::view::{Content, Dir, Entry};

type Listing = Vec<(String, INodeNo)>;

enum Publish {
    Visit(INodeNo, Dir),
    Fold(INodeNo),
}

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
    Physical(Ordinary),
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
            Data::File(_) | Data::Physical(_) => FileType::RegularFile,
        }
    }

    pub(super) fn folder(&self) -> Result<&Folder, Errno> {
        match &self.data {
            Data::Dir(folder) => Ok(folder),
            Data::File(_) | Data::Physical(_) => Err(Errno::ENOTDIR),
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
            Data::File(_) | Data::Physical(_) => unreachable!(),
        }
    }

    pub(super) fn local(&mut self, ino: INodeNo) -> &mut Local {
        self.folder(ino)
            .local
            .as_deref_mut()
            .expect("source directory")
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

    pub(super) fn source_dir(&mut self, parent: INodeNo, mut local: Local) -> INodeNo {
        let mut shortened = name::Map::new();
        local.base = name::component(local.raw_name(), &mut shortened);
        let is_shortened = !shortened.is_empty();
        local.shortened = is_shortened;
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
        self.insert_source(&mut list, ino);
        if is_shortened {
            self.local(parent).shortened_children += 1;
            self.insert_name_map(parent, &mut list);
        }
        self.folder(parent).children = Some(Arc::new(list));
        ino
    }

    fn insert_source(&mut self, list: &mut Listing, ino: INodeNo) {
        let (name, pos) = vacant(self.local(ino).base.clone(), list);
        list.insert(pos, (name, ino));
    }

    fn insert_name_map(&mut self, parent: INodeNo, list: &mut Listing) {
        let position = list.binary_search_by(|entry| entry.0.as_str().cmp(name::FILE));
        let index = match position {
            Ok(index) => {
                self.detach(list.remove(index).1);
                index
            }
            Err(index) => index,
        };
        let local = self.local(parent);
        let data = if local.shortened_children == 0 {
            if local.names.is_empty() {
                return;
            }
            name::render(&local.names)
        } else {
            let mut names = local.names.clone();
            for (_, child) in list.iter() {
                if let Some(local) = self
                    .get(*child)
                    .and_then(Node::folder)
                    .ok()
                    .and_then(|folder| folder.local.as_deref())
                    .filter(|local| local.shortened)
                {
                    names.insert(local.base.clone(), local.raw_name().to_os_string());
                }
            }
            name::render(&names)
        };
        let data = Content::Bytes(Arc::new(data));
        let ino = self.push(parent, parent, Data::File(data), UNIX_EPOCH);
        list.insert(index, (name::FILE.to_owned(), ino));
    }

    pub(super) fn remove(&mut self, ino: INodeNo) {
        let parent = self.node(ino).parent;
        let modified = self.node(ino).modified;
        let mut list = self.replace(parent);
        list.retain(|(_, child)| *child != ino);
        if self.local(ino).shortened {
            self.local(parent).shortened_children -= 1;
            self.insert_name_map(parent, &mut list);
        }
        self.folder(parent).children = (!list.is_empty()).then(|| Arc::new(list));
        self.detach(ino);
        self.update_ancestors(ino, parent, modified, UNIX_EPOCH);
    }

    pub(super) fn publish(&mut self, owner: INodeNo, mut dir: Dir) {
        let node = self.node(owner);
        let (ancestor, previous) = (node.parent, node.modified);
        self.local(owner).names = dir.take_names();
        let mut pending = vec![Publish::Visit(owner, dir)];
        while let Some(work) = pending.pop() {
            let (parent, dir) = match work {
                Publish::Visit(parent, dir) => (parent, dir),
                Publish::Fold(ino) => {
                    let node = self.node(ino);
                    let (parent, modified) = (node.parent, node.modified);
                    let node = self.node(parent);
                    node.modified = node.modified.max(modified);
                    continue;
                }
            };
            if parent != owner {
                pending.push(Publish::Fold(parent));
            }
            let old = self.replace(parent);
            let mut physical = Vec::new();
            let mut children = Vec::with_capacity(dir.0.len());
            let mut entries = dir.0.into_iter().peekable();
            let mut modified = UNIX_EPOCH;
            for (name, ino) in old {
                let node = self.get(ino).expect("live child");
                if node.owner == ino {
                    modified = modified.max(node.modified);
                    if matches!(node.data, Data::Dir(_)) {
                        physical.push(ino);
                        continue;
                    }
                }
                while entries.peek().is_some_and(|(next, _)| *next < name) {
                    let (name, entry) = entries.next().expect("peeked entry");
                    let ino = self.entry(parent, owner, entry, &mut modified, &mut pending);
                    children.push((name, ino));
                }
                if entries.peek().is_some_and(|(next, _)| *next == name) {
                    let (_, entry) = entries.next().expect("peeked entry");
                    let next = match entry {
                        Entry::Dir(dir) if matches!(self.node(ino).data, Data::Dir(_)) => {
                            pending.push(Publish::Visit(ino, dir));
                            children.push((name, ino));
                            continue;
                        }
                        entry => self.entry(parent, owner, entry, &mut modified, &mut pending),
                    };
                    children.push((name, next));
                }
                self.detach(ino);
            }
            for (name, entry) in entries {
                let ino = self.entry(parent, owner, entry, &mut modified, &mut pending);
                children.push((name, ino));
            }
            if parent == owner {
                for ino in physical {
                    self.insert_source(&mut children, ino);
                }
                let local = self.local(parent);
                if !local.names.is_empty() || local.shortened_children != 0 {
                    self.insert_name_map(parent, &mut children);
                }
            }
            self.folder(parent).children = (!children.is_empty()).then(|| Arc::new(children));
            self.node(parent).modified = modified;
        }
        let modified = self.node(owner).modified;
        self.update_ancestors(owner, ancestor, previous, modified);
    }

    pub(super) fn publish_ordinary(&mut self, owner: INodeNo, files: &[Ordinary]) {
        let mut entries = self.replace(owner);
        entries.retain(|(_, ino)| {
            if matches!(self.get(*ino).expect("live entry").data, Data::Physical(_)) {
                self.detach(*ino);
                false
            } else {
                true
            }
        });
        for file in files {
            let mut mapping = name::Map::new();
            let encoded = name::component(
                file.path.file_name().expect("physical file name"),
                &mut mapping,
            );
            self.local(owner).names.extend(mapping);
            let (name, index) = vacant(encoded, &entries);
            let ino = self.push(owner, owner, Data::Physical(file.clone()), file.modified);
            entries.insert(index, (name, ino));
        }
        if !self.local(owner).names.is_empty() {
            self.insert_name_map(owner, &mut entries);
        }
        self.folder(owner).children = (!entries.is_empty()).then(|| Arc::new(entries));
    }

    fn update_ancestors(
        &mut self,
        mut child: INodeNo,
        mut parent: INodeNo,
        mut previous: SystemTime,
        mut modified: SystemTime,
    ) {
        while child != parent && previous != modified {
            let node = self.get(parent).expect("live parent");
            let before = node.modified;
            let after = if modified > before {
                modified
            } else if previous == before && modified < before {
                node.folder()
                    .expect("parent directory")
                    .entries()
                    .iter()
                    .map(|(_, ino)| self.get(*ino).expect("live child").modified)
                    .max()
                    .unwrap_or(UNIX_EPOCH)
            } else {
                break;
            };
            child = parent;
            parent = node.parent;
            self.node(child).modified = after;
            previous = before;
            modified = after;
        }
    }

    fn entry(
        &mut self,
        parent: INodeNo,
        owner: INodeNo,
        entry: Entry,
        modified: &mut SystemTime,
        pending: &mut Vec<Publish>,
    ) -> INodeNo {
        match entry {
            Entry::Dir(dir) => {
                let ino = self.push(parent, owner, Data::Dir(Folder::default()), UNIX_EPOCH);
                pending.push(Publish::Visit(ino, dir));
                ino
            }
            Entry::File(file) => {
                let time = UNIX_EPOCH + Duration::from_nanos(file.modified_ns);
                *modified = (*modified).max(time);
                self.push(parent, owner, Data::File(file.content), time)
            }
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

fn vacant(name: String, list: &Listing) -> (String, usize) {
    let place = |name: &str| list.binary_search_by(|entry| entry.0.as_str().cmp(name));
    if let Err(pos) = place(&name) {
        return (name, pos);
    }
    for n in 2.. {
        let next = format!("{name}~{n}");
        if let Err(pos) = place(&next) {
            return (next, pos);
        }
    }
    unreachable!()
}

#[cfg(test)]
mod conformance;

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use super::*;

    #[test]
    fn removed_directory_stays_in_an_existing_listing_until_close() {
        let root = INodeNo::ROOT;
        let now = Instant::now();
        let mut tree = Tree::new(Local::new(PathBuf::new(), now));
        let old = tree.source_dir(root, Local::new("run".into(), now));
        let old_generation = tree.get(old).unwrap().generation;
        let handle = tree.opendir(root).unwrap();
        tree.remove(old);
        assert_eq!(tree.visible(old).err(), Some(Errno::ENOENT));
        assert_eq!(tree.folder(root).child(OsStr::new("run")), None);
        assert_eq!(
            *tree.listing(handle).unwrap().unwrap(),
            [("run".into(), old)]
        );

        let replacement = tree.source_dir(root, Local::new("run".into(), now));
        assert_ne!(replacement, old);
        tree.releasedir(root, handle);
        assert!(tree.get(old).is_err());
        let next = tree.source_dir(root, Local::new("another".into(), now));
        assert_eq!(next, old);
        assert_ne!(tree.get(next).unwrap().generation, old_generation);
    }

    #[test]
    fn cloned_read_content_survives_inode_release() {
        let mut tree = Tree::new(Local::new(PathBuf::new(), Instant::now()));
        let ino = tree.push(
            INodeNo::ROOT,
            INodeNo::ROOT,
            Data::File(Content::Bytes(Arc::new(b"open snapshot".to_vec()))),
            UNIX_EPOCH,
        );
        tree.hold(ino);
        tree.detach(ino);

        let snapshot = match &tree.get(ino).unwrap().data {
            Data::File(content) => content.clone(),
            _ => unreachable!(),
        };
        tree.release(ino);

        assert!(tree.get(ino).is_err());
        match snapshot {
            Content::Bytes(data) => assert_eq!(*data, b"open snapshot"),
            _ => unreachable!(),
        }
    }

    #[test]
    fn source_aliases_reset_and_short_names_are_published() {
        let root = INodeNo::ROOT;
        let now = Instant::now();
        let mut tree = Tree::new(Local::new(PathBuf::new(), now));
        let images = tree.source_dir(root, Local::new("images".into(), now));
        let scalars = tree.source_dir(root, Local::new("scalars".into(), now));
        assert_eq!(tree.folder(root).child(OsStr::new("images")), Some(images));
        assert_eq!(
            tree.folder(root).child(OsStr::new("scalars")),
            Some(scalars)
        );

        let long_name = "x%".repeat(100);
        let long = tree.source_dir(root, Local::new(long_name.into(), now));
        assert!(tree.folder(root).child(OsStr::new(name::FILE)).is_some());
        tree.remove(long);
        assert!(tree.folder(root).child(OsStr::new(name::FILE)).is_none());
        let mut typed_tree = Tree::new(Local::new(PathBuf::new(), now));
        let typed = typed_tree.push(root, root, Data::File(Content::Static(b"")), UNIX_EPOCH);
        typed_tree.folder(root).children = Some(Arc::new(vec![("images".into(), typed)]));
        let source = typed_tree.source_dir(root, Local::new("images".into(), now));
        assert_eq!(
            typed_tree.folder(root).child(OsStr::new("images")),
            Some(typed)
        );
        assert_eq!(
            typed_tree.folder(root).child(OsStr::new("images~2")),
            Some(source)
        );
        typed_tree.publish(root, Dir::default());
        assert_eq!(
            typed_tree.folder(root).child(OsStr::new("images")),
            Some(source)
        );
    }

    #[test]
    fn ordinary_files_keep_generated_paths_and_use_collision_suffixes() {
        let root = INodeNo::ROOT;
        let now = Instant::now();
        let mut tree = Tree::new(Local::new(PathBuf::new(), now));
        let generated = tree.push(
            root,
            root,
            Data::File(Content::Static(b"generated")),
            UNIX_EPOCH,
        );
        tree.folder(root).children = Some(Arc::new(vec![("catalog.json".into(), generated)]));
        tree.publish_ordinary(
            root,
            &[Ordinary {
                path: PathBuf::from("/source/catalog.json"),
                dev: 1,
                ino: 2,
                len: 8,
                modified: UNIX_EPOCH,
            }],
        );
        assert_eq!(
            tree.folder(root).child(OsStr::new("catalog.json")),
            Some(generated)
        );
        let physical = tree
            .folder(root)
            .child(OsStr::new("catalog.json~2"))
            .unwrap();
        assert!(matches!(
            &tree.get(physical).unwrap().data,
            Data::Physical(file) if file.len == 8 && file.path == Path::new("/source/catalog.json")
        ));
    }

    #[test]
    fn directory_times_follow_maximum_after_decreases_and_removals() {
        let root = INodeNo::ROOT;
        let now = Instant::now();
        let mut tree = Tree::new(Local::new(PathBuf::new(), now));
        let parent = tree.source_dir(root, Local::new("organization".into(), now));
        let run = tree.source_dir(parent, Local::new("run".into(), now));
        let sibling = tree.source_dir(parent, Local::new("sibling".into(), now));
        let later = UNIX_EPOCH + Duration::from_secs(10);
        let earlier = UNIX_EPOCH + Duration::from_secs(5);
        let older = UNIX_EPOCH + Duration::from_secs(3);
        tree.node(run).modified = later;
        tree.node(sibling).modified = earlier;
        tree.node(parent).modified = later;
        tree.node(root).modified = later;

        tree.node(run).modified = older;
        tree.update_ancestors(run, parent, later, older);
        assert_eq!(tree.get(parent).unwrap().modified, earlier);
        assert_eq!(tree.get(root).unwrap().modified, earlier);

        tree.node(run).modified = later;
        tree.node(parent).modified = later;
        tree.node(root).modified = later;
        tree.remove(run);
        assert_eq!(tree.get(parent).unwrap().modified, earlier);
        assert_eq!(tree.get(root).unwrap().modified, earlier);
    }
}
