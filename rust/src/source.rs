mod resolve;

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{File, Metadata};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rustix::fs::{Dir, FileType, Mode, OFlags, ResolveFlags, openat2};
use rustix::io::Errno;

pub(crate) struct Root {
    dir: File,
    resolver: resolve::Resolver,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Stamp {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
    birth: Option<SystemTime>,
}

impl From<&Metadata> for Stamp {
    fn from(meta: &Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            mtime: (meta.mtime(), meta.mtime_nsec()),
            ctime: (meta.ctime(), meta.ctime_nsec()),
            birth: meta.created().ok(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Shard {
    pub path: PathBuf,
    pub modified: SystemTime,
    stamp: Stamp,
}

impl Shard {
    fn new(path: PathBuf, meta: &Metadata) -> io::Result<Self> {
        Ok(Self {
            path,
            modified: meta.modified()?,
            stamp: Stamp::from(meta),
        })
    }

    pub(crate) fn identity(&self) -> (u64, u64) {
        (self.stamp.dev, self.stamp.ino)
    }

    pub fn can_append(&self, next: &Self) -> bool {
        self.path == next.path
            && self.stamp.dev == next.stamp.dev
            && self.stamp.ino == next.stamp.ino
            && self.stamp.birth == next.stamp.birth
            && self.stamp.size <= next.stamp.size
    }
}

#[derive(Default)]
pub(crate) struct Listing {
    pub identity: (u64, u64),
    pub dirs: Vec<PathBuf>,
    pub events: Vec<Shard>,
    pub files: Vec<PathBuf>,
    pub ordinary: Vec<Ordinary>,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Ordinary {
    pub path: PathBuf,
    pub dev: u64,
    pub ino: u64,
    pub len: u64,
    pub modified: SystemTime,
}

pub(crate) struct Discovered {
    pub events: Vec<Shard>,
    pub ordinary: Vec<Ordinary>,
}

pub(crate) struct Source {
    pub file: File,
    pub len: u64,
    stamp: Stamp,
}

impl Root {
    pub fn new(path: &Path, mountpoint: &Path) -> io::Result<Self> {
        let file = File::from(rustix::fs::open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?);
        Ok(Self {
            dir: file,
            resolver: resolve::Resolver::new(mountpoint)?,
        })
    }

    pub fn mounted(&self, mountpoint: &Path) -> io::Result<()> {
        self.resolver.mounted(mountpoint)
    }

    pub(crate) fn exclude(&mut self, directory: &File) -> io::Result<()> {
        self.resolver.exclude(directory)
    }

    fn handle(&self, path: &Path) -> io::Result<Option<File>> {
        let result = open(&self.dir, path, OFlags::PATH).or_else(|err| {
            if [Errno::LOOP, Errno::XDEV]
                .iter()
                .any(|code| err.raw_os_error() == Some(code.raw_os_error()))
            {
                self.resolver.open(&self.dir, path, true)
            } else {
                Err(err)
            }
        });
        match result {
            Ok(file) => Ok(Some(file)),
            Err(err) if unavailable(&err) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn open_dir(&self, path: &Path) -> io::Result<File> {
        let relative = if path.as_os_str().is_empty() {
            Path::new(".")
        } else {
            path
        };
        match open(&self.dir, relative, OFlags::RDONLY | OFlags::DIRECTORY) {
            Ok(file) => Ok(file),
            Err(err) if unavailable(&err) => {
                let handle = self.handle(relative)?.ok_or(Errno::NOENT)?;
                Ok(File::from(rustix::fs::open(
                    fd_path(&handle),
                    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
                    Mode::empty(),
                )?))
            }
            Err(err) => Err(err),
        }
    }

    pub fn list(&self, path: &Path) -> io::Result<Listing> {
        let dir = self.open_dir(path)?;
        self.list_dir(path, &dir, identity(&dir)?, true, false)
    }

    pub fn scan(&self, path: &Path, passthrough: bool) -> io::Result<Listing> {
        let relative = if path.as_os_str().is_empty() {
            Path::new(".")
        } else {
            path
        };
        let (dir, ordinary) = if passthrough {
            match self.physical_handle(relative) {
                Ok(handle) => (
                    File::from(rustix::fs::open(
                        fd_path(&handle),
                        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
                        Mode::empty(),
                    )?),
                    true,
                ),
                Err(err) if unavailable(&err) => (self.open_dir(path)?, false),
                Err(err) => return Err(err),
            }
        } else {
            (self.open_dir(path)?, false)
        };
        self.list_dir(path, &dir, identity(&dir)?, true, ordinary)
    }

    pub fn list_beneath(&self, run: &Path, suffix: &Path) -> io::Result<Listing> {
        let base = self.open_dir(run)?;
        let dir = if suffix.as_os_str().is_empty() {
            base
        } else {
            open(&base, suffix, OFlags::RDONLY | OFlags::DIRECTORY)?
        };
        self.list_dir(&run.join(suffix), &dir, identity(&dir)?, false, false)
    }

    fn list_dir(
        &self,
        path: &Path,
        dir: &File,
        identity: (u64, u64),
        follow: bool,
        ordinary: bool,
    ) -> io::Result<Listing> {
        if self.resolver.excludes(identity) {
            return Err(Errno::XDEV.into());
        }
        let mut listing = Listing {
            identity,
            ..Listing::default()
        };
        for entry in Dir::read_from(dir)? {
            let entry = entry?;
            let bytes = entry.file_name().to_bytes();
            if bytes == b"." || bytes == b".." {
                continue;
            }
            let kind = entry.file_type();
            if !matches!(
                kind,
                FileType::Directory | FileType::RegularFile | FileType::Unknown | FileType::Symlink
            ) {
                continue;
            }
            let name = Path::new(OsStr::from_bytes(bytes));
            let event = bytes.starts_with(b"events.out.tfevents");
            if !ordinary && kind == FileType::RegularFile && !event {
                listing.files.push(path.join(name));
                continue;
            }
            let child = path.join(name);
            let handle = match open(dir, name, OFlags::PATH) {
                Ok(file) => Some(file),
                Err(err) if unavailable(&err) => {
                    if follow {
                        self.handle(&child)?
                    } else {
                        None
                    }
                }
                Err(err) => return Err(err),
            };
            let Some(handle) = handle else {
                continue;
            };
            let meta = handle.metadata()?;
            if self.resolver.excludes((meta.dev(), meta.ino())) {
                continue;
            }
            if ordinary && !event && kind != FileType::Symlink && meta.is_file() {
                listing.ordinary.push(Ordinary {
                    path: child.clone(),
                    dev: meta.dev(),
                    ino: meta.ino(),
                    len: meta.len(),
                    modified: meta.modified()?,
                });
            }
            if meta.is_dir() {
                listing.dirs.push(child);
            } else if meta.is_file() {
                if event {
                    listing.events.push(Shard::new(child, &meta)?);
                } else {
                    listing.files.push(child);
                }
            }
        }
        listing.dirs.sort_unstable();
        listing
            .events
            .sort_unstable_by(|left, right| left.path.cmp(&right.path));
        listing.files.sort_unstable();
        listing
            .ordinary
            .sort_unstable_by(|left, right| left.path.cmp(&right.path));
        Ok(listing)
    }

    pub fn discover(
        &self,
        folder: &Path,
        passthrough: bool,
    ) -> io::Result<BTreeMap<PathBuf, Discovered>> {
        let mut runs = BTreeMap::new();
        let mut ancestors = Vec::new();
        for path in folder.ancestors().skip(1) {
            let meta = self.open_dir(path)?.metadata()?;
            ancestors.push((meta.dev(), meta.ino()));
        }
        self.discover_dir(folder, passthrough, &mut ancestors, &mut runs)?;
        Ok(runs)
    }

    fn discover_dir(
        &self,
        path: &Path,
        passthrough: bool,
        ancestors: &mut Vec<(u64, u64)>,
        runs: &mut BTreeMap<PathBuf, Discovered>,
    ) -> io::Result<()> {
        let listing = match self.scan(path, passthrough) {
            Ok(listing) => listing,
            Err(err) if unavailable(&err) => return Ok(()),
            Err(err) => return Err(err),
        };
        let Listing {
            dirs,
            events,
            ordinary,
            identity,
            ..
        } = listing;
        if ancestors.contains(&identity) {
            return Ok(());
        }
        if !events.is_empty() || !ordinary.is_empty() {
            runs.insert(path.to_owned(), Discovered { events, ordinary });
        }
        ancestors.push(identity);
        for child in dirs {
            self.discover_dir(&child, passthrough, ancestors, runs)?;
        }
        ancestors.pop();
        Ok(())
    }

    fn physical_handle(&self, path: &Path) -> io::Result<File> {
        open(&self.dir, path, OFlags::PATH).or_else(|err| {
            if err.raw_os_error() == Some(Errno::XDEV.raw_os_error()) {
                self.resolver.open(&self.dir, path, false)
            } else {
                Err(err)
            }
        })
    }

    fn pin_ordinary(&self, path: &Path) -> io::Result<(File, Metadata)> {
        let handle = self.physical_handle(path)?;
        let meta = handle.metadata()?;
        if !meta.is_file() {
            return Err(Errno::NOENT.into());
        }
        Ok((handle, meta))
    }

    pub fn open_ordinary(&self, file: &Ordinary) -> io::Result<File> {
        let (handle, meta) = self.pin_ordinary(&file.path)?;
        if (meta.dev(), meta.ino()) != (file.dev, file.ino) {
            return Err(stale());
        }
        File::open(fd_path(&handle))
    }

    fn regular_file(&self, path: &Path) -> io::Result<Option<(File, Metadata)>> {
        let Some(handle) = self.handle(path)? else {
            return Ok(None);
        };
        let meta = handle.metadata()?;
        Ok(meta.is_file().then_some((handle, meta)))
    }

    pub fn restat(&self, path: &Path) -> io::Result<Option<Shard>> {
        self.regular_file(path)?
            .map(|(_, meta)| Shard::new(path.to_owned(), &meta))
            .transpose()
    }

    pub fn open_file(&self, path: &Path) -> io::Result<Option<Source>> {
        let Some((handle, meta)) = self.regular_file(path)? else {
            return Ok(None);
        };
        Source::open(&handle, Stamp::from(&meta)).map(Some)
    }

    pub fn open_file_beneath(&self, run: &Path, suffix: &Path) -> io::Result<Option<Source>> {
        let base = self.open_dir(run)?;
        match open(&base, suffix, OFlags::PATH) {
            Ok(handle) => {
                let meta = handle.metadata()?;
                if !meta.is_file() {
                    return Ok(None);
                }
                Source::open(&handle, Stamp::from(&meta)).map(Some)
            }
            Err(err) if unavailable(&err) => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub fn source(&self, shard: &Shard) -> io::Result<Source> {
        let (handle, meta) = self.regular_file(&shard.path)?.ok_or_else(stale)?;
        if Stamp::from(&meta) != shard.stamp {
            return Err(stale());
        }
        Source::open(&handle, shard.stamp.clone())
    }
}

fn identity(dir: &File) -> io::Result<(u64, u64)> {
    let meta = dir.metadata()?;
    Ok((meta.dev(), meta.ino()))
}

fn open(dir: &File, path: &Path, flags: OFlags) -> io::Result<File> {
    Ok(File::from(openat2(
        dir,
        path,
        flags | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_XDEV,
    )?))
}

fn fd_path(file: &File) -> String {
    format!("/proc/self/fd/{}", file.as_raw_fd())
}

fn unavailable(err: &io::Error) -> bool {
    [Errno::NOENT, Errno::NOTDIR, Errno::LOOP, Errno::XDEV]
        .iter()
        .any(|code| err.raw_os_error() == Some(code.raw_os_error()))
}

impl Source {
    fn open(handle: &File, stamp: Stamp) -> io::Result<Self> {
        let file = File::open(fd_path(handle))?;
        let source = Self {
            file,
            len: stamp.size,
            stamp,
        };
        source.check()?;
        Ok(source)
    }

    pub fn stamp(&self) -> &Stamp {
        &self.stamp
    }

    pub(crate) fn mtime(&self) -> (i64, i64) {
        self.stamp.mtime
    }

    pub(crate) fn key(&self) -> [u8; 16] {
        let stamp = &self.stamp;
        let mut hash = xxhash_rust::xxh3::Xxh3::new();
        for value in [
            stamp.dev,
            stamp.ino,
            stamp.size,
            stamp.mtime.0 as u64,
            stamp.mtime.1 as u64,
            stamp.ctime.0 as u64,
            stamp.ctime.1 as u64,
        ] {
            hash.update(&value.to_le_bytes());
        }
        if let Some(time) = stamp.birth {
            let (sign, age) = match time.duration_since(SystemTime::UNIX_EPOCH) {
                Ok(age) => (1, age),
                Err(err) => (2, err.duration()),
            };
            hash.update(&[sign]);
            hash.update(&age.as_secs().to_le_bytes());
            hash.update(&age.subsec_nanos().to_le_bytes());
        }
        hash.digest128().to_le_bytes()
    }

    pub fn check(&self) -> io::Result<()> {
        if Stamp::from(&self.file.metadata()?) == self.stamp {
            Ok(())
        } else {
            Err(stale())
        }
    }

    pub fn read(&self, data: &mut [u8], offset: u64) -> io::Result<()> {
        self.check()?;
        self.file.read_exact_at(data, offset)?;
        self.check()
    }
}

fn stale() -> io::Error {
    io::Error::other("source changed during access")
}
