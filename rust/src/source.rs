use std::collections::{BTreeMap, HashSet};
use std::ffi::OsStr;
use std::fs::{File, Metadata};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rustix::fs::{AtFlags, Dir, FileType, Mode, OFlags, ResolveFlags, openat2, statat};

pub(crate) struct Root(File);

#[derive(PartialEq, Eq)]
struct Stamp {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl From<&Metadata> for Stamp {
    fn from(meta: &Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            mtime: (meta.mtime(), meta.mtime_nsec()),
            ctime: (meta.ctime(), meta.ctime_nsec()),
        }
    }
}

pub(crate) struct Shard {
    pub path: PathBuf,
    pub modified: SystemTime,
    stamp: Stamp,
}

pub(crate) struct Source {
    pub file: File,
    pub len: u64,
    stamp: Stamp,
}

impl Root {
    pub fn new(path: &Path) -> io::Result<Self> {
        let file = File::from(rustix::fs::open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?);
        Ok(Self(file))
    }

    fn open(&self, path: &Path, flags: OFlags) -> io::Result<File> {
        Ok(File::from(openat2(
            &self.0,
            path,
            flags | OFlags::CLOEXEC,
            Mode::empty(),
            ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_XDEV,
        )?))
    }

    pub fn discover(&self) -> io::Result<BTreeMap<PathBuf, Vec<Shard>>> {
        let mut runs = BTreeMap::new();
        let mut pending = vec![PathBuf::new()];
        let mut visited = HashSet::new();
        while let Some(path) = pending.pop() {
            let dir = if path.as_os_str().is_empty() {
                self.0.try_clone()?
            } else {
                match self.open(&path, OFlags::RDONLY | OFlags::DIRECTORY) {
                    Ok(dir) => dir,
                    Err(err)
                        if err.raw_os_error() == Some(rustix::io::Errno::XDEV.raw_os_error()) =>
                    {
                        continue;
                    }
                    Err(err) => return Err(err),
                }
            };
            let meta = dir.metadata()?;
            if !visited.insert((meta.dev(), meta.ino())) {
                continue;
            }
            let mut shards = Vec::new();
            for entry in Dir::read_from(&dir)? {
                let entry = entry?;
                let name = entry.file_name();
                let bytes = name.to_bytes();
                if bytes == b"." || bytes == b".." {
                    continue;
                }
                let kind = match entry.file_type() {
                    FileType::Unknown => FileType::from_raw_mode(
                        statat(&dir, name, AtFlags::SYMLINK_NOFOLLOW)?.st_mode,
                    ),
                    kind => kind,
                };
                let child = path.join(OsStr::from_bytes(bytes));
                if kind == FileType::Directory {
                    pending.push(child);
                } else if kind == FileType::RegularFile && bytes.starts_with(b"events.out.tfevents")
                {
                    let meta = self.open(&child, OFlags::PATH)?.metadata()?;
                    if meta.is_file() {
                        shards.push(Shard {
                            path: child,
                            modified: meta.modified()?,
                            stamp: Stamp::from(&meta),
                        });
                    }
                }
            }
            if !shards.is_empty() {
                shards.sort_unstable_by(|left, right| left.path.cmp(&right.path));
                runs.insert(path, shards);
            }
        }
        Ok(runs)
    }

    pub fn source(&self, shard: &Shard) -> io::Result<Source> {
        let handle = self.open(&shard.path, OFlags::PATH)?;
        let meta = handle.metadata()?;
        let stamp = Stamp::from(&meta);
        if !meta.is_file() || stamp != shard.stamp {
            return Err(stale());
        }
        let file = File::open(format!("/proc/self/fd/{}", handle.as_raw_fd()))?;
        Ok(Source {
            file,
            len: stamp.size,
            stamp,
        })
    }
}

impl Source {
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
    io::Error::other("event file changed; remount to index the new source")
}
