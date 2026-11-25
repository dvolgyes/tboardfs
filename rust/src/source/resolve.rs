use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::OnceLock;

use rustix::fs::{Mode, OFlags, open, openat, readlinkat};
use rustix::io::Errno;

pub(super) struct Resolver {
    absolute: File,
    covered: (u64, u64),
    covered_mount: u64,
    excluded: Option<(u64, u64)>,
    mounted: OnceLock<Mount>,
}

struct Mount {
    id: u64,
    device: (u64, u64),
}

struct Entry {
    file: File,
    mount: Option<u64>,
    dir: bool,
    link: bool,
}

const PIN: OFlags = OFlags::PATH.union(OFlags::CLOEXEC);

impl Resolver {
    pub(super) fn new(mountpoint: &Path) -> io::Result<Self> {
        let covered = pin_dir(mountpoint)?;
        let meta = covered.metadata()?;
        Ok(Self {
            absolute: pin_dir(Path::new("/"))?,
            covered: (meta.dev(), meta.ino()),
            covered_mount: mount_id(&covered)?,
            excluded: None,
            mounted: OnceLock::new(),
        })
    }

    pub(super) fn exclude(&mut self, directory: &File) -> io::Result<()> {
        let meta = directory.metadata()?;
        self.excluded = Some((meta.dev(), meta.ino()));
        Ok(())
    }

    pub(super) fn excludes(&self, identity: (u64, u64)) -> bool {
        self.excluded == Some(identity)
    }

    pub(super) fn mounted(&self, mountpoint: &Path) -> io::Result<()> {
        let root = pin_dir(mountpoint)?;
        let id = mount_id(&root)?;
        if id == self.covered_mount {
            return Err(io::Error::other("mountpoint is not mounted"));
        }
        let device = mount_device(id)?;
        self.mounted
            .set(Mount { id, device })
            .map_err(|_| io::Error::other("resolver mount already registered"))
    }

    pub(super) fn open(&self, root: &File, path: &Path, follow: bool) -> io::Result<File> {
        let path = path.as_os_str().as_bytes();
        if path.is_empty() {
            return Err(Errno::NOENT.into());
        }
        let mounted = self.mounted.get();
        let base = if path.starts_with(b"/") {
            &self.absolute
        } else {
            root
        };
        let current = self.entry(base.try_clone()?, mounted, None)?;
        let mut links = if follow { 40 } else { 0 };
        Ok(self.walk(current, path, mounted, &mut links)?.file)
    }

    fn walk(
        &self,
        mut current: Entry,
        path: &[u8],
        mounted: Option<&Mount>,
        links: &mut usize,
    ) -> io::Result<Entry> {
        for name in path.split(|&byte| byte == b'/') {
            if !current.dir {
                return Err(Errno::NOTDIR.into());
            }
            if name.is_empty() || name == b"." {
                continue;
            }
            let file = File::from(openat(
                &current.file,
                OsStr::from_bytes(name),
                PIN | OFlags::NOFOLLOW,
                Mode::empty(),
            )?);
            let next = self.entry(file, mounted, current.mount)?;
            current = if next.link {
                *links = links.checked_sub(1).ok_or(Errno::LOOP)?;
                let target = readlinkat(&next.file, c"", Vec::new())?;
                let target = target.to_bytes();
                if target.is_empty() {
                    return Err(Errno::NOENT.into());
                }
                if target.starts_with(b"/") {
                    current = self.entry(self.absolute.try_clone()?, mounted, None)?;
                }
                self.walk(current, target, mounted, links)?
            } else {
                next
            };
        }
        Ok(current)
    }

    fn entry(&self, file: File, mounted: Option<&Mount>, parent: Option<u64>) -> io::Result<Entry> {
        let mount = if let Some(own) = mounted {
            let id = mount_id(&file)?;
            if id == own.id || (parent != Some(id) && mount_device(id)? == own.device) {
                return Err(Errno::XDEV.into());
            }
            Some(id)
        } else {
            None
        };
        let meta = file.metadata()?;
        let identity = (meta.dev(), meta.ino());
        if identity == self.covered || self.excludes(identity) {
            return Err(Errno::XDEV.into());
        }
        Ok(Entry {
            file,
            mount,
            dir: meta.is_dir(),
            link: meta.file_type().is_symlink(),
        })
    }
}

fn pin_dir(path: &Path) -> io::Result<File> {
    Ok(File::from(open(
        path,
        PIN | OFlags::DIRECTORY,
        Mode::empty(),
    )?))
}

fn invalid_proc() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid proc mount identity")
}

fn decimal(bytes: &[u8]) -> io::Result<u64> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(invalid_proc());
    }
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|value| value.parse().ok())
        .ok_or_else(invalid_proc)
}

fn mount_id(file: &File) -> io::Result<u64> {
    let info = std::fs::read(format!("/proc/self/fdinfo/{}", file.as_raw_fd()))?;
    let mut ids = info
        .split(|&byte| byte == b'\n')
        .filter_map(|line| line.strip_prefix(b"mnt_id:"));
    let id = decimal(ids.next().ok_or_else(invalid_proc)?.trim_ascii())?;
    if ids.next().is_some() {
        return Err(invalid_proc());
    }
    Ok(id)
}

fn mount_device(id: u64) -> io::Result<(u64, u64)> {
    let mut info = BufReader::new(File::open("/proc/self/mountinfo")?);
    let mut line = Vec::new();
    let mut device = None;
    while info.read_until(b'\n', &mut line)? != 0 {
        let fields: Vec<_> = line
            .split(u8::is_ascii_whitespace)
            .filter(|field| !field.is_empty())
            .collect();
        if fields.len() < 10 {
            return Err(invalid_proc());
        }
        let entry = decimal(fields[0])?;
        decimal(fields[1])?;
        let pair = fields[2];
        let colon = pair
            .iter()
            .position(|&byte| byte == b':')
            .ok_or_else(invalid_proc)?;
        let pair = (decimal(&pair[..colon])?, decimal(&pair[colon + 1..])?);
        let separator = fields
            .iter()
            .position(|field| *field == b"-")
            .ok_or_else(invalid_proc)?;
        if separator < 6 || fields.len() != separator + 4 {
            return Err(invalid_proc());
        }
        if entry == id {
            if device.is_some() {
                return Err(invalid_proc());
            }
            device = Some(pair);
        }
        line.clear();
    }
    device.ok_or_else(invalid_proc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> io::Result<Self> {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let path = std::env::temp_dir().join(format!(
                    "tboardfs-resolve-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed),
                ));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Ok(Self(path)),
                    Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(err) => return Err(err),
                }
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn resolves_links_and_rejects_covered_mount() -> io::Result<()> {
        let fixture = Fixture::new()?;
        let root = fixture.0.join("source");
        let outside = fixture.0.join("outside");
        let mount = fixture.0.join("mount");
        for dir in [&root, &outside, &mount] {
            std::fs::create_dir(dir)?;
        }
        File::create(outside.join("data"))?;
        symlink("../outside", root.join("relative"))?;
        symlink(outside.join("data"), root.join("absolute"))?;
        symlink("../mount", root.join("guarded"))?;
        symlink("cycle", root.join("cycle"))?;
        let resolver = Resolver::new(&mount)?;
        let root = pin_dir(&root)?;
        for path in ["relative/data", "absolute", "relative/../outside/data"] {
            assert!(
                resolver
                    .open(&root, Path::new(path), true)?
                    .metadata()?
                    .is_file()
            );
        }
        assert!(resolver.open(&root, Path::new("absolute"), false).is_err());
        assert!(
            resolver
                .open(&root, Path::new("relative/data"), false)
                .is_err()
        );
        for (path, errno) in [
            ("absolute/", Errno::NOTDIR),
            ("absolute/.", Errno::NOTDIR),
            ("guarded/file", Errno::XDEV),
            ("cycle", Errno::LOOP),
        ] {
            let err = resolver.open(&root, Path::new(path), true).unwrap_err();
            assert_eq!(err.raw_os_error(), Some(errno.raw_os_error()), "{path}");
        }
        Ok(())
    }

    #[test]
    fn skips_excluded_storage_and_rejects_replaced_passthrough() -> io::Result<()> {
        let fixture = Fixture::new()?;
        let source = fixture.0.join("source");
        let mount = fixture.0.join("mount");
        let cache = source.join("cache");
        std::fs::create_dir_all(&cache)?;
        std::fs::create_dir(&mount)?;
        std::fs::write(cache.join("payload"), b"private")?;
        symlink("cache", source.join("alias"))?;
        std::fs::write(source.join("ordinary"), b"before")?;
        let mut root = super::super::Root::new(&source, &mount)?;
        root.exclude(&pin_dir(&cache)?)?;
        let runs = root.discover(Path::new(""), true)?;
        assert_eq!(runs.len(), 1);
        let files = &runs[Path::new("")].ordinary;
        assert_eq!(files.len(), 1);
        let file = &files[0];
        assert_eq!(file.path, Path::new("ordinary"));
        let mut handle = root.open_ordinary(file)?;
        std::fs::rename(source.join("ordinary"), source.join("previous"))?;
        std::fs::write(source.join("ordinary"), b"after")?;
        assert!(root.open_ordinary(file).is_err());
        let mut data = String::new();
        std::io::Read::read_to_string(&mut handle, &mut data)?;
        assert_eq!(data, "before");
        Ok(())
    }
}
