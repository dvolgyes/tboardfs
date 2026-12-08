use std::env;
use std::ffi::OsStr;
#[cfg(test)]
use std::fs;
use std::fs::{File, Metadata};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crc32c::{crc32c, crc32c_append};
use rustix::fs::{
    AtFlags, Dir, FlockOperation, Mode, OFlags, flock, mkdirat, open, openat, renameat, unlinkat,
};
use rustix::io::Errno;
use rustix::process::geteuid;

use crate::source::Source;

const MAGIC: &[u8; 8] = b"TBIDX\0\x05\0";
const END: &[u8; 8] = b"TBIDXEND";
const HEADER: usize = 52;
const ENTRY: usize = 28;
const OVERHEAD: u64 = (HEADER + END.len()) as u64;
const MAX_PROJECTION: usize = 64 * 1024 * 1024;
const DIR_FLAGS: OFlags = OFlags::RDONLY
    .union(OFlags::DIRECTORY)
    .union(OFlags::NOFOLLOW)
    .union(OFlags::CLOEXEC);

pub(crate) struct DiskIndex {
    directory: File,
    max_bytes: u64,
}

impl DiskIndex {
    pub(crate) fn open(source: &Path, mountpoint: &Path, max_bytes: u64) -> io::Result<Self> {
        let base = match env::var_os("XDG_CACHE_HOME")
            .filter(|value| Path::new(value).is_absolute())
        {
            Some(path) => PathBuf::from(path),
            None => PathBuf::from(env::var_os("HOME").ok_or_else(|| denied("HOME is not set"))?)
                .join(".cache"),
        };
        Self::open_at(&base, source, mountpoint, max_bytes)
    }

    pub(crate) fn open_at(
        base: &Path,
        source: &Path,
        mountpoint: &Path,
        max_bytes: u64,
    ) -> io::Result<Self> {
        if !base.is_absolute() || base.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(denied(
                "cache base must be absolute and must not contain '..'",
            ));
        }
        let source = source.canonicalize()?;
        let mountpoint = mountpoint.canonicalize()?;
        let cache = base.join("tboardfs-rust/index-v1");
        let protected = [&source, &mountpoint];
        if protected
            .iter()
            .any(|path| cache.starts_with(path) || path.starts_with(&cache))
        {
            return Err(denied("cache overlaps source or mountpoint"));
        }
        let protected_ids = [
            identity(&source.metadata()?),
            identity(&mountpoint.metadata()?),
        ];
        let uid = geteuid().as_raw();
        let mut dir = File::from(open("/", DIR_FLAGS, Mode::empty())?);
        let components = cache.components().filter_map(|part| match part {
            Component::Normal(name) => Some(name),
            _ => None,
        });
        for name in components {
            let parent = dir.metadata()?;
            if protected_ids.contains(&identity(&parent))
                || (parent.uid() != 0 && parent.uid() != uid)
            {
                return Err(denied("unsafe cache directory ancestor"));
            }
            dir = match openat(&dir, name, DIR_FLAGS, Mode::empty()) {
                Ok(fd) => File::from(fd),
                Err(Errno::NOENT) => {
                    match mkdirat(&dir, name, Mode::from_bits_truncate(0o700)) {
                        Ok(()) | Err(Errno::EXIST) => (),
                        Err(err) => return Err(err.into()),
                    }
                    File::from(openat(&dir, name, DIR_FLAGS, Mode::empty())?)
                }
                Err(err) => return Err(err.into()),
            };
            let meta = dir.metadata()?;
            if (meta.uid() != 0 && meta.uid() != uid) || protected_ids.contains(&identity(&meta)) {
                return Err(denied("unsafe cache path"));
            }
        }
        let meta = dir.metadata()?;
        if meta.uid() != uid || meta.mode() & 0o7777 != 0o700 {
            return Err(denied(
                "disk index directory must be owned by the user and have mode 0700",
            ));
        }
        for path in protected {
            for ancestor in path.ancestors() {
                if identity(&ancestor.metadata()?) == identity(&meta) {
                    return Err(denied("cache overlaps source or mountpoint"));
                }
            }
        }
        Ok(Self {
            directory: dir,
            max_bytes,
        })
    }

    pub(crate) fn directory(&self) -> &File {
        &self.directory
    }

    pub(crate) fn load(&self, source: &Source) -> io::Result<Option<Reader>> {
        self.load_key(source.key(), source.len, source.mtime())
    }

    fn load_key(
        &self,
        key: [u8; 16],
        source_len: u64,
        source_mtime: (i64, i64),
    ) -> io::Result<Option<Reader>> {
        let name = entry_name(key);
        let Some((handle, meta)) = entry_handle(&self.directory, &name)? else {
            return Ok(None);
        };
        let len = meta.len();
        if len > self.max_bytes {
            return Ok(None);
        }
        if len < OVERHEAD || (source_len == 0 && len != OVERHEAD) {
            return Err(self.reject(&name, &meta, "incomplete disk index"));
        }
        let file = File::open(format!("/proc/self/fd/{}", handle.as_raw_fd()))?;
        let mut footer = [0; END.len()];
        file.read_exact_at(&mut footer, len - END.len() as u64)?;
        let mut file = BufReader::with_capacity(64 * 1024, file);
        let mut header = [0; HEADER];
        file.read_exact(&mut header)?;
        if &footer != END || header != stream_header(key, source_len, source_mtime) {
            return Err(self.reject(&name, &meta, "disk index header or footer does not match"));
        }
        Ok(Some(Reader {
            file,
            directory: self.directory.try_clone()?,
            name,
            identity: identity(&meta),
            next: 0,
            source_len,
            remaining: len - OVERHEAD,
            value: Vec::new(),
            failed: false,
        }))
    }

    fn reject(&self, name: &str, meta: &Metadata, message: &'static str) -> io::Error {
        match discard(&self.directory, name, identity(meta)) {
            Ok(()) => invalid(message),
            Err(err) => io::Error::new(err.kind(), format!("{message}; removing it failed: {err}")),
        }
    }

    pub(crate) fn begin(&self) -> io::Result<Option<Build<'_>>> {
        if self.max_bytes < OVERHEAD {
            return Ok(None);
        }
        let Some(lock) = try_lock(&self.directory)? else {
            return Ok(None);
        };
        Ok(Some(Build {
            owner: self,
            budget: Mutex::new(Budget::scan(&lock, self.max_bytes)?),
            staged: AtomicU64::new(0),
            _lock: lock,
        }))
    }
}

fn try_lock(directory: &File) -> io::Result<Option<File>> {
    let handle = File::from(openat(directory, ".", DIR_FLAGS, Mode::empty())?);
    match flock(&handle, FlockOperation::NonBlockingLockExclusive) {
        Ok(()) => Ok(Some(handle)),
        Err(Errno::AGAIN) => Ok(None),
        Err(err) => Err(err.into()),
    }
}

/// Remove a damaged entry so the next prefetch rebuilds it.
///
/// Skips removal while a build holds the directory lock, and when the name
/// now refers to a different file.
fn discard(directory: &File, name: &str, expected: (u64, u64)) -> io::Result<()> {
    let Some(_lock) = try_lock(directory)? else {
        return Ok(());
    };
    match entry_handle(directory, name)? {
        Some((_, meta)) if identity(&meta) == expected => {
            Ok(unlinkat(directory, name, AtFlags::empty())?)
        }
        _ => Ok(()),
    }
}

pub(crate) struct Build<'a> {
    owner: &'a DiskIndex,
    budget: Mutex<Budget>,
    staged: AtomicU64,
    _lock: File,
}

impl Build<'_> {
    pub(crate) fn write(&self, source: &Source) -> io::Result<Option<Writer<'_>>> {
        self.write_key(source.key(), source.len, source.mtime())
    }

    fn write_key(
        &self,
        key: [u8; 16],
        source_len: u64,
        source_mtime: (i64, i64),
    ) -> io::Result<Option<Writer<'_>>> {
        let directory = &self.owner.directory;
        let name = entry_name(key);
        if !self
            .budget
            .lock()
            .unwrap()
            .fits(OVERHEAD, source_mtime, &name)
        {
            return Ok(None);
        }
        let tmp = format!("{name}.tmp");
        let _ = entry_handle(directory, &name)?;
        self.reserve_staged(OVERHEAD)?;
        let file = match openat(
            directory,
            tmp.as_str(),
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_bits_truncate(0o600),
        ) {
            Ok(fd) => File::from(fd),
            Err(err) => {
                self.release_staged(OVERHEAD);
                return Err(err.into());
            }
        };
        let mut writer = Writer {
            build: self,
            file: Some(BufWriter::with_capacity(64 * 1024, file)),
            key,
            name,
            tmp,
            source_len,
            source_mtime,
            next: 0,
            len: OVERHEAD,
            failed: false,
            published: false,
        };
        writer
            .file
            .as_mut()
            .unwrap()
            .write_all(&stream_header(key, source_len, source_mtime))?;
        Ok(Some(writer))
    }

    fn reserve_staged(&self, bytes: u64) -> io::Result<()> {
        let mut used = self.staged.load(Ordering::Relaxed);
        loop {
            if bytes > self.owner.max_bytes - used {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "disk index staging budget full",
                ));
            }
            match self.staged.compare_exchange_weak(
                used,
                used + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(current) => used = current,
            }
        }
    }

    fn release_staged(&self, bytes: u64) {
        self.staged.fetch_sub(bytes, Ordering::Relaxed);
    }
}

pub(crate) struct Reader {
    file: BufReader<File>,
    directory: File,
    name: String,
    identity: (u64, u64),
    next: u64,
    source_len: u64,
    remaining: u64,
    value: Vec<u8>,
    failed: bool,
}

impl Reader {
    pub(crate) fn read(
        &mut self,
        frame_offset: u64,
        frame_len: usize,
        source_crc: u32,
    ) -> io::Result<Option<&[u8]>> {
        if self.failed {
            return Err(invalid("disk index reader already failed"));
        }
        self.failed = true;
        let next = next_frame(self.next, self.source_len, frame_offset, frame_len)?;
        if self.remaining < ENTRY as u64 {
            return Err(invalid("missing disk index entry"));
        }
        let mut entry = [0; ENTRY];
        self.file.read_exact(&mut entry)?;
        let value_len = u32::from_le_bytes(entry[20..24].try_into().unwrap()) as usize;
        let expected = entry_prefix(frame_offset, frame_len, source_crc, value_len);
        let remaining = self.remaining - ENTRY as u64;
        if entry[..24] != expected || value_len > MAX_PROJECTION || value_len as u64 > remaining {
            return Err(invalid("disk index entry does not match source frame"));
        }
        let remaining = remaining - value_len as u64;
        if (next == self.source_len && remaining != 0)
            || (next != self.source_len && remaining < ENTRY as u64)
        {
            return Err(invalid(
                "disk index entries do not cover exactly the source",
            ));
        }
        self.value.resize(value_len, 0);
        self.file.read_exact(&mut self.value)?;
        if projection_crc(&expected, &self.value)
            != u32::from_le_bytes(entry[24..].try_into().unwrap())
        {
            return Err(invalid("disk index entry checksum mismatch"));
        }
        self.next = next;
        self.remaining = remaining;
        self.failed = false;
        Ok((value_len != 0).then_some(self.value.as_slice()))
    }

    /// Remove this entry after `read` found it damaged.
    pub(crate) fn discard(self) -> io::Result<()> {
        discard(&self.directory, &self.name, self.identity)
    }
}

pub(crate) struct Writer<'a> {
    build: &'a Build<'a>,
    file: Option<BufWriter<File>>,
    key: [u8; 16],
    name: String,
    tmp: String,
    source_len: u64,
    source_mtime: (i64, i64),
    next: u64,
    len: u64,
    failed: bool,
    published: bool,
}

impl Writer<'_> {
    pub(crate) fn record(
        &mut self,
        frame_offset: u64,
        frame_len: usize,
        source_crc: u32,
        value: &[u8],
    ) -> io::Result<()> {
        if self.failed {
            return Err(invalid("disk index writer already failed"));
        }
        self.failed = true;
        let next = next_frame(self.next, self.source_len, frame_offset, frame_len)?;
        let value = if value.len() > MAX_PROJECTION {
            &[][..]
        } else {
            value
        };
        let len = self
            .len
            .checked_add((ENTRY + value.len()) as u64)
            .ok_or_else(|| invalid("disk index size overflow"))?;
        if len > self.build.owner.max_bytes {
            return Err(io::Error::other("shard exceeds disk index budget"));
        }
        self.build.reserve_staged(len - self.len)?;
        self.len = len;
        let prefix = entry_prefix(frame_offset, frame_len, source_crc, value.len());
        let mut entry = [0; ENTRY];
        entry[..24].copy_from_slice(&prefix);
        entry[24..].copy_from_slice(&projection_crc(&prefix, value).to_le_bytes());
        let file = self.file.as_mut().unwrap();
        file.write_all(&entry)?;
        file.write_all(value)?;
        self.next = next;
        self.failed = false;
        Ok(())
    }

    pub(crate) fn finish(mut self, source: &Source) -> io::Result<()> {
        if self.key != source.key() || self.source_len != source.len {
            return Err(invalid("disk index writer source changed"));
        }
        self.flush_complete()?;
        source.check()?;
        self.publish()
    }

    fn flush_complete(&mut self) -> io::Result<()> {
        if self.failed || self.next != self.source_len {
            return Err(invalid("cannot publish incomplete disk index"));
        }
        let file = self.file.as_mut().unwrap();
        file.write_all(END)?;
        file.flush()
    }

    fn publish(mut self) -> io::Result<()> {
        let directory = &self.build.owner.directory;
        let mut budget = self.build.budget.lock().unwrap();
        self.check_temp()?;
        let _ = entry_handle(directory, &self.name)?;
        if !budget.evict_for(directory, self.len, self.source_mtime, &self.name)? {
            return Ok(());
        }
        renameat(directory, self.tmp.as_str(), directory, self.name.as_str())?;
        self.published = true;
        budget.add(std::mem::take(&mut self.name), self.len, self.source_mtime);
        Ok(())
    }

    fn check_temp(&self) -> io::Result<()> {
        let file = self.file.as_ref().unwrap().get_ref();
        let directory = &self.build.owner.directory;
        let Some((_, meta)) = entry_handle(directory, &self.tmp)? else {
            return Err(invalid("disk index temporary file is missing"));
        };
        if identity(&meta) != identity(&file.metadata()?) {
            return Err(invalid("disk index temporary file changed"));
        }
        Ok(())
    }
}

impl Drop for Writer<'_> {
    fn drop(&mut self) {
        let can_unlink = !self.published && self.check_temp().is_ok();
        drop(self.file.take().unwrap().into_parts());
        if self.published
            || (can_unlink
                && unlinkat(
                    &self.build.owner.directory,
                    self.tmp.as_str(),
                    AtFlags::empty(),
                )
                .is_ok())
        {
            self.build.release_staged(self.len);
        }
    }
}

struct Entry {
    name: Vec<u8>,
    size: u64,
    source_mtime: Option<(i64, i64)>,
}
struct Budget {
    entries: Vec<Entry>,
    used: u128,
    max: u64,
}

impl Budget {
    fn scan(directory: &File, max: u64) -> io::Result<Self> {
        let mut used = 0;
        let mut entries = Vec::new();
        for item in Dir::read_from(directory)? {
            let item = item?;
            let bytes = item.file_name().to_bytes();
            let key = bytes.strip_suffix(b".tmp").unwrap_or(bytes);
            if key.len() != 32
                || !key
                    .iter()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
            {
                continue;
            }
            let name = OsStr::from_bytes(bytes);
            let entry = entry_handle(directory, name)?;
            if key.len() != bytes.len() {
                if entry.is_some() {
                    unlinkat(directory, name, AtFlags::empty())?;
                }
                continue;
            }
            let Some((handle, meta)) = entry else {
                continue;
            };
            used += u128::from(meta.len());
            entries.push(Entry {
                name: bytes.to_vec(),
                size: meta.len(),
                source_mtime: stream_source_mtime(&handle),
            });
        }
        Ok(Self { entries, used, max })
    }

    fn fits(&self, pending: u64, incoming: (i64, i64), name: &str) -> bool {
        let protected: u128 = self
            .entries
            .iter()
            .filter(|entry| {
                entry.name != name.as_bytes()
                    && entry.source_mtime.is_some_and(|time| time >= incoming)
            })
            .map(|entry| u128::from(entry.size))
            .sum();
        protected + u128::from(pending) <= u128::from(self.max)
    }

    fn evict_for(
        &mut self,
        directory: &File,
        pending: u64,
        incoming: (i64, i64),
        name: &str,
    ) -> io::Result<bool> {
        if !self.fits(pending, incoming, name) {
            return Ok(false);
        }
        let target = u128::from(self.max - pending);
        let replaced = self
            .entries
            .iter()
            .find(|entry| entry.name == name.as_bytes())
            .map_or(0, |entry| u128::from(entry.size));
        if self.used - replaced <= target {
            return Ok(true);
        }
        self.entries
            .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.source_mtime));
        while self.used - replaced > target {
            let index = self
                .entries
                .iter()
                .rposition(|entry| entry.name != name.as_bytes())
                .expect("evictable cache entry");
            let entry = &self.entries[index];
            unlinkat(directory, OsStr::from_bytes(&entry.name), AtFlags::empty())?;
            self.used -= u128::from(entry.size);
            self.entries.remove(index);
        }
        Ok(true)
    }

    fn add(&mut self, name: String, size: u64, source_mtime: (i64, i64)) {
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.name == name.as_bytes())
        {
            self.used -= u128::from(self.entries.swap_remove(index).size);
        }
        self.used += u128::from(size);
        self.entries.push(Entry {
            name: name.into_bytes(),
            size,
            source_mtime: Some(source_mtime),
        });
    }
}
fn stream_header(key: [u8; 16], source_len: u64, source_mtime: (i64, i64)) -> [u8; HEADER] {
    let mut bytes = [0; HEADER];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8..24].copy_from_slice(&key);
    bytes[24..32].copy_from_slice(&source_len.to_le_bytes());
    bytes[32..40].copy_from_slice(&source_mtime.0.to_le_bytes());
    bytes[40..48].copy_from_slice(&source_mtime.1.to_le_bytes());
    let checksum = crc32c(&bytes[..48]);
    bytes[48..52].copy_from_slice(&checksum.to_le_bytes());
    bytes
}

fn stream_source_mtime(handle: &File) -> Option<(i64, i64)> {
    let file = File::open(format!("/proc/self/fd/{}", handle.as_raw_fd())).ok()?;
    let mut header = [0; HEADER];
    file.read_exact_at(&mut header, 0).ok()?;
    if &header[..8] != MAGIC
        || crc32c(&header[..48]) != u32::from_le_bytes(header[48..52].try_into().ok()?)
    {
        return None;
    }
    Some((
        i64::from_le_bytes(header[32..40].try_into().ok()?),
        i64::from_le_bytes(header[40..48].try_into().ok()?),
    ))
}

fn entry_handle(directory: &File, name: impl AsRef<OsStr>) -> io::Result<Option<(File, Metadata)>> {
    let handle = match openat(
        directory,
        name.as_ref(),
        OFlags::PATH | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(handle) => File::from(handle),
        Err(Errno::NOENT) => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    let meta = handle.metadata()?;
    if !meta.is_file()
        || meta.uid() != geteuid().as_raw()
        || meta.nlink() != 1
        || meta.mode() & 0o7177 != 0
    {
        return Err(denied("disk index entry is not a private regular file"));
    }
    Ok(Some((handle, meta)))
}

fn identity(meta: &Metadata) -> (u64, u64) {
    (meta.dev(), meta.ino())
}

fn entry_name(key: [u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(32);
    for byte in key {
        result.push(HEX[(byte >> 4) as usize] as char);
        result.push(HEX[(byte & 15) as usize] as char);
    }
    result
}

fn entry_prefix(offset: u64, frame_len: usize, source_crc: u32, value_len: usize) -> [u8; 24] {
    let mut bytes = [0; 24];
    bytes[..8].copy_from_slice(&offset.to_le_bytes());
    bytes[8..16].copy_from_slice(&(frame_len as u64).to_le_bytes());
    bytes[16..20].copy_from_slice(&source_crc.to_le_bytes());
    bytes[20..].copy_from_slice(&(value_len as u32).to_le_bytes());
    bytes
}

fn projection_crc(prefix: &[u8], value: &[u8]) -> u32 {
    crc32c_append(crc32c(prefix), value)
}

fn next_frame(next: u64, source_len: u64, offset: u64, frame_len: usize) -> io::Result<u64> {
    if offset != next {
        return Err(invalid("disk index frame order mismatch"));
    }
    offset
        .checked_add(frame_len as u64)
        .and_then(|end| end.checked_add(16))
        .filter(|&end| end <= source_len)
        .ok_or_else(|| invalid("disk index frame extends beyond source"))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn denied(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}

/// Recompute the header and entry checksums of a stored index in place, so a
/// damaged index passes every checksum and reaches the structural checks.
#[cfg(any(test, fuzzing))]
pub(crate) fn reseal(bytes: &mut [u8]) {
    if bytes.len() < HEADER {
        return;
    }
    let checksum = crc32c(&bytes[..48]);
    bytes[48..HEADER].copy_from_slice(&checksum.to_le_bytes());
    let end = bytes.len().saturating_sub(END.len());
    let mut pos = HEADER;
    while pos + ENTRY <= end {
        let value_len = u32::from_le_bytes(bytes[pos + 20..pos + 24].try_into().unwrap()) as usize;
        let Some(next) = (pos + ENTRY)
            .checked_add(value_len)
            .filter(|&next| next <= end)
        else {
            return;
        };
        let checksum = projection_crc(&bytes[pos..pos + 24], &bytes[pos + ENTRY..next]);
        bytes[pos + 24..pos + ENTRY].copy_from_slice(&checksum.to_le_bytes());
        pos = next;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            let path = env::temp_dir().join(format!(
                "tboardfs-disk-index-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fixture(max: u64) -> (Temp, DiskIndex) {
        let temp = Temp::new();
        for dir in ["cache", "source", "mount"] {
            fs::create_dir(temp.path().join(dir)).unwrap();
        }
        let index = DiskIndex::open_at(
            &temp.path().join("cache"),
            &temp.path().join("source"),
            &temp.path().join("mount"),
            max,
        )
        .unwrap();
        (temp, index)
    }

    fn publish(index: &DiskIndex, key: [u8; 16], mtime: (i64, i64), value: &[u8]) {
        let build = index.begin().unwrap().unwrap();
        let mut writer = build.write_key(key, 19, mtime).unwrap().unwrap();
        writer.record(0, 3, 1, value).unwrap();
        writer.flush_complete().unwrap();
        writer.publish().unwrap();
    }

    #[test]
    fn miss_until_atomic_publish_then_stream_entry() {
        let (_temp, index) = fixture(4096);
        let key = [7; 16];
        assert!(index.load_key(key, 19, (0, 0)).unwrap().is_none());
        let build = index.begin().unwrap().unwrap();
        let mut writer = build.write_key(key, 19, (0, 0)).unwrap().unwrap();
        writer.record(0, 3, 0x1234, b"projection").unwrap();
        assert!(index.load_key(key, 19, (0, 0)).unwrap().is_none());
        writer.flush_complete().unwrap();
        writer.publish().unwrap();

        let mut reader = index.load_key(key, 19, (0, 0)).unwrap().unwrap();
        assert_eq!(reader.read(0, 3, 0x1234).unwrap(), Some(&b"projection"[..]));
    }

    #[test]
    fn empty_projection_falls_back_and_damage_is_rejected() {
        let (_temp, index) = fixture(4096);
        let empty = [8; 16];
        publish(&index, empty, (0, 0), &[]);
        assert_eq!(
            index
                .load_key(empty, 19, (0, 0))
                .unwrap()
                .unwrap()
                .read(0, 3, 1)
                .unwrap(),
            None
        );

        let key = [9; 16];
        publish(&index, key, (0, 0), b"good");
        let (handle, _) = entry_handle(&index.directory, entry_name(key))
            .unwrap()
            .unwrap();
        let writable = File::options()
            .write(true)
            .open(format!("/proc/self/fd/{}", handle.as_raw_fd()))
            .unwrap();
        writable
            .write_all_at(b"X", (HEADER + ENTRY) as u64)
            .unwrap();
        assert!(
            index
                .load_key(key, 19, (0, 0))
                .unwrap()
                .unwrap()
                .read(0, 3, 1)
                .is_err()
        );
    }

    fn writable(index: &DiskIndex, key: [u8; 16]) -> File {
        let (handle, _) = entry_handle(&index.directory, entry_name(key))
            .unwrap()
            .unwrap();
        File::options()
            .write(true)
            .open(format!("/proc/self/fd/{}", handle.as_raw_fd()))
            .unwrap()
    }

    fn present(index: &DiskIndex, key: [u8; 16]) -> bool {
        entry_handle(&index.directory, entry_name(key))
            .unwrap()
            .is_some()
    }

    #[test]
    fn damaged_entries_are_removed_unless_a_build_is_active() {
        let (_temp, index) = fixture(4096);
        let key = [20; 16];
        publish(&index, key, (0, 0), b"good");
        writable(&index, key)
            .write_all_at(b"X", (HEADER + ENTRY) as u64)
            .unwrap();
        let mut reader = index.load_key(key, 19, (0, 0)).unwrap().unwrap();
        assert!(reader.read(0, 3, 1).is_err());
        reader.discard().unwrap();
        assert!(!present(&index, key));

        publish(&index, key, (0, 0), b"good");
        let file = writable(&index, key);
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        let build = index.begin().unwrap().unwrap();
        assert!(index.load_key(key, 19, (0, 0)).is_err());
        assert!(present(&index, key));
        drop(build);
        assert!(index.load_key(key, 19, (0, 0)).is_err());
        assert!(!present(&index, key));
    }

    #[test]
    fn dropping_writer_removes_temp_and_bad_order_fails() {
        let (_temp, index) = fixture(4096);
        let key = [10; 16];
        let build = index.begin().unwrap().unwrap();
        let writer = build.write_key(key, 19, (0, 0)).unwrap().unwrap();
        assert_eq!(
            build.write_key(key, 19, (0, 0)).err().unwrap().kind(),
            io::ErrorKind::AlreadyExists
        );
        let temporary = format!("{}.tmp", entry_name(key));
        assert!(
            entry_handle(&index.directory, &temporary)
                .unwrap()
                .is_some()
        );
        drop(writer);
        assert!(
            entry_handle(&index.directory, &temporary)
                .unwrap()
                .is_none()
        );
        let mut writer = build.write_key(key, 19, (0, 0)).unwrap().unwrap();
        assert!(writer.record(1, 3, 1, b"x").is_err());
    }

    #[test]
    fn budget_refuses_oversize_without_eviction_and_prefers_newer_sources() {
        let (_temp, index) = fixture(100);
        let old = [11; 16];
        publish(&index, old, (1, 0), b"old");
        let newer = [12; 16];
        {
            let build = index.begin().unwrap().unwrap();
            let mut writer = build.write_key(newer, 19, (2, 0)).unwrap().unwrap();
            assert!(writer.record(0, 3, 1, &[0; 64]).is_err());
        }
        assert!(index.load_key(old, 19, (1, 0)).unwrap().is_some());
        publish(&index, newer, (2, 0), b"new");
        assert!(index.load_key(old, 19, (1, 0)).unwrap().is_none());
        assert!(index.load_key(newer, 19, (2, 0)).unwrap().is_some());

        let too_old = [13; 16];
        let build = index.begin().unwrap().unwrap();
        assert!(build.write_key(too_old, 19, (0, 0)).unwrap().is_none());
        assert!(index.load_key(newer, 19, (2, 0)).unwrap().is_some());
    }

    #[test]
    fn distinct_writers_stage_concurrently_and_publish_under_one_build() {
        let (_temp, index) = fixture(4096);
        let build = index.begin().unwrap().unwrap();
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for byte in [21, 22] {
                let build = &build;
                let barrier = &barrier;
                scope.spawn(move || {
                    let mut writer = build
                        .write_key([byte; 16], 19, (byte as i64, 0))
                        .unwrap()
                        .unwrap();
                    writer.record(0, 3, u32::from(byte), b"value").unwrap();
                    barrier.wait();
                    writer.flush_complete().unwrap();
                    writer.publish().unwrap();
                });
            }
        });
        assert!(index.load_key([21; 16], 19, (21, 0)).unwrap().is_some());
        assert!(index.load_key([22; 16], 19, (22, 0)).unwrap().is_some());
    }

    #[test]
    fn staging_cap_refusal_releases_bytes_after_writer_drop() {
        let (_temp, index) = fixture(OVERHEAD);
        let build = index.begin().unwrap().unwrap();
        let first = build.write_key([31; 16], 19, (0, 0)).unwrap().unwrap();
        assert_eq!(
            build.write_key([32; 16], 19, (0, 0)).err().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
        drop(first);
        assert!(build.write_key([32; 16], 19, (0, 0)).unwrap().is_some());
    }

    #[test]
    fn staging_growth_refusal_releases_reserved_bytes_after_drop() {
        let (_temp, index) = fixture(OVERHEAD * 2 + ENTRY as u64);
        let build = index.begin().unwrap().unwrap();
        let mut first = build.write_key([41; 16], 19, (0, 0)).unwrap().unwrap();
        let mut second = build.write_key([42; 16], 19, (0, 0)).unwrap().unwrap();
        first.record(0, 3, 1, b"").unwrap();
        assert_eq!(
            second.record(0, 3, 1, b"x").err().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
        drop(second);
        drop(first);
        let mut retry = build.write_key([42; 16], 19, (0, 0)).unwrap().unwrap();
        retry.record(0, 3, 1, b"x").unwrap();
        retry.flush_complete().unwrap();
        retry.publish().unwrap();
        let mut reader = index.load_key([42; 16], 19, (0, 0)).unwrap().unwrap();
        assert_eq!(reader.read(0, 3, 1).unwrap(), Some(b"x".as_slice()));
    }

    #[test]
    fn second_lock_descriptor_cannot_begin_a_concurrent_group() {
        let (_temp, index) = fixture(4096);
        let first = index.begin().unwrap().unwrap();
        assert!(index.begin().unwrap().is_none());
        drop(first);
        assert!(index.begin().unwrap().is_some());
    }

    #[test]
    fn rejects_overlap_and_symlinked_cache_component() {
        let (temp, _index) = fixture(4096);
        let source = temp.path().join("source");
        assert!(DiskIndex::open_at(&source, &source, &temp.path().join("mount"), 4096,).is_err());

        let symlink_temp = Temp::new();
        for dir in ["cache", "source", "mount", "elsewhere"] {
            fs::create_dir(symlink_temp.path().join(dir)).unwrap();
        }
        std::os::unix::fs::symlink(
            symlink_temp.path().join("elsewhere"),
            symlink_temp.path().join("cache/tboardfs-rust"),
        )
        .unwrap();
        assert!(
            DiskIndex::open_at(
                &symlink_temp.path().join("cache"),
                &symlink_temp.path().join("source"),
                &symlink_temp.path().join("mount"),
                4096,
            )
            .is_err()
        );
    }
}
