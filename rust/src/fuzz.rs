//! Entry points for the `cargo fuzz` targets in `rust/fuzz`.
//!
//! The crafted event files in `tests/data/crafted-events` run through every
//! entry point under `cargo test`, and serve as a seed folder for `cargo fuzz`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::disk_index::{self, DiskIndex};
use crate::event::{self, cache};
use crate::source::Root;
use crate::table::Format;
use crate::view::{self, Content, Context, Dir, Entry, LiveIndex, NpyBody, Options, Span};

/// Render an event file as given and with repaired framing, then read every file.
pub fn render(data: &[u8]) {
    let options = options(data);
    for events in [data.to_vec(), reframe(data)] {
        let run = Run::new(&events);
        flatten(
            &run.refresh(&mut LiveIndex::default(), None, &options)
                .expect("first refresh"),
        );
    }
}

/// Check that an append refresh gives the same tree as a fresh scan of the whole file.
pub fn append(data: &[u8]) {
    let options = options(data);
    let split = data
        .first()
        .map_or(0, |&byte| data.len() * usize::from(byte) / 256);
    for events in [data.to_vec(), reframe(data)] {
        let split = split.min(events.len());
        let run = Run::new(&events[..split]);
        let mut live = LiveIndex::default();
        let first = run
            .refresh(&mut live, None, &options)
            .expect("first refresh");
        run.extend(&events[split..]);
        let appended = run.refresh(&mut live, None, &options).unwrap_or(first);
        let fresh = run
            .refresh(&mut LiveIndex::default(), None, &options)
            .expect("fresh refresh");
        assert!(
            flatten(&appended) == flatten(&fresh),
            "append refresh differs from a fresh scan"
        );
    }
}

/// Check that a cached projection decodes to an event that encodes to the same bytes.
pub fn projection(data: &[u8]) {
    let (cached, payload) = data.split_at(data.len() / 2);
    _ = cache::decode(payload, cached);
    let Ok(decoded) = event::decode(data) else {
        return;
    };
    let mut first = Vec::new();
    cache::encode(data, &decoded, &mut first);
    if first.is_empty() {
        return;
    }
    let restored = cache::decode(data, &first).expect("own projection decodes");
    let mut second = Vec::new();
    cache::encode(data, &restored, &mut second);
    assert!(first == second, "projection does not round-trip");
}

/// Damage every stored disk index, then require the cached tree to stay readable.
///
/// The first byte selects the count (low three bits) of three-byte edits that
/// follow it, and with bit 3 a reseal of every checksum after the edits. An
/// edit is a little-endian offset and an XOR mask; a zero mask truncates. A
/// damaged index must give the uncached tree. A resealed index is trusted, so
/// its tree may differ, but every file must still read at its stated length.
pub fn disk_index(data: &[u8]) {
    let Some((&count, rest)) = data.split_first() else {
        return;
    };
    let (program, events) = rest.split_at((3 * usize::from(count % 8)).min(rest.len()));
    let options = options(data);
    let (run, index, expected) = warmed(&reframe(events), &options);
    for path in run.cached() {
        let mut bytes = fs::read(&path).expect("read cache file");
        edit(&mut bytes, program);
        if count & 8 != 0 {
            disk_index::reseal(&mut bytes);
        }
        fs::write(&path, bytes).expect("write cache file");
    }
    for _ in 0..2 {
        let tree = flatten(
            &run.refresh(&mut LiveIndex::default(), Some(&index), &options)
                .expect("cached refresh"),
        );
        assert!(
            count & 8 != 0 || tree == expected,
            "damaged disk index changed the tree"
        );
    }
}

/// Store the disk index of one event file, and return the uncached tree.
fn warmed(events: &[u8], options: &Options) -> (Run, DiskIndex, Vec<(String, Vec<u8>)>) {
    let run = Run::new(events);
    let expected = flatten(
        &run.refresh(&mut LiveIndex::default(), None, options)
            .expect("uncached refresh"),
    );
    let index = run.index();
    let root = run.root();
    {
        let build = index.begin().expect("begin").expect("build lock");
        for shard in &run.shards(&root) {
            view::warm_shard(&root.source(shard).expect("source"), &build, || Ok(()))
                .expect("warm shard");
        }
    }
    (run, index, expected)
}

fn edit(bytes: &mut Vec<u8>, program: &[u8]) {
    for edit in program.as_chunks::<3>().0 {
        if bytes.is_empty() {
            return;
        }
        let offset = usize::from(u16::from_le_bytes([edit[0], edit[1]])) % bytes.len();
        if edit[2] == 0 {
            bytes.truncate(offset);
        } else {
            bytes[offset] ^= edit[2];
        }
    }
}

fn options(data: &[u8]) -> Options {
    let bits = crc32c::crc32c(data);
    let all = vec![Format::Json, Format::Tsv, Format::Csv, Format::Npz];
    Options {
        raw: bits & 1 != 0,
        scalars: all.clone(),
        step_digits: 6,
        histograms: all,
        pr_curve_npy: bits & 2 != 0,
        epoch_breakdown: bits & 4 != 0,
    }
}

/// Frame every record again with valid checksums, so payload edits reach the decoders.
fn reframe(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut rest = data;
    while rest.len() >= 12 {
        let declared = u64::from_le_bytes(rest[..8].try_into().expect("eight bytes"));
        let body = &rest[12..];
        let len = usize::try_from(declared)
            .unwrap_or(usize::MAX)
            .min(body.len());
        out.extend(frame(&body[..len]));
        rest = &body[(len + 4).min(body.len())..];
    }
    out
}

fn masked(data: &[u8]) -> u32 {
    let crc = crc32c::crc32c(data);
    crc.rotate_right(15).wrapping_add(0xa282_ead8)
}

fn frame(payload: &[u8]) -> Vec<u8> {
    let length = (payload.len() as u64).to_le_bytes();
    let mut bytes = length.to_vec();
    bytes.extend(masked(&length).to_le_bytes());
    bytes.extend(payload);
    bytes.extend(masked(payload).to_le_bytes());
    bytes
}

/// A temporary run directory with one event file, a mountpoint and a cache base.
struct Run(PathBuf);

impl Run {
    fn new(events: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tboardfs-fuzz-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        for dir in ["run", "mount", "cache"] {
            fs::create_dir_all(path.join(dir)).expect("create fuzz directory");
        }
        fs::write(path.join("run/events.out.tfevents.1.host"), events).expect("write event file");
        Self(path)
    }

    fn extend(&self, events: &[u8]) {
        File::options()
            .append(true)
            .open(self.0.join("run/events.out.tfevents.1.host"))
            .and_then(|mut file| file.write_all(events))
            .expect("append event file");
    }

    fn root(&self) -> Root {
        Root::new(&self.0.join("run"), &self.0.join("mount")).expect("root")
    }

    fn shards(&self, root: &Root) -> Vec<crate::source::Shard> {
        root.scan(Path::new(""), false).expect("scan").events
    }

    fn index(&self) -> DiskIndex {
        DiskIndex::open_at(
            &self.0.join("cache"),
            &self.0.join("run"),
            &self.0.join("mount"),
            1 << 30,
        )
        .expect("open disk index")
    }

    fn cached(&self) -> Vec<PathBuf> {
        fs::read_dir(self.0.join("cache/tboardfs-rust/index-v1"))
            .expect("list cache")
            .map(|entry| entry.expect("cache entry").path())
            .collect()
    }

    fn refresh(
        &self,
        live: &mut LiveIndex,
        cache: Option<&DiskIndex>,
        options: &Options,
    ) -> Option<Dir> {
        let root = self.root();
        let shards = self.shards(&root);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool");
        let context = Context {
            root: &root,
            pool: &pool,
            options,
            cache,
        };
        live.refresh(context, Path::new(""), &shards, true)
            .expect("refresh must degrade gracefully")
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        _ = fs::remove_dir_all(&self.0);
    }
}

/// List every file with its full contents, reading spans from the event file.
fn flatten(dir: &Dir) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    walk(dir, String::new(), &mut files);
    files
}

fn walk(dir: &Dir, prefix: String, files: &mut Vec<(String, Vec<u8>)>) {
    for (name, entry) in &dir.0 {
        let path = format!("{prefix}/{name}");
        match entry {
            Entry::Dir(child) => walk(child, path, files),
            Entry::File(leaf) => {
                let bytes = read(&leaf.content);
                assert_eq!(bytes.len() as u64, leaf.content.len(), "{path}: length");
                files.push((path, bytes));
            }
        }
    }
}

fn read(content: &Content) -> Vec<u8> {
    match content {
        Content::Bytes(data) => data.to_vec(),
        Content::Static(data) => data.to_vec(),
        Content::Derived(source, data) => {
            source.check().expect("derived source is current");
            data.to_vec()
        }
        Content::Span(span) => spanned(span),
        Content::Npy(file) => {
            let mut bytes = file.header.to_vec();
            match &file.body {
                NpyBody::Bytes(data) => bytes.extend(data.iter()),
                NpyBody::Span(span) => bytes.extend(spanned(span)),
            }
            bytes
        }
    }
}

fn spanned(span: &Span) -> Vec<u8> {
    let mut bytes = vec![0; usize::try_from(span.len).expect("span fits memory")];
    span.source
        .read(&mut bytes, span.offset)
        .expect("span is readable");
    bytes
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    fn corpus() -> Vec<(String, Vec<u8>)> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/data/crafted-events");
        let mut cases: Vec<_> = fs::read_dir(&dir)
            .expect("list crafted events")
            .map(|entry| {
                let path = entry.expect("crafted event").path();
                let name = path
                    .file_name()
                    .expect("name")
                    .to_string_lossy()
                    .into_owned();
                (name, fs::read(&path).expect("read crafted event"))
            })
            .collect();
        cases.sort();
        assert!(cases.len() > 1000, "crafted corpus is missing");
        cases
    }

    fn each(check: impl Fn(&[u8])) {
        for (name, data) in corpus() {
            if let Err(panic) =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&data)))
            {
                eprintln!("crafted case {name} failed");
                std::panic::resume_unwind(panic);
            }
        }
    }

    fn payloads(mut data: &[u8]) -> Vec<&[u8]> {
        let mut out = Vec::new();
        while data.len() >= 16 {
            let len = usize::try_from(u64::from_le_bytes(data[..8].try_into().expect("length")))
                .expect("crafted length fits");
            out.push(&data[12..12 + len]);
            data = &data[16 + len..];
        }
        out
    }

    #[test]
    fn crafted_events_render() {
        each(super::render);
    }

    #[test]
    fn crafted_events_append() {
        each(super::append);
    }

    #[test]
    fn crafted_records_project() {
        each(|data| payloads(data).into_iter().for_each(super::projection));
    }

    #[test]
    fn crafted_events_survive_a_damaged_disk_index() {
        each(|data| {
            super::disk_index(&[[0].as_slice(), data].concat());
            super::disk_index(&[[2, 0x30, 0, 0xff, 0x20, 1, 0].as_slice(), data].concat());
        });
    }
}
