use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::path::Path;
use std::sync::Arc;

use rayon::ThreadPool;

use crate::event::{self, Item, Number};
use crate::record::{self, Frame};
use crate::source::{Root, Shard, Source};

pub(crate) enum Content {
    Text(String),
    Span {
        source: Arc<Source>,
        offset: u64,
        len: u64,
    },
}

impl Content {
    pub fn len(&self) -> u64 {
        match self {
            Self::Text(text) => text.len() as u64,
            Self::Span { len, .. } => *len,
        }
    }
}

#[derive(Default)]
pub(crate) struct Dir(pub BTreeMap<String, Entry>);

pub(crate) enum Entry {
    Dir(Dir),
    File(Content),
}

impl Dir {
    fn dir(&mut self, name: String) -> &mut Self {
        let name = match self.0.get(&name) {
            Some(Entry::File(_)) => (2..)
                .map(|n| format!("{name}~{n}"))
                .find(|alias| !matches!(self.0.get(alias), Some(Entry::File(_))))
                .expect("an unused directory name"),
            _ => name,
        };
        match self
            .0
            .entry(name)
            .or_insert_with(|| Entry::Dir(Self::default()))
        {
            Entry::Dir(dir) => dir,
            Entry::File(_) => unreachable!(),
        }
    }

    fn tag(&mut self, tag: &str) -> &mut Self {
        tag.split('/')
            .fold(self, |dir, name| dir.dir(part(name.as_ref())))
    }

    fn file(&mut self, name: String, content: Content) {
        let name = if self.0.contains_key(&name) {
            let (stem, ext) = name.rsplit_once('.').unwrap_or((&name, ""));
            (2..)
                .map(|n| format!("{stem}~{n}.{ext}"))
                .find(|candidate| !self.0.contains_key(candidate))
                .expect("an unused file name")
        } else {
            name
        };
        self.0.insert(name, Entry::File(content));
    }
}

pub(crate) fn part(name: &OsStr) -> String {
    if name.is_empty() {
        return "~empty".into();
    }
    if let Some(text) = name.to_str() {
        if matches!(text, "." | ".." | ".tboardfs-names.json") {
            return format!("%2E{}", text[1..].replace('.', "%2E"));
        }
        let mut encoded = String::with_capacity(text.len().min(220));
        for ch in text.chars() {
            if ch <= '\u{1f}' || matches!(ch, '\u{7f}' | '\\' | '/' | '%' | '~') {
                write!(encoded, "%{:02X}", ch as u32).expect("formatting a string");
            } else {
                encoded.push(ch);
            }
        }
        fit(encoded)
    } else {
        let bytes = name.as_encoded_bytes();
        let mut encoded = String::with_capacity(bytes.len());
        for &byte in bytes {
            match byte {
                b' '..=b'~' if !matches!(byte, b'\\' | b'/' | b'%' | b'~') => {
                    encoded.push(byte.into())
                }
                _ => write!(encoded, "%{byte:02X}").expect("formatting a string"),
            }
        }
        fit(encoded)
    }
}

fn fit(mut name: String) -> String {
    if name.len() > 220 {
        let mut hash = DefaultHasher::new();
        name.hash(&mut hash);
        let mut end = 203;
        while !name.is_char_boundary(end) {
            end -= 1;
        }
        name.truncate(end);
        write!(name, "~{:016x}", hash.finish()).expect("formatting a string");
    }
    name
}

struct Image {
    tag: String,
    kind: &'static str,
    ext: &'static str,
    offset: u64,
    len: u64,
    sample: Option<(usize, usize)>,
}

enum Value {
    Scalar(String, Number),
    Image(Image),
}

struct Decoded {
    offset: u64,
    len: u64,
    typed: Option<(i64, f64, bool, Vec<Value>)>,
}

fn supported_tag(tag: &str) -> bool {
    tag.len() <= 16 * 1024 && tag.bytes().filter(|&byte| byte == b'/').take(128).count() < 128
}

fn decode(frame: Frame) -> Decoded {
    let typed = event::decode(&frame.data).ok().map(|event| {
        let mut values = Vec::with_capacity(event.items.len());
        for item in event.items {
            values.push(match item {
                Item::Scalar { tag, value } if supported_tag(tag) => {
                    Value::Scalar(tag.to_owned(), value)
                }
                Item::Image { tag, data, sample } if supported_tag(tag) => {
                    let ext = image_ext(data);
                    Value::Image(Image {
                        tag: tag.to_owned(),
                        kind: if ext == "gif" { "videos" } else { "images" },
                        ext,
                        offset: frame.offset
                            + 12
                            + (data.as_ptr() as usize - frame.data.as_ptr() as usize) as u64,
                        len: data.len() as u64,
                        sample,
                    })
                }
                _ => continue,
            });
        }
        (event.step, event.wall_time, event.has_values, values)
    });
    Decoded {
        offset: frame.offset,
        len: frame.data.len() as u64 + 16,
        typed,
    }
}

fn image_ext(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        "png"
    } else if data.starts_with(b"\xff\xd8\xff") {
        "jpg"
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        "gif"
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        "webp"
    } else if data.starts_with(b"BM") {
        "bmp"
    } else if data.starts_with(b"II*\0") || data.starts_with(b"MM\0*") {
        "tiff"
    } else {
        "bin"
    }
}

struct Row {
    step: i64,
    time: f64,
    relative: f64,
    value: Number,
}

pub(crate) fn index(
    root: &Root,
    shards: &[Shard],
    pool: &ThreadPool,
    raw: bool,
) -> io::Result<Dir> {
    let mut dir = Dir::default();
    let mut scalars = BTreeMap::<String, Vec<Row>>::new();
    for shard in shards {
        index_shard(root, shard, pool, raw, &mut dir, &mut scalars).map_err(|err| {
            io::Error::new(err.kind(), format!("{}: {err}", shard.path.display()))
        })?;
    }
    if !scalars.is_empty() {
        write_scalars(dir.dir("scalars".into()), scalars);
    }
    Ok(dir)
}

fn index_shard(
    root: &Root,
    shard: &Shard,
    pool: &ThreadPool,
    raw: bool,
    dir: &mut Dir,
    scalars: &mut BTreeMap<String, Vec<Row>>,
) -> io::Result<()> {
    let source = Arc::new(root.source(shard)?);
    let mut first = None;
    let mut malformed = 0;
    let name = part(shard.path.file_name().expect("event file name"));
    record::scan(
        &source.file,
        source.len,
        pool,
        |frame| Ok(decode(frame)),
        |record| {
            if raw {
                dir.dir("raw".into()).dir(name.clone()).file(
                    format!("{:020}.tfrecord", record.offset),
                    Content::Span {
                        source: source.clone(),
                        offset: record.offset,
                        len: record.len,
                    },
                );
            }
            let Some((step, time, has_values, values)) = record.typed else {
                malformed += 1;
                return Ok(());
            };
            if first.is_none() && has_values {
                first = Some(time);
            }
            for value in values {
                match value {
                    Value::Scalar(tag, value) => scalars.entry(tag).or_default().push(Row {
                        step,
                        time,
                        relative: time - first.unwrap_or(f64::NAN),
                        value,
                    }),
                    Value::Image(image) => {
                        let mut name = format!("{step:06}");
                        if let Some((sample, count)) = image.sample {
                            let width = (count - 1).checked_ilog10().unwrap_or(0) as usize + 1;
                            write!(name, "_{sample:0width$}").expect("formatting a string");
                        }
                        write!(name, ".{}", image.ext).expect("formatting a string");
                        dir.dir(image.kind.into()).tag(&image.tag).file(
                            name,
                            Content::Span {
                                source: source.clone(),
                                offset: image.offset,
                                len: image.len,
                            },
                        );
                    }
                }
            }
            Ok(())
        },
    )?;
    source.check()?;
    if malformed > 0 {
        eprintln!(
            "{}: {malformed} record(s) could not be decoded as Event protobufs",
            shard.path.display()
        );
    }
    Ok(())
}

fn write_scalars(dir: &mut Dir, mut series: BTreeMap<String, Vec<Row>>) {
    let mut markers = BTreeMap::<String, BTreeMap<i64, Option<i64>>>::new();
    for (tag, rows) in &mut series {
        rows.sort_by_key(|row| row.step);
        let scope = if tag == "epoch" {
            Some("")
        } else {
            tag.split_once('/')
                .and_then(|(scope, name)| (name == "epoch").then_some(scope))
        };
        if let Some(scope) = scope {
            markers.insert(
                scope.to_owned(),
                rows.iter()
                    .map(|row| (row.step, epoch_id(row.value)))
                    .collect(),
            );
        }
    }
    for (tag, rows) in series {
        let scoped = tag.split('/').next().and_then(|head| markers.get(head));
        let global = markers.get("");
        let epoch = |step| {
            [scoped, global]
                .into_iter()
                .flatten()
                .find_map(|rows| rows.range(..=step).next_back().map(|(_, epoch)| *epoch))
                .flatten()
        };
        let (parent, leaf) = tag
            .rsplit_once('/')
            .map_or((None, tag.as_str()), |(parent, leaf)| (Some(parent), leaf));
        let parent = match parent {
            Some(parent) => dir.tag(parent),
            None => &mut *dir,
        };
        let name = part(leaf.as_ref());
        let mut json = String::from("[\n");
        let mut tsv = String::from("epoch\tstep\twall_time\trelative_time\tvalue\n");
        for (index, row) in rows.iter().enumerate() {
            let epoch = epoch(row.step);
            let end = if index + 1 == rows.len() { "" } else { "," };
            writeln!(json, "  {{\"epoch\":{},\"step\":{},\"wall_time\":{},\"relative_time\":{},\"value\":{}}}{end}",
                Cell(epoch.map(Number::Int), true), row.step, Cell(Some(Number::Float(row.time)), true),
                Cell(Some(Number::Float(row.relative)), true), Cell(Some(row.value), true)).expect("formatting a string");
            writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}",
                Cell(epoch.map(Number::Int), false),
                row.step,
                Cell(Some(Number::Float(row.time)), false),
                Cell(Some(Number::Float(row.relative)), false),
                Cell(Some(row.value), false)
            )
            .expect("formatting a string");
        }
        json.push_str("]\n");
        parent.file(format!("{name}.json"), Content::Text(json));
        parent.file(format!("{name}.tsv"), Content::Text(tsv));
    }
}

fn epoch_id(value: Number) -> Option<i64> {
    match value {
        Number::Int(value) if value >= 0 => Some(value),
        Number::Uint(value) => i64::try_from(value).ok(),
        Number::Float(value) if value >= 0.0 && value < i64::MAX as f64 && value.fract() == 0.0 => {
            Some(value as i64)
        }
        _ => None,
    }
}

struct Cell(Option<Number>, bool);

impl std::fmt::Display for Cell {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(Number::Int(value)) => value.fmt(out),
            Some(Number::Uint(value)) => value.fmt(out),
            Some(Number::Bool(value)) if self.1 => value.fmt(out),
            Some(Number::Bool(value)) => out.write_str(if value { "True" } else { "False" }),
            Some(Number::Float(value)) if value.is_finite() => std::fmt::Debug::fmt(&value, out),
            Some(Number::Float(value)) if value.is_infinite() => {
                out.write_str(match (value.is_sign_positive(), self.1) {
                    (true, true) => "\"Infinity\"",
                    (false, true) => "\"-Infinity\"",
                    (true, false) => "inf",
                    (false, false) => "-inf",
                })
            }
            _ => out.write_str(if self.1 { "null" } else { "nan" }),
        }
    }
}

pub(crate) fn run_name(path: &Path) -> impl Iterator<Item = String> + '_ {
    path.iter().map(|name| match name.to_str() {
        Some("images" | "videos" | "scalars" | "raw") => format!("~{}", name.to_string_lossy()),
        _ => part(name),
    })
}
