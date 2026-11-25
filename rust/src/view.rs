use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::path::Path;
use std::sync::Arc;

use rayon::ThreadPool;

use crate::event::{self, Cell, GraphKind, Item, Media, Number, TextKind};
use crate::graph_proto;
use crate::histogram::{self, Observation};
use crate::hparams::Hparams;
use crate::mesh;
use crate::pr_curve;
use crate::record;
use crate::scalar::{self, Dtype, Dtypes, Row};
use crate::source::{Root, Shard, Source, Stamp};
use crate::table::{self, Format};
use crate::tensor;
use crate::visual;
use crate::{embedded_archive, embedded_native};
use crate::{keras_graph, run_metadata};

mod epoch;
mod reports;
mod sidecars;

use epoch::Projection;

#[derive(Clone)]
pub(crate) enum Content {
    Bytes(Arc<Vec<u8>>),
    Derived(Arc<Source>, Arc<Vec<u8>>),
    Static(&'static [u8]),
    Span(Span),
    Npy(Box<Npy>),
    Shared(Arc<Content>),
}

impl Content {
    pub fn base(&self) -> &Self {
        match self {
            Self::Shared(content) => content,
            _ => self,
        }
    }

    pub fn len(&self) -> u64 {
        match self.base() {
            Self::Bytes(data) => data.len() as u64,
            Self::Derived(_, data) => data.len() as u64,
            Self::Static(data) => data.len() as u64,
            Self::Span(span) => span.len,
            Self::Npy(file) => file.header.len() as u64 + file.body.len(),
            Self::Shared(_) => unreachable!("resolved content"),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Span {
    pub source: Arc<Source>,
    pub offset: u64,
    pub len: u64,
}

impl Span {
    fn payload(source: &Arc<Source>, frame: &record::Frame<'_>, data: &[u8]) -> Self {
        let offset = data.as_ptr() as usize - frame.data.as_ptr() as usize;
        Self {
            source: source.clone(),
            offset: frame.offset + 12 + offset as u64,
            len: data.len() as u64,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Npy {
    pub header: Arc<Vec<u8>>,
    pub body: NpyBody,
}

#[derive(Clone)]
pub(crate) enum NpyBody {
    Bytes(Arc<Vec<u8>>),
    Span(Span),
}

impl NpyBody {
    fn len(&self) -> u64 {
        match self {
            Self::Bytes(data) => data.len() as u64,
            Self::Span(span) => span.len,
        }
    }
}
#[derive(Clone, Default)]
pub(crate) struct Dir(pub BTreeMap<String, Entry>, Option<Box<str>>);

#[derive(Clone)]
pub(crate) struct Leaf {
    pub content: Content,
    projection: Projection,
    scalar_tag: Option<Arc<str>>,
}

#[derive(Clone)]
pub(crate) enum Entry {
    Dir(Dir),
    File(Leaf),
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

    fn step_tag(&mut self, tag: &str) -> &mut Self {
        let dir = self.tag(tag);
        if dir.1.is_none() {
            dir.1 = Some(tag.into());
        }
        dir
    }

    fn file(&mut self, name: String, content: Content) {
        self.store_file(name, content, false);
    }

    fn store_file(&mut self, name: String, content: Content, replace: bool) {
        self.store_leaf(name, content, replace, Projection::None);
    }

    fn store_leaf(
        &mut self,
        name: String,
        content: Content,
        replace: bool,
        projection: Projection,
    ) {
        let collision = |name: &str| match self.0.get(name) {
            Some(Entry::Dir(_)) => true,
            Some(Entry::File(_)) => !replace,
            None => false,
        };
        let name = if collision(&name) {
            let (stem, ext) = name.rsplit_once('.').unwrap_or((&name, ""));
            (2..)
                .map(|n| format!("{stem}~{n}.{ext}"))
                .find(|candidate| !collision(candidate))
                .expect("an unused file name")
        } else {
            name
        };
        self.0.insert(
            name,
            Entry::File(Leaf {
                content,
                projection,
                scalar_tag: None,
            }),
        );
    }

    fn step_file(&mut self, name: String, content: Content, replace: bool, step: i64) {
        self.store_leaf(name, content, replace, Projection::Step(step));
    }

    fn step_bytes(&mut self, stem: &str, ext: &str, bytes: Vec<u8>, step: i64) {
        self.step_file(
            format!("{stem}.{ext}"),
            Content::Bytes(Arc::new(bytes)),
            true,
            step,
        );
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

fn supported_tag(tag: &str) -> bool {
    tag.len() <= 16 * 1024 && tag.bytes().filter(|&byte| byte == b'/').take(128).count() < 128
}

fn embedded_ext(data: &[u8], packed_float: bool) -> Option<&'static str> {
    if packed_float {
        return Some("bin");
    }
    let ext = embedded_native::extension(data)
        .or_else(|| embedded_archive::extension(data))
        .unwrap_or_else(|| media_ext(data));
    (data.len() >= event::LARGE_TENSOR || !matches!(ext, "bin" | "txt")).then_some(ext)
}

fn media_ext(data: &[u8]) -> &'static str {
    if let Some(ext) = visual::extension(data) {
        return ext;
    }
    let ext = audio_ext(data);
    if ext == "bin"
        && !data.is_empty()
        && data
            .iter()
            .all(|&b| b >= 32 && b != 127 || matches!(b, 9 | 10 | 12 | 13))
        && std::str::from_utf8(data).is_ok()
    {
        "txt"
    } else {
        ext
    }
}

fn audio_ext(data: &[u8]) -> &'static str {
    if ((data.starts_with(b"RIFF") || data.starts_with(b"RF64") || data.starts_with(b"BW64"))
        && data.get(8..12) == Some(b"WAVE"))
        || (data.get(..16) == Some(b"riff\x2e\x91\xcf\x11\xa5\xd6\x28\xdb\x04\xc1\x00\x00")
            && data.get(24..40) == Some(b"wave\xf3\xac\xd3\x11\x8c\xd1\x00\xc0\x4f\x8e\xdb\x8a"))
    {
        "wav"
    } else if data.starts_with(b"FORM") && matches!(data.get(8..12), Some(b"AIFF") | Some(b"AIFC"))
    {
        "aiff"
    } else if data.starts_with(b"fLaC") {
        "flac"
    } else if data.starts_with(b"OggS") {
        "ogg"
    } else if data.starts_with(b"caff") {
        "caf"
    } else if data.starts_with(b"MThd") {
        "mid"
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"RMID") {
        "rmi"
    } else if data.get(4..8) == Some(b"ftyp")
        && matches!(
            data.get(8..12),
            Some(b"M4A ") | Some(b"M4B ") | Some(b"M4P ")
        )
    {
        "m4a"
    } else if data.len() >= 7 && data[0] == 0xff && data[1] & 0xf6 == 0xf0 {
        "aac"
    } else if data.starts_with(b"ID3") {
        "mp3"
    } else if data.len() >= 4 && data[0] == 0xff && data[1] & 0xe0 == 0xe0 {
        match (data[1] >> 1) & 3 {
            1 => "mp3",
            2 => "mp2",
            _ => "bin",
        }
    } else if data.starts_with(b"\x1a\x45\xdf\xa3") {
        "webm"
    } else {
        "bin"
    }
}

#[derive(Clone)]
struct Series {
    rows: Vec<Row>,
    dtypes: Dtypes,
    shard: usize,
    shard_dtype: Dtype,
    mixed: bool,
}

impl Series {
    fn new(row: Row, dtype: Dtype, shard: usize) -> Self {
        Self {
            rows: vec![row],
            dtypes: Dtypes::default(),
            shard,
            shard_dtype: dtype,
            mixed: false,
        }
    }

    fn push(&mut self, row: Row, dtype: Dtype, shard: usize) {
        if self.shard != shard {
            self.finish_shard();
            self.shard = shard;
            self.shard_dtype = dtype;
            self.mixed = false;
        }
        self.mixed |= self.shard_dtype != dtype;
        self.rows.push(row);
    }

    fn finish_shard(&mut self) {
        self.dtypes.add(if self.mixed {
            Dtype::F64
        } else {
            self.shard_dtype
        });
    }
}

pub(crate) struct Options {
    pub raw: bool,
    pub scalars: Vec<Format>,
    pub step_digits: usize,
    pub histograms: Vec<Format>,
    pub pr_curve_npy: bool,
    pub epoch_breakdown: bool,
}

type Scalars = BTreeMap<String, Series>;
type Histograms = BTreeMap<String, BTreeMap<i64, Vec<Observation>>>;
type MarkerRows = BTreeMap<i64, Option<i64>>;

#[derive(Default)]
struct Markers {
    global: Option<MarkerRows>,
    scoped: BTreeMap<String, MarkerRows>,
}

impl Markers {
    fn is_empty(&self) -> bool {
        self.global.is_none() && self.scoped.is_empty()
    }
}

type Fallbacks = BTreeMap<(&'static str, Option<String>, String, i64), Vec<u8>>;

#[derive(Clone, Default)]
struct Index {
    dir: Dir,
    scalars: Scalars,
    histograms: Histograms,
    fallbacks: Fallbacks,
    embedded: BTreeMap<String, BTreeMap<String, (i64, Span)>>,
    graphs: Vec<Span>,
    meta_graphs: Vec<Span>,
    meshes: BTreeMap<(String, i64), Arc<mesh::Group>>,
    hparams: Hparams,
    layout: Option<Vec<u8>>,
    metadata: event::RunMetadata,
}
fn rebind_source(index: &mut Index, old: &Arc<Source>, new: &Arc<Source>) {
    fn bind(content: &mut Content, old: &Arc<Source>, new: &Arc<Source>) {
        match content {
            Content::Span(span) if Arc::ptr_eq(&span.source, old) => span.source = new.clone(),
            Content::Derived(source, _) if Arc::ptr_eq(source, old) => *source = new.clone(),
            Content::Npy(file) => match &mut file.body {
                NpyBody::Span(span) if Arc::ptr_eq(&span.source, old) => span.source = new.clone(),
                _ => {}
            },
            Content::Shared(content) => {
                if let Some(content) = Arc::get_mut(content) {
                    bind(content, old, new);
                }
            }
            _ => {}
        }
    }
    fn visit(dir: &mut Dir, old: &Arc<Source>, new: &Arc<Source>) {
        for entry in dir.0.values_mut() {
            match entry {
                Entry::Dir(child) => visit(child, old, new),
                Entry::File(leaf) => bind(&mut leaf.content, old, new),
            }
        }
    }
    visit(&mut index.dir, old, new);
    for files in index.embedded.values_mut() {
        for (_, span) in files.values_mut() {
            if Arc::ptr_eq(&span.source, old) {
                span.source = new.clone();
            }
        }
    }
    for span in index.graphs.iter_mut().chain(&mut index.meta_graphs) {
        if Arc::ptr_eq(&span.source, old) {
            span.source = new.clone();
        }
    }
}
#[derive(Clone)]
struct LiveShard {
    shard: Shard,
    source: Arc<Source>,
    checkpoint: Option<record::Checkpoint>,
    first: Option<f64>,
}

#[derive(Default)]
pub(crate) struct LiveIndex {
    shards: Vec<LiveShard>,
    index: Index,
    asset_keys: Vec<(&'static str, Vec<OsString>, Stamp)>,
    built: bool,
}
impl LiveIndex {
    pub(crate) fn refresh(
        &mut self,
        root: &Root,
        path: &Path,
        shards: &[Shard],
        pool: &ThreadPool,
        options: &Options,
    ) -> io::Result<Option<Dir>> {
        if shards.windows(2).any(|pair| pair[0].path >= pair[1].path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "event shards are not sorted",
            ));
        }
        let assets = sidecars::collect(root, path)?;
        let asset_keys: Vec<_> = assets
            .iter()
            .map(|asset| (asset.tab, asset.parts.clone(), asset.source.stamp().clone()))
            .collect();
        if self.built
            && self.shards.iter().map(|saved| &saved.shard).eq(shards)
            && self.asset_keys == asset_keys
        {
            return Ok(None);
        }
        let old_len = self.shards.len();
        let exact_prefix = old_len <= shards.len()
            && self
                .shards
                .iter()
                .zip(shards)
                .all(|(saved, shard)| saved.shard == *shard);
        let append_last = old_len == shards.len()
            && old_len > 0
            && self.shards[..old_len - 1]
                .iter()
                .zip(&shards[..old_len - 1])
                .all(|(saved, shard)| saved.shard == *shard)
            && self.shards[old_len - 1]
                .shard
                .can_append(&shards[old_len - 1]);
        let mut rebuilding = !(exact_prefix || append_last);
        let mut next = if rebuilding {
            0
        } else if append_last {
            old_len - 1
        } else {
            old_len
        };
        let mut state = if rebuilding {
            Vec::new()
        } else {
            self.shards.clone()
        };
        let mut index = if rebuilding {
            Index::default()
        } else {
            self.index.clone()
        };
        let mut append_source = None;
        if !rebuilding && append_last {
            let source = Arc::new(root.source(&shards[old_len - 1])?);
            let saved = &state[old_len - 1];
            let valid = match saved.checkpoint {
                Some(checkpoint) => checkpoint.matches(&source.file, source.len)?,
                None => true,
            };
            if !valid {
                rebuilding = true;
                next = 0;
                state.clear();
                index = Index::default();
            } else {
                rebind_source(&mut index, &saved.source, &source);
                state[old_len - 1].shard = shards[old_len - 1].clone();
                state[old_len - 1].source = source.clone();
                append_source = Some(source);
            }
        }
        for (ordinal, shard) in shards.iter().enumerate().skip(next) {
            let checkpoint = state.get(ordinal).and_then(|saved| saved.checkpoint);
            let first = state.get(ordinal).and_then(|saved| saved.first);
            let start = checkpoint.map_or(0, |checkpoint| checkpoint.end);
            let source = if append_last && !rebuilding && ordinal == old_len - 1 {
                append_source.take().expect("validated append source")
            } else {
                Arc::new(root.source(shard)?)
            };
            let mut saved = LiveShard {
                shard: shard.clone(),
                source,
                checkpoint,
                first,
            };
            index_shard(&mut saved, ordinal, pool, options, &mut index, start).map_err(|err| {
                io::Error::new(err.kind(), format!("{}: {err}", shard.path.display()))
            })?;
            if ordinal < state.len() {
                state[ordinal] = saved;
            } else {
                state.push(saved);
            }
        }
        state.truncate(shards.len());
        let dir = render(options, &index, assets)?;
        self.shards = state;
        self.index = index;
        self.asset_keys = asset_keys;
        self.built = true;
        Ok(Some(dir))
    }
}

fn render(options: &Options, index: &Index, assets: Vec<sidecars::Asset>) -> io::Result<Dir> {
    let Index {
        mut dir,
        mut scalars,
        histograms,
        fallbacks,
        embedded,
        graphs,
        meta_graphs,
        meshes,
        hparams,
        layout,
        metadata: _,
    } = index.clone();
    let markers = markers(&mut scalars);
    let breakdown = options.epoch_breakdown && !markers.is_empty();
    let metrics = scalars.iter().filter_map(|(tag, series)| {
        series
            .rows
            .iter()
            .max_by_key(|row| row.step)
            .map(|row| (tag.as_str(), series.dtypes.common().cast(row.value)))
    });
    if let Some(json) = hparams.render(metrics) {
        dir.dir("hparams".into())
            .file("hparams.json".into(), Content::Bytes(Arc::new(json)));
    }
    if let Some(json) = layout {
        dir.dir("custom_scalars".into())
            .file("layout.json".into(), Content::Bytes(Arc::new(json)));
    }
    if !scalars.is_empty() {
        write_scalars(
            dir.dir("scalars".into()),
            &scalars,
            &markers,
            &options.scalars,
            breakdown,
        )?;
    }
    let digits = options.step_digits;
    write_histograms(&mut dir, histograms, &markers, &options.histograms, digits)?;
    write_graphs(&mut dir, graphs, meta_graphs)?;
    for ((tag, step), group) in meshes {
        match group.render() {
            Ok(files) if !files.is_empty() => {
                let dir = dir.dir("meshes".into()).step_tag(&tag);
                let stem = format!("{step:0digits$}");
                for (ext, bytes) in files {
                    dir.step_bytes(&stem, ext, bytes, step);
                }
            }
            Ok(_) => {}
            Err(err) => eprintln!("tboardfs-rust: mesh {tag:?} at step {step}: {err}"),
        }
    }
    for ((tab, plugin, tag, step), json) in fallbacks {
        let tab = dir.dir(tab.into());
        let parent = match plugin {
            Some(plugin) => tab.dir(plugin),
            None => tab,
        };
        parent
            .step_tag(&tag)
            .step_bytes(&format!("{step:0digits$}"), "json", json, step);
    }
    for (tag, files) in embedded {
        let dir = dir.dir("tensors".into()).step_tag(&tag);
        for (mut name, (step, span)) in files {
            if matches!(dir.0.get(&name), Some(Entry::File(_))) {
                let dot = name.rfind('.').expect("embedded file has an extension");
                name.insert_str(dot, ".embedded");
            }
            dir.step_file(name, Content::Span(span), true, step);
        }
    }
    for asset in assets {
        let mut parent = if asset.tab == "open3d" {
            dir.dir("plugins".into())
                .dir("Open3D".into())
                .dir("~assets".into())
        } else {
            dir.dir(asset.tab.into())
        };
        for part_name in &asset.parts[..asset.parts.len().saturating_sub(1)] {
            parent = parent.dir(part(part_name.as_os_str()));
        }
        let name = asset
            .parts
            .last()
            .map_or_else(|| "asset".into(), |name| part(name.as_os_str()));
        let len = asset.source.len;
        parent.file(
            name,
            Content::Span(Span {
                source: Arc::new(asset.source),
                offset: 0,
                len,
            }),
        );
    }
    dir.file(
        "llms.txt".into(),
        Content::Static(include_bytes!("../../tboardfs/llms.txt")),
    );
    let reports = reports::collect(&dir, &scalars, &markers, breakdown)?;
    dir.file(
        "catalog.json".into(),
        Content::Bytes(Arc::new(reports.catalog)),
    );
    if let Some(epochs) = reports.epochs {
        dir.file("epochs.tsv".into(), Content::Bytes(Arc::new(epochs.tsv)));
        dir.file("epochs.json".into(), Content::Bytes(Arc::new(epochs.json)));
    }
    if breakdown {
        epoch::add(&mut dir, &markers);
    }
    Ok(dir)
}

fn write_graphs(dir: &mut Dir, graphs: Vec<Span>, meta: Vec<Span>) -> io::Result<()> {
    if graphs.is_empty() && meta.is_empty() {
        return Ok(());
    }
    let dir = dir.dir("graphs".into());
    if let Some(span) = meta
        .last()
        .filter(|span| graphs.is_empty() && span.len <= graph_proto::MAX_BYTES as u64)
    {
        let mut data = vec![0; span.len as usize];
        span.source.read(&mut data, span.offset)?;
        if let Some(graph) = graph_proto::graph_from_meta(&data) {
            dir.file(
                "graph.pb".into(),
                Content::Derived(span.source.clone(), Arc::new(graph)),
            );
        }
    }
    for (stem, mut files) in [("graph", graphs), ("meta_graph", meta)] {
        if let Some(latest) = files.pop() {
            if !files.is_empty() {
                for (i, span) in files.into_iter().chain([latest.clone()]).enumerate() {
                    dir.file(format!("{stem}_{i}.pb"), Content::Span(span));
                }
            }
            dir.file(format!("{stem}.pb"), Content::Span(latest));
        }
    }
    Ok(())
}

fn index_shard(
    live: &mut LiveShard,
    shard_id: usize,
    pool: &ThreadPool,
    options: &Options,
    index: &mut Index,
    start: u64,
) -> io::Result<()> {
    let LiveShard {
        shard,
        source,
        checkpoint,
        first,
    } = live;
    let mut malformed = 0;
    let name = part(shard.path.file_name().expect("event file name"));
    let digits = options.step_digits;
    let profiles = OnceCell::new();
    let scan = record::scan_from(&source.file, start, source.len, |batch| {
        batch.decode(
            pool,
            |frame| {
                let event = event::decode(frame.data).ok();
                Ok((frame, event))
            },
            |(frame, event)| {
                *checkpoint = Some(frame.checkpoint());
                if options.raw {
                    index.dir.dir("raw".into()).dir(name.clone()).file(
                        format!("{:020}.tfrecord", frame.offset),
                        Content::Span(Span {
                            source: source.clone(),
                            offset: frame.offset,
                            len: frame.data.len() as u64 + 16,
                        }),
                    );
                }
                let Some(event) = event else {
                    malformed += 1;
                    return Ok(());
                };
                let event = index.metadata.resolve(frame.data, event).map_err(|_| {
                    malformed += 1;
                    io::Error::new(io::ErrorKind::InvalidData, "metadata replay failed")
                })?;
                let step = event.step;
                let time = event.wall_time;
                let step_stem = OnceCell::new();
                let stem = || step_stem.get_or_init(|| format!("{step:0digits$}")).as_str();
                if first.is_none() && event.has_values {
                    *first = Some(time);
                }
                let multiple = event.items.len() > 1;
                let mut media_names = std::collections::BTreeSet::new();
                let mut graph_names = std::collections::BTreeSet::new();
                for item in event.items {
                    match item {
                        Item::Graph { meta, data } => {
                            let files = if meta {
                                &mut index.meta_graphs
                            } else {
                                &mut index.graphs
                            };
                            files.push(Span::payload(source, &frame, data));
                        }
                        Item::GraphSummary {
                            kind,
                            tag,
                            data,
                            value_ordinal,
                        } if supported_tag(tag) => {
                            let (native, graph_ext, graph, profile) = match kind {
                                GraphKind::Keras => ("json", "conceptual.pb", keras_graph::conceptual(data), None),
                                GraphKind::Run { graph, profile } => {
                                    let renderer = profiles.get_or_init(run_metadata::Renderer::new);
                                    let (graph, profile) = renderer.render(data, graph, profile);
                                    ("run_metadata.pb", "pb", graph, profile)
                                }
                            };
                            let dir = index.dir.dir("graphs".into()).step_tag(tag);
                            let native_name = if graph_names.insert((tag, step, native)) {
                                format!("{}.{native}", stem())
                            } else {
                                format!("{}_v{value_ordinal}.{native}", stem())
                            };
                            let span = Span::payload(source, &frame, data);
                            dir.step_file(native_name, Content::Span(span), true, step);
                            for (ext, bytes) in [(graph_ext, graph), ("run_metadata.pbtxt", profile)] {
                                if let Some(bytes) = bytes {
                                    dir.step_file(format!("{}.{ext}", stem()), Content::Derived(source.clone(), Arc::new(bytes)), true, step);
                                }
                            }
                        }
                        Item::Scalar { tag, value, dtype } if supported_tag(tag) => {
                            let row = Row {
                                step,
                                time,
                                relative: time - first.unwrap_or(f64::NAN),
                                value,
                            };
                            if let Some(rows) = index.scalars.get_mut(tag) {
                                rows.push(row, dtype, shard_id);
                            } else {
                                index.scalars.insert(tag.to_owned(), Series::new(row, dtype, shard_id));
                            }
                        }
                        Item::Media {
                            kind,
                            tag,
                            data,
                            sample,
                            value_ordinal,
                        } if supported_tag(tag) => {
                            let (tab, ext) = if let Media::Embedded { packed_float } = kind {
                                let Some(ext) = embedded_ext(data, packed_float) else {
                                    continue;
                                };
                                ("tensors", ext)
                            } else {
                                let ext = media_ext(data);
                                let tab = match kind {
                                    Media::Image if ext != "gif" => "images",
                                    Media::Audio => "audio",
                                    _ => "videos",
                                };
                                (tab, ext)
                            };
                            let mut name = format!("{step:0digits$}");
                            let suffix = sample.map(|(sample, count)| {
                                (
                                    sample,
                                    (count - 1).checked_ilog10().unwrap_or(0) as usize + 1,
                                )
                            });
                            if let Some((sample, width)) = suffix {
                                write!(name, "_{sample:0width$}").expect("formatting a string");
                            }
                            if multiple && !media_names.insert((tab, tag, suffix, ext)) {
                                write!(name, "_v{value_ordinal}").expect("formatting a string");
                            }
                            write!(name, ".{ext}").expect("formatting a string");
                            let span = Span::payload(source, &frame, data);
                            if matches!(kind, Media::Embedded { .. }) {
                                let files = if let Some(files) = index.embedded.get_mut(tag) {
                                    files
                                } else {
                                    index.embedded.entry(tag.to_owned()).or_default()
                                };
                                files.insert(name, (step, span));
                            } else {
                                index.dir.dir(tab.into()).step_tag(tag).step_file(
                                    name,
                                    Content::Span(span),
                                    true,
                                    step,
                                );
                            }
                        }
                        Item::Histogram { tag, buckets }
                            if !buckets.is_empty() && supported_tag(tag) =>
                        {
                            let observation = Observation {
                                buckets,
                                time,
                                relative: time - first.unwrap_or(f64::NAN),
                            };
                            let steps = if let Some(steps) = index.histograms.get_mut(tag) {
                                steps
                            } else {
                                index.histograms.entry(tag.to_owned()).or_default()
                            };
                            steps.entry(step).or_default().push(observation);
                        }
                        Item::PrCurve { tag, array } if supported_tag(tag) => {
                            let dir = index.dir.dir("pr_curves".into()).step_tag(tag);
                            for (format, bytes) in pr_curve::render(&array)? {
                                dir.step_bytes(stem(), format.ext(), bytes, step);
                            }
                            if options.pr_curve_npy {
                                dir.step_bytes(stem(), "npy", array.npy()?, step);
                            }
                        }
                        Item::Tensor { tag, array } if supported_tag(tag) => {
                            let json = tensor::json(&array)?;
                            let header = array.npy_header()?;
                            let body = match array.into_bytes() {
                                Cow::Borrowed(data) if !data.is_empty() => {
                                    NpyBody::Span(Span::payload(source, &frame, data))
                                }
                                data => NpyBody::Bytes(Arc::new(data.into_owned())),
                            };
                            let dir = index.dir.dir("tensors".into()).step_tag(tag);
                            if let Some(json) = json {
                                dir.step_bytes(stem(), "json", json, step);
                            } else {
                                eprintln!("tboardfs-rust: tensor {tag:?} at step {step} exceeds the nested JSON array limit");
                            }
                            dir.step_file(
                                format!("{}.npy", stem()),
                                Content::Npy(Box::new(Npy { header: Arc::new(header), body })),
                                true,
                                step,
                            );
                        }
                        Item::Strings { tag, kind, array } if supported_tag(tag) => {
                            let tab = match kind {
                                TextKind::Text => "text",
                                TextKind::Tensor => "tensors",
                                TextKind::PrCurve => "pr_curves",
                            };
                            let dir = index.dir.dir(tab.into()).step_tag(tag);
                            match kind {
                                TextKind::PrCurve => {
                                    for (format, bytes) in pr_curve::render_strings(&array)? {
                                        dir.step_bytes(stem(), format.ext(), bytes, step);
                                    }
                                    if options.pr_curve_npy {
                                        dir.step_bytes(stem(), "npy", array.npy()?, step);
                                    }
                                }
                                TextKind::Text | TextKind::Tensor => {
                                    if matches!(kind, TextKind::Tensor) || array.len() > 1 {
                                        let json = tensor::json_array(
                                            &array.dtype(),
                                            array.shape(),
                                            array.len(),
                                            |i| Cell::Text(array.cell(i)),
                                        )?;
                                        if let Some(json) = json {
                                            dir.step_bytes(stem(), "json", json, step);
                                        }
                                    }
                                    if matches!(kind, TextKind::Text) {
                                        dir.step_bytes(stem(), "txt", array.markdown(), step);
                                    } else {
                                        dir.step_bytes(stem(), "npy", array.npy()?, step);
                                    }
                                }
                            }
                        }
                        Item::Mesh { tag, part, array } if supported_tag(&tag) => {
                            Arc::make_mut(index.meshes.entry((tag, step)).or_default())
                                .push(part, array.into_owned());
                        }
                        Item::Hparams(content) => index.hparams.add(content.as_ref()),
                        Item::Layout(layout) => { index.layout.get_or_insert(layout); }
                        Item::Fallback { tag, plugin, json } if supported_tag(tag) => {
                            let tab = event::plugin_tab(&plugin);
                            let plugin = (tab == "plugins")
                                .then(|| part(OsStr::new(plugin.as_ref())));
                            index.fallbacks.insert((tab, plugin, tag.to_owned(), step), json);
                        }
                        _ => {}
                    }
                }
                Ok(())
            },
        )
    });
    if let Err(err) = scan {
        if !record::is_tail(&err) {
            return Err(err);
        }
        if err.kind() != io::ErrorKind::UnexpectedEof {
            eprintln!(
                "{}: retaining complete frames before {err}",
                shard.path.display()
            );
        }
    }
    source.check()?;
    if malformed > 0 {
        eprintln!(
            "{}: {malformed} record(s) could not be decoded as Event protobufs",
            shard.path.display()
        );
    }
    Ok(())
}

fn markers(series: &mut Scalars) -> Markers {
    let mut markers = Markers::default();
    for (tag, series) in series {
        series.finish_shard();
        if !series.rows.is_sorted_by_key(|row| row.step) {
            series.rows.sort_by_key(|row| row.step);
        }
        let scope = if tag == "epoch" {
            Some(None)
        } else {
            tag.split_once('/')
                .and_then(|(scope, name)| (name == "epoch").then_some(Some(scope)))
        };
        if let Some(scope) = scope {
            let rows = series
                .rows
                .iter()
                .map(|row| (row.step, epoch_id(row.value)))
                .collect();
            if let Some(scope) = scope {
                markers.scoped.insert(scope.into(), rows);
            } else {
                markers.global = Some(rows);
            }
        }
    }
    markers
}

fn epochs<'a>(markers: &'a Markers, tag: &str) -> impl Fn(i64) -> Option<i64> + use<'a> {
    let head = tag.split_once('/').map_or(tag, |(head, _)| head);
    let scoped = markers.scoped.get(head);
    let global = markers.global.as_ref();
    move |step| {
        [scoped, global]
            .into_iter()
            .flatten()
            .find_map(|rows| rows.range(..=step).next_back().map(|(_, epoch)| *epoch))
            .flatten()
    }
}

fn write_histograms(
    dir: &mut Dir,
    histograms: Histograms,
    markers: &Markers,
    formats: &[Format],
    digits: usize,
) -> io::Result<()> {
    for (tag, steps) in histograms {
        let epoch = epochs(markers, &tag);
        for (step, observations) in steps {
            let stem = format!("{step:0digits$}");
            for (kind, columns) in ["histograms", "distributions"]
                .into_iter()
                .zip(histogram::tables(step, epoch(step), &observations))
            {
                let dir = dir.dir(kind.into()).step_tag(&tag);
                for &format in formats {
                    dir.step_file(
                        format!("{stem}.{}", format.ext()),
                        Content::Bytes(Arc::new(table::render(&columns, format)?)),
                        false,
                        step,
                    );
                }
            }
        }
    }
    Ok(())
}

fn write_scalars(
    dir: &mut Dir,
    series: &Scalars,
    markers: &Markers,
    formats: &[Format],
    breakdown: bool,
) -> io::Result<()> {
    for (tag, rows) in series {
        let sorted_rows = &rows.rows;
        let epoch = epochs(markers, tag);
        let (parent, leaf) = tag
            .rsplit_once('/')
            .map_or((None, tag.as_str()), |(parent, leaf)| (Some(parent), leaf));
        let parent = match parent {
            Some(parent) => dir.tag(parent),
            None => &mut *dir,
        };
        let name = part(leaf.as_ref());
        let dtype = rows.dtypes.common();
        let ranges = if breakdown {
            epoch::ranges(sorted_rows, &epoch)
        } else {
            BTreeMap::new()
        };
        for &format in formats {
            let content = Content::Bytes(Arc::new(scalar::render(
                sorted_rows,
                dtype,
                &epoch,
                format,
            )?));
            let projection = match ranges.first_key_value() {
                None => Projection::None,
                Some((&id, spans)) if spans.len() == 1 && spans[0] == (0..sorted_rows.len()) => {
                    Projection::Whole(id)
                }
                Some(_) => Projection::Slices(
                    ranges
                        .iter()
                        .map(|(&id, spans)| {
                            scalar::render_slice(sorted_rows, spans, dtype, id, format)
                                .map(|bytes| (id, bytes))
                        })
                        .collect::<io::Result<_>>()?,
                ),
            };
            parent.store_leaf(
                format!("{name}.{}", format.ext()),
                content,
                false,
                projection,
            );
            if let Some(Entry::File(leaf)) = parent.0.get_mut(&format!("{name}.{}", format.ext())) {
                leaf.scalar_tag = Some(Arc::from(tag.as_str()));
            }
        }
    }
    Ok(())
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

pub(crate) fn run_name(path: &Path) -> impl Iterator<Item = String> + '_ {
    path.iter().map(|name| match name.to_str() {
        Some(
            "images" | "videos" | "scalars" | "histograms" | "distributions" | "pr_curves" | "raw",
        ) => {
            format!("~{}", name.to_string_lossy())
        }
        _ => part(name),
    })
}
