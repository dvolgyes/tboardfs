use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write;
use std::io;
use std::path::Path;
use std::sync::Arc;

use rayon::ThreadPool;

use crate::disk_index::{Build, DiskIndex, Reader};
use crate::event::{self, Cell, GraphKind, Item, Media, Number, TextKind};
use crate::float_text::Precision;
use crate::graph_proto;
use crate::histogram::{self, Observation};
use crate::hparams::Hparams;
use crate::mesh;
use crate::name;
use crate::open3d;
use crate::pr_curve;
use crate::record;
use crate::scalar::{self, Dtype, Dtypes, Row};
use crate::source::{Root, Shard, Source};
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
    Npy(Arc<Npy>),
}

impl Content {
    pub fn len(&self) -> u64 {
        match self {
            Self::Bytes(data) => data.len() as u64,
            Self::Derived(_, data) => data.len() as u64,
            Self::Static(data) => data.len() as u64,
            Self::Span(span) => span.len,
            Self::Npy(file) => file.header.len() as u64 + file.body.len(),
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
pub(crate) struct Dir(
    pub BTreeMap<String, Entry>,
    Option<Box<str>>,
    Option<Arc<name::Map>>,
);

#[derive(Clone)]
pub(crate) struct Leaf {
    pub content: Content,
    pub(crate) modified_ns: u64,
    projection: Projection,
    scalar_tag: Option<Arc<str>>,
}

#[derive(Clone)]
pub(crate) enum Entry {
    Dir(Dir),
    File(Leaf),
}

impl Dir {
    pub(crate) fn take_names(&mut self) -> name::Map {
        self.2
            .take()
            .map_or_else(name::Map::new, Arc::unwrap_or_clone)
    }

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

    fn tag(&mut self, tag: &str, names: &mut name::Map) -> &mut Self {
        tag.split('/').fold(self, |dir, part| {
            dir.dir(name::component(part.as_ref(), names))
        })
    }

    fn step_tag(&mut self, tag: &str, names: &mut name::Map) -> &mut Self {
        let dir = self.tag(tag, names);
        if dir.1.is_none() {
            dir.1 = Some(tag.into());
        }
        dir
    }

    fn file(&mut self, name: String, content: Content) {
        self.store_file(name, content, false);
    }

    fn store_file(&mut self, name: String, content: Content, replace: bool) {
        self.store_leaf(name, content, replace, Projection::None, 0);
    }

    fn timed_file(&mut self, name: String, content: Content, modified_ns: u64) {
        self.store_leaf(name, content, false, Projection::None, modified_ns);
    }

    fn store_leaf(
        &mut self,
        name: String,
        content: Content,
        replace: bool,
        projection: Projection,
        modified_ns: u64,
    ) -> &mut Leaf {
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
        let file = Entry::File(Leaf {
            content,
            modified_ns,
            projection,
            scalar_tag: None,
        });
        use std::collections::btree_map::Entry as Slot;
        let entry = match self.0.entry(name) {
            Slot::Occupied(mut slot) => {
                slot.insert(file);
                slot.into_mut()
            }
            Slot::Vacant(slot) => slot.insert(file),
        };
        let Entry::File(leaf) = entry else {
            unreachable!()
        };
        leaf
    }

    fn step_file(&mut self, name: String, content: Content, replace: bool, step: i64, time: f64) {
        self.store_leaf(
            name,
            content,
            replace,
            Projection::Step(step),
            wall_ns(time),
        );
    }

    fn step_bytes(&mut self, stem: &str, ext: &str, bytes: Vec<u8>, step: i64, time: f64) {
        self.step_file(
            format!("{stem}.{ext}"),
            Content::Bytes(Arc::new(bytes)),
            true,
            step,
            time,
        );
    }

    fn retain_steps_before(&mut self, limit: i64) {
        self.0.retain(|_, entry| match entry {
            Entry::Dir(dir) => {
                dir.retain_steps_before(limit);
                !dir.0.is_empty()
            }
            Entry::File(leaf) => match leaf.projection {
                Projection::Step(step) => step < limit,
                _ => true,
            },
        });
    }
}

fn wall_ns(time: f64) -> u64 {
    if !(0.0..(1_u64 << 33) as f64).contains(&time) {
        return 0;
    }
    let secs = time as u64;
    secs * 1_000_000_000 + ((time - secs as f64) * 1_000_000_000.0) as u64
}

fn newer(old: f64, time: f64) -> f64 {
    if time > old { time } else { old }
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
    groups: Vec<(usize, Dtype, f64)>,
    shard: usize,
    shard_dtype: Dtype,
    shard_time: f64,
    mixed: bool,
}

impl Series {
    fn new(row: Row, dtype: Dtype, shard: usize) -> Self {
        let shard_time = row.time;
        Self {
            rows: vec![row],
            groups: Vec::new(),
            shard,
            shard_dtype: dtype,
            shard_time,
            mixed: false,
        }
    }

    fn push(&mut self, row: Row, dtype: Dtype, shard: usize) {
        if self.shard != shard {
            if self.rows.len() > self.previous_rows() {
                self.groups
                    .push((self.rows.len(), self.shard_type(), self.shard_time));
            }
            self.shard = shard;
            self.shard_dtype = dtype;
            self.shard_time = row.time;
            self.mixed = false;
        } else {
            self.shard_time = row.time;
        }
        self.mixed |= self.shard_dtype != dtype;
        self.rows.push(row);
    }

    fn previous_rows(&self) -> usize {
        self.groups.last().map_or(0, |&(end, _, _)| end)
    }

    fn shard_type(&self) -> Dtype {
        if self.mixed {
            Dtype::F64
        } else {
            self.shard_dtype
        }
    }

    fn dtype(&self) -> Dtype {
        let mut dtypes = Dtypes::default();
        for &(_, dtype, _) in &self.groups {
            dtypes.add(dtype);
        }
        if self.rows.len() > self.previous_rows() {
            dtypes.add(self.shard_type());
        }
        dtypes.common()
    }

    fn modified_time(&self) -> f64 {
        self.groups
            .iter()
            .map(|&(_, _, time)| time)
            .chain((self.rows.len() > self.previous_rows()).then_some(self.shard_time))
            .reduce(newer)
            .unwrap_or(0.0)
    }

    fn retain_before(&mut self, limit: i64) {
        let mut groups = self.groups.iter_mut().peekable();
        let (mut seen, mut kept) = (0, 0);
        self.rows.retain(|row| {
            let keep = row.step < limit;
            kept += usize::from(keep);
            seen += 1;
            if groups.peek().is_some_and(|group| group.0 == seen) {
                groups.next().expect("matching scalar group").0 = kept;
            }
            keep
        });
        let mut prev = 0;
        self.groups.retain(|&(end, _, _)| {
            let keep = end != prev;
            prev = end;
            keep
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

type Fallbacks = BTreeMap<(&'static str, Option<String>, String, i64), (Vec<u8>, f64)>;
type Embedded = BTreeMap<String, BTreeMap<String, (i64, Span, f64)>>;
type Graphs = Vec<(Span, f64)>;
type Layouts = Vec<(i64, Option<Arc<Vec<u8>>>, f64)>;

#[derive(Clone, Default)]
struct Index {
    dir: Dir,
    scalars: Scalars,
    histograms: Histograms,
    hist_mtimes: BTreeMap<String, BTreeMap<usize, (i64, f64)>>,
    fallbacks: Fallbacks,
    embedded: Embedded,
    graphs: Graphs,
    meta_graphs: Graphs,
    meshes: BTreeMap<(String, i64), (Arc<mesh::Group>, f64)>,
    hparams: Hparams,
    layouts: Layouts,
    metadata: event::RunMetadata,
    version: f64,
    names: name::Map,
    damage: BTreeMap<usize, Damage>,
}

/// Where scanning of one event file stopped at corrupt data.
#[derive(Clone)]
struct Damage {
    file: String,
    valid: u64,
    reason: String,
}

impl Index {
    fn purge(&mut self, step: i64, shard: usize) {
        self.dir.0.retain(|name, entry| {
            if matches!(name.as_str(), "raw" | "graphs") {
                return true;
            }
            let Entry::Dir(dir) = entry else {
                return true;
            };
            dir.retain_steps_before(step);
            !dir.0.is_empty()
        });
        self.scalars.retain(|_, series| {
            series.retain_before(step);
            !series.rows.is_empty() || series.shard == shard
        });
        self.histograms.retain(|_, series| {
            series.split_off(&step);
            !series.is_empty()
        });
        self.hist_mtimes.retain(|tag, shards| {
            shards.retain(|&id, (min_step, _)| id == shard || *min_step < step);
            !shards.is_empty() && self.histograms.contains_key(tag)
        });
        self.fallbacks.retain(|(_, _, _, time), _| *time < step);
        self.embedded.retain(|_, files| {
            files.retain(|_, (time, _, _)| *time < step);
            !files.is_empty()
        });
        self.meshes.retain(|(_, time), _| *time < step);
        self.hparams.purge(step);
        self.layouts.retain(|(time, _, _)| *time < step);
    }

    fn layout(&mut self, step: i64, layout: Vec<u8>, time: f64) {
        if let Some((_, _, latest)) = self.layouts.iter_mut().find(|(seen, _, _)| *seen == step) {
            *latest = newer(*latest, time);
            return;
        }
        let selected = self
            .layouts
            .iter()
            .filter_map(|(step, data, _)| data.as_ref().map(|_| *step))
            .min();
        let data = if selected.is_none_or(|selected| step < selected) {
            for (_, data, _) in &mut self.layouts {
                *data = None;
            }
            Some(Arc::new(layout))
        } else {
            None
        };
        self.layouts.push((step, data, time));
    }
}

fn rebind_source(index: &mut Index, old: &Arc<Source>, new: &Arc<Source>) {
    fn bind(content: &mut Content, old: &Arc<Source>, new: &Arc<Source>) {
        match content {
            Content::Span(span) if Arc::ptr_eq(&span.source, old) => span.source = new.clone(),
            Content::Derived(source, _) if Arc::ptr_eq(source, old) => *source = new.clone(),
            Content::Npy(file) => {
                if matches!(&file.body, NpyBody::Span(span) if Arc::ptr_eq(&span.source, old)) {
                    let NpyBody::Span(span) = &mut Arc::make_mut(file).body else {
                        unreachable!("matched NPY span")
                    };
                    span.source = new.clone();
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
        for (_, span, _) in files.values_mut() {
            if Arc::ptr_eq(&span.source, old) {
                span.source = new.clone();
            }
        }
    }
    for (span, _) in index.graphs.iter_mut().chain(&mut index.meta_graphs) {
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

/// What a refresh reads and indexes with, the same for each run of a mount.
#[derive(Clone, Copy)]
pub(crate) struct Context<'a> {
    pub root: &'a Root,
    pub pool: &'a ThreadPool,
    pub options: &'a Options,
    /// Saved shard indexes to load instead of parsing again, if enabled.
    pub cache: Option<&'a DiskIndex>,
}

#[derive(Default)]
pub(crate) struct LiveIndex {
    shards: Vec<LiveShard>,
    index: Index,
    assets: sidecars::Assets,
    built: bool,
}
impl LiveIndex {
    pub(crate) fn has_sidecars(&self) -> bool {
        !self.assets.is_empty()
    }

    pub(crate) fn refresh(
        &mut self,
        context: Context<'_>,
        path: &Path,
        shards: &[Shard],
        discover: bool,
    ) -> io::Result<Option<Dir>> {
        let Context {
            root,
            pool,
            options,
            cache,
        } = context;
        if shards.windows(2).any(|pair| pair[0].path >= pair[1].path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "event shards are not sorted",
            ));
        }
        let next_assets = if discover || !self.built {
            Some(sidecars::collect(root, path)?)
        } else {
            sidecars::restat(root, path, &self.assets)?
        };
        if self.built
            && self.shards.iter().map(|saved| &saved.shard).eq(shards)
            && next_assets
                .as_ref()
                .is_none_or(|assets| assets == &self.assets)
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
            let cached = cache.filter(|_| start == 0).and_then(|cache| {
                cache.load(&saved.source).unwrap_or_else(|err| {
                    log::warn!("reading disk index for {}: {err}", shard.path.display());
                    None
                })
            });
            index_shard(
                &mut saved, ordinal, pool, options, &mut index, start, cached,
            )
            .map_err(|err| {
                io::Error::new(err.kind(), format!("{}: {err}", shard.path.display()))
            })?;
            if ordinal < state.len() {
                state[ordinal] = saved;
            } else {
                state.push(saved);
            }
        }
        state.truncate(shards.len());
        let assets = next_assets.as_ref().unwrap_or(&self.assets);
        let dir = render(options, &index, assets)?;
        self.shards = state;
        self.index = index;
        if let Some(assets) = next_assets {
            self.assets = assets;
        }
        self.built = true;
        Ok(Some(dir))
    }
}

fn render(options: &Options, index: &Index, assets: &sidecars::Assets) -> io::Result<Dir> {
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
        layouts,
        mut names,
        ..
    } = index.clone();
    scalars.retain(|_, series| !series.rows.is_empty());
    let markers = markers(&mut scalars);
    let breakdown = options.epoch_breakdown && !markers.is_empty();
    let metrics = scalars.iter().filter_map(|(tag, series)| {
        series
            .rows
            .iter()
            .max_by_key(|row| row.step)
            .map(|row| (tag.as_str(), series.dtype().text(row)))
    });
    if let Some(json) = hparams.render(metrics) {
        dir.dir("hparams".into()).timed_file(
            "hparams.json".into(),
            Content::Bytes(Arc::new(json)),
            wall_ns(hparams.modified_time()),
        );
    }
    if let Some((_, Some(json), _)) = layouts.iter().min_by_key(|(step, _, _)| *step) {
        let time = layouts
            .iter()
            .map(|(_, _, time)| *time)
            .reduce(newer)
            .unwrap_or(0.0);
        dir.dir("custom_scalars".into()).timed_file(
            "layout.json".into(),
            Content::Bytes(json.clone()),
            wall_ns(time),
        );
    }
    if !scalars.is_empty() {
        write_scalars(
            dir.dir("scalars".into()),
            &scalars,
            &markers,
            &options.scalars,
            breakdown,
            &mut names,
        )?;
    }
    let digits = options.step_digits;
    write_histograms(
        &mut dir,
        histograms,
        &index.hist_mtimes,
        &markers,
        &options.histograms,
        digits,
        &mut names,
    )?;
    write_graphs(&mut dir, graphs, meta_graphs)?;
    for ((tag, step), (group, time)) in meshes {
        match group.render() {
            Ok(files) if !files.is_empty() => {
                let dir = dir.dir("meshes".into()).step_tag(&tag, &mut names);
                let stem = format!("{step:0digits$}");
                for (ext, bytes) in files {
                    dir.step_bytes(&stem, ext, bytes, step, time);
                }
            }
            Ok(_) => {}
            Err(err) => log::warn!("mesh {tag:?} at step {step}: {err}"),
        }
    }
    let geometry: BTreeMap<_, _> = assets
        .values()
        .filter(|asset| asset.tab == "open3d")
        .filter_map(|asset| Some((asset.parts.last()?.as_os_str(), asset.source.len)))
        .collect();
    for ((tab, plugin, tag, step), (json, time)) in fallbacks {
        let open3d = plugin.as_deref() == Some("Open3D");
        let tab = dir.dir(tab.into());
        let parent = match plugin {
            Some(plugin) => tab.dir(name::component(plugin.as_ref(), &mut names)),
            None => tab,
        }
        .step_tag(&tag, &mut names);
        let stem = format!("{step:0digits$}");
        let manifest = open3d
            .then(|| {
                open3d::manifest(&json, step, |name, end| {
                    let name = OsStr::new(name);
                    geometry.get(name).filter(|&&len| end <= len)?;
                    Some(format!(
                        "plugins/Open3D/~assets/{}",
                        name::component(name, &mut names)
                    ))
                })
            })
            .flatten();
        if let Some(manifest) = manifest {
            parent.step_bytes(&stem, "manifest.json", manifest, step, time);
        }
        parent.step_bytes(&stem, "json", json, step, time);
    }
    for (tag, files) in embedded {
        let dir = dir.dir("tensors".into()).step_tag(&tag, &mut names);
        for (mut name, (step, span, time)) in files {
            if matches!(dir.0.get(&name), Some(Entry::File(_))) {
                let dot = name.rfind('.').expect("embedded file has an extension");
                name.insert_str(dot, ".embedded");
            }
            dir.step_file(name, Content::Span(span), true, step, time);
        }
    }
    for asset in assets.values() {
        let mut parent = if asset.tab == "open3d" {
            dir.dir("plugins".into())
                .dir("Open3D".into())
                .dir("~assets".into())
        } else {
            dir.dir(asset.tab.into())
        };
        for part_name in &asset.parts[..asset.parts.len().saturating_sub(1)] {
            parent = parent.dir(name::component(part_name.as_os_str(), &mut names));
        }
        let name = asset.parts.last().map_or_else(
            || "asset".into(),
            |name| name::component(name.as_os_str(), &mut names),
        );
        let len = asset.source.len;
        let (secs, nanos) = asset.source.mtime();
        let modified_ns =
            if (0..(1_i64 << 33)).contains(&secs) && (0..1_000_000_000).contains(&nanos) {
                secs as u64 * 1_000_000_000 + nanos as u64
            } else {
                0
            };
        parent.timed_file(
            name,
            Content::Span(Span {
                source: asset.source.clone(),
                offset: 0,
                len,
            }),
            modified_ns,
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
    if !index.damage.is_empty() {
        dir.file(
            "WARNING.txt".into(),
            Content::Bytes(Arc::new(warning(&index.damage))),
        );
    }
    if breakdown {
        epoch::add(&mut dir, &markers);
    }
    if !names.is_empty() {
        dir.2 = Some(Arc::new(names));
    }
    Ok(dir)
}

fn write_graphs(dir: &mut Dir, graphs: Graphs, meta: Graphs) -> io::Result<()> {
    if graphs.is_empty() && meta.is_empty() {
        return Ok(());
    }
    let dir = dir.dir("graphs".into());
    if let Some((span, time)) = meta
        .last()
        .filter(|(span, _)| graphs.is_empty() && span.len <= graph_proto::MAX_BYTES as u64)
    {
        let mut data = vec![0; span.len as usize];
        span.source.read(&mut data, span.offset)?;
        if let Some(graph) = graph_proto::graph_from_meta(&data) {
            dir.timed_file(
                "graph.pb".into(),
                Content::Derived(span.source.clone(), Arc::new(graph)),
                wall_ns(*time),
            );
        }
    }
    for (stem, mut files) in [("graph", graphs), ("meta_graph", meta)] {
        if let Some(latest) = files.pop() {
            if !files.is_empty() {
                for (i, (span, time)) in files.into_iter().chain([latest.clone()]).enumerate() {
                    dir.timed_file(format!("{stem}_{i}.pb"), Content::Span(span), wall_ns(time));
                }
            }
            dir.timed_file(
                format!("{stem}.pb"),
                Content::Span(latest.0),
                wall_ns(latest.1),
            );
        }
    }
    Ok(())
}

pub(crate) fn warm_shard(
    source: &Source,
    build: &Build<'_>,
    mut checkpoint: impl FnMut() -> io::Result<()>,
) -> io::Result<()> {
    checkpoint()?;
    let Some(mut writer) = build.write(source)? else {
        return Ok(());
    };
    let mut bytes = Vec::new();
    let result =
        record::scan_with_checkpoint(&source.file, 0, source.len, &mut checkpoint, |batch| {
            batch.replay(|frame| {
                if let Ok(event) = event::decode(frame.data) {
                    event::cache::encode(frame.data, &event, &mut bytes);
                } else {
                    bytes.clear();
                }
                writer.record(frame.offset, frame.data.len(), frame.crc(), &bytes)
            })
        });
    match result {
        Ok(()) => {
            checkpoint()?;
            writer.finish(source)
        }
        Err(err) if record::is_tail(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

fn index_shard(
    live: &mut LiveShard,
    shard_id: usize,
    pool: &ThreadPool,
    options: &Options,
    index: &mut Index,
    start: u64,
    mut cached: Option<Reader>,
) -> io::Result<()> {
    let LiveShard {
        shard,
        source,
        checkpoint,
        first,
    } = live;
    index.damage.remove(&shard_id);
    let mut corrupt = None;
    let name = options.raw.then(|| {
        name::component(
            shard.path.file_name().expect("event file name"),
            &mut index.names,
        )
    });
    let digits = options.step_digits;
    let profiles = OnceCell::new();
    let scan = record::scan_from(&source.file, start, source.len, |batch| {
        let mut consume = |(frame, event): (
            record::Frame<'_>,
            Result<event::Event<'_>, event::Failure>,
        )| {
            let event = match event {
                Ok(event) => index.metadata.resolve(frame.data, event),
                Err(event::Failure::Skipped(err)) => Err(err),
                Err(event::Failure::Invalid(err)) => {
                    let reason = "the record is not a valid Event protobuf";
                    log::debug!(
                        "{}: {reason} at byte {}: {err}",
                        shard.path.display(),
                        frame.offset
                    );
                    corrupt = Some((frame.offset, reason));
                    return Err(io::Error::new(io::ErrorKind::InvalidData, reason));
                }
            };
            let event = match event {
                Ok(event) => Some(event),
                Err(err) => {
                    log::warn!(
                        "{}: skipping the record at byte {}: {err}",
                        shard.path.display(),
                        frame.offset
                    );
                    None
                }
            };
            *checkpoint = Some(frame.checkpoint());
            if let Some(name) = &name {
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
                return Ok(());
            };
            let step = event.step;
            match event.control {
                Some(event::Control::Version(version)) => index.version = version,
                Some(event::Control::Start) if index.version >= 2.0 => {
                    index.purge(step, shard_id);
                }
                _ => {}
            }
            let time = event.wall_time;
            let step_stem = OnceCell::new();
            let stem = || {
                step_stem
                    .get_or_init(|| format!("{step:0digits$}"))
                    .as_str()
            };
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
                        files.push((Span::payload(source, &frame, data), time));
                    }
                    Item::GraphSummary {
                        kind,
                        tag,
                        data,
                        value_ordinal,
                    } if supported_tag(tag) => {
                        let (native, graph_ext, graph, profile) = match kind {
                            GraphKind::Keras => {
                                ("json", "conceptual.pb", keras_graph::conceptual(data), None)
                            }
                            GraphKind::Run { graph, profile } => {
                                let renderer = profiles.get_or_init(run_metadata::Renderer::new);
                                let (graph, profile) = renderer.render(data, graph, profile);
                                ("run_metadata.pb", "pb", graph, profile)
                            }
                        };
                        let dir = index
                            .dir
                            .dir("graphs".into())
                            .step_tag(tag, &mut index.names);
                        let native_name = if graph_names.insert((tag, step, native)) {
                            format!("{}.{native}", stem())
                        } else {
                            format!("{}_v{value_ordinal}.{native}", stem())
                        };
                        let span = Span::payload(source, &frame, data);
                        dir.step_file(native_name, Content::Span(span), true, step, time);
                        for (ext, bytes) in [(graph_ext, graph), ("run_metadata.pbtxt", profile)] {
                            if let Some(bytes) = bytes {
                                dir.step_file(
                                    format!("{}.{ext}", stem()),
                                    Content::Derived(source.clone(), Arc::new(bytes)),
                                    true,
                                    step,
                                    time,
                                );
                            }
                        }
                    }
                    Item::Scalar {
                        tag,
                        value,
                        dtype,
                        narrow,
                    } if supported_tag(tag) => {
                        let row = Row {
                            step,
                            time,
                            relative: time - first.unwrap_or(f64::NAN),
                            value,
                            narrow,
                        };
                        if let Some(rows) = index.scalars.get_mut(tag) {
                            rows.push(row, dtype, shard_id);
                        } else {
                            index
                                .scalars
                                .insert(tag.to_owned(), Series::new(row, dtype, shard_id));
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
                            files.insert(name, (step, span, time));
                        } else {
                            index
                                .dir
                                .dir(tab.into())
                                .step_tag(tag, &mut index.names)
                                .step_file(name, Content::Span(span), true, step, time);
                        }
                    }
                    Item::Histogram {
                        tag,
                        buckets,
                        narrow,
                    } if !buckets.is_empty() && supported_tag(tag) => {
                        let observation = Observation {
                            buckets,
                            time,
                            relative: time - first.unwrap_or(f64::NAN),
                            source: Precision::widened(u32::from(narrow)),
                        };
                        let steps = if let Some(steps) = index.histograms.get_mut(tag) {
                            steps
                        } else {
                            index.histograms.entry(tag.to_owned()).or_default()
                        };
                        steps.entry(step).or_default().push(observation);
                        let shards = index.hist_mtimes.entry(tag.to_owned()).or_default();
                        match shards.get_mut(&shard_id) {
                            Some((min_step, latest)) => {
                                *min_step = (*min_step).min(step);
                                *latest = time;
                            }
                            None => {
                                shards.insert(shard_id, (step, time));
                            }
                        }
                    }
                    Item::PrCurve { tag, array } if supported_tag(tag) => {
                        let dir = index
                            .dir
                            .dir("pr_curves".into())
                            .step_tag(tag, &mut index.names);
                        for (format, bytes) in pr_curve::render(&array)? {
                            dir.step_bytes(stem(), format.ext(), bytes, step, time);
                        }
                        if options.pr_curve_npy {
                            dir.step_bytes(stem(), "npy", array.npy()?, step, time);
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
                        let dir = index
                            .dir
                            .dir("tensors".into())
                            .step_tag(tag, &mut index.names);
                        if let Some(json) = json {
                            dir.step_bytes(stem(), "json", json, step, time);
                        } else {
                            log::warn!(
                                "tensor {tag:?} at step {step} exceeds the nested JSON array limit"
                            );
                        }
                        dir.step_file(
                            format!("{}.npy", stem()),
                            Content::Npy(Arc::new(Npy {
                                header: Arc::new(header),
                                body,
                            })),
                            true,
                            step,
                            time,
                        );
                    }
                    Item::Strings { tag, kind, array } if supported_tag(tag) => {
                        let tab = match kind {
                            TextKind::Text => "text",
                            TextKind::Tensor => "tensors",
                            TextKind::PrCurve => "pr_curves",
                        };
                        let dir = index.dir.dir(tab.into()).step_tag(tag, &mut index.names);
                        match kind {
                            TextKind::PrCurve => {
                                for (format, bytes) in pr_curve::render_strings(&array)? {
                                    dir.step_bytes(stem(), format.ext(), bytes, step, time);
                                }
                                if options.pr_curve_npy {
                                    dir.step_bytes(stem(), "npy", array.npy()?, step, time);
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
                                        dir.step_bytes(stem(), "json", json, step, time);
                                    }
                                }
                                if matches!(kind, TextKind::Text) {
                                    dir.step_bytes(stem(), "txt", array.markdown(), step, time);
                                } else {
                                    dir.step_bytes(stem(), "npy", array.npy()?, step, time);
                                }
                            }
                        }
                    }
                    Item::Mesh { tag, part, array } if supported_tag(&tag) => {
                        let (group, modified) = index
                            .meshes
                            .entry((tag, step))
                            .or_insert_with(|| (Arc::default(), time));
                        *modified = newer(*modified, time);
                        Arc::make_mut(group).push(part, array.into_owned());
                    }
                    Item::Hparams(content) => index.hparams.add(step, time, content.as_ref()),
                    Item::Layout(layout) => index.layout(step, layout, time),
                    Item::Fallback { tag, plugin, json } if supported_tag(tag) => {
                        let tab = event::plugin_tab(&plugin);
                        let plugin = (tab == "plugins").then(|| plugin.into_owned());
                        index
                            .fallbacks
                            .insert((tab, plugin, tag.to_owned(), step), (json, time));
                    }
                    _ => {}
                }
            }
            Ok(())
        };
        if cached.is_some() {
            batch.replay(|frame| {
                let entry = cached
                    .as_mut()
                    .map(|reader| reader.read(frame.offset, frame.data.len(), frame.crc()));
                let event = match entry {
                    Some(Ok(Some(bytes))) => event::cache::decode(frame.data, bytes)
                        .map_or_else(|| event::decode(frame.data), Ok),
                    Some(Err(err)) => {
                        log::warn!(
                            "removing damaged disk index for {}: {err}",
                            shard.path.display()
                        );
                        if let Some(Err(err)) = cached.take().map(Reader::discard) {
                            log::warn!("removing disk index for {}: {err}", shard.path.display());
                        }
                        event::decode(frame.data)
                    }
                    _ => event::decode(frame.data),
                };
                consume((frame, event))
            })
        } else {
            batch.decode(
                pool,
                |frame| {
                    let event = event::decode(frame.data);
                    Ok((frame, event))
                },
                consume,
            )
        }
    });
    let damage = match (scan, corrupt) {
        (Ok(()), _) => None,
        (Err(_), Some((offset, reason))) => Some((offset, reason.to_owned())),
        (Err(err), None) => match record::corruption(&err) {
            Some((offset, reason)) => Some((offset, reason.to_owned())),
            None if record::is_tail(&err) => None,
            None => return Err(err),
        },
    };
    source.check()?;
    if let Some((valid, reason)) = damage {
        log::warn!(
            "{}: stopped reading at corrupt data at byte {valid}: {reason}",
            shard.path.display()
        );
        let file = shard.path.file_name().unwrap_or(shard.path.as_os_str());
        index.damage.insert(
            shard_id,
            Damage {
                file: file.to_string_lossy().into_owned(),
                valid,
                reason,
            },
        );
    }
    Ok(())
}

fn warning(damage: &BTreeMap<usize, Damage>) -> Vec<u8> {
    let mut text = String::from(
        "tboardfs stopped reading these event files at corrupt data.\n\
         It shows only the data before the corruption.\n\n",
    );
    for Damage {
        file,
        valid,
        reason,
    } in damage.values()
    {
        writeln!(
            text,
            "{file}: the first {valid} bytes are valid; corrupt data starts at byte {valid} ({reason})."
        )
        .expect("formatting a string");
    }
    text.into_bytes()
}

fn markers(series: &mut Scalars) -> Markers {
    let mut markers = Markers::default();
    for (tag, series) in series {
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
    mtimes: &BTreeMap<String, BTreeMap<usize, (i64, f64)>>,
    markers: &Markers,
    formats: &[Format],
    digits: usize,
    names: &mut name::Map,
) -> io::Result<()> {
    for (tag, steps) in histograms {
        let time = mtimes
            .get(&tag)
            .into_iter()
            .flat_map(|shards| shards.values().map(|(_, time)| *time))
            .reduce(newer)
            .unwrap_or(0.0);
        let epoch = epochs(markers, &tag);
        for (step, observations) in steps {
            let stem = format!("{step:0digits$}");
            let [buckets, distribution] = histogram::tables(step, epoch(step), &observations);
            let text = histogram::text(&buckets, &observations);
            for (kind, exact, text) in [
                ("histograms", &buckets, text.as_ref().unwrap_or(&buckets)),
                ("distributions", &distribution, &distribution),
            ] {
                let dir = dir.dir(kind.into()).step_tag(&tag, names);
                for &format in formats {
                    let columns = if format == Format::Npz { exact } else { text };
                    dir.step_file(
                        format!("{stem}.{}", format.ext()),
                        Content::Bytes(Arc::new(table::render(columns, format)?)),
                        false,
                        step,
                        time,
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
    names: &mut name::Map,
) -> io::Result<()> {
    for (tag, rows) in series {
        let sorted_rows = &rows.rows;
        let epoch = epochs(markers, tag);
        let (parent, leaf) = tag
            .rsplit_once('/')
            .map_or((None, tag.as_str()), |(parent, leaf)| (Some(parent), leaf));
        let parent = match parent {
            Some(parent) => dir.tag(parent, names),
            None => &mut *dir,
        };
        let name = name::component(leaf.as_ref(), names);
        let tag: Arc<str> = Arc::from(tag.as_str());
        let dtype = rows.dtype();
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
            let ext = format.ext();
            let mut path = format!("{name}.{ext}");
            if path.len() > 255 {
                path = name::fit(path, OsStr::new(&format!("{leaf}.{ext}")), names);
            }
            parent
                .store_leaf(
                    path,
                    content,
                    false,
                    projection,
                    wall_ns(rows.modified_time()),
                )
                .scalar_tag = Some(tag.clone());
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "tboardfs-view-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(path.join("run")).unwrap();
            fs::create_dir(path.join("mount")).unwrap();
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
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

    fn scalar(tag: &str, step: u8) -> Vec<u8> {
        let mut value = vec![0x0a, tag.len() as u8];
        value.extend(tag.as_bytes());
        value.extend([0x15, 0, 0, 0x80, 0x3f]);
        let mut summary = vec![0x0a, value.len() as u8];
        summary.extend(value);
        let mut event = vec![0x09, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0x10, step];
        event.extend([0x2a, summary.len() as u8]);
        event.extend(summary);
        frame(&event)
    }

    const NAME: &str = "events.out.tfevents.1.host";
    const NOT_EVENT: &str = "the record is not a valid Event protobuf";
    const NESTED_GARBAGE: &[u8] =
        b"\x10\x02\x2a\x10\x0a\x0e\x0a\x03mid\x4a\x02\x0f\x00\x15\x00\x00\x80\x3f";
    const MID: &[u8] = b"\x10\x02\x2a\x0c\x0a\x0a\x0a\x03mid\x15\x00\x00\x80\x3f";
    const BAD_STRINGS: [(&str, &[u8]); 9] = [
        ("log_message", b"\x10\x02\x32\x04\x12\x02\xff\xfe"),
        ("session_log", b"\x10\x02\x3a\x04\x1a\x02\xff\xfe"),
        ("checkpoint_path", b"\x10\x02\x3a\x03\x12\x01\xff"),
        ("source_writer", b"\x10\x02\x52\x03\x0a\x01\xff"),
        ("tagged_tag", b"\x10\x02\x42\x03\x0a\x01\xff"),
        (
            "audio_content_type",
            b"\x10\x02\x2a\x07\x0a\x05\x32\x03\x2a\x01\xff",
        ),
        (
            "resource_device",
            b"\x10\x02\x2a\x0b\x0a\x09\x42\x07\x08\x14\x72\x03\x0a\x01\xff",
        ),
        ("surrogate", b"\x10\x02\x32\x05\x12\x03\xed\xa0\x80"),
        ("overlong", b"\x10\x02\x32\x04\x12\x02\xc0\x80"),
    ];

    fn expected(valid: usize, reason: &str) -> String {
        format!(
            "tboardfs stopped reading these event files at corrupt data.\n\
             It shows only the data before the corruption.\n\n\
             {NAME}: the first {valid} bytes are valid; corrupt data starts at byte {valid} ({reason}).\n"
        )
    }

    struct Live {
        temp: Temp,
        root: Root,
        pool: ThreadPool,
        options: Options,
        index: LiveIndex,
        dir: Option<Dir>,
    }

    impl Live {
        fn new(bytes: &[u8]) -> Self {
            let temp = Temp::new();
            fs::write(temp.0.join("run").join(NAME), bytes).unwrap();
            let root = Root::new(&temp.0.join("run"), &temp.0.join("mount")).unwrap();
            Self {
                temp,
                root,
                pool: rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
                options: Options {
                    raw: false,
                    scalars: vec![Format::Tsv, Format::Json],
                    step_digits: 6,
                    histograms: Vec::new(),
                    pr_curve_npy: false,
                    epoch_breakdown: false,
                },
                index: LiveIndex::default(),
                dir: None,
            }
        }

        fn path(&self) -> PathBuf {
            self.temp.0.join("run").join(NAME)
        }

        fn refresh(&mut self) -> &Dir {
            let shards = self.root.scan(Path::new(""), false).unwrap().events;
            let next = self
                .index
                .refresh(
                    Context {
                        root: &self.root,
                        pool: &self.pool,
                        options: &self.options,
                        cache: None,
                    },
                    Path::new(""),
                    &shards,
                    true,
                )
                .unwrap();
            if let Some(dir) = next {
                self.dir = Some(dir);
            }
            self.dir.as_ref().expect("a rendered run")
        }
    }

    fn render(bytes: &[u8]) -> Dir {
        let mut live = Live::new(bytes);
        live.refresh();
        live.dir.take().unwrap()
    }

    fn varint(mut value: usize, bytes: &mut Vec<u8>) {
        while value >= 0x80 {
            bytes.push(value as u8 | 0x80);
            value >>= 7;
        }
        bytes.push(value as u8);
    }

    fn names(dir: &Dir, found: &mut Vec<String>) {
        for (name, entry) in &dir.0 {
            found.push(name.clone());
            if let Entry::Dir(child) = entry {
                names(child, found);
            }
        }
    }

    fn has(dir: &Dir, name: &str) -> bool {
        let mut found = Vec::new();
        names(dir, &mut found);
        found.iter().any(|found| found.contains(name))
    }

    fn warning(dir: &Dir) -> Option<String> {
        match dir.0.get("WARNING.txt")? {
            Entry::File(Leaf {
                content: Content::Bytes(bytes),
                ..
            }) => Some(String::from_utf8(bytes.to_vec()).unwrap()),
            _ => panic!("WARNING.txt is not a byte file"),
        }
    }

    #[test]
    fn undecodable_record_stops_the_scan_with_a_warning() {
        let before = scalar("before", 1);
        let mut bytes = before.clone();
        bytes.extend(frame(&[0x0f, 0x00]));
        bytes.extend(scalar("after", 2));
        let dir = render(&bytes);
        assert_eq!(before.len(), 44);
        assert!(has(&dir, "before"));
        assert!(!has(&dir, "after"));
        assert_eq!(warning(&dir), Some(expected(44, NOT_EVENT)));
    }

    #[test]
    fn malformed_nested_message_is_corruption() {
        let mut bytes = scalar("before", 1);
        bytes.extend(frame(NESTED_GARBAGE));
        bytes.extend(scalar("after", 3));
        let dir = render(&bytes);
        assert!(has(&dir, "before"));
        assert!(!has(&dir, "mid") && !has(&dir, "after"));
        assert_eq!(warning(&dir), Some(expected(44, NOT_EVENT)));
    }

    #[test]
    fn invalid_utf8_in_any_string_field_is_corruption() {
        for (field, payload) in BAD_STRINGS {
            let mut bytes = scalar("before", 1);
            bytes.extend(frame(payload));
            bytes.extend(scalar("after", 3));
            let dir = render(&bytes);
            assert!(has(&dir, "before") && !has(&dir, "after"), "{field}");
            assert_eq!(warning(&dir), Some(expected(44, NOT_EVENT)), "{field}");
        }
    }

    #[test]
    fn unknown_groups_nest_up_to_the_parser_limit() {
        let file = |depth: usize| {
            let mut event = MID.to_vec();
            event.extend(std::iter::repeat_n(0x7b, depth));
            event.extend(std::iter::repeat_n(0x7c, depth));
            let mut bytes = scalar("before", 1);
            bytes.extend(frame(&event));
            bytes.extend(scalar("after", 3));
            bytes
        };
        let dir = render(&file(100));
        assert!(has(&dir, "before") && has(&dir, "mid") && has(&dir, "after"));
        assert_eq!(warning(&dir), None);
        let dir = render(&file(101));
        assert!(has(&dir, "before") && !has(&dir, "mid") && !has(&dir, "after"));
        assert_eq!(warning(&dir), Some(expected(44, NOT_EVENT)));
    }

    #[test]
    fn wire_type_mismatch_is_an_unknown_field() {
        let mut event = b"\x28\x01\x12\x01\x00".to_vec();
        event.extend(MID);
        let dir = render(&frame(&event));
        assert!(has(&dir, "mid"));
        assert_eq!(warning(&dir), None);
    }

    #[test]
    fn zero_filled_region_stops_the_scan_with_a_warning() {
        let mut bytes = scalar("before", 1);
        bytes.extend([0; 64]);
        bytes.extend(scalar("after", 3));
        let dir = render(&bytes);
        assert!(has(&dir, "before"));
        assert!(!has(&dir, "after"));
        assert_eq!(
            warning(&dir),
            Some(expected(44, "length checksum mismatch"))
        );
    }

    const COUNT: usize = 65_537;

    fn field(tag: u8, body: &[u8]) -> Vec<u8> {
        let mut bytes = vec![tag];
        varint(body.len(), &mut bytes);
        bytes.extend(body);
        bytes
    }

    fn summary_event(values: &[u8]) -> Vec<u8> {
        let mut event = vec![0x09, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0x10, 0x01];
        event.extend(field(0x2a, values));
        event
    }

    fn value(plugin: &str, body: &[u8]) -> Vec<u8> {
        let mut value = field(0x0a, b"many");
        value.extend(field(0x4a, &field(0x0a, &field(0x0a, plugin.as_bytes()))));
        value.extend(body);
        field(0x0a, &value)
    }

    fn tensor(dtype: u8, dims: &[usize], body: &[u8]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &size in dims {
            let mut dim = vec![0x08];
            varint(size, &mut dim);
            shape.extend(field(0x12, &dim));
        }
        let mut tensor = vec![0x08, dtype];
        tensor.extend(field(0x12, &shape));
        tensor.extend(body);
        field(0x42, &tensor)
    }

    fn header(size: u64) -> Vec<u8> {
        let length = size.to_le_bytes();
        let mut bytes = length.to_vec();
        bytes.extend(masked(&length).to_le_bytes());
        bytes
    }

    fn exists(dir: &Dir, path: &str) -> bool {
        let mut dir = dir;
        let (parents, name) = path.rsplit_once('/').unwrap_or(("", path));
        for parent in parents.split('/').filter(|part| !part.is_empty()) {
            match dir.0.get(parent) {
                Some(Entry::Dir(child)) => dir = child,
                _ => return false,
            }
        }
        dir.0.contains_key(name)
    }

    fn served(values: &[u8]) -> Dir {
        let dir = render(&frame(&summary_event(values)));
        assert_eq!(warning(&dir), None);
        dir
    }

    #[test]
    fn a_record_over_64_mib_is_indexed() {
        let mut event = summary_event(&field(0x0a, b"\x0a\x05large\x15\x00\x00\x80\x3f"));
        event.extend(field(0x7a, &vec![0; (64 << 20) + 1]));
        let dir = render(&frame(&event));
        assert!(exists(&dir, "scalars/large.tsv"));
        assert_eq!(warning(&dir), None);
    }

    #[test]
    fn a_record_over_1_gib_is_corruption() {
        let before = scalar("before", 1);
        let file = |size: u64| [before.clone(), header(size), vec![0; 64]].concat();
        let mut live = Live::new(&file((1 << 30) + 1));
        assert_eq!(
            warning(live.refresh()),
            Some(expected(
                before.len(),
                "length 1073741825 exceeds maximum 1073741824"
            ))
        );
        fs::write(live.path(), file(1 << 30)).unwrap();
        assert_eq!(warning(live.refresh()), None);
    }

    #[test]
    fn an_event_with_many_values_is_indexed() {
        let values = field(0x0a, b"\x0a\x04many\x15\x00\x00\x80\x3f").repeat(COUNT);
        assert!(exists(&served(&values), "scalars/many.tsv"));
    }

    #[test]
    fn a_histogram_with_many_buckets_is_indexed() {
        let limits: Vec<u8> = (0..COUNT).flat_map(|n| (n as f64).to_le_bytes()).collect();
        let counts = 1.0f64.to_le_bytes().repeat(COUNT);
        let histo = [field(0x32, &limits), field(0x3a, &counts)].concat();
        let dir = served(&field(
            0x0a,
            &[field(0x0a, b"many"), field(0x2a, &histo)].concat(),
        ));
        assert!(exists(&dir, "histograms/many"));
    }

    #[test]
    fn a_pr_curve_with_many_cells_is_indexed() {
        let columns = COUNT / 6 + 1;
        let content = field(0x22, &1.0f32.to_le_bytes().repeat(6 * columns));
        let dir = served(&value("pr_curves", &tensor(1, &[6, columns], &content)));
        assert!(exists(&dir, "pr_curves/many/000001.tsv"));
    }

    #[test]
    fn a_text_with_many_strings_is_indexed() {
        let strings = field(0x42, b"x").repeat(COUNT);
        let dir = served(&value("text", &tensor(7, &[COUNT], &strings)));
        assert!(exists(&dir, "text/many/000001.txt"));
    }

    #[test]
    fn a_tensor_over_64_mib_is_indexed() {
        let size = (64 << 20) / 4 + 1;
        let content = field(0x22, &vec![0; 4 * size]);
        let dir = served(&value("tensors", &tensor(1, &[size], &content)));
        assert!(exists(&dir, "tensors/many/000001.npy"));
    }

    const ONE: [u8; 5] = [0x2d, 0, 0, 0x80, 0x3f];

    fn npy(dtype: u8, dims: &[usize], body: &[u8]) -> bool {
        let dir = served(&value("tensors", &tensor(dtype, dims, body)));
        exists(&dir, "tensors/many/000001.npy")
    }

    #[test]
    fn a_record_length_of_2_64_minus_1_is_corruption() {
        let before = scalar("before", 1);
        let dir = render(&[before.clone(), header(u64::MAX), vec![0; 64]].concat());
        assert_eq!(
            warning(&dir),
            Some(expected(
                before.len(),
                "length 18446744073709551615 exceeds maximum 1073741824"
            ))
        );
    }

    #[test]
    fn one_number_fills_at_most_1024_bytes() {
        assert!(npy(1, &[256], &ONE));
        assert!(!npy(1, &[257], &ONE));
    }

    #[test]
    fn one_string_fills_at_most_1024_bytes() {
        let text = |size| {
            let dir = served(&value("text", &tensor(7, &[size], &field(0x42, b"x"))));
            exists(&dir, "text/many/000001.txt")
        };
        assert!(text(256));
        assert!(!text(257));
    }

    #[test]
    fn a_tensor_has_at_most_64_dimensions() {
        assert!(npy(1, &[1; 64], &ONE));
        assert!(!npy(1, &[1; 65], &ONE));
    }

    #[test]
    fn an_empty_array_must_fit_numpy_index_range() {
        assert!(npy(1, &[0, 5], &[]));
        assert!(npy(1, &[0, (1 << 61) - 1], &[]));
        assert!(!npy(1, &[0, 1 << 61], &[]));
        assert!(npy(19, &[0, (1 << 62) - 1], &[]));
        assert!(!npy(19, &[0, 1 << 62], &[]));
    }

    #[test]
    fn tensor_content_must_fill_the_shape() {
        let content = |count| field(0x22, &1.0f32.to_le_bytes().repeat(count));
        assert!(!npy(1, &[4], &content(3)));
        assert!(npy(1, &[4], &content(4)));
        assert!(!npy(1, &[4], &content(5)));
    }

    #[test]
    fn an_empty_pr_curve_is_not_a_table() {
        let dir = served(&value("pr_curves", &tensor(1, &[6, 0], &[])));
        assert!(!exists(&dir, "pr_curves/many/000001.tsv"));
    }

    #[test]
    fn repaired_region_removes_the_warning() {
        use std::os::unix::fs::FileExt;
        let before = scalar("before", 1);
        let middle = scalar("middle", 2);
        let mut bytes = before.clone();
        bytes.extend(vec![0; middle.len()]);
        let mut live = Live::new(&bytes);
        assert_eq!(
            warning(live.refresh()),
            Some(expected(44, "length checksum mismatch"))
        );

        let file = fs::OpenOptions::new()
            .write(true)
            .open(live.path())
            .unwrap();
        file.write_all_at(&middle, before.len() as u64).unwrap();
        let dir = live.refresh();
        assert!(has(dir, "before") && has(dir, "middle"));
        assert_eq!(warning(dir), None);

        let mut file = fs::OpenOptions::new()
            .append(true)
            .open(live.path())
            .unwrap();
        std::io::Write::write_all(&mut file, &scalar("after", 3)).unwrap();
        let dir = live.refresh();
        assert!(has(dir, "middle") && has(dir, "after"));
        assert_eq!(warning(dir), None);
    }

    #[test]
    fn rewritten_file_removes_the_warning() {
        let before = scalar("before", 1);
        let mut bytes = before.clone();
        bytes.extend(frame(&[0x0f, 0x00]));
        bytes.extend(scalar("after", 2));
        let mut live = Live::new(&bytes);
        assert!(warning(live.refresh()).is_some());

        let mut clean = before;
        clean.extend(scalar("after", 2));
        fs::write(live.path(), clean).unwrap();
        let dir = live.refresh();
        assert!(has(dir, "before") && has(dir, "after"));
        assert_eq!(warning(dir), None);
    }

    #[test]
    fn payload_crc_mismatch_stops_the_scan_with_a_warning() {
        let before = scalar("before", 1);
        let mut bad = scalar("middle", 2);
        let last = bad.len() - 5;
        bad[last] ^= 1;
        let mut bytes = before.clone();
        bytes.extend(bad);
        bytes.extend(scalar("after", 3));
        let dir = render(&bytes);
        assert!(has(&dir, "before"));
        assert!(!has(&dir, "middle") && !has(&dir, "after"));
        assert_eq!(
            warning(&dir),
            Some(expected(before.len(), "payload checksum mismatch"))
        );
    }

    #[test]
    fn incomplete_tail_is_not_a_warning() {
        let mut bytes = scalar("before", 1);
        let after = scalar("after", 2);
        bytes.extend(&after[..after.len() - 1]);
        let dir = render(&bytes);
        assert!(has(&dir, "before"));
        assert!(!has(&dir, "after"));
        assert!(warning(&dir).is_none());
    }

    const DT_BFLOAT16: u8 = 14;
    const DT_HALF: u8 = 19;
    const F16: [u16; 6] = [0xfbff, 0xae66, 0x0001, 0x0400, 0x3555, 0x7bff];
    const BF16: [u16; 6] = [0xff7f, 0xbdcd, 0x0001, 0x0080, 0x3eab, 0x7f7f];
    const F16_CRC: u32 = 3_817_714_550;
    const BF16_CRC: u32 = 3_826_807_644;
    const F32_CRC: u32 = 720_084_714;

    fn le<T: Copy, const N: usize>(values: &[T], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
        values.iter().flat_map(|&value| bytes(value)).collect()
    }

    fn text(dir: &Dir, path: &str) -> String {
        String::from_utf8(bytes(dir, path)).unwrap()
    }

    fn bytes(dir: &Dir, path: &str) -> Vec<u8> {
        let (parents, name) = path.rsplit_once('/').unwrap_or(("", path));
        let mut dir = dir;
        for parent in parents.split('/').filter(|part| !part.is_empty()) {
            let Some(Entry::Dir(child)) = dir.0.get(parent) else {
                panic!("{path} has no directory {parent}");
            };
            dir = child;
        }
        match dir.0.get(name) {
            Some(Entry::File(Leaf {
                content: Content::Bytes(bytes),
                ..
            })) => bytes.to_vec(),
            _ => panic!("{path} is not a byte file"),
        }
    }

    fn content(plugin: &str, dtype: u8, dims: &[usize], data: &[u8]) -> Dir {
        served(&value(plugin, &tensor(dtype, dims, &field(0x22, data))))
    }

    fn values_text(document: &str) -> String {
        let (_, values) = document.split_once("\"values\":").unwrap();
        values
            .chars()
            .filter(|c| !c.is_whitespace() && !matches!(c, '[' | ']'))
            .collect::<String>()
            .trim_end_matches('}')
            .to_owned()
    }

    fn numbers(text: &str) -> Vec<&str> {
        text.split(|c: char| c.is_whitespace() || ",:{}[]".contains(c))
            .filter(|token| token.starts_with(|c: char| c == '-' || c.is_ascii_digit()))
            .filter(|token| token.parse::<f64>().is_ok())
            .collect()
    }

    #[test]
    fn json_names_every_type_and_has_its_digits() {
        let f32s = [
            -3.402_823_5e38_f32,
            -0.1,
            1e-45,
            1.175_494_4e-38,
            1.0 / 3.0,
            3.402_823_5e38,
        ];
        let f64s = [f64::MIN, -0.1, 5e-324, f64::MIN_POSITIVE, 1.0 / 3.0, 1e308];
        let i32s = le(&[i32::MIN, i32::MAX], i32::to_le_bytes);
        let i16s = le(&[i16::MIN, i16::MAX], i16::to_le_bytes);
        let i8s = le(&[i8::MIN, i8::MAX], i8::to_le_bytes);
        let u16s = le(&[0, u16::MAX], u16::to_le_bytes);
        let cases: [(u8, &str, Vec<u8>, &[&str]); 20] = [
            (
                1,
                "float32",
                le(&f32s, f32::to_le_bytes),
                &[
                    "-3.4028235e38",
                    "-0.1",
                    "1e-45",
                    "1.1754944e-38",
                    "0.33333334",
                ],
            ),
            (
                2,
                "float64",
                le(&f64s, f64::to_le_bytes),
                &["-1.7976931348623157e308", "-0.1", "5e-324"],
            ),
            (3, "int32", i32s.clone(), &["-2147483648", "2147483647"]),
            (4, "uint8", vec![0, 255], &["0", "255"]),
            (5, "int16", i16s.clone(), &["-32768", "32767"]),
            (6, "int8", i8s.clone(), &["-128", "127"]),
            (
                8,
                "complex64",
                le(&[0.1_f32, -0.1], f32::to_le_bytes),
                &["0.1", "-0.1"],
            ),
            (
                9,
                "int64",
                le(&[i64::MIN, i64::MAX], i64::to_le_bytes),
                &["-9223372036854775808", "9223372036854775807"],
            ),
            (10, "bool", vec![0, 1], &["false", "true"]),
            (11, "int8", i8s, &["-128", "127"]),
            (12, "uint8", vec![0, 255], &["0", "255"]),
            (13, "int32", i32s, &["-2147483648", "2147483647"]),
            (
                DT_BFLOAT16,
                "bfloat16",
                le(&BF16, u16::to_le_bytes),
                &["-3.39e38", "-0.1", "9e-41", "1.18e-38", "0.334", "3.39e38"],
            ),
            (15, "int16", i16s, &["-32768", "32767"]),
            (16, "uint16", u16s.clone(), &["0", "65535"]),
            (17, "uint16", u16s, &["0", "65535"]),
            (
                18,
                "complex128",
                le(&[0.1_f64, -0.1], f64::to_le_bytes),
                &["0.1", "-0.1"],
            ),
            (
                DT_HALF,
                "float16",
                le(&F16, u16::to_le_bytes),
                &[
                    "-65500.0",
                    "-0.1",
                    "6e-8",
                    "0.00006104",
                    "0.3333",
                    "65500.0",
                ],
            ),
            (
                22,
                "uint32",
                le(&[0, u32::MAX], u32::to_le_bytes),
                &["0", "4294967295"],
            ),
            (
                23,
                "uint64",
                le(&[0, u64::MAX], u64::to_le_bytes),
                &["0", "18446744073709551615"],
            ),
        ];
        for (dtype, label, data, expected) in cases {
            let width = match dtype {
                4 | 6 | 10 | 11 | 12 => 1,
                5 | 15 | 16 | 17 | DT_BFLOAT16 | DT_HALF => 2,
                1 | 3 | 13 | 22 => 4,
                18 => 16,
                _ => 8,
            };
            let count = data.len() / width;
            let dir = content("tensors", dtype, &[count], &data);
            let document = text(&dir, "tensors/many/000001.json");
            assert!(
                document.contains(&format!("\"dtype\":\"{label}\"")),
                "{document}"
            );
            let values = values_text(&document);
            let tokens: Vec<&str> = values.split(',').collect();
            assert_eq!(&tokens[..expected.len()], expected, "dtype {dtype}");
        }
    }

    #[test]
    fn half_val_matches_tensor_content() {
        for (dtype, bits) in [(DT_HALF, F16), (DT_BFLOAT16, BF16)] {
            let from_content = content("tensors", dtype, &[6], &le(&bits, u16::to_le_bytes));
            let mut packed = Vec::new();
            for bit in bits {
                varint(usize::from(bit), &mut packed);
            }
            let from_half = served(&value(
                "tensors",
                &tensor(dtype, &[6], &field(0x6a, &packed)),
            ));
            assert_eq!(
                text(&from_half, "tensors/many/000001.json"),
                text(&from_content, "tensors/many/000001.json")
            );
        }
    }

    #[test]
    fn special_floats_are_spelled_out() {
        let specials = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let cases = [
            (1, le(&specials.map(|n| n as f32), f32::to_le_bytes)),
            (2, le(&specials, f64::to_le_bytes)),
            (DT_HALF, le(&[0x7e00_u16, 0x7c00, 0xfc00], u16::to_le_bytes)),
            (
                DT_BFLOAT16,
                le(&[0x7fc0_u16, 0x7f80, 0xff80], u16::to_le_bytes),
            ),
        ];
        for (dtype, data) in cases {
            let dir = content("tensors", dtype, &[3], &data);
            let document = text(&dir, "tensors/many/000001.json");
            assert_eq!(values_text(&document), "\"NaN\",\"Infinity\",\"-Infinity\"");
        }
    }

    #[test]
    fn every_pattern_has_the_same_json_in_both_backends() {
        let patterns: Vec<u32> = (0..1 << 16).collect();
        let halves: Vec<u16> = patterns.iter().map(|&n| n as u16).collect();
        let singles: Vec<u32> = patterns.iter().map(|&n| n * 65_537).collect();
        let cases = [
            (DT_HALF, le(&halves, u16::to_le_bytes), F16_CRC),
            (DT_BFLOAT16, le(&halves, u16::to_le_bytes), BF16_CRC),
            (1, le(&singles, u32::to_le_bytes), F32_CRC),
        ];
        for (dtype, data, crc) in cases {
            let dir = content("tensors", dtype, &[1 << 16], &data);
            let document = text(&dir, "tensors/many/000001.json");
            assert_eq!(
                crc32c::crc32c(values_text(&document).as_bytes()),
                crc,
                "dtype {dtype}"
            );
        }
    }

    fn scalar_text(dtype: Option<u8>, data: &[u8], format: &str) -> String {
        let dir = match dtype {
            None => served(&field(
                0x0a,
                &[field(0x0a, b"many"), vec![0x15], data.to_vec()].concat(),
            )),
            Some(dtype) => content("scalars", dtype, &[], data),
        };
        text(&dir, &format!("scalars/many.{format}"))
    }

    #[test]
    fn an_int8_shard_takes_the_float_type_of_another_shard() {
        let int8 = tensor(6, &[], &field(0x22, &[0xfd]));
        for (dtype, data) in [
            (1, 0.1_f32.to_le_bytes().to_vec()),
            (2, 0.1_f64.to_le_bytes().to_vec()),
        ] {
            let float = tensor(dtype, &[], &field(0x22, &data));
            let mut live = Live::new(&frame(&summary_event(&value("scalars", &float))));
            let mut second = summary_event(&value("scalars", &int8));
            second[1..9].copy_from_slice(&2.0_f64.to_le_bytes());
            second[10] = 2;
            let path = live.temp.0.join("run").join("events.out.tfevents.2.host");
            fs::write(path, frame(&second)).unwrap();
            let rows = text(live.refresh(), "scalars/many.json");
            let values: Vec<&str> = rows
                .lines()
                .filter_map(|line| line.trim().strip_prefix("\"value\": "))
                .map(|value| value.trim_end_matches(','))
                .collect();
            assert_eq!(values, ["0.1", "-3.0"], "dtype {dtype}");
        }
    }

    #[test]
    fn a_narrow_scalar_keeps_its_digits_beside_another_type() {
        let cases = [
            (
                DT_BFLOAT16,
                0x3dcd_u16.to_le_bytes().to_vec(),
                1,
                0.2_f32.to_le_bytes().to_vec(),
            ),
            (25, vec![0x1d], 2, 0.2_f64.to_le_bytes().to_vec()),
        ];
        for (narrow, raw, dtype, data) in cases {
            let first = summary_event(&value("scalars", &tensor(narrow, &[], &field(0x22, &raw))));
            let mut second =
                summary_event(&value("scalars", &tensor(dtype, &[], &field(0x22, &data))));
            second[1..9].copy_from_slice(&2.0_f64.to_le_bytes());
            second[10] = 2;
            for files in [1, 2] {
                let mut live = if files == 1 {
                    Live::new(&[frame(&first), frame(&second)].concat())
                } else {
                    Live::new(&frame(&first))
                };
                if files == 2 {
                    let path = live.temp.0.join("run").join("events.out.tfevents.2.host");
                    fs::write(path, frame(&second)).unwrap();
                }
                let dir = live.refresh();
                let json = text(dir, "scalars/many.json");
                let values: Vec<&str> = json
                    .lines()
                    .filter_map(|line| line.trim().strip_prefix("\"value\": "))
                    .collect();
                assert_eq!(values, ["0.1", "0.2"], "dtype {narrow} files {files}");
                let tsv = text(dir, "scalars/many.tsv");
                let values: Vec<&str> = tsv
                    .lines()
                    .skip(1)
                    .filter_map(|line| line.rsplit('\t').next())
                    .collect();
                assert_eq!(values, ["0.1", "0.2"], "dtype {narrow} files {files}");
            }
        }
    }

    #[test]
    fn a_metric_has_the_digits_of_its_type() {
        let named = |tag: &str, body: &[u8]| {
            field(0x0a, &[field(0x0a, tag.as_bytes()), body.to_vec()].concat())
        };
        let mut plugin = field(0x0a, b"hparams");
        plugin.extend(field(0x12, &[0x1a, 0x00]));
        let start = named(
            "_hparams_/session_start_info",
            &field(0x4a, &field(0x0a, &plugin)),
        );
        let mut third = vec![0x15];
        third.extend((1.0_f32 / 3.0).to_le_bytes());
        let mut tenth = field(0x4a, &field(0x0a, &field(0x0a, b"scalars")));
        tenth.extend(tensor(
            DT_BFLOAT16,
            &[],
            &field(0x22, &0x3dcd_u16.to_le_bytes()),
        ));
        let data: Vec<u8> = [start, named("third", &third), named("tenth", &tenth)]
            .iter()
            .flat_map(|values| frame(&summary_event(values)))
            .collect();
        let mut live = Live::new(&data);
        let json = text(live.refresh(), "hparams/hparams.json");
        assert!(
            json.contains(r#""metrics":{"tenth":0.1,"third":0.33333334}"#),
            "{json}"
        );
    }

    #[test]
    fn a_histogram_has_the_digits_of_its_type() {
        use std::io::{Cursor, Read};
        let cases = [
            (1, le(&[0.1_f32; 3], f32::to_le_bytes), f64::from(0.1_f32)),
            (
                DT_HALF,
                le(&[0x2e66_u16; 3], u16::to_le_bytes),
                0.099_975_585_937_5,
            ),
            (
                DT_BFLOAT16,
                le(&[0x3dcd_u16; 3], u16::to_le_bytes),
                0.100_097_656_25,
            ),
            (25, vec![0x1d; 3], 0.101_562_5),
        ];
        let buckets = ["bucket_left", "bucket_right", "count"];
        for (dtype, data, exact) in cases {
            let body = tensor(dtype, &[1, 3], &field(0x22, &data));
            let mut live = Live::new(&frame(&summary_event(&value("histograms", &body))));
            live.options.histograms = vec![Format::Json, Format::Tsv, Format::Npz];
            let dir = live.refresh();
            let json = text(dir, "histograms/many/000001.json");
            let document: serde_json::Value = serde_json::from_str(&json).unwrap();
            let values = buckets.map(|key| document[0][key].to_string());
            assert_eq!(values, ["0.1"; 3], "dtype {dtype}: {json}");
            let tsv = text(dir, "histograms/many/000001.tsv");
            let rows: Vec<Vec<&str>> = tsv
                .lines()
                .map(|line| line.split('\t').skip(4).collect())
                .collect();
            assert_eq!(rows, [buckets, ["0.1"; 3]], "dtype {dtype}: {tsv}");
            let npz = bytes(dir, "histograms/many/000001.npz");
            let mut archive = zip::ZipArchive::new(Cursor::new(npz)).unwrap();
            for name in buckets {
                let mut npy = Vec::new();
                archive
                    .by_name(&format!("{name}.npy"))
                    .unwrap()
                    .read_to_end(&mut npy)
                    .unwrap();
                let values: Vec<f64> = npyz::NpyFile::new(&npy[..]).unwrap().into_vec().unwrap();
                assert_eq!(values, [exact], "dtype {dtype} {name}");
            }
        }
    }

    #[test]
    fn a_scalar_has_the_digits_of_its_type() {
        let cases = [
            (None, 0.1_f32.to_le_bytes().to_vec()),
            (Some(1), 0.1_f32.to_le_bytes().to_vec()),
            (Some(2), 0.1_f64.to_le_bytes().to_vec()),
            (Some(DT_HALF), 0x2e66_u16.to_le_bytes().to_vec()),
            (Some(DT_BFLOAT16), 0x3dcd_u16.to_le_bytes().to_vec()),
            (Some(25), vec![0x1d]),
        ];
        for (dtype, data) in cases {
            for format in ["tsv", "json"] {
                let text = scalar_text(dtype, &data, format);
                assert_eq!(
                    numbers(&text).last(),
                    Some(&"0.1"),
                    "{dtype:?} {format}: {text}"
                );
            }
        }
    }

    #[test]
    fn a_float32_scalar_has_the_float64_layout() {
        for (value, expected) in [(-8e-6_f32, "-8e-6"), (9.007_199e15, "9007199000000000.0")] {
            for dtype in [None, Some(1)] {
                for format in ["tsv", "json"] {
                    let text = scalar_text(dtype, &value.to_le_bytes(), format);
                    assert_eq!(
                        numbers(&text).last(),
                        Some(&expected),
                        "{dtype:?} {format}: {text}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_pr_curve_has_the_digits_of_its_type() {
        let cases = [
            (1, le(&[0.1_f32; 6], f32::to_le_bytes)),
            (DT_HALF, le(&[0x2e66_u16; 6], u16::to_le_bytes)),
            (DT_BFLOAT16, le(&[0x3dcd_u16; 6], u16::to_le_bytes)),
            (25, vec![0x1d; 6]),
        ];
        for (dtype, data) in cases {
            let dir = content("pr_curves", dtype, &[6, 1], &data);
            for format in ["tsv", "json"] {
                let text = text(&dir, &format!("pr_curves/many/000001.{format}"));
                let (_, body) = text.split_once('\n').unwrap();
                let mut found = numbers(body);
                found.retain(|&n| n != "0.0" && n != "1.0");
                found.dedup();
                assert_eq!(found, ["0.1"], "dtype {dtype} {format}: {text}");
            }
        }
    }

    const NAN: u32 = 0x7fc0_0000;
    const NEGATIVE_NAN: u32 = 0xffc0_0000;

    fn bits(value: f32) -> u32 {
        value.to_bits()
    }

    fn pow2(exponent: i32) -> u32 {
        bits(2f32.powi(exponent))
    }

    type Patterns = Vec<(u8, u32)>;

    fn narrow_floats() -> [(u8, &'static str, Patterns); 7] {
        let inf = bits(f32::INFINITY);
        [
            (
                24,
                "float8_e5m2",
                vec![
                    (0x00, 0),
                    (0x01, pow2(-16)),
                    (0x3c, bits(1.0)),
                    (0x7b, bits(57344.0)),
                    (0x7c, inf),
                    (0x7d, NAN),
                    (0xfc, bits(f32::NEG_INFINITY)),
                    (0x80, bits(-0.0)),
                    (0xbc, bits(-1.0)),
                ],
            ),
            (
                25,
                "float8_e4m3fn",
                vec![
                    (0x01, pow2(-9)),
                    (0x08, pow2(-6)),
                    (0x38, bits(1.0)),
                    (0x7e, bits(448.0)),
                    (0x7f, NAN),
                    (0xff, NEGATIVE_NAN),
                    (0x80, bits(-0.0)),
                    (0xfe, bits(-448.0)),
                ],
            ),
            (
                26,
                "float8_e4m3fnuz",
                vec![
                    (0x01, pow2(-10)),
                    (0x40, bits(1.0)),
                    (0x7f, bits(240.0)),
                    (0x80, NEGATIVE_NAN),
                    (0xc0, bits(-1.0)),
                ],
            ),
            (
                27,
                "float8_e4m3b11fnuz",
                vec![
                    (0x01, pow2(-13)),
                    (0x58, bits(1.0)),
                    (0x7f, bits(30.0)),
                    (0x80, NEGATIVE_NAN),
                ],
            ),
            (
                28,
                "float8_e5m2fnuz",
                vec![
                    (0x01, pow2(-17)),
                    (0x40, bits(1.0)),
                    (0x7f, bits(57344.0)),
                    (0x80, NEGATIVE_NAN),
                ],
            ),
            (
                33,
                "float4_e2m1fn",
                vec![
                    (0x0, 0),
                    (0x1, bits(0.5)),
                    (0x2, bits(1.0)),
                    (0x3, bits(1.5)),
                    (0x4, bits(2.0)),
                    (0x5, bits(3.0)),
                    (0x6, bits(4.0)),
                    (0x7, bits(6.0)),
                    (0x8, bits(-0.0)),
                    (0xf, bits(-6.0)),
                    (0xf3, bits(1.5)),
                ],
            ),
            (
                34,
                "float8_e8m0fnu",
                vec![
                    (0x00, pow2(-127)),
                    (0x7f, bits(1.0)),
                    (0x80, bits(2.0)),
                    (0xfe, pow2(127)),
                    (0xff, NAN),
                ],
            ),
        ]
    }

    type LowBits = (
        u8,
        &'static str,
        &'static str,
        &'static [i64],
        &'static [u8],
        [i64; 2],
    );

    #[rustfmt::skip]
    const LOW_BITS: [LowBits; 4] = [
        (29, "int4", "|i1", &[-8, -1, 0, 7], &[0xf8, 0x0f, 0x70, 0x07], [-9, 8]),
        (30, "uint4", "|u1", &[0, 1, 15], &[0xf0, 0x01, 0xff], [-1, 16]),
        (31, "int2", "|i1", &[-2, -1, 0, 1], &[0xfe, 0x03, 0xfc, 0x01], [-3, 2]),
        (32, "uint2", "|u1", &[0, 1, 3], &[0xfc, 0x01, 0x03], [-1, 4]),
    ];

    fn float8_val(data: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0x92, 0x01];
        varint(data.len(), &mut bytes);
        bytes.extend(data);
        bytes
    }

    fn int_val(values: &[i64]) -> Vec<u8> {
        let mut packed = Vec::new();
        for &value in values {
            varint(value as u64 as usize, &mut packed);
        }
        field(0x3a, &packed)
    }

    fn npy_bytes(dir: &Dir, path: &str) -> (String, Vec<u8>) {
        let (parents, name) = path.rsplit_once('/').unwrap();
        let mut dir = dir;
        for parent in parents.split('/') {
            let Some(Entry::Dir(child)) = dir.0.get(parent) else {
                panic!("{path} has no directory {parent}");
            };
            dir = child;
        }
        let Some(Entry::File(Leaf {
            content: Content::Npy(npy),
            ..
        })) = dir.0.get(name)
        else {
            panic!("{path} is not an NPY file");
        };
        let NpyBody::Bytes(body) = &npy.body else {
            panic!("{path} does not hold decoded bytes");
        };
        (
            String::from_utf8_lossy(&npy.header).into_owned(),
            body.to_vec(),
        )
    }

    #[test]
    fn a_narrow_float_decodes_to_float32() {
        for (dtype, _, cases) in narrow_floats() {
            let patterns: Vec<u8> = cases.iter().map(|&(pattern, _)| pattern).collect();
            let expected: Vec<u32> = cases.iter().map(|&(_, value)| value).collect();
            let dims = [patterns.len()];
            for body in [field(0x22, &patterns), float8_val(&patterns)] {
                let dir = served(&value("tensors", &tensor(dtype, &dims, &body)));
                let (header, data) = npy_bytes(&dir, "tensors/many/000001.npy");
                let found: Vec<u32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes))
                    .collect();
                assert!(header.contains("'<f4'"), "{header}");
                assert_eq!(found, expected, "dtype {dtype}");
            }
        }
    }

    #[test]
    fn one_float8_val_byte_fills_the_shape() {
        let dir = served(&value("tensors", &tensor(25, &[3], &float8_val(&[0x38]))));
        let (_, data) = npy_bytes(&dir, "tensors/many/000001.npy");
        assert_eq!(data, 1.0f32.to_le_bytes().repeat(3));
    }

    #[test]
    fn a_low_bit_integer_decodes_from_int_val() {
        for (dtype, name, descr, values, _, _) in LOW_BITS {
            let body = tensor(dtype, &[values.len()], &int_val(values));
            let dir = served(&value("tensors", &body));
            let (header, data) = npy_bytes(&dir, "tensors/many/000001.npy");
            let document: serde_json::Value =
                serde_json::from_str(&text(&dir, "tensors/many/000001.json")).unwrap();
            assert!(header.contains(&format!("'{descr}'")), "{header}");
            assert_eq!(data, values.iter().map(|&v| v as u8).collect::<Vec<_>>());
            assert_eq!(
                document,
                serde_json::json!({"shape": [values.len()], "dtype": name, "values": values})
            );
        }
    }

    #[test]
    fn a_low_bit_integer_keeps_the_low_bits_of_each_content_byte() {
        for (dtype, _, _, values, wide, _) in LOW_BITS {
            let dir = content("tensors", dtype, &[wide.len()], wide);
            let (_, data) = npy_bytes(&dir, "tensors/many/000001.npy");
            assert_eq!(data, values.iter().map(|&v| v as u8).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_low_bit_integer_outside_its_range_is_left_out() {
        for (dtype, _, _, _, _, outside) in LOW_BITS {
            for number in outside {
                let body = tensor(dtype, &[], &int_val(&[number]));
                let dir = served(&value("tensors", &body));
                assert!(!exists(&dir, "tensors/many/000001.npy"), "{dtype} {number}");
            }
        }
    }

    #[test]
    fn json_names_a_narrow_float_and_spells_out_specials() {
        for (dtype, name, cases) in narrow_floats() {
            let patterns: Vec<u8> = cases.iter().map(|&(pattern, _)| pattern).collect();
            let dir = content("tensors", dtype, &[patterns.len()], &patterns);
            let document = text(&dir, "tensors/many/000001.json");
            assert!(
                document.contains(&format!("\"dtype\":\"{name}\"")),
                "{document}"
            );
            let values = values_text(&document);
            for ((_, value), token) in cases.iter().zip(values.split(',')) {
                let value = f32::from_bits(*value);
                let spelled = match value {
                    f32::INFINITY => "\"Infinity\"",
                    f32::NEG_INFINITY => "\"-Infinity\"",
                    _ if value.is_nan() => "\"NaN\"",
                    _ => continue,
                };
                assert_eq!(token, spelled, "dtype {dtype}");
            }
        }
    }

    #[test]
    fn every_narrow_pattern_has_the_same_json_in_both_backends() {
        let crcs = [
            (24, 23_553_041),
            (25, 2_256_782_462),
            (26, 1_606_531_406),
            (27, 3_025_749_591),
            (28, 1_972_262_217),
            (33, 4_268_453_081),
            (34, 1_394_020_758),
        ];
        let patterns: Vec<u8> = (0..=255).collect();
        for (dtype, crc) in crcs {
            let dir = content("tensors", dtype, &[256], &patterns);
            let document = text(&dir, "tensors/many/000001.json");
            assert_eq!(
                crc32c::crc32c(values_text(&document).as_bytes()),
                crc,
                "dtype {dtype}"
            );
        }
    }

    #[test]
    fn a_narrow_float_scalar_is_served() {
        let text = scalar_text(Some(25), &[0x3a], "json");
        assert_eq!(numbers(&text).last(), Some(&"1.2"), "{text}");
    }

    #[test]
    fn a_narrow_float_histogram_is_served() {
        let body = tensor(25, &[1, 3], &field(0x22, &[0x30, 0x38, 0x40]));
        let mut live = Live::new(&frame(&summary_event(&value("histograms", &body))));
        live.options.histograms = vec![Format::Json];
        let document: serde_json::Value =
            serde_json::from_str(&text(live.refresh(), "histograms/many/000001.json")).unwrap();
        let bucket = ["bucket_left", "bucket_right", "count"].map(|key| &document[0][key]);
        assert_eq!(bucket, [0.5, 1.0, 2.0]);
    }
}
