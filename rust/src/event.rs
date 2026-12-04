use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write;
use std::io;

use quick_protobuf::{BytesReader, Error, Result};

use crate::float_text::{Minifloat, Precision, shortest};
use crate::scalar::Dtype;
use crate::text::Strings;

#[path = "tensor_fallback.rs"]
mod fallback;

pub(crate) mod cache;
mod control;
mod schema;

pub(crate) use control::Control;

/// Nesting limit of messages and groups in one Event, as in Python's upb parser.
const MAX_DEPTH: u8 = 100;
const DT_STRING: u32 = 7;
pub(crate) const LARGE_TENSOR: usize = 1024;
const MAX_REPEATED_TENSOR_BYTES: usize = 1024;
const MAX_NUMPY_RANK: usize = 64;

pub(crate) struct Event<'a> {
    pub step: i64,
    pub wall_time: f64,
    pub control: Option<Control>,
    pub items: Vec<Item<'a>>,
    pub has_values: bool,
    metadata: MetadataHints<'a>,
}

pub(crate) enum Item<'a> {
    Graph {
        meta: bool,
        data: &'a [u8],
    },
    GraphSummary {
        kind: GraphKind,
        tag: &'a str,
        data: &'a [u8],
        value_ordinal: usize,
    },
    Scalar {
        tag: &'a str,
        value: Number,
        dtype: Dtype,
        /// TensorProto dtype of a narrow float source, such as bfloat16, or 0.
        narrow: u8,
    },
    Media {
        kind: Media,
        tag: &'a str,
        data: &'a [u8],
        sample: Option<(usize, usize)>,
        value_ordinal: usize,
    },
    Histogram {
        tag: &'a str,
        buckets: Vec<[f64; 3]>,
        /// TensorProto dtype of a float32, float16 or narrow float source, or 0.
        narrow: u8,
    },
    PrCurve {
        tag: &'a str,
        array: Array<'a>,
    },
    Tensor {
        tag: &'a str,
        array: Array<'a>,
    },
    Mesh {
        tag: String,
        part: crate::mesh::Part,
        array: Array<'a>,
    },
    Hparams(Cow<'a, [u8]>),
    Layout(Vec<u8>),
    Strings {
        tag: &'a str,
        kind: TextKind,
        array: Strings<'a>,
    },
    Fallback {
        tag: &'a str,
        plugin: Cow<'a, str>,
        json: Vec<u8>,
    },
}

pub(crate) enum TextKind {
    Text,
    Tensor,
    PrCurve,
}

pub(crate) enum GraphKind {
    Keras,
    Run { graph: bool, profile: bool },
}

impl GraphKind {
    fn plugin(name: &str) -> Option<Self> {
        let head = name.get(..6)?;
        if !head.eq_ignore_ascii_case("graph_") {
            return None;
        }
        let tail = &name[6..];
        if tail.eq_ignore_ascii_case("keras_model") {
            Some(Self::Keras)
        } else if tail.eq_ignore_ascii_case("run_metadata") {
            Some(Self::Run {
                graph: true,
                profile: true,
            })
        } else if tail.eq_ignore_ascii_case("run_metadata_graph") {
            Some(Self::Run {
                graph: true,
                profile: false,
            })
        } else if tail.eq_ignore_ascii_case("tagged_run_metadata") {
            Some(Self::Run {
                graph: false,
                profile: true,
            })
        } else {
            None
        }
    }

    fn enabled(&self, content: &[u8]) -> bool {
        content == b"1" || matches!(self, Self::Run { graph: false, .. })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Media {
    Image,
    Audio,
    Video,
    Embedded { packed_float: bool },
}

impl Media {
    fn plugin(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("images") {
            Some(Self::Image)
        } else if name.eq_ignore_ascii_case("audio") {
            Some(Self::Audio)
        } else if name.eq_ignore_ascii_case("videos") || name.eq_ignore_ascii_case("video") {
            Some(Self::Video)
        } else {
            None
        }
    }
}

fn media_item<'a>(
    kind: Media,
    tag: &'a str,
    data: &'a [u8],
    sample: Option<(usize, usize)>,
    ordinal: usize,
) -> Item<'a> {
    Item::Media {
        kind,
        tag,
        data,
        sample,
        value_ordinal: ordinal,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Number {
    Float(f64),
    Int(i64),
    Uint(u64),
    Bool(bool),
}

#[derive(Clone, Copy)]
pub(crate) enum Cell<'a> {
    Real(Number),
    Text(&'a str),
    Complex { real: f64, imag: f64, single: bool },
}

#[derive(Clone)]
pub(crate) struct Array<'a> {
    shape: Vec<u64>,
    dtype: u32,
    data: Cow<'a, [u8]>,
}

impl<'a> Array<'a> {
    pub(crate) fn dtype_name(&self) -> &'static str {
        numeric_dtype(self.dtype).unwrap().name
    }

    /// Name the source type in JSON: a narrow float widens to float32 for
    /// NPY, and a 2- or 4-bit integer to int8 or uint8.
    pub(crate) fn json_name(&self) -> &'static str {
        match self.dtype {
            14 => "bfloat16",
            29 => "int4",
            30 => "uint4",
            31 => "int2",
            32 => "uint2",
            dtype => Minifloat::of(dtype).map_or_else(|| self.dtype_name(), |format| format.name),
        }
    }

    pub(crate) fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub(crate) fn len(&self) -> usize {
        self.data.len() / numeric_dtype(self.dtype).unwrap().width
    }

    pub(crate) fn cell(&self, index: usize) -> Cell<'static> {
        let (real, imag, single) = match self.dtype {
            8 => {
                let bytes = &self.data[index * 8..][..8];
                let real = f32::from_le_bytes(bytes[..4].try_into().unwrap());
                let imag = f32::from_le_bytes(bytes[4..].try_into().unwrap());
                (f64::from(real), f64::from(imag), true)
            }
            18 => {
                let bytes = &self.data[index * 16..][..16];
                let real = f64::from_le_bytes(bytes[..8].try_into().unwrap());
                let imag = f64::from_le_bytes(bytes[8..].try_into().unwrap());
                (real, imag, false)
            }
            _ => return Cell::Real(self.number(index)),
        };
        Cell::Complex { real, imag, single }
    }

    /// Return a cell for text, with the shortest digits of its source type.
    pub(crate) fn text_cell(&self, index: usize) -> Cell<'static> {
        let precision = match self.dtype {
            1 | 8 => Precision::Single,
            14 => Precision::Brain,
            19 => Precision::Half,
            dtype => Minifloat::of(dtype).map_or(Precision::Double, Precision::Mini),
        };
        match self.cell(index) {
            Cell::Real(Number::Float(value)) => {
                Cell::Real(Number::Float(shortest(value, precision)))
            }
            Cell::Complex { real, imag, single } => Cell::Complex {
                real: shortest(real, precision),
                imag: shortest(imag, precision),
                single,
            },
            cell => cell,
        }
    }

    fn number(&self, index: usize) -> Number {
        let width = numeric_dtype(self.dtype).unwrap().width;
        let bytes = &self.data[index * width..(index + 1) * width];
        let mut raw = [0u8; 8];
        raw[..width].copy_from_slice(bytes);
        number(self.dtype, u64::from_le_bytes(raw))
    }

    pub(crate) fn npy(self) -> io::Result<Vec<u8>> {
        let mut out = npy_prefix(self.descr(), &self.shape, self.data.len())?;
        out.extend_from_slice(&self.data);
        Ok(out)
    }

    pub(crate) fn npy_header(&self) -> io::Result<Vec<u8>> {
        npy_header(self.descr(), &self.shape)
    }
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    pub(crate) fn into_bytes(self) -> Cow<'a, [u8]> {
        self.data
    }

    pub(crate) fn into_owned(self) -> Array<'static> {
        Array {
            shape: self.shape,
            dtype: self.dtype,
            data: Cow::Owned(self.data.into_owned()),
        }
    }

    fn descr(&self) -> &'static str {
        numeric_dtype(self.dtype).unwrap().npy
    }
}

fn npy_header(descr: &str, shape: &[u64]) -> io::Result<Vec<u8>> {
    npy_prefix(descr, shape, 0)
}

pub(crate) fn npy_prefix(
    descr: &str,
    shape: &[u64],
    payload_capacity: usize,
) -> io::Result<Vec<u8>> {
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (");
    for (index, dim) in shape.iter().enumerate() {
        if index != 0 {
            header.push_str(", ");
        }
        write!(header, "{dim}").expect("formatting a string");
    }
    if shape.len() == 1 {
        header.push(',');
    }
    header.push_str("), }");
    let padding = (16 - ((10 + header.len() + 1) % 16)) % 16;
    let header_len = u16::try_from(header.len() + padding + 1)
        .map_err(|_| invalid_data("NumPy header too large"))?;
    let mut out = Vec::with_capacity(10 + usize::from(header_len) + payload_capacity);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.resize(out.len() + padding, b' ');
    out.push(b'\n');
    Ok(out)
}

const LIMIT: &str = "the Event exceeds a decoding limit: ";

/// A wire-valid Event that this decoder will not index; the scan skips it.
fn limit(message: &str) -> Error {
    Error::Message(format!("{LIMIT}{message}"))
}

/// Why a record yields no Event.
#[derive(Debug)]
pub(crate) enum Failure {
    /// The record is not a valid Event protobuf, so the event file is corrupt.
    Invalid(Error),
    /// The record is a valid Event that this decoder cannot index; the scan skips it.
    Skipped(Error),
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) struct Wire<'a> {
    data: &'a [u8],
    reader: BytesReader,
}

impl<'a> Wire<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            reader: BytesReader::from_bytes(data),
        }
    }

    pub(crate) fn rest(&self) -> &'a [u8] {
        &self.data[self.data.len() - self.reader.len()..]
    }

    pub(crate) fn next(&mut self) -> Result<Option<u32>> {
        if self.reader.is_eof() {
            return Ok(None);
        }
        let tag = u32::try_from(self.varint()?).map_err(|_| Error::Varint)?;
        if tag >> 3 == 0 {
            return Err(Error::Message("invalid protobuf field number".into()));
        }
        Ok(Some(tag))
    }

    pub(crate) fn varint(&mut self) -> Result<u64> {
        self.reader.read_varint64(self.data)
    }

    fn fixed32(&mut self) -> Result<u32> {
        self.reader.read_fixed32(self.data)
    }

    fn fixed64(&mut self) -> Result<u64> {
        self.reader.read_fixed64(self.data)
    }

    pub(crate) fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = usize::try_from(self.varint()?).map_err(|_| Error::Varint)?;
        let rest = self.rest();
        let data = rest.get(..len).ok_or(Error::UnexpectedEndOfBuffer)?;
        *self = Self::new(&rest[len..]);
        Ok(data)
    }

    pub(crate) fn string(&mut self) -> Result<&'a str> {
        Ok(std::str::from_utf8(self.bytes()?)?)
    }

    pub(crate) fn skip(&mut self, tag: u32, depth: u8) -> Result<()> {
        match tag & 7 {
            0 => {
                self.varint()?;
            }
            1 => {
                self.fixed64()?;
            }
            2 => {
                self.bytes()?;
            }
            3 if depth < MAX_DEPTH => {
                let end = tag + 1;
                loop {
                    let field = self.next()?.ok_or(Error::UnexpectedEndOfBuffer)?;
                    if field == end {
                        break;
                    }
                    self.skip(field, depth + 1)?;
                }
            }
            5 => {
                self.fixed32()?;
            }
            wire => return Err(Error::UnknownWireType(wire as u8)),
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Binding<'a> {
    plugin: &'a str,
    content: &'a [u8],
}

#[derive(Clone, Default)]
struct OwnedBinding {
    plugin: String,
    content: Vec<u8>,
}

impl OwnedBinding {
    fn borrowed(&self) -> Binding<'_> {
        Binding {
            plugin: &self.plugin,
            content: &self.content,
        }
    }
}

struct MetadataHint<'a> {
    value: &'a [u8],
    tag: &'a str,
    explicit: Option<Binding<'a>>,
}

#[derive(Default)]
struct MetadataHints<'a> {
    first: Option<MetadataHint<'a>>,
    rest: Vec<MetadataHint<'a>>,
}

impl<'a> MetadataHints<'a> {
    fn push(&mut self, hint: MetadataHint<'a>) {
        if self.first.is_none() {
            self.first = Some(hint);
        } else {
            self.rest.push(hint);
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct RunMetadata(HashMap<String, OwnedBinding>);

impl RunMetadata {
    pub(crate) fn resolve<'a>(
        &mut self,
        data: &'a [u8],
        mut event: Event<'a>,
    ) -> Result<Event<'a>> {
        let hints = std::mem::take(&mut event.metadata);
        let mut pending = HashMap::new();
        let mut inherited = Vec::new();
        for hint in hints.first.into_iter().chain(hints.rest) {
            let binding = pending
                .get(hint.tag)
                .copied()
                .or_else(|| self.0.get(hint.tag).map(OwnedBinding::borrowed))
                .unwrap_or_default();
            if let Some(explicit) = hint.explicit {
                if explicit != binding {
                    pending.insert(hint.tag, explicit);
                }
            } else if binding != Binding::default() {
                inherited.push((hint.value, binding));
            }
        }
        if !inherited.is_empty() {
            event = decode_projection(data, Some(&inherited))?;
        }
        drop(inherited);
        for (tag, binding) in pending {
            if binding.plugin.is_empty() && binding.content.is_empty() {
                self.0.remove(tag);
            } else if let Some(previous) = self.0.get_mut(tag) {
                if previous.plugin != binding.plugin {
                    previous.plugin.clear();
                    previous.plugin.push_str(binding.plugin);
                }
                if previous.content != binding.content {
                    previous.content.clear();
                    previous.content.extend_from_slice(binding.content);
                }
            } else {
                self.0.insert(
                    tag.to_owned(),
                    OwnedBinding {
                        plugin: binding.plugin.to_owned(),
                        content: binding.content.to_vec(),
                    },
                );
            }
        }
        Ok(event)
    }
}

type Inherited<'frame, 'binding> = &'binding [(&'frame [u8], Binding<'binding>)];

#[derive(Default)]
enum EventPayload<'a> {
    #[default]
    None,
    Summary,
    Version(&'a str),
    Graph {
        meta: bool,
        data: &'a [u8],
    },
    Session(i32),
    Tagged {
        tag: &'a str,
        data: &'a [u8],
    },
}

pub(crate) fn decode(data: &[u8]) -> std::result::Result<Event<'_>, Failure> {
    schema::validate(data).map_err(Failure::Invalid)?;
    decode_projection(data, None).map_err(Failure::Skipped)
}

fn decode_projection<'a>(
    data: &'a [u8],
    mut inherited: Option<Inherited<'a, '_>>,
) -> Result<Event<'a>> {
    let mut wire = Wire::new(data);
    let mut ordinal = 0;
    let mut payload = EventPayload::None;
    let mut event = Event {
        step: 0,
        wall_time: 0.0,
        control: None,
        items: Vec::new(),
        has_values: false,
        metadata: MetadataHints::default(),
    };
    while let Some(tag) = wire.next()? {
        match tag {
            9 => event.wall_time = f64::from_bits(wire.fixed64()?),
            16 => event.step = wire.varint()? as i64,
            42 => {
                if !matches!(payload, EventPayload::Summary) {
                    event.items.clear();
                    event.metadata.first = None;
                    event.metadata.rest.clear();
                    ordinal = 0;
                    event.has_values = false;
                }
                summary(
                    wire.bytes()?,
                    &mut event.items,
                    &mut event.has_values,
                    &mut event.metadata,
                    &mut inherited,
                    &mut ordinal,
                )?;
                payload = EventPayload::Summary;
            }
            26 | 34 | 50 | 58 | 66 | 74 => {
                let data = wire.bytes()?;
                payload = match tag {
                    26 => EventPayload::Version(std::str::from_utf8(data)?),
                    34 | 74 => EventPayload::Graph {
                        meta: tag == 74,
                        data,
                    },
                    50 => {
                        control::validate_message(data)?;
                        EventPayload::None
                    }
                    58 => {
                        let status = match payload {
                            EventPayload::Session(status) => status,
                            _ => 0,
                        };
                        EventPayload::Session(control::session_status(data, status)?)
                    }
                    66 => {
                        let (tag, previous) = match payload {
                            EventPayload::Tagged { tag, data } => (tag, data),
                            _ => ("", &data[..0]),
                        };
                        tagged_metadata(data, tag, previous)?
                    }
                    _ => unreachable!(),
                };
                event.items.clear();
                event.metadata.first = None;
                event.metadata.rest.clear();
                ordinal = 0;
                event.has_values = false;
            }
            82 => control::validate_message(wire.bytes()?)?,
            _ => wire.skip(tag, 0)?,
        }
    }
    match payload {
        EventPayload::Summary => {}
        EventPayload::Version(text) => {
            event.control = Some(Control::Version(control::version(text)))
        }
        EventPayload::Session(1) => event.control = Some(Control::Start),
        EventPayload::Graph { meta, data } => event.items.push(Item::Graph { meta, data }),
        EventPayload::Tagged { tag, data } => {
            event.items.push(Item::GraphSummary {
                kind: GraphKind::Run {
                    graph: false,
                    profile: true,
                },
                tag,
                data,
                value_ordinal: 0,
            });
            event.has_values = true;
        }
        EventPayload::None | EventPayload::Session(_) => {}
    }
    Ok(event)
}

fn tagged_metadata<'a>(
    data: &'a [u8],
    mut tag: &'a str,
    mut payload: &'a [u8],
) -> Result<EventPayload<'a>> {
    let mut wire = Wire::new(data);
    while let Some(field) = wire.next()? {
        match field {
            10 => tag = wire.string()?,
            18 => payload = wire.bytes()?,
            _ => wire.skip(field, 0)?,
        }
    }
    Ok(EventPayload::Tagged { tag, data: payload })
}

fn summary<'a>(
    data: &'a [u8],
    items: &mut Vec<Item<'a>>,
    has_values: &mut bool,
    metadata: &mut MetadataHints<'a>,
    inherited: &mut Option<Inherited<'a, '_>>,
    ordinal: &mut usize,
) -> Result<()> {
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next()? {
        if tag == 10 {
            *has_values = true;
            value(wire.bytes()?, items, metadata, inherited, *ordinal)?;
            *ordinal += 1;
        } else {
            wire.skip(tag, 0)?;
        }
    }
    Ok(())
}

#[derive(Default)]
enum Value<'a> {
    #[default]
    Other,
    Scalar(Number),
    Image(Option<&'a [u8]>),
    Audio(Option<&'a [u8]>),
    Tensor,
    Histogram,
}

fn value<'a>(
    data: &'a [u8],
    items: &mut Vec<Item<'a>>,
    metadata: &mut MetadataHints<'a>,
    inherited: &mut Option<Inherited<'a, '_>>,
    ordinal: usize,
) -> Result<()> {
    let mut wire = Wire::new(data);
    let mut name = "";
    let mut node_name = "";
    let mut explicit = None;
    let mut active = Value::Other;
    let mut tensor = Tensor::default();
    let mut tensor_fields = &[][..];
    let mut histogram = LegacyHistogram::default();
    while !wire.reader.is_eof() {
        let field = wire.rest();
        match wire.next()?.ok_or(Error::UnexpectedEndOfBuffer)? {
            10 => name = wire.string()?,
            21 => active = Value::Scalar(Number::Float(f32::from_bits(wire.fixed32()?) as f64)),
            34 => {
                let image = encoded_blob(wire.bytes()?)?;
                if let Value::Image(current) = &mut active {
                    if image.is_some() {
                        *current = image;
                    }
                } else {
                    active = Value::Image(image);
                }
            }
            50 => {
                let audio = encoded_blob(wire.bytes()?)?;
                if let Value::Audio(current) = &mut active {
                    if audio.is_some() {
                        *current = audio;
                    }
                } else {
                    active = Value::Audio(audio);
                }
            }
            42 => {
                if !matches!(active, Value::Histogram) {
                    histogram = LegacyHistogram::default();
                }
                histogram.read(wire.bytes()?)?;
                active = Value::Histogram;
            }
            26 => {
                wire.bytes()?;
                active = Value::Other;
            }
            58 => node_name = wire.string()?,
            66 => {
                if !matches!(active, Value::Tensor) {
                    tensor = Tensor::default();
                    tensor_fields = field;
                }
                tensor.read(wire.bytes()?)?;
                active = Value::Tensor;
            }
            74 => read_metadata(wire.bytes()?, &mut explicit)?,
            tag => wire.skip(tag, 0)?,
        }
    }
    let has_tensor = matches!(active, Value::Tensor);
    if name.is_empty() && has_tensor {
        name = node_name;
    }
    let mut bound = None;
    if let Some(replay) = inherited {
        if let Some(((value, binding), rest)) = replay.split_first() {
            if std::ptr::eq(data, *value) {
                bound = Some(*binding);
                *replay = rest;
            }
        }
    } else {
        metadata.push(MetadataHint {
            value: data,
            tag: name,
            explicit,
        });
    }
    let Binding {
        plugin,
        content: plugin_content,
    } = explicit.or(bound).unwrap_or_default();
    if plugin.eq_ignore_ascii_case("hparams") || plugin.eq_ignore_ascii_case("hparams_keras") {
        let scalar = match active {
            Value::Scalar(value) => Some((value, Dtype::F32, 0)),
            Value::Tensor => tensor
                .scalar()
                .map(|(value, dtype)| (value, dtype, tensor.narrow())),
            _ => None,
        };
        if let Some((value, dtype, narrow)) = scalar {
            items.push(Item::Scalar {
                tag: name,
                value,
                dtype,
                narrow,
            });
        }
        items.push(Item::Hparams(match explicit {
            Some(binding) => Cow::Borrowed(binding.content),
            None => Cow::Owned(plugin_content.to_vec()),
        }));
        return Ok(());
    }
    let before = items.len();
    let scalar = if has_tensor { tensor.scalar() } else { None };
    if let Some((value, dtype)) = scalar {
        items.push(Item::Scalar {
            tag: name,
            value,
            dtype,
            narrow: tensor.narrow(),
        });
    }
    if plugin.eq_ignore_ascii_case("custom_scalars") {
        if !matches!(active, Value::Tensor) || tensor.strings == 0 {
            return Ok(());
        }
        let mut parsed = None;
        tensor.samples(tensor_fields, |_, data| {
            if parsed.is_none() {
                parsed = crate::custom_scalars::parse(data);
            }
        })?;
        if let Some(layout) = parsed {
            items.push(Item::Layout(layout));
        }
        return Ok(());
    }
    if plugin.eq_ignore_ascii_case("mesh") || plugin.eq_ignore_ascii_case("meshes") {
        if !matches!(active, Value::Tensor) {
            return Ok(());
        }
        let Some((tag, part)) = crate::mesh::Part::parse(plugin_content, name) else {
            return Ok(());
        };
        if let Some(array) = tensor.array(tensor_fields, false)? {
            items.push(Item::Mesh { tag, part, array });
        }
        return Ok(());
    }
    match active {
        Value::Scalar(value) => {
            items.push(Item::Scalar {
                tag: name,
                value,
                dtype: Dtype::F32,
                narrow: 0,
            });
        }
        Value::Image(Some(data)) | Value::Audio(Some(data)) if !data.is_empty() => {
            let kind = if matches!(active, Value::Image(_)) {
                Media::Image
            } else {
                Media::Audio
            };
            items.push(media_item(kind, name, data, None, ordinal));
        }
        Value::Tensor
            if tensor.dtype == DT_STRING || Media::plugin(plugin) == Some(Media::Video) =>
        {
            if let Some(data) = tensor.first_string {
                if let Some(kind) =
                    GraphKind::plugin(plugin).filter(|kind| kind.enabled(plugin_content))
                {
                    items.push(Item::GraphSummary {
                        kind,
                        tag: name,
                        data,
                        value_ordinal: ordinal,
                    });
                    return Ok(());
                }
            }
            let kind = Media::plugin(plugin).or_else(|| {
                (plugin.is_empty()
                    && tensor.content.is_empty()
                    && tensor.strings >= 3
                    && !tensor.not_image_envelope)
                    .then_some(Media::Image)
            });
            if let Some(kind) = kind {
                if tensor.media(tensor_fields, kind, name, ordinal, items)? {
                    return Ok(());
                }
            } else if let Some(kind) = match plugin {
                name if tensor_plugin(name) => Some(TextKind::Tensor),
                name if name.eq_ignore_ascii_case("pr_curve")
                    || name.eq_ignore_ascii_case("pr_curves") =>
                {
                    Some(TextKind::PrCurve)
                }
                "" if tensor.strings > 0 => Some(TextKind::Text),
                name if name.eq_ignore_ascii_case("text") && tensor.strings > 0 => {
                    Some(TextKind::Text)
                }
                _ => None,
            } {
                let array = tensor.string_array(tensor_fields)?;
                if let Some(array) =
                    array.filter(|array| !matches!(kind, TextKind::PrCurve) || array.len() != 0)
                {
                    items.push(Item::Strings {
                        tag: name,
                        kind,
                        array,
                    });
                }
            }
        }
        Value::Tensor if plugin.eq_ignore_ascii_case("scalars") => {}
        Value::Histogram => {
            items.push(Item::Histogram {
                tag: name,
                buckets: histogram.buckets(),
                narrow: 0,
            });
        }
        Value::Tensor if plugin.eq_ignore_ascii_case("histograms") => {
            if let Some(buckets) = tensor.histogram(tensor_fields)? {
                items.push(Item::Histogram {
                    tag: name,
                    buckets,
                    narrow: tensor.widened(),
                });
            }
        }
        Value::Tensor
            if plugin.eq_ignore_ascii_case("pr_curves")
                || plugin.eq_ignore_ascii_case("pr_curve") =>
        {
            if let Some(array) = tensor.array(tensor_fields, true)? {
                items.push(Item::PrCurve { tag: name, array });
            }
        }
        Value::Tensor if (plugin.is_empty() && scalar.is_none()) || tensor_plugin(plugin) => {
            if let Some(array) = tensor.array(tensor_fields, false)? {
                items.push(Item::Tensor { tag: name, array });
            }
        }
        _ => {}
    }
    let typed = ((matches!(active, Value::Scalar(_)) || scalar.is_some())
        && (plugin.is_empty() || plugin.eq_ignore_ascii_case("scalars")))
        || items[before..]
            .iter()
            .any(|item| !matches!(item, Item::Scalar { .. }));
    if has_tensor {
        tensor.embedded(tensor_fields, plugin, name, ordinal, items)?;
    }
    if !typed {
        let plugin = match plugin {
            "" if has_tensor && tensor.dtype != DT_STRING => "tensors",
            "" if has_tensor && tensor.strings != 0 => "text",
            "" => return Ok(()),
            plugin => plugin,
        };
        let json = fallback::render(tensor_fields, name, plugin, plugin_content, has_tensor)?;
        items.push(Item::Fallback {
            tag: name,
            plugin: match explicit {
                Some(binding) if !binding.plugin.is_empty() => Cow::Borrowed(binding.plugin),
                _ if bound.is_some_and(|binding| !binding.plugin.is_empty()) => {
                    Cow::Owned(plugin.to_owned())
                }
                _ => Cow::Borrowed(match plugin {
                    "text" => "text",
                    _ => "tensors",
                }),
            },
            json,
        });
    }
    Ok(())
}

fn tensor_plugin(plugin: &str) -> bool {
    plugin.eq_ignore_ascii_case("tensors") || plugin.eq_ignore_ascii_case("tensor")
}

pub(crate) fn plugin_tab(plugin: &str) -> &'static str {
    [
        ("custom_scalars", "custom_scalars"),
        ("histograms", "histograms"),
        ("hparams", "hparams"),
        ("hparams_keras", "hparams"),
        ("mesh", "meshes"),
        ("meshes", "meshes"),
        ("pr_curve", "pr_curves"),
        ("pr_curves", "pr_curves"),
        ("profile", "profile"),
        ("projector", "projector"),
        ("scalars", "scalars"),
        ("tensor", "tensors"),
        ("tensors", "tensors"),
        ("text", "text"),
        ("video", "videos"),
        ("videos", "videos"),
    ]
    .into_iter()
    .find(|(name, _)| plugin.eq_ignore_ascii_case(name))
    .map_or("plugins", |(_, tab)| tab)
}

fn encoded_blob(data: &[u8]) -> Result<Option<&[u8]>> {
    let mut wire = Wire::new(data);
    let mut image = None;
    while let Some(tag) = wire.next()? {
        if tag == 34 {
            image = Some(wire.bytes()?);
        } else {
            wire.skip(tag, 0)?;
        }
    }
    Ok(image)
}

fn read_metadata<'a>(data: &'a [u8], explicit: &mut Option<Binding<'a>>) -> Result<()> {
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next()? {
        match tag {
            10 => {
                let mut fields = Wire::new(wire.bytes()?);
                let mut binding = Binding::default();
                while let Some(field) = fields.next()? {
                    match field {
                        10 => binding.plugin = fields.string()?,
                        18 => binding.content = fields.bytes()?,
                        _ => fields.skip(field, 0)?,
                    }
                }
                *explicit = Some(binding);
            }
            18 | 26 => {
                wire.string()?;
            }
            _ => wire.skip(tag, 0)?,
        }
    }
    Ok(())
}

#[derive(Default)]
struct LegacyHistogram {
    min: f64,
    max: f64,
    limits: Vec<f64>,
    counts: Vec<f64>,
}

impl LegacyHistogram {
    fn read(&mut self, data: &[u8]) -> Result<()> {
        let mut wire = Wire::new(data);
        while let Some(tag) = wire.next()? {
            match tag {
                9 => self.min = f64::from_bits(wire.fixed64()?),
                17 => self.max = f64::from_bits(wire.fixed64()?),
                49 => self.add_double(f64::from_bits(wire.fixed64()?), false),
                50 => self.read_doubles(wire.bytes()?, false)?,
                57 => self.add_double(f64::from_bits(wire.fixed64()?), true),
                58 => self.read_doubles(wire.bytes()?, true)?,
                _ => wire.skip(tag, 0)?,
            }
        }
        Ok(())
    }

    fn read_doubles(&mut self, data: &[u8], counts: bool) -> Result<()> {
        let values = if counts {
            &mut self.counts
        } else {
            &mut self.limits
        };
        if data.len() % 8 != 0 {
            return Err(Error::UnexpectedEndOfBuffer);
        }
        let mut wire = Wire::new(data);
        while !wire.reader.is_eof() {
            values.push(f64::from_bits(wire.fixed64()?));
        }
        Ok(())
    }
    fn add_double(&mut self, value: f64, counts: bool) {
        if counts {
            self.counts.push(value);
        } else {
            self.limits.push(value);
        }
    }

    fn buckets(&self) -> Vec<[f64; 3]> {
        let Some(start) = self.counts.iter().position(|count| *count > 0.0) else {
            return Vec::new();
        };
        let end = self.counts.iter().rposition(|count| *count > 0.0).unwrap();
        let inner_count = (end - start).min(self.limits.len().saturating_sub(start));
        let full_count = (end - start + 1).min(inner_count + 1);
        let mut buckets = Vec::with_capacity(full_count);
        for offset in 0..full_count {
            buckets.push([
                if offset == 0 {
                    self.min
                } else {
                    self.limits[start + offset - 1]
                },
                if offset == inner_count {
                    self.max
                } else {
                    self.limits[start + offset]
                },
                self.counts[start + offset],
            ]);
        }
        buckets
    }
}

#[derive(Default)]
struct Shape {
    rank: usize,
    first: u64,
    second: u64,
    rest: Vec<u64>,
    not_singleton: bool,
    unknown_rank: bool,
}

impl Shape {
    fn read(&mut self, data: &[u8]) -> Result<()> {
        let mut wire = Wire::new(data);
        while let Some(tag) = wire.next()? {
            match tag {
                18 => {
                    let mut dim = Wire::new(wire.bytes()?);
                    let mut size = 0;
                    while let Some(field) = dim.next()? {
                        match field {
                            8 => size = dim.varint()?,
                            18 => {
                                dim.string()?;
                            }
                            _ => dim.skip(field, 0)?,
                        }
                    }
                    match self.rank {
                        0 => self.first = size,
                        1 => self.second = size,
                        rank if rank < MAX_NUMPY_RANK => self.rest.push(size),
                        _ => {}
                    }
                    self.rank += 1;
                    self.not_singleton |= size != 1;
                }
                24 => self.unknown_rank = wire.varint()? != 0,
                _ => wire.skip(tag, 0)?,
            }
        }
        Ok(())
    }

    fn dimensions(&self) -> impl Iterator<Item = u64> + '_ {
        [self.first, self.second]
            .into_iter()
            .take(self.rank.min(2))
            .chain(self.rest.iter().copied())
    }
}

#[derive(Clone, Copy, Default)]
struct Repeated {
    first: u64,
    count: usize,
}

impl Repeated {
    fn add(&mut self, raw: u64, count: usize) {
        if self.count == 0 {
            self.first = raw;
        }
        self.count = self.count.saturating_add(count).min(2);
    }

    fn read_packed(&mut self, data: &[u8], encoding: u32) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let mut wire = Wire::new(data);
        let width = match encoding {
            1 => 8,
            5 => 4,
            _ => 0,
        };
        if width == 0 {
            while !wire.reader.is_eof() {
                self.add(wire.varint()?, 1);
            }
        } else {
            if data.len() % width != 0 {
                return Err(Error::UnexpectedEndOfBuffer);
            }
            let first = if width == 4 {
                u64::from(wire.fixed32()?)
            } else {
                wire.fixed64()?
            };
            self.add(first, data.len() / width);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Tensor<'a> {
    dtype: u32,
    content: &'a [u8],
    float8: &'a [u8],
    shape: Shape,
    numbers: [Repeated; 8],
    first_string: Option<&'a [u8]>,
    strings: usize,
    not_image_envelope: bool,
    other_numbers: bool,
}

impl<'a> Tensor<'a> {
    fn read(&mut self, data: &'a [u8]) -> Result<()> {
        let mut wire = Wire::new(data);
        while let Some(tag) = wire.next()? {
            match tag {
                8 => self.dtype = wire.varint()? as u32,
                18 => self.shape.read(wire.bytes()?)?,
                34 => self.content = wire.bytes()?,
                66 => {
                    let data = wire.bytes()?;
                    if self.strings == 0 {
                        self.first_string = Some(data);
                    }
                    if self.strings < 2 {
                        self.not_image_envelope |= !dimension(data);
                    } else {
                        self.not_image_envelope |= !image_signature(data);
                    }
                    self.strings += 1;
                }
                146 => {
                    self.float8 = wire.bytes()?;
                    self.other_numbers |= !self.float8.is_empty();
                }
                90 | 98 | 114 | 122 => {
                    self.other_numbers |= !wire.bytes()?.is_empty();
                }
                88 | 96 => {
                    self.other_numbers = true;
                    wire.varint()?;
                }
                93 => {
                    self.other_numbers = true;
                    wire.fixed32()?;
                }
                97 => {
                    self.other_numbers = true;
                    wire.fixed64()?;
                }
                _ => {
                    let (index, encoding) = match tag >> 3 {
                        5 => (0, 5),
                        6 => (1, 1),
                        7 => (2, 0),
                        10 => (3, 0),
                        11 => (4, 0),
                        13 => (5, 0),
                        16 => (6, 0),
                        17 => (7, 0),
                        _ => {
                            wire.skip(tag, 0)?;
                            continue;
                        }
                    };
                    let number = &mut self.numbers[index];
                    match tag & 7 {
                        2 => number.read_packed(wire.bytes()?, encoding)?,
                        0 if encoding == 0 => number.add(wire.varint()?, 1),
                        1 if encoding == 1 => number.add(wire.fixed64()?, 1),
                        5 if encoding == 5 => number.add(u64::from(wire.fixed32()?), 1),
                        _ => wire.skip(tag, 0)?,
                    }
                }
            }
        }
        Ok(())
    }

    fn string_array(&self, fields: &'a [u8]) -> Result<Option<Strings<'a>>> {
        if self.shape.unknown_rank || self.shape.rank > MAX_NUMPY_RANK {
            return Ok(None);
        }
        let mut raw = Vec::with_capacity(self.strings);
        let mut outer = Wire::new(fields);
        while let Some(tag) = outer.next()? {
            if tag != 66 {
                outer.skip(tag, 0)?;
                continue;
            }
            let mut tensor = Wire::new(outer.bytes()?);
            while let Some(tag) = tensor.next()? {
                if tag == 66 {
                    raw.push(tensor.bytes()?);
                } else {
                    tensor.skip(tag, 0)?;
                }
            }
        }
        Ok(Strings::new(self.shape.dimensions().collect(), raw))
    }

    fn array(&self, fields: &'a [u8], nonempty: bool) -> Result<Option<Array<'a>>> {
        let Some(spec) = numeric_dtype(self.dtype) else {
            return Ok(None);
        };
        if self.shape.unknown_rank || self.shape.rank > MAX_NUMPY_RANK {
            return Ok(None);
        }
        let mut nonzero_bytes = spec.width;
        let mut empty = false;
        for dim in self.shape.dimensions() {
            if dim == 0 {
                empty = true;
            } else {
                let Some(bytes) = usize::try_from(dim)
                    .ok()
                    .and_then(|dim| nonzero_bytes.checked_mul(dim))
                    .filter(|&bytes| bytes <= isize::MAX as usize)
                else {
                    return Ok(None);
                };
                nonzero_bytes = bytes;
            }
        }
        let byte_count = if empty { 0 } else { nonzero_bytes };
        let count = byte_count / spec.width;
        if nonempty && count == 0 {
            return Ok(None);
        }
        let data = if !self.content.is_empty() {
            if self.content.len() != count * spec.source_width {
                return Ok(None);
            }
            if self.dtype == 14 {
                let mut data = Vec::with_capacity(byte_count);
                for bits in self.content.chunks_exact(2) {
                    data.extend_from_slice(&[0, 0, bits[0], bits[1]]);
                }
                Cow::Owned(data)
            } else if let Some(format) = Minifloat::of(self.dtype) {
                Cow::Owned(widen(format, self.content))
            } else if let Some(low) = LowBits::of(self.dtype) {
                Cow::Owned(self.content.iter().map(|&byte| low.keep(byte)).collect())
            } else {
                Cow::Borrowed(self.content)
            }
        } else if let Some(format) = Minifloat::of(self.dtype) {
            let Some(bytes) = filled(self.float8, count) else {
                return Ok(None);
            };
            Cow::Owned(widen(format, &bytes))
        } else {
            let Some(data) = self.repeated_array(fields, spec, byte_count)? else {
                return Ok(None);
            };
            Cow::Owned(data)
        };
        Ok(Some(Array {
            shape: self.shape.dimensions().collect(),
            dtype: self.dtype,
            data,
        }))
    }

    fn repeated_array(
        &self,
        fields: &'a [u8],
        spec: NumericDtype,
        byte_count: usize,
    ) -> Result<Option<Vec<u8>>> {
        let (field_number, encoding) = spec.repeated;
        let mut data = Vec::new();
        let limit = byte_count.max(spec.width);
        let mut outer = Wire::new(fields);
        while let Some(tag) = outer.next()? {
            if tag != 66 {
                outer.skip(tag, 0)?;
                continue;
            }
            let mut tensor = Wire::new(outer.bytes()?);
            while let Some(field) = tensor.next()? {
                if field >> 3 != field_number {
                    tensor.skip(field, 0)?;
                    continue;
                }
                let wire_type = field & 7;
                if wire_type == 2 && encoding != 0 {
                    let packed = tensor.bytes()?;
                    let width = if encoding == 5 { 4 } else { 8 };
                    if packed.len() % width != 0 {
                        return Err(Error::UnexpectedEndOfBuffer);
                    }
                    if packed.len() > limit - data.len() {
                        return Ok(None);
                    }
                    data.extend_from_slice(packed);
                } else if wire_type == 2 || wire_type == encoding {
                    let mut push = |raw: u64| {
                        let width = match (self.dtype, encoding) {
                            (_, 5) => 4,
                            (_, 1) => 8,
                            _ => spec.width,
                        };
                        if width > limit - data.len() || !fits_repeated(self.dtype, raw) {
                            return false;
                        }
                        let raw = match self.dtype {
                            10 => u64::from(raw != 0),
                            14 => raw << 16,
                            _ => raw,
                        };
                        data.extend_from_slice(&raw.to_le_bytes()[..width]);
                        true
                    };
                    if wire_type == 2 {
                        let mut packed = Wire::new(tensor.bytes()?);
                        while !packed.reader.is_eof() {
                            if !push(packed.varint()?) {
                                return Ok(None);
                            }
                        }
                    } else {
                        let raw = match encoding {
                            1 => tensor.fixed64()?,
                            5 => u64::from(tensor.fixed32()?),
                            _ => tensor.varint()?,
                        };
                        if !push(raw) {
                            return Ok(None);
                        }
                    }
                } else {
                    tensor.skip(field, 0)?;
                }
            }
        }
        if byte_count == 0 {
            return if data.is_empty() || data.len() == spec.width {
                Ok(Some(Vec::new()))
            } else {
                Ok(None)
            };
        }
        if data.len() == byte_count {
            return Ok(Some(data));
        }
        if data.len() != spec.width || byte_count > MAX_REPEATED_TENSOR_BYTES {
            return Ok(None);
        }
        data.reserve_exact(byte_count - data.len());
        while data.len() < byte_count {
            let bytes = data.len().min(byte_count - data.len());
            data.extend_from_within(..bytes);
        }
        Ok(Some(data))
    }

    fn narrow(&self) -> u8 {
        Precision::narrow(self.dtype).map_or(0, |_| self.dtype as u8)
    }

    fn widened(&self) -> u8 {
        Precision::widened(self.dtype).map_or(0, |_| self.dtype as u8)
    }

    fn scalar(&self) -> Option<(Number, Dtype)> {
        if self.shape.unknown_rank || self.shape.not_singleton || self.shape.rank > MAX_NUMPY_RANK {
            return None;
        }
        if let Some(format) = Minifloat::of(self.dtype) {
            let raw = if self.content.is_empty() {
                self.float8
            } else {
                self.content
            };
            let &[pattern] = raw else {
                return None;
            };
            let value = Number::Float(f64::from(format.value(pattern)));
            return Some((value, Dtype::tensor(self.dtype)?));
        }
        let (index, width) = match self.dtype {
            1 => (0, 4),
            2 => (1, 8),
            3 | 13 => (2, 4),
            4 | 12 => (2, 1),
            5 | 15 | 16 | 17 => (2, 2),
            6 | 11 | 29..=32 => (2, 1),
            9 => (3, 8),
            10 => (4, 1),
            14 | 19 => (5, 2),
            22 => (6, 4),
            23 => (7, 8),
            _ => return None,
        };
        let raw = if self.content.is_empty() {
            let repeated = self.numbers[index];
            if repeated.count != 1 || !fits_repeated(self.dtype, repeated.first) {
                return None;
            }
            repeated.first
        } else {
            if self.content.len() != width {
                return None;
            }
            let mut raw = [0; 8];
            raw[..width].copy_from_slice(self.content);
            u64::from_le_bytes(raw)
        };
        let value = match self.dtype {
            1 => Number::Float(f32::from_bits(raw as u32) as f64),
            2 => Number::Float(f64::from_bits(raw)),
            3 | 13 => Number::Int(raw as i32 as i64),
            4 | 12 => Number::Uint(raw as u8 as u64),
            5 | 15 => Number::Int(raw as i16 as i64),
            6 | 11 => Number::Int(raw as i8 as i64),
            9 => Number::Int(raw as i64),
            10 => Number::Bool(raw != 0),
            14 => Number::Float(f32::from_bits(u32::from(raw as u16) << 16) as f64),
            16 | 17 => Number::Uint(raw as u16 as u64),
            19 => Number::Float(half(raw as u16)),
            22 => Number::Uint(raw as u32 as u64),
            23 => Number::Uint(raw),
            29..=32 => number(
                self.dtype,
                u64::from(LowBits::of(self.dtype)?.keep(raw as u8)),
            ),
            _ => unreachable!(),
        };
        Some((value, Dtype::tensor(self.dtype)?))
    }
    fn histogram(&self, fields: &'a [u8]) -> Result<Option<Vec<[f64; 3]>>> {
        if self.shape.unknown_rank || self.shape.rank != 2 || self.shape.second != 3 {
            return Ok(None);
        }
        let (field, wire_type, width) = match self.dtype {
            1 => (5, 5, 4),
            2 => (6, 1, 8),
            3 | 13 => (7, 0, 4),
            4 | 12 | 6 | 11 | 29..=32 => (7, 0, 1),
            5 | 15 | 16 | 17 => (7, 0, 2),
            9 => (10, 0, 8),
            14 | 19 => (13, 0, 2),
            22 => (16, 0, 4),
            23 => (17, 0, 8),
            24..=28 | 33 | 34 => (18, 2, 1),
            _ => return Ok(None),
        };
        let narrow = Minifloat::of(self.dtype);
        let low = LowBits::of(self.dtype);
        let elements = usize::try_from(self.shape.first)
            .ok()
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| limit("invalid histogram tensor shape"))?;
        let bytes = elements
            .checked_mul(width)
            .ok_or_else(|| limit("invalid histogram tensor size"))?;
        let mut values = Vec::new();
        if self.content.is_empty() {
            let mut wire = Wire::new(fields);
            while let Some(tag) = wire.next()? {
                if tag >> 3 != 8 {
                    wire.skip(tag, 0)?;
                    continue;
                }
                let mut tensor = Wire::new(wire.bytes()?);
                while let Some(tag) = tensor.next()? {
                    if tag >> 3 != field {
                        tensor.skip(tag, 0)?;
                        continue;
                    }
                    match tag & 7 {
                        2 if narrow.is_some() => {
                            values.clear();
                            values.extend(tensor.bytes()?.iter().map(|&byte| u64::from(byte)));
                        }
                        2 => {
                            let packed = tensor.bytes()?;
                            if wire_type == 1 || wire_type == 5 {
                                let item_width = if wire_type == 5 { 4 } else { 8 };
                                if packed.len() % item_width != 0 {
                                    return Ok(None);
                                }
                                let mut packed_wire = Wire::new(packed);
                                while !packed_wire.reader.is_eof() {
                                    values.push(if item_width == 4 {
                                        u64::from(packed_wire.fixed32()?)
                                    } else {
                                        packed_wire.fixed64()?
                                    });
                                    if values.len() > elements.max(1) {
                                        return Ok(None);
                                    }
                                }
                            } else {
                                let mut packed_wire = Wire::new(packed);
                                while !packed_wire.reader.is_eof() {
                                    values.push(packed_wire.varint()?);
                                    if values.len() > elements.max(1) {
                                        return Ok(None);
                                    }
                                }
                            }
                        }
                        0 if wire_type == 0 => {
                            values.push(tensor.varint()?);
                            if values.len() > elements.max(1) {
                                return Ok(None);
                            }
                        }
                        1 if wire_type == 1 => {
                            values.push(tensor.fixed64()?);
                            if values.len() > elements.max(1) {
                                return Ok(None);
                            }
                        }
                        5 if wire_type == 5 => {
                            values.push(u64::from(tensor.fixed32()?));
                            if values.len() > elements.max(1) {
                                return Ok(None);
                            }
                        }
                        _ => tensor.skip(tag, 0)?,
                    }
                }
            }
            if values.len() == 1 && elements != 1 {
                let broadcast_width = if self.dtype == 14 || narrow.is_some() {
                    4
                } else {
                    width
                };
                let Some(broadcast_size) = elements.checked_mul(broadcast_width) else {
                    return Ok(None);
                };
                if broadcast_size > MAX_REPEATED_TENSOR_BYTES {
                    return Ok(None);
                }
                values.resize(elements, values[0]);
            }
            if values.len() != elements {
                return Ok(None);
            }
            let fits = match self.dtype {
                4 | 12 => values
                    .iter()
                    .all(|raw| (0..=u8::MAX as i32).contains(&(*raw as i32))),
                5 | 15 => values
                    .iter()
                    .all(|raw| (i16::MIN as i32..=i16::MAX as i32).contains(&(*raw as i32))),
                6 | 11 => values
                    .iter()
                    .all(|raw| (i8::MIN as i32..=i8::MAX as i32).contains(&(*raw as i32))),
                14 | 16 | 17 | 19 => values
                    .iter()
                    .all(|raw| (0..=u16::MAX as i32).contains(&(*raw as i32))),
                22 => values.iter().all(|raw| *raw <= u32::MAX as u64),
                29..=32 => values.iter().all(|&raw| fits_repeated(self.dtype, raw)),
                _ => true,
            };
            if !fits {
                return Ok(None);
            }
        } else if self.content.len() != bytes {
            return Ok(None);
        }
        let get = |index: usize| -> u64 {
            if self.content.is_empty() {
                values[index]
            } else {
                let start = index * width;
                let mut raw = [0u8; 8];
                raw[..width].copy_from_slice(&self.content[start..start + width]);
                u64::from_le_bytes(raw)
            }
        };
        let mut buckets = Vec::with_capacity(self.shape.first as usize);
        for row in 0..self.shape.first as usize {
            let mut bucket = [0.0; 3];
            for (col, value) in bucket.iter_mut().enumerate() {
                let raw = get(row * 3 + col);
                *value = match self.dtype {
                    1 => f32::from_bits(raw as u32) as f64,
                    2 => f64::from_bits(raw),
                    3 | 13 => raw as u32 as i32 as f64,
                    4 | 12 => raw as u8 as f64,
                    5 | 15 => raw as u16 as i16 as f64,
                    6 | 11 => raw as u8 as i8 as f64,
                    9 => raw as i64 as f64,
                    14 => f32::from_bits((raw as u32) << 16) as f64,
                    16 | 17 => raw as u16 as f64,
                    19 => half(raw as u16),
                    22 => raw as u32 as f64,
                    23 => raw as f64,
                    _ => match (narrow, low) {
                        (Some(format), _) => f64::from(format.value(raw as u8)),
                        (_, Some(low)) => f64::from(low.value(raw as u8)),
                        _ => unreachable!(),
                    },
                };
            }
            buckets.push(bucket);
        }
        Ok(Some(buckets))
    }

    fn embedded(
        &self,
        fields: &'a [u8],
        plugin: &str,
        name: &'a str,
        ordinal: usize,
        items: &mut Vec<Item<'a>>,
    ) -> Result<()> {
        if (self.strings == 0 && self.content.len() < LARGE_TENSOR && self.dtype != 4)
            || Media::plugin(plugin).is_some()
            || GraphKind::plugin(plugin).is_some()
            || !matches!(plugin_tab(plugin), "plugins" | "tensors")
        {
            return Ok(());
        }
        if self.content.is_empty() {
            self.samples(fields, |index, data| {
                items.push(media_item(
                    Media::Embedded {
                        packed_float: false,
                    },
                    name,
                    data,
                    (self.strings > 1).then_some((index, self.strings)),
                    ordinal,
                ));
            })?;
        } else {
            let packed_float = self.dtype == 1
                && self.strings == 0
                && (1..=MAX_NUMPY_RANK).contains(&self.shape.rank)
                && !self.shape.unknown_rank
                && !self.other_numbers
                && self.numbers.iter().all(|r| r.count == 0)
                && self.shape.dimensions().try_fold(4u64, u64::checked_mul)
                    == Some(self.content.len() as u64);
            items.push(media_item(
                Media::Embedded { packed_float },
                name,
                self.content,
                None,
                ordinal,
            ));
        }
        Ok(())
    }

    fn media(
        &self,
        fields: &'a [u8],
        kind: Media,
        name: &'a str,
        ordinal: usize,
        items: &mut Vec<Item<'a>>,
    ) -> Result<bool> {
        let vector = !self.shape.unknown_rank
            && self.shape.rank == 1
            && self.shape.first == self.strings as u64;
        let (skip, stride) = match kind {
            Media::Image if vector && self.strings >= 2 => (2, 1),
            Media::Audio if vector => (0, 1),
            Media::Audio
                if !self.shape.unknown_rank
                    && self.shape.rank == 2
                    && self.shape.second == 2
                    && self.shape.first.checked_mul(2) == Some(self.strings as u64) =>
            {
                (0, 2)
            }
            Media::Video if !self.content.is_empty() => {
                items.push(media_item(kind, name, self.content, None, ordinal));
                return Ok(true);
            }
            Media::Video => (0, 1),
            _ => return Ok(false),
        };
        let total = (self.strings - skip) / stride;
        if total == 0 {
            return Ok(kind != Media::Video);
        }
        self.samples(fields, |index, data| {
            if index >= skip && (index - skip) % stride == 0 {
                let sample = (total > 1).then_some(((index - skip) / stride, total));
                items.push(media_item(kind, name, data, sample, ordinal));
            }
        })?;
        Ok(true)
    }

    fn samples(&self, fields: &'a [u8], mut sample: impl FnMut(usize, &'a [u8])) -> Result<()> {
        let mut values = Wire::new(fields);
        let mut index = 0;
        while let Some(tag) = values.next()? {
            if tag != 66 {
                values.skip(tag, 0)?;
                continue;
            }
            let mut tensor = Wire::new(values.bytes()?);
            while let Some(field) = tensor.next()? {
                if field != 66 {
                    tensor.skip(field, 0)?;
                    continue;
                }
                sample(index, tensor.bytes()?);
                index += 1;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct NumericDtype {
    width: usize,
    source_width: usize,
    npy: &'static str,
    name: &'static str,
    repeated: (u32, u32),
}

fn numeric_dtype(dtype: u32) -> Option<NumericDtype> {
    let (width, source_width, npy, name, repeated) = match dtype {
        1 => (4, 4, "<f4", "float32", (5, 5)),
        2 => (8, 8, "<f8", "float64", (6, 1)),
        3 | 13 => (4, 4, "<i4", "int32", (7, 0)),
        4 | 12 => (1, 1, "|u1", "uint8", (7, 0)),
        5 | 15 => (2, 2, "<i2", "int16", (7, 0)),
        6 | 11 => (1, 1, "|i1", "int8", (7, 0)),
        8 => (8, 8, "<c8", "complex64", (9, 5)),
        9 => (8, 8, "<i8", "int64", (10, 0)),
        10 => (1, 1, "|b1", "bool", (11, 0)),
        14 => (4, 2, "<f4", "float32", (13, 0)),
        16 | 17 => (2, 2, "<u2", "uint16", (7, 0)),
        18 => (16, 16, "<c16", "complex128", (12, 1)),
        19 => (2, 2, "<f2", "float16", (13, 0)),
        22 => (4, 4, "<u4", "uint32", (16, 0)),
        23 => (8, 8, "<u8", "uint64", (17, 0)),
        24..=28 | 33 | 34 => (4, 1, "<f4", "float32", (18, 2)),
        29 | 31 => (1, 1, "|i1", "int8", (7, 0)),
        30 | 32 => (1, 1, "|u1", "uint8", (7, 0)),
        _ => return None,
    };
    Some(NumericDtype {
        width,
        source_width,
        npy,
        name,
        repeated,
    })
}

fn fits_repeated(dtype: u32, raw: u64) -> bool {
    match dtype {
        4 | 12 => u8::try_from(raw as i32).is_ok(),
        5 | 15 => i16::try_from(raw as i32).is_ok(),
        6 | 11 => i8::try_from(raw as i32).is_ok(),
        14 | 16 | 17 | 19 => u16::try_from(raw as i32).is_ok(),
        _ => LowBits::of(dtype).is_none_or(|low| low.fits(raw as i32)),
    }
}

/// A 2- or 4-bit integer type, stored in one byte per value.
#[derive(Clone, Copy)]
struct LowBits {
    bits: u32,
    signed: bool,
}

impl LowBits {
    fn of(dtype: u32) -> Option<Self> {
        let (bits, signed) = match dtype {
            29 => (4, true),
            30 => (4, false),
            31 => (2, true),
            32 => (2, false),
            _ => return None,
        };
        Some(Self { bits, signed })
    }

    /// Keep the low bits of a byte, sign-extended for a signed type.
    fn keep(self, byte: u8) -> u8 {
        let mask = (1u8 << self.bits) - 1;
        let low = byte & mask;
        if self.signed && low >> (self.bits - 1) != 0 {
            low | !mask
        } else {
            low
        }
    }

    /// Return the integer that the low bits of a byte hold.
    fn value(self, byte: u8) -> i16 {
        let kept = self.keep(byte);
        if self.signed {
            i16::from(kept as i8)
        } else {
            i16::from(kept)
        }
    }

    /// Return whether an int_val item is in the range of the type.
    fn fits(self, value: i32) -> bool {
        i32::from(self.value(value as u8)) == value
    }
}

/// Return the f32 bytes of minifloat patterns.
fn widen(format: Minifloat, patterns: &[u8]) -> Vec<u8> {
    patterns
        .iter()
        .flat_map(|&pattern| format.value(pattern).to_le_bytes())
        .collect()
}

/// Return one pattern per value from float8_val, as make_ndarray does: all
/// of them, or one repeated when its f32 values take at most
/// MAX_REPEATED_TENSOR_BYTES.
fn filled(patterns: &[u8], count: usize) -> Option<Cow<'_, [u8]>> {
    if patterns.len() == count {
        return Some(Cow::Borrowed(patterns));
    }
    if patterns.len() != 1 || count.checked_mul(4)? > MAX_REPEATED_TENSOR_BYTES {
        return None;
    }
    Some(Cow::Owned(vec![patterns[0]; count]))
}

fn number(dtype: u32, raw: u64) -> Number {
    match dtype {
        1 => Number::Float(f32::from_bits(raw as u32) as f64),
        2 => Number::Float(f64::from_bits(raw)),
        3 | 13 => Number::Int(raw as u32 as i32 as i64),
        4 | 12 | 30 | 32 => Number::Uint(raw as u8 as u64),
        5 | 15 => Number::Int(raw as u16 as i16 as i64),
        6 | 11 | 29 | 31 => Number::Int(raw as u8 as i8 as i64),
        9 => Number::Int(raw as i64),
        10 => Number::Bool(raw != 0),
        14 | 24..=28 | 33 | 34 => Number::Float(f32::from_bits(raw as u32) as f64),
        16 | 17 => Number::Uint(raw as u16 as u64),
        19 => Number::Float(half(raw as u16)),
        22 => Number::Uint(raw as u32 as u64),
        23 => Number::Uint(raw),
        _ => unreachable!(),
    }
}

pub(crate) fn half(raw: u16) -> f64 {
    let fraction = (raw & 0x03ff) as u32;
    let exponent = u32::from((raw >> 10) & 31);
    let sign = u32::from(raw & 0x8000) << 16;
    if exponent == 0 {
        let magnitude = f64::from(fraction) / 16_777_216.0;
        if sign == 0 { magnitude } else { -magnitude }
    } else {
        let exponent = if exponent == 31 { 255 } else { exponent + 112 };
        f32::from_bits(sign | (exponent << 23) | (fraction << 13)) as f64
    }
}

fn dimension(data: &[u8]) -> bool {
    !data.is_empty() && data.len() <= 10 && data.iter().all(u8::is_ascii_digit)
}

fn image_signature(data: &[u8]) -> bool {
    data.starts_with(b"\x89PNG\r\n\x1a\n")
        || data.starts_with(b"\xff\xd8\xff")
        || data.starts_with(b"GIF87a")
        || data.starts_with(b"GIF89a")
        || data.starts_with(b"BM")
        || data.starts_with(b"II*\0")
        || data.starts_with(b"MM\0*")
        || (data.starts_with(b"RIFF") && data.get(8..12) == Some(&b"WEBP"[..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while value >= 0x80 {
            out.push((value as u8) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
        out
    }

    fn bytes_field(number: u32, data: &[u8]) -> Vec<u8> {
        let mut out = varint(u64::from(number << 3 | 2));
        out.extend(varint(data.len() as u64));
        out.extend_from_slice(data);
        out
    }

    fn scalar_event(value: &[u8]) -> Vec<u8> {
        let summary = bytes_field(1, value);
        bytes_field(5, &summary)
    }

    #[test]
    fn reads_legacy_scalar_and_reports_value_presence() {
        let mut value = bytes_field(1, b"loss");
        value.push(21);
        value.extend(1.25f32.to_bits().to_le_bytes());
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert!(event.has_values);
        assert_eq!(event.items.len(), 1);
        match event.items[0] {
            Item::Scalar {
                tag,
                value: Number::Float(number),
                dtype: Dtype::F32,
                narrow: 0,
            } => {
                assert_eq!(tag, "loss");
                assert_eq!(number, 1.25);
            }
            _ => panic!("expected legacy scalar"),
        }
    }

    #[test]
    fn reads_singleton_float_tensor_content_and_scalar_plugin() {
        let mut tensor = vec![8, 1, 34, 4];
        tensor.extend(2.5f32.to_le_bytes());
        let plugin_data = bytes_field(1, b"scalars");
        let metadata = bytes_field(1, &plugin_data);
        let mut value = bytes_field(1, b"loss");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &metadata));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 1);
        match event.items[0] {
            Item::Scalar {
                value: Number::Float(number),
                ..
            } => assert_eq!(number, 2.5),
            _ => panic!("expected TensorProto scalar"),
        }
        assert!(event.has_values);
    }

    #[test]
    fn reads_packed_int64_singleton_scalar() {
        let tensor = [8, 9, 82, 1, 42];
        let metadata = bytes_field(1, &bytes_field(1, b"scalars"));
        let mut value = bytes_field(1, b"step");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &metadata));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 1);
        match event.items[0] {
            Item::Scalar {
                value: Number::Int(number),
                ..
            } => assert_eq!(number, 42),
            _ => panic!("expected TensorProto int64 scalar"),
        }
    }

    fn plugin_tensor_value(tag: &[u8], plugin: Option<&[u8]>) -> Vec<u8> {
        let tensor = [8, 1, 45, 0, 0, 128, 63];
        let mut value = bytes_field(1, tag);
        value.extend(bytes_field(8, &tensor));
        if let Some(plugin) = plugin {
            value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, plugin))));
        }
        value
    }

    fn values_frame(values: &[Vec<u8>]) -> Vec<u8> {
        let summary = values
            .iter()
            .flat_map(|value| bytes_field(1, value))
            .collect::<Vec<_>>();
        bytes_field(5, &summary)
    }

    fn has_fallback_plugin(event: &Event<'_>, expected: &str) -> bool {
        event.items.iter().any(
            |item| matches!(item, Item::Fallback { plugin, .. } if plugin.as_ref() == expected),
        )
    }
    fn image_tensor_value(tag: &[u8], plugin: Option<&[u8]>) -> Vec<u8> {
        let shape = bytes_field(2, &[8, 3]);
        let mut tensor = vec![8, DT_STRING as u8];
        tensor.extend(bytes_field(2, &shape));
        tensor.extend(bytes_field(8, b"1"));
        tensor.extend(bytes_field(8, b"1"));
        tensor.extend(bytes_field(8, b"\x89PNG\r\n\x1a\npixels"));
        let mut value = bytes_field(1, tag);
        value.extend(bytes_field(8, &tensor));
        if let Some(plugin) = plugin {
            value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, plugin))));
        }
        value
    }

    #[test]
    fn image_envelopes_survive_empty_and_absent_metadata() {
        let mut metadata = RunMetadata::default();
        for plugin in [Some(&b"images"[..]), None, Some(&b""[..]), None] {
            let frame = scalar_event(&image_tensor_value(b"train/image", plugin));
            let event = metadata.resolve(&frame, decode(&frame).unwrap()).unwrap();
            assert!(event.items.iter().any(|item| matches!(
                item,
                Item::Media {
                    kind: Media::Image,
                    tag: "train/image",
                    ..
                }
            )));
        }
    }

    #[test]
    fn metadata_inherits_only_after_a_successful_frame_decode() {
        let first = scalar_event(&plugin_tensor_value(b"x", Some(b"my_plugin")));
        let mut metadata = RunMetadata::default();
        let event = metadata.resolve(&first, decode(&first).unwrap()).unwrap();
        assert!(has_fallback_plugin(&event, "my_plugin"));

        let unresolved = scalar_event(&plugin_tensor_value(b"other", None));
        let event = metadata
            .resolve(&unresolved, decode(&unresolved).unwrap())
            .unwrap();
        assert!(!has_fallback_plugin(&event, "my_plugin"));

        let inherited = scalar_event(&plugin_tensor_value(b"x", None));
        let event = metadata
            .resolve(&inherited, decode(&inherited).unwrap())
            .unwrap();
        assert!(has_fallback_plugin(&event, "my_plugin"));
    }

    #[test]
    fn metadata_definitions_are_ordered_within_a_frame() {
        let frame = values_frame(&[
            plugin_tensor_value(b"x", Some(b"my_plugin")),
            plugin_tensor_value(b"x", None),
        ]);
        let event = decode(&frame).unwrap();
        let event = RunMetadata::default().resolve(&frame, event).unwrap();
        assert_eq!(
            event
                .items
                .iter()
                .filter(|item| {
                    matches!(item, Item::Fallback { plugin, .. } if plugin.as_ref() == "my_plugin")
                })
                .count(),
            2
        );
    }

    #[test]
    fn explicit_empty_metadata_clears_inherited_plugin() {
        let mut metadata = RunMetadata::default();
        let first = scalar_event(&plugin_tensor_value(b"x", Some(b"my_plugin")));
        metadata.resolve(&first, decode(&first).unwrap()).unwrap();

        let clear = scalar_event(&plugin_tensor_value(b"x", Some(b"")));
        let event = metadata.resolve(&clear, decode(&clear).unwrap()).unwrap();
        assert!(!has_fallback_plugin(&event, "my_plugin"));

        let later = scalar_event(&plugin_tensor_value(b"x", None));
        let event = metadata.resolve(&later, decode(&later).unwrap()).unwrap();
        assert!(!has_fallback_plugin(&event, "my_plugin"));
    }

    #[test]
    fn unresolved_metadata_does_not_replay() {
        let mut value = bytes_field(1, b"x");
        value.push(21);
        value.extend(1.0f32.to_bits().to_le_bytes());
        let frame = scalar_event(&value);
        let event = decode(&frame).unwrap();
        let event = RunMetadata::default().resolve(&frame, event).unwrap();
        assert!(matches!(event.items.as_slice(), [Item::Scalar { .. }]));
    }

    #[test]
    fn explicit_non_scalar_plugin_keeps_numeric_singleton_projection() {
        let frame = scalar_event(&plugin_tensor_value(b"x", Some(b"my_plugin")));
        let event = decode(&frame).unwrap();
        assert!(
            event
                .items
                .iter()
                .any(|item| matches!(item, Item::Scalar { .. }))
        );
        assert!(has_fallback_plugin(&event, "my_plugin"));
    }
    #[test]
    fn empty_tensor_tag_uses_node_name() {
        let tensor = [8, 1, 45, 0, 0, 128, 63];
        let mut value = bytes_field(7, b"node/name");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, b"scalars"))));
        let frame = scalar_event(&value);
        let event = decode(&frame).unwrap();
        assert!(matches!(
            event.items.as_slice(),
            [Item::Scalar {
                tag: "node/name",
                ..
            }]
        ));
    }

    #[test]
    fn inherited_metadata_keeps_legacy_image_and_audio_projection() {
        let image_definition = plugin_tensor_value(b"image", Some(b"other_plugin"));
        let audio_definition = plugin_tensor_value(b"audio", Some(b"other_plugin"));
        let image = {
            let mut value = bytes_field(1, b"image");
            value.extend(bytes_field(4, &bytes_field(4, b"\x89PNG\r\n\x1a\npixels")));
            value
        };
        let audio = {
            let mut value = bytes_field(1, b"audio");
            value.extend(bytes_field(
                6,
                &bytes_field(4, b"RIFF\x00\x00\x00\x00WAVEaudio"),
            ));
            value
        };
        let frame = values_frame(&[image_definition, audio_definition, image, audio]);
        let event = decode(&frame).unwrap();
        let event = RunMetadata::default().resolve(&frame, event).unwrap();
        assert!(event.items.iter().any(|item| matches!(
            item,
            Item::Media {
                kind: Media::Image,
                tag: "image",
                ..
            }
        )));
        assert!(event.items.iter().any(|item| matches!(
            item,
            Item::Media {
                kind: Media::Audio,
                tag: "audio",
                ..
            }
        )));
    }

    #[test]
    fn preserves_opaque_metadata_alongside_legacy_scalar() {
        let mut value = bytes_field(1, b"opaque");
        value.extend([0x15, 0, 0, 160, 64]);
        let mut plugin = bytes_field(1, b"unrecognized");
        plugin.extend(bytes_field(2, b"\0\xffmetadata"));
        value.extend(bytes_field(9, &bytes_field(1, &plugin)));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert!(event.items.iter().any(|item| matches!(
            item,
            Item::Scalar {
                tag: "opaque",
                value: Number::Float(5.0),
                dtype: Dtype::F32,
                narrow: 0
            }
        )));
        let json = event
            .items
            .iter()
            .find_map(|item| match item {
                Item::Fallback {
                    tag: "opaque",
                    plugin,
                    json,
                } if plugin == "unrecognized" => Some(json),
                _ => None,
            })
            .expect("opaque plugin view");
        let json: serde_json::Value = serde_json::from_slice(json).unwrap();
        assert_eq!(json["plugin_name"], "unrecognized");
        assert_eq!(json["plugin_content"]["base64"], "AP9tZXRhZGF0YQ==");
        assert!(json.get("tensor").is_none());
    }

    #[test]
    fn retains_tensor_from_unrelated_plugin_as_fallback() {
        let tensor = [8, 1, 45, 0, 0, 128, 63];
        let metadata = bytes_field(1, &bytes_field(1, b"my_plugin"));
        let mut value = bytes_field(1, b"plugin/value");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &metadata));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        let Some(Item::Fallback { tag, plugin, json }) = event
            .items
            .iter()
            .find(|item| matches!(item, Item::Fallback { .. }))
        else {
            panic!("expected packed plugin record");
        };
        assert_eq!((*tag, plugin.as_ref()), ("plugin/value", "my_plugin"));
        assert!(
            std::str::from_utf8(json)
                .unwrap()
                .contains(r#""values":{"5":[1.0]}"#)
        );
        assert!(
            event
                .items
                .iter()
                .any(|item| matches!(item, Item::Scalar { .. }))
        );
        assert!(event.has_values);
    }

    #[test]
    fn unknown_field_value_keeps_has_values_true() {
        let data = scalar_event(&[0x98, 0x06, 0x01]);
        let event = decode(&data).unwrap();
        assert!(event.items.is_empty());
        assert!(event.has_values);
    }

    #[test]
    fn reads_tf2_image_without_repeated_metadata() {
        let shape = bytes_field(2, &[8, 3]);
        let mut tensor = vec![8, DT_STRING as u8];
        tensor.extend(bytes_field(2, &shape));
        tensor.extend(bytes_field(8, b"1"));
        tensor.extend(bytes_field(8, b"1"));
        tensor.extend(bytes_field(8, b"\x89PNG\r\n\x1a\npixels"));
        let mut value = bytes_field(1, b"train/example");
        value.extend(bytes_field(8, &tensor));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 1);
        match event.items[0] {
            Item::Media {
                kind: Media::Image,
                tag,
                data,
                sample,
                ..
            } => {
                assert_eq!(tag, "train/example");
                assert_eq!(data, b"\x89PNG\r\n\x1a\npixels");
                assert_eq!(sample, None);
            }
            _ => panic!("expected TF2 image"),
        }
    }

    #[test]
    fn numbers_tf2_image_samples_for_tag_value() {
        let shape = bytes_field(2, &[8, 4]);
        let mut tensor = vec![8, DT_STRING as u8];
        tensor.extend(bytes_field(2, &shape));
        tensor.extend(bytes_field(8, b"1"));
        tensor.extend(bytes_field(8, b"1"));
        tensor.extend(bytes_field(8, b"\x89PNG\r\n\x1a\nfirst"));
        tensor.extend(bytes_field(8, b"\xff\xd8\xffsecond"));
        let mut value = bytes_field(1, b"train/example");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, b"images"))));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 2);
        for (index, item) in event.items.iter().enumerate() {
            match item {
                Item::Media {
                    kind: Media::Image,
                    sample,
                    ..
                } => assert_eq!(*sample, Some((index, 2))),
                _ => panic!("expected TF2 image"),
            }
        }
    }

    #[test]
    fn reads_tf1_audio_payload() {
        let audio = bytes_field(4, b"RIFF\x00\x00\x00\x00WAVEaudio");
        let mut value = bytes_field(1, b"train/audio");
        value.extend(bytes_field(6, &audio));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 1);
        match event.items[0] {
            Item::Media {
                kind: Media::Audio,
                tag,
                data,
                sample,
                ..
            } => {
                assert_eq!(tag, "train/audio");
                assert_eq!(data, b"RIFF\x00\x00\x00\x00WAVEaudio");
                assert_eq!(sample, None);
            }
            _ => panic!("expected TF1 audio"),
        }
    }

    #[test]
    fn reads_tf2_audio_rows_and_omits_labels() {
        let shape = [bytes_field(2, &[8, 2]), bytes_field(2, &[8, 2])].concat();
        let mut tensor = vec![8, DT_STRING as u8];
        tensor.extend(bytes_field(2, &shape));
        tensor.extend(bytes_field(8, b"first clip"));
        tensor.extend(bytes_field(8, b"first label"));
        tensor.extend(bytes_field(8, b"second clip"));
        tensor.extend(bytes_field(8, b"second label"));
        let mut value = bytes_field(1, b"audio");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, b"audio"))));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 2);
        for (index, item) in event.items.iter().enumerate() {
            match item {
                Item::Media {
                    kind: Media::Audio,
                    data,
                    sample,
                    ..
                } => {
                    assert_eq!(*data, [b"first clip".as_slice(), b"second clip"][index]);
                    assert_eq!(*sample, Some((index, 2)));
                }
                _ => panic!("expected TF2 audio"),
            }
        }
    }

    #[test]
    fn retains_tf2_audio_with_unrepresentable_shape_as_fallback() {
        let shape = [bytes_field(2, &[8, 1]), bytes_field(2, &[8, 3])].concat();
        let mut tensor = vec![8, DT_STRING as u8];
        tensor.extend(bytes_field(2, &shape));
        for sample in [b"clip".as_slice(), b"label", b"extra"] {
            tensor.extend(bytes_field(8, sample));
        }
        let mut value = bytes_field(1, b"audio");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, b"audio"))));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert!(event.items.iter().any(
            |item| matches!(item, Item::Fallback { plugin, .. } if plugin.as_ref() == "audio")
        ));
    }

    #[test]
    fn retains_empty_tf2_audio_samples() {
        let shape = bytes_field(2, &[8, 1]);
        let mut tensor = vec![8, DT_STRING as u8];
        tensor.extend(bytes_field(2, &shape));
        tensor.extend(bytes_field(8, b""));
        let mut value = bytes_field(1, b"audio");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, b"audio"))));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 1);
        match event.items[0] {
            Item::Media {
                kind: Media::Audio,
                data,
                sample,
                ..
            } => {
                assert!(data.is_empty());
                assert_eq!(sample, None);
            }
            _ => panic!("expected empty TF2 audio sample"),
        }
    }

    #[test]
    fn rejects_truncated_length_delimited_field() {
        assert!(decode(&[42, 5, 10]).is_err());
    }

    #[test]
    fn last_oneof_value_wins() {
        let mut value = bytes_field(1, b"loss");
        value.push(21);
        value.extend(1.0f32.to_bits().to_le_bytes());
        value.extend(bytes_field(3, b"obsolete"));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert!(event.has_values);
        assert!(event.items.is_empty());
    }

    #[test]
    fn non_summary_event_oneof_clears_summary_state() {
        let value = bytes_field(1, b"unsupported");
        let mut data = scalar_event(&value);
        data.extend(bytes_field(3, b"brain.Event:2"));
        let event = decode(&data).unwrap();
        assert!(event.items.is_empty());
        assert!(!event.has_values);
    }
    #[test]
    fn repeated_summary_messages_merge_and_final_oneof_wins() {
        let mut first = bytes_field(1, b"first");
        first.push(21);
        first.extend(1.0f32.to_bits().to_le_bytes());
        let mut second = bytes_field(1, b"second");
        second.push(21);
        second.extend(2.0f32.to_bits().to_le_bytes());
        let mut data = scalar_event(&first);
        data.extend(bytes_field(5, &bytes_field(1, &second)));
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 2);

        data.extend(bytes_field(3, b"brain.Event:2"));
        let event = decode(&data).unwrap();
        assert!(event.items.is_empty());
        assert!(!event.has_values);
        assert_eq!(event.control, Some(Control::Version(2.0)));
    }

    #[test]
    fn file_version_uses_python_suffix_and_float_fallback() {
        let mut data = bytes_field(3, b"prefix brain.Event:2");
        data.extend(bytes_field(3, b"not-a-version"));
        let event = decode(&data).unwrap();
        assert_eq!(event.control, Some(Control::Version(-1.0)));

        let data = bytes_field(3, b"2");
        let event = decode(&data).unwrap();
        assert_eq!(event.control, Some(Control::Version(2.0)));
        assert_eq!(decode(&[]).unwrap().control, None);
    }

    #[test]
    fn session_log_status_merges_and_requires_final_start() {
        let start = [8, 1];
        let mut data = bytes_field(7, &start);
        data.extend(bytes_field(7, &[]));
        let event = decode(&data).unwrap();
        assert_eq!(event.step, 0);
        assert_eq!(event.control, Some(Control::Start));

        data.extend(bytes_field(7, &[8, 2]));
        assert_eq!(decode(&data).unwrap().control, None);

        let mut data = bytes_field(7, &start);
        data.extend(bytes_field(7, &[8, 9]));
        assert_eq!(decode(&data).unwrap().control, Some(Control::Start));
    }

    #[test]
    fn malformed_control_messages_are_rejected() {
        assert!(decode(&bytes_field(3, &[0xff])).is_err());
        assert!(decode(&bytes_field(7, &[8])).is_err());
        for field in [6, 8, 10] {
            assert!(decode(&bytes_field(field, &[10])).is_err());
            assert!(decode(&bytes_field(field, &[10, 0])).is_ok());
        }
    }

    #[test]
    fn empty_event_defaults_step_and_control() {
        let event = decode(&[]).unwrap();
        assert_eq!(event.step, 0);
        assert_eq!(event.control, None);
    }
    fn f64_field(number: u32, values: &[f64], packed: bool) -> Vec<u8> {
        if packed {
            let mut raw = Vec::new();
            for value in values {
                raw.extend(value.to_le_bytes());
            }
            bytes_field(number, &raw)
        } else {
            let mut raw = Vec::new();
            for value in values {
                raw.extend(varint(u64::from(number << 3 | 1)));
                raw.extend(value.to_le_bytes());
            }
            raw
        }
    }

    fn histogram_value(name: &[u8], histogram: &[u8]) -> Vec<u8> {
        let mut value = bytes_field(1, name);
        value.extend(bytes_field(5, histogram));
        value
    }

    fn tf2_histogram_value(name: &[u8], tensor: &[u8]) -> Vec<u8> {
        let metadata = bytes_field(1, &bytes_field(1, b"histograms"));
        let mut value = bytes_field(1, name);
        value.extend(bytes_field(8, tensor));
        value.extend(bytes_field(9, &metadata));
        value
    }

    #[test]
    fn reads_tf1_histogram_and_merges_messages() {
        let mut first = Vec::new();
        first.extend(varint(9));
        first.extend(1.0f64.to_le_bytes());
        first.extend(f64_field(6, &[1.0, 2.0, 3.0, 4.0], true));
        let mut second = Vec::new();
        second.push(17);
        second.extend(5.0f64.to_le_bytes());
        second.extend(f64_field(7, &[0.0, 2.0, 0.0, 3.0, 0.0], false));
        let mut value = bytes_field(1, b"loss");
        value.extend(bytes_field(5, &first));
        value.extend(bytes_field(5, &second));
        let bytes = scalar_event(&value);
        let event = decode(&bytes).unwrap();
        assert_eq!(event.items.len(), 1);
        match &event.items[0] {
            Item::Histogram {
                tag,
                buckets,
                narrow,
            } => {
                assert_eq!(*tag, "loss");
                assert_eq!(*narrow, 0);
                assert_eq!(
                    buckets,
                    &[[1.0, 2.0, 2.0], [2.0, 3.0, 0.0], [3.0, 5.0, 3.0]]
                );
            }
            _ => panic!("expected TF1 histogram"),
        }
    }

    #[test]
    fn reads_tf2_histogram_from_mixed_repeated_encoding() {
        let mut shape = bytes_field(2, &[8, 2]);
        shape.extend(bytes_field(2, &[8, 3]));
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &shape));
        let mut packed = Vec::new();
        for value in [1.0f32, 2.0, 3.0] {
            packed.extend(value.to_le_bytes());
        }
        tensor.extend(bytes_field(5, &packed));
        for value in [4.0f32, 5.0, 6.0] {
            tensor.push(45);
            tensor.extend(value.to_le_bytes());
        }
        let bytes = scalar_event(&tf2_histogram_value(b"dist", &tensor));
        let event = decode(&bytes).unwrap();
        assert_eq!(event.items.len(), 1);
        match &event.items[0] {
            Item::Histogram {
                tag,
                buckets,
                narrow,
            } => {
                assert_eq!(*tag, "dist");
                assert_eq!(*narrow, 1);
                assert_eq!(buckets, &[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
            }
            _ => panic!("expected TF2 histogram"),
        }
    }

    #[test]
    fn tf2_histogram_content_takes_precedence_over_repeated_values() {
        let shape = bytes_field(2, &[8, 1]);
        let shape = [shape.as_slice(), &[0x12, 2, 8, 3]].concat();
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &shape));
        tensor.extend(bytes_field(5, &[0, 0, 0, 0]));
        let mut content = Vec::new();
        for value in [7.0f32, 8.0, 9.0] {
            content.extend(value.to_le_bytes());
        }
        tensor.extend(bytes_field(4, &content));
        let bytes = scalar_event(&tf2_histogram_value(b"dist", &tensor));
        let event = decode(&bytes).unwrap();
        match &event.items[0] {
            Item::Histogram { buckets, .. } => assert_eq!(buckets, &[[7.0, 8.0, 9.0]]),
            _ => panic!("expected TF2 histogram"),
        }
    }

    #[test]
    fn reads_histogram_half_val_at_its_declared_precision() {
        let shape = [bytes_field(2, &[8, 1]), bytes_field(2, &[8, 3])].concat();
        for (dtype, words) in [
            (14, [0xbf80, 0x3fc0, 0x4020]),
            (19, [0xbc00, 0x3e00, 0x4100]),
        ] {
            let mut tensor = vec![8, dtype];
            tensor.extend(bytes_field(2, &shape));
            tensor.extend(bytes_field(
                13,
                &words.into_iter().flat_map(varint).collect::<Vec<_>>(),
            ));
            let bytes = scalar_event(&tf2_histogram_value(b"dist", &tensor));
            let event = decode(&bytes).unwrap();
            match event.items.as_slice() {
                [Item::Histogram { buckets, .. }] => assert_eq!(buckets, &[[-1.0, 1.5, 2.5]]),
                _ => panic!("expected half precision histogram"),
            }
        }
    }

    #[test]
    fn retains_tf2_histogram_with_oversized_declared_shape_as_fallback() {
        let mut dim = vec![8];
        dim.extend(varint(65_537));
        let shape = [bytes_field(2, &dim), bytes_field(2, &[8, 3])].concat();
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &shape));
        let bytes = scalar_event(&tf2_histogram_value(b"large", &tensor));
        let event = decode(&bytes).unwrap();
        assert!(event.items.iter().any(
            |item| matches!(item, Item::Fallback { plugin, .. } if plugin.as_ref() == "histograms")
        ));
    }

    #[test]
    fn rejects_malformed_packed_histogram_wire() {
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(
            2,
            &[bytes_field(2, &[8, 1]), bytes_field(2, &[8, 3])].concat(),
        ));
        tensor.extend(bytes_field(5, &[1, 2, 3]));
        let value = tf2_histogram_value(b"bad", &tensor);
        assert!(decode(&scalar_event(&value)).is_err());
    }
    #[test]
    fn tf1_histogram_with_missing_limits_keeps_available_bucket() {
        let mut histogram = Vec::new();
        histogram.extend(varint(9));
        histogram.extend(1.0f64.to_le_bytes());
        histogram.extend(varint(17));
        histogram.extend(4.0f64.to_le_bytes());
        histogram.extend(f64_field(7, &[2.0, 3.0], true));
        let bytes = scalar_event(&histogram_value(b"partial", &histogram));
        let event = decode(&bytes).unwrap();
        match &event.items[0] {
            Item::Histogram { buckets, .. } => assert_eq!(buckets, &[[1.0, 4.0, 2.0]]),
            _ => panic!("expected TF1 histogram"),
        }
    }

    #[test]
    fn histogram_oneof_is_replaced_by_later_scalar() {
        let mut value = histogram_value(b"loss", &f64_field(7, &[1.0], true));
        value.push(21);
        value.extend(2.0f32.to_bits().to_le_bytes());
        let bytes = scalar_event(&value);
        let event = decode(&bytes).unwrap();
        assert_eq!(event.items.len(), 1);
        assert!(matches!(
            event.items[0],
            Item::Scalar {
                value: Number::Float(2.0),
                ..
            }
        ));
    }

    fn pr_curve_value(name: &[u8], tensor: &[u8], plugin: &[u8]) -> Vec<u8> {
        let mut value = bytes_field(1, name);
        value.extend(bytes_field(8, tensor));
        value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, plugin))));
        value
    }

    fn tensor_shape(dims: &[i64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &dim in dims {
            let mut encoded = vec![8];
            encoded.extend(varint(dim as u64));
            shape.extend(bytes_field(2, &encoded));
        }
        shape
    }

    #[test]
    fn tensor_plugin_preserves_borrowed_numeric_content_and_zero_shapes() {
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &tensor_shape(&[2, 0, 3])));
        let bytes = scalar_event(&pr_curve_value(b"empty", &tensor, b"tensors"));
        let event = decode(&bytes).unwrap();
        let [Item::Tensor { tag, array }] = event.items.as_slice() else {
            panic!("expected numeric tensor array");
        };
        assert_eq!(*tag, "empty");
        assert_eq!(array.shape(), &[2, 0, 3]);
        assert_eq!(array.len(), 0);
        let header = array.npy_header().unwrap();
        assert!(
            std::str::from_utf8(&header[10..])
                .unwrap()
                .contains("'shape': (2, 0, 3)")
        );

        let content = 2.5f32.to_le_bytes();
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &tensor_shape(&[1])));
        tensor.extend(bytes_field(4, &content));
        let bytes = scalar_event(&pr_curve_value(b"raw", &tensor, b"tensors"));
        let event = decode(&bytes).unwrap();
        let [
            Item::Scalar {
                value: Number::Float(2.5),
                ..
            },
            Item::Tensor { array, .. },
        ] = event.items.as_slice()
        else {
            panic!("expected raw numeric tensor");
        };
        assert!(matches!(&array.data, Cow::Borrowed(_)));
        assert_eq!(array.clone().into_bytes().as_ref(), &content);
    }

    #[test]
    fn tensor_plugin_preserves_rank_zero_numpy_shape() {
        let mut tensor = vec![8, 1, 34, 4];
        tensor.extend(3.5f32.to_le_bytes());
        let bytes = scalar_event(&pr_curve_value(b"scalar", &tensor, b"tensors"));
        let event = decode(&bytes).unwrap();
        let [
            Item::Scalar {
                value: Number::Float(3.5),
                ..
            },
            Item::Tensor { array, .. },
        ] = event.items.as_slice()
        else {
            panic!("expected rank-zero numeric tensor");
        };
        assert!(array.shape().is_empty());
        assert_eq!(array.len(), 1);
        let npy = array.clone().npy().unwrap();
        assert!(
            std::str::from_utf8(&npy[10..])
                .unwrap()
                .contains("'shape': (),")
        );
    }

    #[test]
    fn tensor_plugin_rejects_content_that_cannot_fill_shape() {
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &tensor_shape(&[2])));
        tensor.extend(bytes_field(4, &1.0f32.to_le_bytes()));
        let bytes = scalar_event(&pr_curve_value(b"mismatch", &tensor, b"tensors"));
        let event = decode(&bytes).unwrap();
        assert!(event.items.iter().any(
            |item| matches!(item, Item::Fallback { plugin, .. } if plugin.as_ref() == "tensors")
        ));
    }

    #[test]
    fn unnamed_rank_zero_numeric_tensor_remains_a_scalar() {
        let mut tensor = vec![8, 1, 34, 4];
        tensor.extend(3.5f32.to_le_bytes());
        let bytes = scalar_event(&bytes_field(8, &tensor));
        assert!(matches!(
            decode(&bytes).unwrap().items.as_slice(),
            [Item::Scalar {
                value: Number::Float(3.5),
                ..
            }]
        ));
    }

    #[test]
    fn pr_curve_decodes_float_content_and_emits_exact_npy() {
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &tensor_shape(&[2])));
        let payload = [0.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat();
        tensor.extend(bytes_field(4, &payload));
        let bytes = scalar_event(&pr_curve_value(b"pr", &tensor, b"pr_curve"));
        let event = decode(&bytes).unwrap();
        let [Item::PrCurve { tag, array }] = event.items.as_slice() else {
            panic!("expected PR curve array");
        };
        assert_eq!(*tag, "pr");
        assert_eq!(array.shape(), &[2]);
        assert_eq!(array.len(), 2);
        assert_eq!(array.number(0), Number::Float(0.25));
        assert_eq!(array.number(1), Number::Float(-2.5));
        let npy = array.clone().npy().unwrap();
        assert_eq!(&npy[..8], b"\x93NUMPY\x01\x00");
        let header_size = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        assert!(
            std::str::from_utf8(&npy[10..10 + header_size])
                .unwrap()
                .contains("'descr': '<f4'")
        );
        assert_eq!(&npy[10 + header_size..], &payload);
    }

    #[test]
    fn pr_curve_decodes_bfloat16_and_unpacked_half_values() {
        let mut tensor = vec![8, 14];
        tensor.extend(bytes_field(2, &tensor_shape(&[2])));
        for bits in [0x3f80, 0xbf80] {
            tensor.push(13 << 3);
            tensor.extend(varint(bits));
        }
        let bytes = scalar_event(&pr_curve_value(b"bf", &tensor, b"pr_curves"));
        let event = decode(&bytes).unwrap();
        let [Item::PrCurve { array, .. }] = event.items.as_slice() else {
            panic!("expected bfloat16 PR curve");
        };
        assert_eq!(array.number(0), Number::Float(1.0));
        assert_eq!(array.number(1), Number::Float(-1.0));
        let npy = array.clone().npy().unwrap();
        let header_size = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        assert!(
            std::str::from_utf8(&npy[10..10 + header_size])
                .unwrap()
                .contains("'descr': '<f4'")
        );
        assert_eq!(
            &npy[10 + header_size..],
            &[1.0f32.to_le_bytes(), (-1.0f32).to_le_bytes()].concat()
        );
    }

    #[test]
    fn pr_curve_accepts_only_representable_uint16_from_int_val() {
        for bits in [65_535, 65_536] {
            let mut tensor = vec![8, 17];
            tensor.extend(bytes_field(2, &tensor_shape(&[1])));
            tensor.extend(bytes_field(7, &varint(bits)));
            let bytes = scalar_event(&pr_curve_value(b"uint16", &tensor, b"pr_curves"));
            let event = decode(&bytes).unwrap();
            match (bits, event.items.as_slice()) {
                (65_535, [Item::Scalar { value: Number::Uint(65_535), .. }, Item::PrCurve { array, .. }]) => {
                    assert_eq!(array.number(0), Number::Uint(65_535));
                }
                (65_536, items)
                    if items.iter().any(
                        |item| matches!(item, Item::Fallback { plugin, .. } if plugin.as_ref() == "pr_curves")
                    ) => {}
                _ => panic!("expected only the representable uint16 value"),
            }
        }
    }

    #[test]
    fn pr_curve_preserves_complex_component_pairs_in_npy() {
        for (dtype, field, dtype_name, data) in [
            (
                8,
                9,
                "<c8",
                [1.75f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat(),
            ),
            (
                18,
                4,
                "<c16",
                [1.75f64.to_le_bytes(), (-2.5f64).to_le_bytes()].concat(),
            ),
        ] {
            let mut tensor = vec![8, dtype];
            tensor.extend(bytes_field(2, &tensor_shape(&[1])));
            tensor.extend(bytes_field(field, &data));
            let bytes = scalar_event(&pr_curve_value(b"complex", &tensor, b"pr_curves"));
            let event = decode(&bytes).unwrap();
            let [Item::PrCurve { array, .. }] = event.items.as_slice() else {
                panic!("expected complex PR curve");
            };
            let npy = array.clone().npy().unwrap();
            let header = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
            assert!(
                std::str::from_utf8(&npy[10..header])
                    .unwrap()
                    .contains(dtype_name)
            );
            assert_eq!(&npy[header..], data.as_slice());
        }
    }

    #[test]
    fn pr_curve_preserves_large_integer_values_and_tensor_merge_precedence() {
        let first = [8, 1];
        let mut later = vec![8, 23];
        later.extend(bytes_field(2, &tensor_shape(&[1])));
        later.extend(bytes_field(4, &u64::MAX.to_le_bytes()));
        let mut value = bytes_field(1, b"integer");
        value.extend(bytes_field(8, &first));
        value.extend(bytes_field(8, &later));
        value.extend(bytes_field(
            9,
            &bytes_field(1, &bytes_field(1, b"pr_curves")),
        ));
        let bytes = scalar_event(&value);
        let event = decode(&bytes).unwrap();
        let [
            Item::Scalar {
                value: Number::Uint(u64::MAX),
                ..
            },
            Item::PrCurve { array, .. },
        ] = event.items.as_slice()
        else {
            panic!("expected merged PR curve");
        };
        assert_eq!(array.number(0), Number::Uint(u64::MAX));
        assert_eq!(array.shape(), &[1]);
    }

    #[test]
    fn pr_curve_rejects_bad_sizes_zero_dims_and_large_broadcasts() {
        let mut negative = vec![8, 1];
        negative.extend(bytes_field(2, &tensor_shape(&[-1])));
        negative.extend(bytes_field(4, &[0; 4]));
        let mut mismatch = vec![8, 1];
        mismatch.extend(bytes_field(2, &tensor_shape(&[2])));
        mismatch.extend(bytes_field(4, &[0; 4]));
        let mut zero = vec![8, 1];
        zero.extend(bytes_field(2, &tensor_shape(&[0])));
        let mut broadcast = vec![8, 1];
        broadcast.extend(bytes_field(2, &tensor_shape(&[257])));
        broadcast.extend(bytes_field(5, &1.0f32.to_le_bytes()));
        for tensor in [negative, mismatch, zero, broadcast] {
            let bytes = scalar_event(&pr_curve_value(b"bad", &tensor, b"pr_curves"));
            let event = decode(&bytes).unwrap();
            assert!(event.items.iter().any(
                |item| matches!(item, Item::Fallback { plugin, .. } if plugin.as_ref() == "pr_curves")
            ));
        }
    }

    #[test]
    fn pr_curve_uses_final_metadata_plugin() {
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &tensor_shape(&[1])));
        tensor.extend(bytes_field(4, &1.0f32.to_le_bytes()));
        let mut value = bytes_field(1, b"plugin");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(
            9,
            &bytes_field(1, &bytes_field(1, b"pr_curves")),
        ));
        value.extend(bytes_field(9, &bytes_field(1, &bytes_field(1, b"scalars"))));
        assert!(matches!(
            decode(&scalar_event(&value)).unwrap().items.as_slice(),
            [Item::Scalar {
                value: Number::Float(1.0),
                ..
            }]
        ));
    }

    #[test]
    fn pr_curve_tensor_content_overrides_repeated_values() {
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &tensor_shape(&[1])));
        tensor.extend(bytes_field(4, &2.5f32.to_le_bytes()));
        tensor.extend(bytes_field(5, &1.0f32.to_le_bytes()));
        let bytes = scalar_event(&pr_curve_value(b"content", &tensor, b"pr_curves"));
        let event = decode(&bytes).unwrap();
        let [
            Item::Scalar {
                value: Number::Float(2.5),
                ..
            },
            Item::PrCurve { array, .. },
        ] = event.items.as_slice()
        else {
            panic!("expected content-backed PR curve");
        };
        assert_eq!(array.number(0), Number::Float(2.5));
    }

    #[test]
    fn pr_curve_preserves_half_val_bits_and_dtype() {
        let mut tensor = vec![8, 19];
        tensor.extend(bytes_field(2, &tensor_shape(&[1])));
        tensor.extend(bytes_field(13, &varint(0x3c00)));
        let bytes = scalar_event(&pr_curve_value(b"half", &tensor, b"pr_curves"));
        let event = decode(&bytes).unwrap();
        let [
            Item::Scalar {
                value: Number::Float(1.0),
                ..
            },
            Item::PrCurve { array, .. },
        ] = event.items.as_slice()
        else {
            panic!("expected float16 PR curve");
        };
        assert_eq!(array.number(0), Number::Float(1.0));
        let npy = array.clone().npy().unwrap();
        let header_size = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        assert!(
            std::str::from_utf8(&npy[10..10 + header_size])
                .unwrap()
                .contains("'descr': '<f2'")
        );
        assert_eq!(&npy[10 + header_size..], &0x3c00u16.to_le_bytes());
    }

    #[test]
    fn pr_curve_broadcasts_one_value_at_the_1024_byte_limit() {
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &tensor_shape(&[256])));
        tensor.extend(bytes_field(5, &1.5f32.to_le_bytes()));
        let bytes = scalar_event(&pr_curve_value(b"broadcast", &tensor, b"pr_curves"));
        let event = decode(&bytes).unwrap();
        let [Item::PrCurve { array, .. }] = event.items.as_slice() else {
            panic!("expected broadcast PR curve");
        };
        assert_eq!(array.len(), 256);
        assert_eq!(array.number(255), Number::Float(1.5));
    }
}
