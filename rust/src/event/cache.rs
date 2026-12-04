use std::borrow::Cow;

use super::{Control, Event, GraphKind, Item, Media, MetadataHint, MetadataHints, Number};
use crate::float_text::Precision;
use crate::scalar::Dtype;

const EVENT: u8 = 1;
const MAX_ITEMS: usize = 65_536;

/// Encode a decoded projection without copying borrowed source data. An empty
/// output means that the projection cannot safely be cached.
pub(crate) fn encode(data: &[u8], event: &Event<'_>, out: &mut Vec<u8>) {
    out.clear();
    let mut w = Writer { out };
    w.u8(EVENT);
    w.i64(event.step);
    w.u64(event.wall_time.to_bits());
    match event.control {
        None => w.u8(0),
        Some(Control::Start) => w.u8(1),
        Some(Control::Version(v)) => {
            w.u8(2);
            w.u64(v.to_bits());
        }
    }
    w.u8(u8::from(event.has_values));
    if event.items.len() > MAX_ITEMS || !w.count(event.items.len()) {
        w.out.clear();
        return;
    }
    for item in &event.items {
        match item {
            Item::Scalar {
                tag,
                value,
                dtype,
                narrow,
            } => {
                w.u8(1);
                if !w.text(data, tag) {
                    w.out.clear();
                    return;
                }
                match value {
                    Number::Float(v) => {
                        w.u8(0);
                        w.u64(v.to_bits());
                    }
                    Number::Int(v) => {
                        w.u8(1);
                        w.i64(*v);
                    }
                    Number::Uint(v) => {
                        w.u8(2);
                        w.u64(*v);
                    }
                    Number::Bool(v) => {
                        w.u8(3);
                        w.u8(u8::from(*v));
                    }
                }
                w.u8(dtype_id(*dtype));
                w.u8(*narrow);
            }
            Item::Media {
                kind,
                tag,
                data: payload,
                sample,
                value_ordinal,
            } => {
                w.u8(2);
                if !w.text(data, tag) || !w.span(data, payload) {
                    w.out.clear();
                    return;
                }
                match kind {
                    Media::Image => w.u8(0),
                    Media::Audio => w.u8(1),
                    Media::Video => w.u8(2),
                    Media::Embedded { packed_float } => {
                        w.u8(3);
                        w.u8(u8::from(*packed_float));
                    }
                }
                match sample {
                    None => w.u8(0),
                    Some((i, n)) => {
                        w.u8(1);
                        w.usize(*i);
                        w.usize(*n);
                    }
                }
                w.usize(*value_ordinal);
            }
            Item::Histogram {
                tag,
                buckets,
                narrow,
            } => {
                w.u8(3);
                if !w.text(data, tag) || buckets.len() > MAX_ITEMS || !w.count(buckets.len()) {
                    w.out.clear();
                    return;
                }
                for bucket in buckets {
                    for v in bucket {
                        w.u64(v.to_bits());
                    }
                }
                w.u8(*narrow);
            }
            Item::Graph {
                meta,
                data: payload,
            } => {
                w.u8(4);
                w.u8(u8::from(*meta));
                if !w.span(data, payload) {
                    w.out.clear();
                    return;
                }
            }
            Item::GraphSummary {
                kind,
                tag,
                data: payload,
                value_ordinal,
            } => {
                w.u8(5);
                if !w.text(data, tag) || !w.span(data, payload) {
                    w.out.clear();
                    return;
                }
                match kind {
                    GraphKind::Keras => w.u8(0),
                    GraphKind::Run { graph, profile } => {
                        w.u8(1);
                        w.u8(u8::from(*graph) | (u8::from(*profile) << 1));
                    }
                }
                w.usize(*value_ordinal);
            }
            Item::Hparams(bytes) => {
                w.u8(6);
                if !w.span(data, bytes) {
                    w.out.clear();
                    return;
                }
            }
            Item::Layout(bytes) => {
                w.u8(7);
                w.owned(bytes);
            }
            Item::Fallback { tag, plugin, json } => {
                w.u8(8);
                if !w.text(data, tag) || !w.text(data, plugin) {
                    w.out.clear();
                    return;
                }
                w.owned(json);
            }
            Item::Tensor { .. }
            | Item::PrCurve { .. }
            | Item::Mesh { .. }
            | Item::Strings { .. } => {
                w.out.clear();
                return;
            }
        }
    }
    match event.metadata.first.as_ref() {
        None => w.u8(0),
        Some(hint) => {
            w.u8(1);
            if !w.hint(data, hint) {
                w.out.clear();
                return;
            }
            if event.metadata.rest.len() > MAX_ITEMS || !w.count(event.metadata.rest.len()) {
                w.out.clear();
                return;
            }
            for hint in &event.metadata.rest {
                if !w.hint(data, hint) {
                    w.out.clear();
                    return;
                }
            }
        }
    }
}

/// Decode a cached projection. None requests a real protobuf decode.
pub(crate) fn decode<'a>(data: &'a [u8], cached: &[u8]) -> Option<Event<'a>> {
    let mut r = Reader {
        data: cached,
        pos: 0,
    };
    match r.u8()? {
        EVENT => {}
        _ => return None,
    }
    let step = r.i64()?;
    let wall_time = f64::from_bits(r.u64()?);
    let control = match r.u8()? {
        0 => None,
        1 => Some(Control::Start),
        2 => Some(Control::Version(f64::from_bits(r.u64()?))),
        _ => return None,
    };
    let has_values = r.boolean()?;
    let count = r.count_bytes(MAX_ITEMS, 1)?;
    let mut items = Vec::with_capacity(count);
    for _ in 0..count {
        let item = match r.u8()? {
            1 => {
                let tag = r.text(data)?;
                let value = match r.u8()? {
                    0 => Number::Float(f64::from_bits(r.u64()?)),
                    1 => Number::Int(r.i64()?),
                    2 => Number::Uint(r.u64()?),
                    3 => Number::Bool(r.boolean()?),
                    _ => return None,
                };
                let dtype = dtype(r.u8()?)?;
                let narrow = r.u8()?;
                if narrow != 0 && Precision::narrow(u32::from(narrow)).is_none() {
                    return None;
                }
                Item::Scalar {
                    tag,
                    value,
                    dtype,
                    narrow,
                }
            }
            2 => {
                let tag = r.text(data)?;
                let payload = r.span(data)?;
                let kind = match r.u8()? {
                    0 => Media::Image,
                    1 => Media::Audio,
                    2 => Media::Video,
                    3 => Media::Embedded {
                        packed_float: r.boolean()?,
                    },
                    _ => return None,
                };
                let sample = match r.u8()? {
                    0 => None,
                    1 => {
                        let (sample, count) = (r.usize()?, r.usize()?);
                        if sample >= count {
                            return None;
                        }
                        Some((sample, count))
                    }
                    _ => return None,
                };
                let value_ordinal = r.usize()?;
                Item::Media {
                    kind,
                    tag,
                    data: payload,
                    sample,
                    value_ordinal,
                }
            }
            3 => {
                let tag = r.text(data)?;
                let n = r.count_bytes(MAX_ITEMS, 24)?;
                let mut buckets = Vec::with_capacity(n);
                for _ in 0..n {
                    buckets.push([
                        f64::from_bits(r.u64()?),
                        f64::from_bits(r.u64()?),
                        f64::from_bits(r.u64()?),
                    ]);
                }
                let narrow = r.u8()?;
                if narrow != 0 && Precision::widened(u32::from(narrow)).is_none() {
                    return None;
                }
                Item::Histogram {
                    tag,
                    buckets,
                    narrow,
                }
            }
            4 => {
                let meta = r.boolean()?;
                let payload = r.span(data)?;
                Item::Graph {
                    meta,
                    data: payload,
                }
            }
            5 => {
                let tag = r.text(data)?;
                let payload = r.span(data)?;
                let kind = match r.u8()? {
                    0 => GraphKind::Keras,
                    1 => {
                        let bits = r.u8()?;
                        if bits & !3 != 0 {
                            return None;
                        }
                        GraphKind::Run {
                            graph: bits & 1 != 0,
                            profile: bits & 2 != 0,
                        }
                    }
                    _ => return None,
                };
                let value_ordinal = r.usize()?;
                Item::GraphSummary {
                    kind,
                    tag,
                    data: payload,
                    value_ordinal,
                }
            }
            6 => Item::Hparams(Cow::Borrowed(r.span(data)?)),
            7 => Item::Layout(r.owned()?.to_vec()),
            8 => {
                let tag = r.text(data)?;
                let plugin = Cow::Borrowed(r.text(data)?);
                let json = r.owned()?.to_vec();
                Item::Fallback { tag, plugin, json }
            }
            _ => return None,
        };
        items.push(item);
    }
    let metadata = match r.u8()? {
        0 => MetadataHints::default(),
        1 => {
            let first = r.hint(data)?;
            let n = r.count_bytes(MAX_ITEMS, 33)?;
            let mut rest = Vec::with_capacity(n);
            for _ in 0..n {
                rest.push(r.hint(data)?);
            }
            MetadataHints {
                first: Some(first),
                rest,
            }
        }
        _ => return None,
    };
    if r.pos != cached.len() {
        return None;
    }
    Some(Event {
        step,
        wall_time,
        control,
        items,
        has_values,
        metadata,
    })
}

struct Writer<'a> {
    out: &'a mut Vec<u8>,
}
impl Writer<'_> {
    fn bytes(&mut self, b: &[u8]) {
        self.out.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.out.push(v);
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.u64(v as u64);
    }
    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }
    fn count(&mut self, v: usize) -> bool {
        if v > MAX_ITEMS {
            false
        } else {
            self.u64(v as u64);
            true
        }
    }
    fn owned(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.bytes(b);
    }
    fn span_exact(&mut self, frame: &[u8], b: &[u8]) -> bool {
        let base = frame.as_ptr() as usize;
        let start = b.as_ptr() as usize;
        let Some(offset) = start.checked_sub(base) else {
            return false;
        };
        let Some(end) = offset.checked_add(b.len()) else {
            return false;
        };
        if end > frame.len() {
            return false;
        }
        self.u64(offset as u64);
        self.u64(b.len() as u64);
        true
    }
    fn span(&mut self, frame: &[u8], b: &[u8]) -> bool {
        if self.span_exact(frame, b) {
            return true;
        }
        if b.is_empty() {
            self.u64(0);
            self.u64(0);
            true
        } else {
            false
        }
    }
    fn text(&mut self, frame: &[u8], s: &str) -> bool {
        self.span(frame, s.as_bytes())
    }
    fn hint(&mut self, frame: &[u8], h: &MetadataHint<'_>) -> bool {
        if !self.span_exact(frame, h.value) || !self.text(frame, h.tag) {
            return false;
        }
        match h.explicit {
            None => self.u8(0),
            Some(binding) => {
                self.u8(1);
                if !self.text(frame, binding.plugin) || !self.span(frame, binding.content) {
                    return false;
                }
            }
        }
        true
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let b = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(b)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(*self.take(1)?.first()?)
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn i64(&mut self) -> Option<i64> {
        Some(self.u64()? as i64)
    }
    fn usize(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }
    fn boolean(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn count(&mut self, max: usize) -> Option<usize> {
        let n = self.usize()?;
        (n <= max).then_some(n)
    }
    fn count_bytes(&mut self, max: usize, min_bytes: usize) -> Option<usize> {
        let n = self.count(max)?;
        (n <= self.data.len().saturating_sub(self.pos) / min_bytes).then_some(n)
    }
    fn span<'frame>(&mut self, frame: &'frame [u8]) -> Option<&'frame [u8]> {
        let offset = self.usize()?;
        let len = self.usize()?;
        frame.get(offset..offset.checked_add(len)?)
    }
    fn text<'frame>(&mut self, frame: &'frame [u8]) -> Option<&'frame str> {
        std::str::from_utf8(self.span(frame)?).ok()
    }
    fn owned(&mut self) -> Option<&'a [u8]> {
        let n = self.usize()?;
        self.take(n)
    }
    fn hint<'frame>(&mut self, frame: &'frame [u8]) -> Option<MetadataHint<'frame>> {
        let value = self.span(frame)?;
        let tag = self.text(frame)?;
        let explicit = match self.u8()? {
            0 => None,
            1 => Some(super::Binding {
                plugin: self.text(frame)?,
                content: self.span(frame)?,
            }),
            _ => return None,
        };
        Some(MetadataHint {
            value,
            tag,
            explicit,
        })
    }
}

fn dtype_id(v: Dtype) -> u8 {
    use Dtype::*;
    match v {
        Bool => 0,
        I8 => 1,
        I16 => 2,
        I32 => 3,
        I64 => 4,
        U8 => 5,
        U16 => 6,
        U32 => 7,
        U64 => 8,
        F16 => 9,
        F32 => 10,
        F64 => 11,
    }
}
fn dtype(v: u8) -> Option<Dtype> {
    use Dtype::*;
    Some(match v {
        0 => Bool,
        1 => I8,
        2 => I16,
        3 => I32,
        4 => I64,
        5 => U8,
        6 => U16,
        7 => U32,
        8 => U64,
        9 => F16,
        10 => F32,
        11 => F64,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_supported_fields_and_metadata_spans() {
        let frame = b"scalar-media-tag-payload-plugin-content-hint-one-hint-two";
        let scalar_tag = std::str::from_utf8(&frame[0..6]).unwrap();
        let media_tag = std::str::from_utf8(&frame[7..12]).unwrap();
        let payload = &frame[17..24];
        let plugin = std::str::from_utf8(&frame[25..31]).unwrap();
        let content = &frame[32..39];
        let first_value = &frame[40..48];
        let second_value = &frame[49..57];
        let event = Event {
            step: i64::MIN,
            wall_time: f64::from_bits(0x7ff8_0000_0000_1234),
            control: Some(Control::Version(f64::INFINITY)),
            items: vec![
                Item::Scalar {
                    tag: scalar_tag,
                    value: Number::Float(f64::from_bits(0xfff8_0000_0000_9876)),
                    dtype: Dtype::F64,
                    narrow: 14,
                },
                Item::Scalar {
                    tag: scalar_tag,
                    value: Number::Uint(u64::MAX),
                    dtype: Dtype::U64,
                    narrow: 0,
                },
                Item::Media {
                    kind: Media::Embedded { packed_float: true },
                    tag: media_tag,
                    data: payload,
                    sample: Some((2, 3)),
                    value_ordinal: 9,
                },
                Item::Histogram {
                    tag: scalar_tag,
                    buckets: vec![[
                        f64::NEG_INFINITY,
                        f64::from_bits(0x8000_0000_0000_0000),
                        f64::NAN,
                    ]],
                    narrow: 19,
                },
                Item::Hparams(Cow::Borrowed(content)),
            ],
            has_values: true,
            metadata: MetadataHints {
                first: Some(MetadataHint {
                    value: first_value,
                    tag: scalar_tag,
                    explicit: Some(super::super::Binding { plugin, content }),
                }),
                rest: vec![
                    MetadataHint {
                        value: second_value,
                        tag: media_tag,
                        explicit: Some(super::super::Binding {
                            plugin: "",
                            content: &frame[39..39],
                        }),
                    },
                    MetadataHint {
                        value: first_value,
                        tag: scalar_tag,
                        explicit: None,
                    },
                ],
            },
        };
        let mut encoded = Vec::new();
        encode(frame, &event, &mut encoded);
        let decoded = decode(frame, &encoded).unwrap();
        assert_eq!(decoded.step, i64::MIN);
        assert_eq!(decoded.wall_time.to_bits(), event.wall_time.to_bits());
        assert!(
            matches!(decoded.control, Some(Control::Version(v)) if v.to_bits() == f64::INFINITY.to_bits())
        );
        assert!(decoded.has_values);
        assert!(
            matches!(&decoded.items[0], Item::Scalar { value: Number::Float(v), narrow: 14, .. } if v.to_bits() == 0xfff8_0000_0000_9876)
        );
        assert!(matches!(
            &decoded.items[1],
            Item::Scalar {
                value: Number::Uint(u64::MAX),
                ..
            }
        ));
        assert!(
            matches!(&decoded.items[2], Item::Media { kind: Media::Embedded { packed_float: true }, sample: Some((2, 3)), value_ordinal: 9, data: got, .. } if *got == payload)
        );
        assert!(
            matches!(&decoded.items[3], Item::Histogram { buckets, narrow: 19, .. } if buckets[0][0] == f64::NEG_INFINITY && buckets[0][1].to_bits() == 0x8000_0000_0000_0000 && buckets[0][2].is_nan())
        );
        assert!(
            matches!(&decoded.items[4], Item::Hparams(Cow::Borrowed(value)) if *value == content)
        );
        let first = decoded.metadata.first.as_ref().unwrap();
        assert_eq!(first.value, first_value);
        assert_eq!(first.tag, scalar_tag);
        assert_eq!(first.explicit.unwrap().plugin, plugin);
        assert_eq!(first.explicit.unwrap().content, content);
        assert_eq!(decoded.metadata.rest.len(), 2);
        assert_eq!(decoded.metadata.rest[0].value, second_value);
        assert_eq!(decoded.metadata.rest[0].tag, media_tag);
        let explicit_empty = decoded.metadata.rest[0].explicit.unwrap();
        assert_eq!(explicit_empty.plugin, "");
        assert!(explicit_empty.content.is_empty());
        assert!(decoded.metadata.rest[1].explicit.is_none());
    }

    #[test]
    fn malformed_and_truncated_entries_are_fallbacks() {
        assert!(decode(b"", &[0]).is_none());
        assert!(decode(b"", &[EVENT]).is_none());
        assert!(decode(b"", &[0, 0]).is_none());
        assert!(decode(b"", &[0xff]).is_none());
        assert!(decode(b"", &[]).is_none());
    }

    #[test]
    fn an_unknown_narrow_float_type_is_a_fallback() {
        let frame = b"tag";
        let tag = std::str::from_utf8(frame).unwrap();
        let scalar = |narrow| Item::Scalar {
            tag,
            value: Number::Float(0.5),
            dtype: Dtype::F32,
            narrow,
        };
        let histogram = |narrow| Item::Histogram {
            tag,
            buckets: vec![[0.0, 1.0, 2.0]],
            narrow,
        };
        let decodes = |item| {
            let event = Event {
                step: 0,
                wall_time: 0.0,
                control: None,
                items: vec![item],
                has_values: true,
                metadata: MetadataHints::default(),
            };
            let mut encoded = Vec::new();
            encode(frame, &event, &mut encoded);
            decode(frame, &encoded).is_some()
        };
        assert!(decodes(scalar(25)));
        assert!(!decodes(scalar(1)));
        assert!(decodes(histogram(1)));
        assert!(!decodes(histogram(2)));
    }

    #[test]
    fn unsupported_owned_projection_falls_back_to_protobuf() {
        let frame = b"tag";
        let event = Event {
            step: 0,
            wall_time: 0.0,
            control: None,
            items: vec![Item::Tensor {
                tag: "tag",
                array: super::super::Array {
                    data: Cow::Borrowed(&[]),
                    dtype: 4,
                    shape: Vec::new(),
                },
            }],
            has_values: false,
            metadata: MetadataHints::default(),
        };
        let mut encoded = vec![0xaa];
        encode(frame, &event, &mut encoded);
        assert!(encoded.is_empty());
    }
}
