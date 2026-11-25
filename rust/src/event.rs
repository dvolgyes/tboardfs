use quick_protobuf::{BytesReader, Error, Result};

const MAX_ITEMS: usize = 65_536;
const MAX_GROUP_DEPTH: u8 = 16;
const DT_STRING: u32 = 7;

pub(crate) struct Event<'a> {
    pub step: i64,
    pub wall_time: f64,
    pub items: Vec<Item<'a>>,
    pub has_values: bool,
}

pub(crate) enum Item<'a> {
    Scalar {
        tag: &'a str,
        value: Number,
    },
    Image {
        tag: &'a str,
        data: &'a [u8],
        sample: Option<(usize, usize)>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Number {
    Float(f64),
    Int(i64),
    Uint(u64),
    Bool(bool),
}

struct Wire<'a> {
    data: &'a [u8],
    reader: BytesReader,
}

impl<'a> Wire<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            reader: BytesReader::from_bytes(data),
        }
    }

    fn rest(&self) -> &'a [u8] {
        &self.data[self.data.len() - self.reader.len()..]
    }

    fn next(&mut self) -> Result<Option<u32>> {
        if self.reader.is_eof() {
            return Ok(None);
        }
        let tag = u32::try_from(self.varint()?).map_err(|_| Error::Varint)?;
        if tag >> 3 == 0 {
            return Err(Error::Message("invalid protobuf field number".into()));
        }
        Ok(Some(tag))
    }

    fn varint(&mut self) -> Result<u64> {
        self.reader.read_varint64(self.data)
    }

    fn fixed32(&mut self) -> Result<u32> {
        self.reader.read_fixed32(self.data)
    }

    fn fixed64(&mut self) -> Result<u64> {
        self.reader.read_fixed64(self.data)
    }

    fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = usize::try_from(self.varint()?).map_err(|_| Error::Varint)?;
        let rest = self.rest();
        let data = rest.get(..len).ok_or(Error::UnexpectedEndOfBuffer)?;
        *self = Self::new(&rest[len..]);
        Ok(data)
    }

    fn string(&mut self) -> Result<&'a str> {
        Ok(std::str::from_utf8(self.bytes()?)?)
    }

    fn skip(&mut self, tag: u32, depth: u8) -> Result<()> {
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
            3 if depth < MAX_GROUP_DEPTH => {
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

pub(crate) fn decode(data: &[u8]) -> Result<Event<'_>> {
    let mut wire = Wire::new(data);
    let mut event = Event {
        step: 0,
        wall_time: 0.0,
        items: Vec::new(),
        has_values: false,
    };
    while let Some(tag) = wire.next()? {
        match tag {
            9 => event.wall_time = f64::from_bits(wire.fixed64()?),
            16 => event.step = wire.varint()? as i64,
            42 => summary(wire.bytes()?, &mut event.items, &mut event.has_values)?,
            26 | 34 | 50 | 58 | 66 | 74 => {
                wire.bytes()?;
                event.items.clear();
                event.has_values = false;
            }
            _ => wire.skip(tag, 0)?,
        }
    }
    Ok(event)
}

fn summary<'a>(data: &'a [u8], items: &mut Vec<Item<'a>>, has_values: &mut bool) -> Result<()> {
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next()? {
        if tag == 10 {
            *has_values = true;
            value(wire.bytes()?, items)?;
        } else {
            wire.skip(tag, 0)?;
        }
    }
    Ok(())
}

fn reserve_items(items: &[Item<'_>], count: usize) -> Result<()> {
    if count > MAX_ITEMS - items.len() {
        return Err(Error::Message("too many typed items in Event".into()));
    }
    Ok(())
}

#[derive(Default)]
enum Value<'a> {
    #[default]
    Other,
    Scalar(Number),
    Image(Option<&'a [u8]>),
    Tensor,
}

fn value<'a>(data: &'a [u8], items: &mut Vec<Item<'a>>) -> Result<()> {
    let mut wire = Wire::new(data);
    let mut name = "";
    let mut plugin = "";
    let mut active = Value::Other;
    let mut tensor = Tensor::default();
    let mut tensor_fields = &[][..];
    while !wire.reader.is_eof() {
        let field = wire.rest();
        match wire.next()?.ok_or(Error::UnexpectedEndOfBuffer)? {
            10 => name = wire.string()?,
            21 => active = Value::Scalar(Number::Float(f32::from_bits(wire.fixed32()?) as f64)),
            34 => {
                let image = legacy_image(wire.bytes()?)?;
                if let Value::Image(current) = &mut active {
                    if image.is_some() {
                        *current = image;
                    }
                } else {
                    active = Value::Image(image);
                }
            }
            26 | 42 | 50 => {
                wire.bytes()?;
                active = Value::Other;
            }
            58 => {
                wire.string()?;
            }
            66 => {
                if !matches!(active, Value::Tensor) {
                    tensor = Tensor::default();
                    tensor_fields = field;
                }
                tensor.read(wire.bytes()?)?;
                active = Value::Tensor;
            }
            74 => read_metadata(wire.bytes()?, &mut plugin)?,
            tag => wire.skip(tag, 0)?,
        }
    }
    match active {
        Value::Scalar(value) => {
            reserve_items(items, 1)?;
            items.push(Item::Scalar { tag: name, value });
        }
        Value::Image(Some(data)) if !data.is_empty() => {
            reserve_items(items, 1)?;
            items.push(Item::Image {
                tag: name,
                data,
                sample: None,
            });
        }
        Value::Tensor if tensor.dtype == DT_STRING => {
            tensor.images(tensor_fields, plugin, name, items)?;
        }
        Value::Tensor if plugin == "scalars" => {
            if let Some(value) = tensor.number() {
                reserve_items(items, 1)?;
                items.push(Item::Scalar { tag: name, value });
            }
        }
        _ => {}
    }
    Ok(())
}

fn legacy_image(data: &[u8]) -> Result<Option<&[u8]>> {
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

fn read_metadata<'a>(data: &'a [u8], plugin: &mut &'a str) -> Result<()> {
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next()? {
        match tag {
            10 => {
                let mut fields = Wire::new(wire.bytes()?);
                while let Some(field) = fields.next()? {
                    if field == 10 {
                        *plugin = fields.string()?;
                    } else {
                        fields.skip(field, 0)?;
                    }
                }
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
struct Shape {
    rank: usize,
    first: u64,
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
                    if self.rank == 0 {
                        self.first = size;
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
}

#[derive(Clone, Copy, Default)]
struct Repeated {
    first: u64,
    count: u8,
}

impl Repeated {
    fn add(&mut self, raw: u64, count: u8) {
        if self.count == 0 {
            self.first = raw;
        }
        self.count = (self.count + count).min(2);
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
            self.add(first, if data.len() == width { 1 } else { 2 });
        }
        Ok(())
    }
}

#[derive(Default)]
struct Tensor<'a> {
    dtype: u32,
    content: &'a [u8],
    shape: Shape,
    numbers: [Repeated; 8],
    strings: usize,
    empty_image: bool,
    not_image_envelope: bool,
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
                    if self.strings < 2 {
                        self.not_image_envelope |= !dimension(data);
                    } else {
                        self.empty_image |= data.is_empty();
                        self.not_image_envelope |= !image_signature(data);
                    }
                    self.strings += 1;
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

    fn number(&self) -> Option<Number> {
        if self.shape.unknown_rank || self.shape.not_singleton {
            return None;
        }
        let (index, width) = match self.dtype {
            1 => (0, 4),
            2 => (1, 8),
            3 | 13 => (2, 4),
            4 | 12 => (2, 1),
            5 | 15 | 16 | 17 => (2, 2),
            6 | 11 => (2, 1),
            9 => (3, 8),
            10 => (4, 1),
            14 | 19 => (5, 2),
            22 => (6, 4),
            23 => (7, 8),
            _ => return None,
        };
        let raw = if self.content.is_empty() {
            let repeated = self.numbers[index];
            if repeated.count > 1 {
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
        Some(match self.dtype {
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
            _ => unreachable!(),
        })
    }

    fn images(
        &self,
        fields: &'a [u8],
        plugin: &str,
        name: &'a str,
        items: &mut Vec<Item<'a>>,
    ) -> Result<()> {
        if !self.content.is_empty()
            || self.shape.unknown_rank
            || self.shape.rank != 1
            || self.shape.first != self.strings as u64
            || self.strings < 3
            || self.empty_image
            || !(plugin == "images" || (plugin.is_empty() && !self.not_image_envelope))
        {
            return Ok(());
        }
        let total = self.strings - 2;
        reserve_items(items, total)?;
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
                let data = tensor.bytes()?;
                if index >= 2 {
                    items.push(Item::Image {
                        tag: name,
                        data,
                        sample: (total > 1).then_some((index - 2, total)),
                    });
                }
                index += 1;
            }
        }
        Ok(())
    }
}

fn half(raw: u16) -> f64 {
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

    #[test]
    fn ignores_tensor_from_unrelated_plugin() {
        let tensor = [8, 1, 45, 0, 0, 128, 63];
        let metadata = bytes_field(1, &bytes_field(1, b"my_plugin"));
        let mut value = bytes_field(1, b"plugin/value");
        value.extend(bytes_field(8, &tensor));
        value.extend(bytes_field(9, &metadata));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert!(event.items.is_empty());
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
            Item::Image { tag, data, sample } => {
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
        let mut value = bytes_field(1, b"train/examples");
        value.extend(bytes_field(8, &tensor));
        let data = scalar_event(&value);
        let event = decode(&data).unwrap();
        assert_eq!(event.items.len(), 2);
        for (index, item) in event.items.iter().enumerate() {
            match item {
                Item::Image { sample, .. } => assert_eq!(*sample, Some((index, 2))),
                _ => panic!("expected TF2 image"),
            }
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
}
