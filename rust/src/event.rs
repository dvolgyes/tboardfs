use quick_protobuf::{BytesReader, Error, Result};

const MAX_ITEMS: usize = 65_536;
const MAX_GROUP_DEPTH: u8 = 16;
const DT_STRING: u32 = 7;
const MAX_REPEATED_TENSOR_BYTES: usize = 1024;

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
    Histogram {
        tag: &'a str,
        buckets: Vec<[f64; 3]>,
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
    let mut histogram_budget = MAX_ITEMS;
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
            42 => summary(
                wire.bytes()?,
                &mut event.items,
                &mut event.has_values,
                &mut histogram_budget,
            )?,
            26 | 34 | 50 | 58 | 66 | 74 => {
                wire.bytes()?;
                event.items.clear();
                histogram_budget = MAX_ITEMS;
                event.has_values = false;
            }
            _ => wire.skip(tag, 0)?,
        }
    }
    Ok(event)
}

fn summary<'a>(
    data: &'a [u8],
    items: &mut Vec<Item<'a>>,
    has_values: &mut bool,
    histogram_budget: &mut usize,
) -> Result<()> {
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next()? {
        if tag == 10 {
            *has_values = true;
            value(wire.bytes()?, items, histogram_budget)?;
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
    Histogram,
}

fn value<'a>(
    data: &'a [u8],
    items: &mut Vec<Item<'a>>,
    histogram_budget: &mut usize,
) -> Result<()> {
    let mut wire = Wire::new(data);
    let mut name = "";
    let mut plugin = "";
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
                let image = legacy_image(wire.bytes()?)?;
                if let Value::Image(current) = &mut active {
                    if image.is_some() {
                        *current = image;
                    }
                } else {
                    active = Value::Image(image);
                }
            }
            42 => {
                if !matches!(active, Value::Histogram) {
                    histogram = LegacyHistogram::default();
                }
                histogram.read(wire.bytes()?)?;
                active = Value::Histogram;
            }
            26 | 50 => {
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
        Value::Histogram => {
            if let Some(buckets) = histogram.buckets(*histogram_budget) {
                *histogram_budget -= buckets.len();
                reserve_items(items, 1)?;
                items.push(Item::Histogram { tag: name, buckets });
            }
        }
        Value::Tensor if plugin == "histograms" => {
            if let Some(buckets) = tensor.histogram(tensor_fields, *histogram_budget)? {
                *histogram_budget -= buckets.len();
                reserve_items(items, 1)?;
                items.push(Item::Histogram { tag: name, buckets });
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
                49 => self.add_double(f64::from_bits(wire.fixed64()?), false)?,
                50 => self.read_doubles(wire.bytes()?, false)?,
                57 => self.add_double(f64::from_bits(wire.fixed64()?), true)?,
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
            if values.len() == MAX_ITEMS {
                return Err(Error::Message("too many histogram buckets".into()));
            }
            values.push(f64::from_bits(wire.fixed64()?));
        }
        Ok(())
    }
    fn add_double(&mut self, value: f64, counts: bool) -> Result<()> {
        let values = if counts {
            &mut self.counts
        } else {
            &mut self.limits
        };
        if values.len() == MAX_ITEMS {
            return Err(Error::Message("too many histogram buckets".into()));
        }
        values.push(value);
        Ok(())
    }

    fn buckets(&self, budget: usize) -> Option<Vec<[f64; 3]>> {
        let Some(start) = self.counts.iter().position(|count| *count > 0.0) else {
            return Some(Vec::new());
        };
        let end = self.counts.iter().rposition(|count| *count > 0.0).unwrap();
        let inner_count = (end - start).min(self.limits.len().saturating_sub(start));
        let full_count = (end - start + 1).min(inner_count + 1);
        if full_count > budget {
            return None;
        }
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
        Some(buckets)
    }
}

#[derive(Default)]
struct Shape {
    rank: usize,
    first: u64,
    second: u64,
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
    fn histogram(&self, fields: &'a [u8], bucket_budget: usize) -> Result<Option<Vec<[f64; 3]>>> {
        if self.shape.unknown_rank
            || self.shape.rank != 2
            || self.shape.second != 3
            || self.shape.first > bucket_budget as u64
        {
            return Ok(None);
        }
        let (field, wire_type, width) = match self.dtype {
            1 => (5, 5, 4),
            2 => (6, 1, 8),
            3 | 13 => (7, 0, 4),
            4 | 12 | 6 | 11 => (7, 0, 1),
            5 | 15 | 16 | 17 => (7, 0, 2),
            9 => (10, 0, 8),
            14 | 19 => (13, 0, 2),
            22 => (16, 0, 4),
            23 => (17, 0, 8),
            _ => return Ok(None),
        };
        let elements = usize::try_from(self.shape.first)
            .ok()
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::Message("invalid histogram tensor shape".into()))?;
        let bytes = elements
            .checked_mul(width)
            .ok_or_else(|| Error::Message("invalid histogram tensor size".into()))?;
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
                let broadcast_width = if self.dtype == 14 { 4 } else { width };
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
                    _ => unreachable!(),
                };
            }
            buckets.push(bucket);
        }
        Ok(Some(buckets))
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
            Item::Histogram { tag, buckets } => {
                assert_eq!(*tag, "loss");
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
            Item::Histogram { tag, buckets } => {
                assert_eq!(*tag, "dist");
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
    fn ignores_tf2_histogram_with_oversized_declared_shape() {
        let mut dim = vec![8];
        dim.extend(varint(MAX_ITEMS as u64 + 1));
        let shape = [bytes_field(2, &dim), bytes_field(2, &[8, 3])].concat();
        let mut tensor = vec![8, 1];
        tensor.extend(bytes_field(2, &shape));
        let bytes = scalar_event(&tf2_histogram_value(b"large", &tensor));
        let event = decode(&bytes).unwrap();
        assert!(event.items.is_empty());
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
}
