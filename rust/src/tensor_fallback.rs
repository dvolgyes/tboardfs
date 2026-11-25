use std::fmt::{self, Write};

use base64::{Engine, engine::general_purpose::STANDARD};
use quick_protobuf::{Error, Result};

use super::Wire;
use crate::table::write_json_string;

const VALUE_FIELDS: &[(u32, Scalar)] = &[
    (5, Scalar::Float),
    (6, Scalar::Double),
    (7, Scalar::Int32),
    (9, Scalar::Float),
    (10, Scalar::Int64),
    (11, Scalar::Bool),
    (12, Scalar::Double),
    (13, Scalar::Int32),
    (16, Scalar::UInt32),
    (17, Scalar::UInt64),
];

pub(super) fn render(
    fields: &[u8],
    tag: &str,
    plugin: &str,
    plugin_content: &[u8],
    has_tensor: bool,
    budget: usize,
) -> Result<Option<Vec<u8>>> {
    let mut tensor = Tensor::default();
    walk_tensor(fields, has_tensor, |wire, field| tensor.read(wire, field))?;

    let mut json = Json::new(budget);
    json.push(b"{\"plugin_name\":");
    json.string(plugin);
    json.push(b",\"tag\":");
    json.string(tag);
    if !plugin_content.is_empty() {
        json.push(b",\"plugin_content\":");
        json.bytes(plugin_content);
    }
    if has_tensor {
        json.push(b",\"tensor\":{\"dtype\":");
        json.number(tensor.dtype);
        if tensor.has_shape {
            json.push(b",\"shape\":[");
            let mut first = true;
            if !json.exceeded {
                walk_tensor(fields, true, |wire, field| {
                    if field == 18 {
                        read_shape(wire.bytes()?, &mut tensor.unknown_rank, |size| {
                            json.separator(&mut first);
                            json.number(size);
                        })
                    } else {
                        wire.skip(field, 0)
                    }
                })?;
            }
            json.push(b"]");
            if tensor.unknown_rank {
                json.push(b",\"unknown_rank\":true");
            }
        }
        if !tensor.content.is_empty() {
            json.push(b",\"tensor_content\":");
            json.bytes(tensor.content);
        }
        if tensor.values != 0 {
            json.push(b",\"values\":{");
            let mut first_field = true;
            for &(number, scalar) in VALUE_FIELDS {
                if json.exceeded {
                    break;
                }
                if tensor.values & (1 << number) == 0 {
                    continue;
                }
                json.separator(&mut first_field);
                json.push(b"\"");
                json.number(number);
                json.push(b"\":[");
                let mut first = true;
                walk_tensor(fields, true, |wire, field| {
                    if field >> 3 == number {
                        scalar.read(wire, field, Some((&mut json, &mut first)))?;
                        Ok(())
                    } else {
                        wire.skip(field, 0)
                    }
                })?;
                json.push(b"]");
            }
            json.push(b"}");
        }
        if tensor.has_strings && !json.exceeded {
            json.push(b",\"string_val\":[");
            let mut first = true;
            walk_tensor(fields, true, |wire, field| {
                if field == 66 {
                    json.separator(&mut first);
                    json.bytes(wire.bytes()?);
                    Ok(())
                } else {
                    wire.skip(field, 0)
                }
            })?;
            json.push(b"]");
        }
        json.push(b"}");
    }
    json.push(b"}\n");
    Ok((!json.exceeded).then_some(json.data))
}

fn walk_tensor<'a>(
    fields: &'a [u8],
    has_tensor: bool,
    mut visit: impl FnMut(&mut Wire<'a>, u32) -> Result<()>,
) -> Result<()> {
    let mut value = Wire::new(fields);
    while let Some(tag) = value.next()? {
        if has_tensor && tag == 66 {
            let mut tensor = Wire::new(value.bytes()?);
            while let Some(field) = tensor.next()? {
                visit(&mut tensor, field)?;
            }
        } else {
            value.skip(tag, 0)?;
        }
    }
    Ok(())
}

#[derive(Default)]
struct Tensor<'a> {
    dtype: i32,
    has_shape: bool,
    unknown_rank: bool,
    content: &'a [u8],
    values: u32,
    has_strings: bool,
}

impl<'a> Tensor<'a> {
    fn read(&mut self, wire: &mut Wire<'a>, field: u32) -> Result<()> {
        match field {
            8 => self.dtype = wire.varint()? as i32,
            18 => {
                self.has_shape = true;
                read_shape(wire.bytes()?, &mut self.unknown_rank, |_| {})?;
            }
            34 => self.content = wire.bytes()?,
            66 => {
                wire.bytes()?;
                self.has_strings = true;
            }
            _ => {
                let number = field >> 3;
                if let Some(&(_, scalar)) = VALUE_FIELDS.iter().find(|&&(n, _)| n == number) {
                    if scalar.read(wire, field, None)? {
                        self.values |= 1 << number;
                    }
                } else {
                    wire.skip(field, 0)?;
                }
            }
        }
        Ok(())
    }
}

fn read_shape(data: &[u8], unknown_rank: &mut bool, mut dim: impl FnMut(i64)) -> Result<()> {
    let mut shape = Wire::new(data);
    while let Some(field) = shape.next()? {
        match field {
            18 => {
                let mut dimension = Wire::new(shape.bytes()?);
                let mut size = 0;
                while let Some(field) = dimension.next()? {
                    match field {
                        8 => size = dimension.varint()? as i64,
                        18 => {
                            dimension.string()?;
                        }
                        _ => dimension.skip(field, 0)?,
                    }
                }
                dim(size);
            }
            24 => *unknown_rank = shape.varint()? != 0,
            _ => shape.skip(field, 0)?,
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Scalar {
    Float,
    Double,
    Int32,
    Int64,
    Bool,
    UInt32,
    UInt64,
}

impl Scalar {
    fn read(
        self,
        wire: &mut Wire<'_>,
        field: u32,
        mut output: Option<(&mut Json, &mut bool)>,
    ) -> Result<bool> {
        let (kind, width) = match self {
            Self::Float => (5, 4),
            Self::Double => (1, 8),
            _ => (0, 0),
        };
        let scanning = output.is_none();
        let mut emit = |value| {
            if let Some((json, first)) = output.as_mut() {
                if !json.exceeded {
                    json.separator(first);
                    self.emit(json, value);
                }
            }
        };
        match field & 7 {
            2 => {
                let data = wire.bytes()?;
                if width != 0 {
                    if data.len() % width != 0 {
                        return Err(Error::UnexpectedEndOfBuffer);
                    }
                    if scanning {
                        return Ok(!data.is_empty());
                    }
                }
                let mut packed = Wire::new(data);
                while !packed.rest().is_empty() {
                    emit(Self::bits(&mut packed, kind)?);
                }
                Ok(!data.is_empty())
            }
            actual if actual == kind => {
                emit(Self::bits(wire, kind)?);
                Ok(true)
            }
            _ => {
                wire.skip(field, 0)?;
                Ok(false)
            }
        }
    }

    fn bits(wire: &mut Wire<'_>, kind: u32) -> Result<u64> {
        match kind {
            5 => Ok(wire.fixed32()?.into()),
            1 => wire.fixed64(),
            _ => wire.varint(),
        }
    }

    fn emit(self, json: &mut Json, value: u64) {
        match self {
            Self::Float => json.float(f64::from(f32::from_bits(value as u32))),
            Self::Double => json.float(f64::from_bits(value)),
            Self::Int32 => json.number(value as i32),
            Self::Int64 => json.number(value as i64),
            Self::Bool => json.push(if value == 0 { b"false" } else { b"true" }),
            Self::UInt32 => json.number(value as u32),
            Self::UInt64 => json.number(value),
        }
    }
}

struct Json {
    data: Vec<u8>,
    budget: usize,
    exceeded: bool,
}

impl Json {
    fn new(budget: usize) -> Self {
        Self {
            data: Vec::new(),
            budget,
            exceeded: false,
        }
    }

    fn reserve(&mut self, len: usize) -> bool {
        if self.exceeded || len > self.budget - self.data.len() {
            self.exceeded = true;
            return false;
        }
        let needed = self.data.len() + len;
        if needed > self.data.capacity() {
            let capacity = needed.max(self.data.capacity().saturating_mul(2).max(64));
            self.data
                .reserve_exact(capacity.min(self.budget) - self.data.len());
        }
        true
    }

    fn push(&mut self, data: &[u8]) {
        if self.reserve(data.len()) {
            self.data.extend_from_slice(data);
        }
    }

    fn separator(&mut self, first: &mut bool) {
        if !std::mem::replace(first, false) {
            self.push(b",");
        }
    }

    fn number(&mut self, value: impl fmt::Display) {
        write!(self, "{value}").expect("writing JSON to a byte vector cannot fail");
    }

    fn float(&mut self, value: f64) {
        if value.is_finite() {
            self.push(ryu::Buffer::new().format_finite(value).as_bytes());
        } else if value.is_nan() {
            self.push(b"\"NaN\"");
        } else if value.is_sign_positive() {
            self.push(b"\"Infinity\"");
        } else {
            self.push(b"\"-Infinity\"");
        }
    }

    fn string(&mut self, value: &str) {
        if self.exceeded {
            return;
        }
        let mut len = value.len() + 2;
        let available = self.budget - self.data.len();
        for byte in value.bytes() {
            if len > available {
                self.exceeded = true;
                return;
            }
            len += match byte {
                b'"' | b'\\' | b'\x08' | b'\x0c' | b'\n' | b'\r' | b'\t' => 1,
                0..=31 => 5,
                _ => 0,
            };
        }
        if self.reserve(len) {
            write_json_string(&mut self.data, value)
                .expect("writing JSON to a byte vector cannot fail");
        }
    }

    fn bytes(&mut self, bytes: &[u8]) {
        if self.exceeded {
            return;
        }
        match std::str::from_utf8(bytes) {
            Ok(value) => self.string(value),
            Err(_) => {
                let len = bytes.len().div_ceil(3) * 4;
                if self.reserve(len + b"{\"base64\":\"\"}".len()) {
                    self.push(b"{\"base64\":\"");
                    let start = self.data.len();
                    self.data.resize(start + len, 0);
                    STANDARD
                        .encode_slice(bytes, &mut self.data[start..])
                        .expect("output is sized for padded base64");
                    self.push(b"\"}");
                }
            }
        }
    }
}

impl fmt::Write for Json {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        self.push(value.as_bytes());
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::render;

    fn varint(mut value: usize, output: &mut Vec<u8>) {
        while value >= 0x80 {
            output.push(value as u8 | 0x80);
            value >>= 7;
        }
        output.push(value as u8);
    }

    fn bytes_field(number: u8, value: &[u8], output: &mut Vec<u8>) {
        output.push(number << 3 | 2);
        varint(value.len(), output);
        output.extend_from_slice(value);
    }

    fn tensor(value: &[u8], output: &mut Vec<u8>) {
        bytes_field(8, value, output);
    }

    #[test]
    fn renders_merged_packed_unpacked_and_binary_values() {
        let mut shape = vec![18, 2, 8, 0x7f];
        shape.extend_from_slice(&[24, 1]);
        let mut first = vec![8, 3];
        bytes_field(2, &shape, &mut first);
        first.extend_from_slice(&[45, 0, 0, 0x80, 0x3f]);
        bytes_field(5, &[0, 0, 0, 0x40], &mut first);
        bytes_field(8, &[0xff, 0], &mut first);
        let mut second = vec![8, 7];
        bytes_field(4, b"raw", &mut second);

        let mut fields = Vec::new();
        tensor(&first, &mut fields);
        tensor(&second, &mut fields);
        let output = render(&fields, "tag", "unknown", &[], true, 4096)
            .unwrap()
            .unwrap();
        let text = std::str::from_utf8(&output).unwrap();
        assert!(text.contains("\"dtype\":7"));
        assert!(text.contains("\"shape\":[127]"));
        assert!(text.contains("\"unknown_rank\":true"));
        assert!(text.contains("\"tensor_content\":\"raw\""));
        assert!(text.contains("\"5\":[1.0,2.0]"));
        assert!(text.contains("\"string_val\":[{\"base64\":\"/wA=\"}]"));
    }

    #[test]
    fn supports_metadata_only_and_obeys_budget() {
        assert_eq!(
            render(&[], "tag", "plugin", b"\xff", false, 256).unwrap(),
            Some(
                b"{\"plugin_name\":\"plugin\",\"tag\":\"tag\",\"plugin_content\":{\"base64\":\"/w==\"}}\n"
                    .to_vec()
            )
        );
        assert_eq!(render(&[], "tag", "plugin", &[], false, 1).unwrap(), None);
    }

    #[test]
    fn rejects_malformed_suffix_even_when_output_would_exceed_budget() {
        assert!(render(&[0x42, 2, 8], "tag", "plugin", &[], true, 1).is_err());
    }
}
