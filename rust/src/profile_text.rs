//! Bounded protobuf text output for RunMetadata profiles.

use std::collections::HashMap;
use std::fmt::{self, Write};
use std::str;

use prost_reflect::{DynamicMessage, Kind, MapKey, Value};

const MAX_DEPTH: usize = 100;
const INDENT: [u8; MAX_DEPTH * 2] = [b' '; MAX_DEPTH * 2];

pub(crate) fn render(message: &DynamicMessage, limit: usize) -> Option<Vec<u8>> {
    let mut out = Capped {
        bytes: Vec::new(),
        limit,
    };
    write_message(&mut out, message, 0).ok()?;
    if out.bytes.is_empty() {
        out.write_char('\n').ok()?;
    }
    Some(out.bytes)
}

struct Capped {
    bytes: Vec<u8>,
    limit: usize,
}

impl Capped {
    fn remaining(&self) -> usize {
        self.limit - self.bytes.len()
    }

    fn indent(&mut self, depth: usize) -> fmt::Result {
        self.write_str(str::from_utf8(&INDENT[..depth * 2]).map_err(|_| fmt::Error)?)
    }
}

impl Write for Capped {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if text.len() > self.remaining() {
            return Err(fmt::Error);
        }
        let len = self.bytes.len();
        let capacity = self.bytes.capacity();
        if len + text.len() > capacity {
            let next = capacity
                .saturating_mul(2)
                .max(64)
                .max(len + text.len())
                .min(self.limit);
            self.bytes
                .try_reserve_exact(next - len)
                .map_err(|_| fmt::Error)?;
        }
        self.bytes.extend_from_slice(text.as_bytes());
        Ok(())
    }
}

fn write_message(out: &mut Capped, message: &DynamicMessage, depth: usize) -> fmt::Result {
    if depth > MAX_DEPTH {
        return Err(fmt::Error);
    }
    for (field, value) in message.fields() {
        let kind = field.kind();
        let name = match &kind {
            Kind::Message(group) if field.is_group() => group.name(),
            _ => field.name(),
        };
        write_field(out, name, &kind, value, depth)?;
    }
    Ok(())
}

fn write_field(
    out: &mut Capped,
    name: &str,
    kind: &Kind,
    value: &Value,
    depth: usize,
) -> fmt::Result {
    match value {
        Value::List(items) => {
            for item in items {
                write_entry(out, name, kind, item, depth)?;
            }
            Ok(())
        }
        Value::Map(items) => write_map(out, name, kind, items, depth),
        _ => write_entry(out, name, kind, value, depth),
    }
}

fn write_entry(
    out: &mut Capped,
    name: &str,
    kind: &Kind,
    value: &Value,
    depth: usize,
) -> fmt::Result {
    out.indent(depth)?;
    out.write_str(name)?;
    match value {
        Value::Message(message) => {
            out.write_str(" {\n")?;
            write_message(out, message, depth + 1)?;
            out.indent(depth)?;
            out.write_str("}\n")
        }
        _ => {
            out.write_str(": ")?;
            write_scalar(out, kind, value)?;
            out.write_char('\n')
        }
    }
}

fn write_map(
    out: &mut Capped,
    name: &str,
    kind: &Kind,
    items: &HashMap<MapKey, Value>,
    depth: usize,
) -> fmt::Result {
    let Kind::Message(entry) = kind else {
        return Err(fmt::Error);
    };
    if depth >= MAX_DEPTH || items.len() > out.remaining() / 20 {
        return Err(fmt::Error);
    }
    let mut pairs = Vec::new();
    pairs
        .try_reserve_exact(items.len())
        .map_err(|_| fmt::Error)?;
    pairs.extend(items);
    pairs.sort_unstable_by_key(|(key, _)| *key);

    let value_kind = entry.map_entry_value_field().kind();
    for (key, value) in pairs {
        out.indent(depth)?;
        out.write_str(name)?;
        out.write_str(" {\n")?;
        out.indent(depth + 1)?;
        out.write_str("key: ")?;
        match key {
            MapKey::Bool(value) => write!(out, "{value}")?,
            MapKey::I32(value) => write!(out, "{value}")?,
            MapKey::I64(value) => write!(out, "{value}")?,
            MapKey::U32(value) => write!(out, "{value}")?,
            MapKey::U64(value) => write!(out, "{value}")?,
            MapKey::String(value) => write_quoted(out, value.as_bytes(), true)?,
        }
        out.write_char('\n')?;
        write_entry(out, "value", &value_kind, value, depth + 1)?;
        out.indent(depth)?;
        out.write_str("}\n")?;
    }
    Ok(())
}

fn write_scalar(out: &mut Capped, kind: &Kind, value: &Value) -> fmt::Result {
    match value {
        Value::Bool(value) => write!(out, "{value}"),
        Value::I32(value) => write!(out, "{value}"),
        Value::I64(value) => write!(out, "{value}"),
        Value::U32(value) => write!(out, "{value}"),
        Value::U64(value) => write!(out, "{value}"),
        Value::F32(value) => write_float(out, f64::from(*value), true),
        Value::F64(value) => write_float(out, *value, false),
        Value::String(value) => write_quoted(out, value.as_bytes(), true),
        Value::Bytes(value) => write_quoted(out, value, false),
        Value::EnumNumber(value) => {
            if let Kind::Enum(enumeration) = kind {
                if let Some(symbol) = enumeration.get_value(*value) {
                    return out.write_str(symbol.name());
                }
            }
            write!(out, "{value}")
        }
        _ => Err(fmt::Error),
    }
}

fn write_quoted(out: &mut Capped, bytes: &[u8], utf8: bool) -> fmt::Result {
    if bytes.len() > out.remaining().saturating_sub(2) {
        return Err(fmt::Error);
    }
    out.write_char('"')?;
    let mut start = 0;
    for (index, &byte) in bytes.iter().enumerate() {
        let mut octal = [
            b'\\',
            b'0' + (byte >> 6),
            b'0' + ((byte >> 3) & 7),
            b'0' + (byte & 7),
        ];
        let escape = match byte {
            b'\t' => "\\t",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'"' => "\\\"",
            b'\'' => "\\'",
            b'\\' => "\\\\",
            0..=31 | 127 => str::from_utf8_mut(&mut octal).map_err(|_| fmt::Error)?,
            128..=255 if !utf8 => str::from_utf8_mut(&mut octal).map_err(|_| fmt::Error)?,
            _ => continue,
        };
        out.write_str(str::from_utf8(&bytes[start..index]).map_err(|_| fmt::Error)?)?;
        out.write_str(escape)?;
        start = index + 1;
    }
    out.write_str(str::from_utf8(&bytes[start..]).map_err(|_| fmt::Error)?)?;
    out.write_char('"')
}

fn write_float(out: &mut Capped, value: f64, single: bool) -> fmt::Result {
    if value.is_nan() {
        return out.write_str("nan");
    }
    if value.is_sign_negative() {
        out.write_char('-')?;
    }
    let value = value.abs();
    if value.is_infinite() {
        return out.write_str("inf");
    }

    // Match upb's %g output: try the standard decimal precision first, then
    // use enough digits for a lossless round trip. Rust's scientific format
    // supplies the rounded digits; the exponent selects fixed or e notation.
    let mut precision = if single { 6 } else { 15 };
    let mut buffer = [0u8; 32];
    let scientific = loop {
        let mut tail = buffer.as_mut_slice();
        std::io::Write::write_fmt(&mut tail, format_args!("{:.*e}", precision - 1, value))
            .map_err(|_| fmt::Error)?;
        let len = 32 - tail.len();
        let scientific = str::from_utf8(&buffer[..len]).map_err(|_| fmt::Error)?;
        let exact = if single {
            scientific.parse::<f32>().map_err(|_| fmt::Error)? == value as f32
        } else {
            scientific.parse::<f64>().map_err(|_| fmt::Error)? == value
        };
        if exact {
            break scientific;
        }
        precision = if single { 9 } else { 17 };
    };
    let (digits, exponent) = scientific.split_once('e').ok_or(fmt::Error)?;
    let exponent: i32 = exponent.parse().map_err(|_| fmt::Error)?;
    let first = &digits[..1];
    let fraction = digits[2..].trim_end_matches('0');
    if exponent < -4 || exponent >= precision as i32 {
        out.write_str(first)?;
        if !fraction.is_empty() {
            out.write_char('.')?;
            out.write_str(fraction)?;
        }
        write!(out, "e{exponent:+03}")
    } else if exponent < 0 {
        out.write_str("0.")?;
        for _ in 0..(-exponent - 1) {
            out.write_char('0')?;
        }
        out.write_str(first)?;
        out.write_str(fraction)
    } else {
        out.write_str(first)?;
        let whole = (exponent as usize).min(fraction.len());
        out.write_str(&fraction[..whole])?;
        for _ in whole..exponent as usize {
            out.write_char('0')?;
        }
        if whole < fraction.len() {
            out.write_char('.')?;
            out.write_str(&fraction[whole..])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost_reflect::DescriptorPool;

    const PACKAGE: &str = "tboardfs.vendored.tensorboard";

    #[test]
    fn renders_ordered_repeats_maps_and_escaped_values() {
        let pool = DescriptorPool::decode(include_bytes!("run_metadata_descriptor.bin").as_slice())
            .unwrap();
        let mut attr = DynamicMessage::new(
            pool.get_message_by_name(&format!("{PACKAGE}.AttrValue"))
                .unwrap(),
        );
        attr.set_field_by_name("s", Value::Bytes(b"\0\xff\"\\\n".as_slice().into()));
        let mut node = DynamicMessage::new(
            pool.get_message_by_name(&format!("{PACKAGE}.NodeDef"))
                .unwrap(),
        );
        node.set_field_by_name(
            "input",
            Value::List(vec![
                Value::String("first".into()),
                Value::String("second".into()),
            ]),
        );
        node.set_field_by_name(
            "attr",
            Value::Map(HashMap::from([
                (
                    MapKey::String("z".into()),
                    Value::Message(DynamicMessage::new(
                        pool.get_message_by_name(&format!("{PACKAGE}.AttrValue"))
                            .unwrap(),
                    )),
                ),
                (MapKey::String("a".into()), Value::Message(attr)),
            ])),
        );
        node.set_field_by_name("name", Value::String("é\u{7f}".into()));
        let expected = concat!(
            "name: \"é\\177\"\n",
            "input: \"first\"\ninput: \"second\"\n",
            "attr {\n  key: \"a\"\n  value {\n    s: \"\\000\\377\\\"\\\\\\n\"\n  }\n}\n",
            "attr {\n  key: \"z\"\n  value {\n  }\n}\n",
        )
        .as_bytes();
        assert_eq!(render(&node, expected.len()).as_deref(), Some(expected));
        assert_eq!(render(&node, expected.len() - 1), None);
        assert_eq!(render(&node, 0), None);
    }

    #[test]
    fn formats_upb_float_spellings() {
        for (value, single, expected) in [
            (f64::from(f32::from_bits(1)), true, "1.4013e-45"),
            (1e-5, false, "1e-05"),
            (1e16, false, "1e+16"),
            (0.000125, false, "0.000125"),
            (123.5, false, "123.5"),
            (f64::from(1.234_567_9_f32), true, "1.23456788"),
            (-0.0, false, "-0"),
            (f64::NEG_INFINITY, false, "-inf"),
            (f64::NAN, false, "nan"),
        ] {
            let mut out = Capped {
                bytes: Vec::new(),
                limit: expected.len(),
            };
            write_float(&mut out, value, single).unwrap();
            assert_eq!(out.bytes, expected.as_bytes());
        }
    }
}
