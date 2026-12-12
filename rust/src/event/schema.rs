//! Validation of a record against the vendored Event schema, by the rules of
//! Python's upb parser, so that both backends agree on which records are corrupt.

use std::sync::LazyLock;

use prost_reflect::{DescriptorPool, Kind, MessageDescriptor, Syntax};
use quick_protobuf::{Error, Result};

use super::{MAX_DEPTH, Wire};

const EVENT: &str = "tboardfs.vendored.tensorboard.Event";

static SCHEMA: LazyLock<Schema> = LazyLock::new(Schema::load);

/// Checks that `data` parses as an Event, as upb would parse it.
///
/// A field with an unexpected wire type is an unknown field, as in upb.
/// Unknown fields are checked only for framing and group nesting.
pub(super) fn validate(data: &[u8]) -> Result<()> {
    SCHEMA.message(data, 0, 0)
}

#[derive(Clone, Copy)]
enum Field {
    Message(usize),
    Text,
    Packed(Packed),
}

#[derive(Clone, Copy)]
enum Packed {
    Varint,
    Fixed32,
    Fixed64,
}

/// Field rules of every message reachable from Event; index 0 is Event.
struct Schema(Vec<Vec<(u32, Field)>>);

impl Schema {
    fn load() -> Self {
        let pool = DescriptorPool::decode(include_bytes!("../event_descriptor.bin").as_slice())
            .expect("valid bundled Event descriptors");
        let mut messages = vec![pool.get_message_by_name(EVENT).expect("bundled Event")];
        let mut tables = Vec::new();
        while let Some(message) = messages.get(tables.len()).cloned() {
            let proto3 = message.parent_file().syntax() == Syntax::Proto3;
            let mut fields = Vec::new();
            for field in message.fields() {
                let rule = match field.kind() {
                    Kind::Message(nested) if !field.is_group() => {
                        Field::Message(position(&mut messages, nested))
                    }
                    Kind::String if proto3 => Field::Text,
                    Kind::Double | Kind::Fixed64 | Kind::Sfixed64 if field.is_list() => {
                        Field::Packed(Packed::Fixed64)
                    }
                    Kind::Float | Kind::Fixed32 | Kind::Sfixed32 if field.is_list() => {
                        Field::Packed(Packed::Fixed32)
                    }
                    Kind::Int32
                    | Kind::Int64
                    | Kind::Uint32
                    | Kind::Uint64
                    | Kind::Sint32
                    | Kind::Sint64
                    | Kind::Bool
                    | Kind::Enum(_)
                        if field.is_list() =>
                    {
                        Field::Packed(Packed::Varint)
                    }
                    _ => continue,
                };
                fields.push((field.number(), rule));
            }
            fields.sort_unstable_by_key(|(number, _)| *number);
            tables.push(fields);
        }
        Self(tables)
    }

    fn message(&self, data: &[u8], index: usize, depth: u8) -> Result<()> {
        let fields = &self.0[index];
        let mut wire = Wire::new(data);
        while let Some(tag) = wire.next()? {
            let field = fields
                .binary_search_by_key(&(tag >> 3), |(number, _)| *number)
                .map(|found| fields[found].1);
            match (tag & 7, field) {
                (2, Ok(Field::Message(nested))) => {
                    self.message(wire.bytes()?, nested, nest(depth)?)?
                }
                (2, Ok(Field::Text)) => _ = std::str::from_utf8(wire.bytes()?)?,
                (2, Ok(Field::Packed(packed))) => packed.check(wire.bytes()?)?,
                _ => skip(&mut wire, tag, depth)?,
            }
        }
        Ok(())
    }
}

fn position(messages: &mut Vec<MessageDescriptor>, message: MessageDescriptor) -> usize {
    match messages.iter().position(|known| *known == message) {
        Some(index) => index,
        None => {
            messages.push(message);
            messages.len() - 1
        }
    }
}

impl Packed {
    fn check(self, data: &[u8]) -> Result<()> {
        let width = match self {
            Self::Varint => {
                let mut wire = Wire::new(data);
                while !wire.rest().is_empty() {
                    wire.varint()?;
                }
                return Ok(());
            }
            Self::Fixed32 => 4,
            Self::Fixed64 => 8,
        };
        if data.len().is_multiple_of(width) {
            Ok(())
        } else {
            Err(Error::UnexpectedEndOfBuffer)
        }
    }
}

fn nest(depth: u8) -> Result<u8> {
    if depth < MAX_DEPTH {
        Ok(depth + 1)
    } else {
        Err(Error::Message(format!(
            "protobuf nesting exceeds {MAX_DEPTH} levels"
        )))
    }
}

fn skip(wire: &mut Wire<'_>, tag: u32, depth: u8) -> Result<()> {
    if tag & 7 != 3 {
        return wire.skip(tag, 0);
    }
    let depth = nest(depth)?;
    loop {
        let field = wire.next()?.ok_or(Error::UnexpectedEndOfBuffer)?;
        if field == tag + 1 {
            return Ok(());
        }
        skip(wire, field, depth)?;
    }
}

#[cfg(test)]
mod tests {
    use super::validate;

    fn delimited(tag: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        let mut len = body.len();
        while len >= 0x80 {
            out.push(len as u8 | 0x80);
            len >>= 7;
        }
        out.push(len as u8);
        out.extend(body);
        out
    }

    fn tensor(body: &[u8]) -> Vec<u8> {
        delimited(0x2a, &delimited(0x0a, &delimited(0x42, body)))
    }

    #[test]
    fn packed_fixed_width_values_must_be_whole() {
        assert!(validate(&tensor(&delimited(0x2a, &[0; 8]))).is_ok());
        assert!(validate(&tensor(&delimited(0x2a, &[0; 7]))).is_err());
        assert!(validate(&tensor(&delimited(0x3a, b"\x01\x80\x01"))).is_ok());
        assert!(validate(&tensor(&delimited(0x3a, b"\x01\x80"))).is_err());
    }

    #[test]
    fn bytes_fields_and_unknown_fields_are_not_text() {
        assert!(validate(&tensor(&delimited(0x42, b"\xff"))).is_ok());
        assert!(validate(&delimited(0x7a, b"\xff")).is_ok());
    }

    #[test]
    fn messages_and_groups_share_the_nesting_limit() {
        let nested = |depth: usize| {
            let mut body = Vec::new();
            for _ in 0..depth {
                body = delimited(0x7a, &delimited(0x1a, &body));
            }
            tensor(&body)
        };
        assert!(validate(&nested(48)).is_ok());
        assert!(validate(&nested(49)).is_err());
        let groups = |depth: usize| {
            let mut summary = vec![0x7b; depth];
            summary.extend(vec![0x7c; depth]);
            delimited(0x2a, &summary)
        };
        assert!(validate(&groups(99)).is_ok());
        assert!(validate(&groups(100)).is_err());
    }
}
