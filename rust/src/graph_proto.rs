//! Bounded MetaGraphDef parsing with Python-compatible deterministic GraphDef output.
use std::cmp::Ordering;
use std::collections::BTreeMap;

#[path = "graph_schema.rs"]
mod schema;
use schema::SCHEMA;

pub(crate) const MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_DEPTH: usize = 100;
const MAX_VALUES: usize = 1_000_000;

pub(crate) fn graph_from_meta(data: &[u8]) -> Option<Vec<u8>> {
    let mut meta = parse(data, 0)?;
    match meta.fields.remove(&2) {
        Some((_, Value::Child(graph))) => encode(*graph),
        None => Some(Vec::new()),
        _ => None,
    }
}

pub(crate) fn normalize_graph(data: &[u8]) -> Option<Vec<u8>> {
    encode(parse(data, 1)?)
}

fn parse(data: &[u8], schema: usize) -> Option<Message<'_>> {
    if data.len() > MAX_BYTES {
        return None;
    }
    let mut budget = MAX_VALUES;
    let mut graph = Message::default();
    graph.merge(schema, data, 0, &mut budget)?;
    Some(graph)
}

fn encode(mut graph: Message<'_>) -> Option<Vec<u8>> {
    graph.measure();
    if graph.len > MAX_BYTES {
        return None;
    }
    let mut output = Vec::with_capacity(graph.len);
    graph.encode(&mut output);
    Some(output)
}

#[derive(Clone, Copy)]
enum Kind {
    Varint,
    Int32,
    Uint32,
    SInt64,
    Bool,
    Fixed32,
    Fixed64,
    Text,
    Bytes,
    Message(usize),
}

impl Kind {
    fn wire(self) -> u8 {
        match self {
            Self::Varint | Self::Int32 | Self::Uint32 | Self::SInt64 | Self::Bool => 0,
            Self::Fixed64 => 1,
            Self::Text | Self::Bytes | Self::Message(_) => 2,
            Self::Fixed32 => 5,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cardinality {
    Implicit,
    Present,
    Oneof(usize),
    Repeated,
    Packed,
    Map,
}

#[derive(Clone, Copy)]
struct Field(u32, Kind, Cardinality);

#[derive(Clone, Copy)]
enum Scalar<'a> {
    Number(u64),
    Bytes(&'a [u8]),
}

impl Scalar<'_> {
    fn is_default(self) -> bool {
        match self {
            Self::Number(n) => n == 0,
            Self::Bytes(b) => b.is_empty(),
        }
    }
    fn number(self, kind: Kind) -> Option<u64> {
        let Self::Number(n) = self else { return None };
        Some(if matches!(kind, Kind::SInt64) {
            (n << 1) ^ ((n as i64 >> 63) as u64)
        } else {
            n
        })
    }
    fn len(self, kind: Kind) -> usize {
        match self {
            Self::Bytes(b) => varint_len(b.len() as u64) + b.len(),
            Self::Number(_) => match kind.wire() {
                1 => 8,
                5 => 4,
                _ => varint_len(self.number(kind).unwrap()),
            },
        }
    }
    fn encode(self, kind: Kind, out: &mut Vec<u8>) {
        match self {
            Self::Bytes(b) => {
                put_varint(b.len() as u64, out);
                out.extend_from_slice(b);
            }
            Self::Number(n) => match kind.wire() {
                1 => out.extend_from_slice(&n.to_le_bytes()),
                5 => out.extend_from_slice(&(n as u32).to_le_bytes()),
                _ => put_varint(self.number(kind).unwrap(), out),
            },
        }
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum MapKey<'a> {
    Number(u64),
    Bytes(&'a [u8]),
}

impl Ord for MapKey<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Number(a), Self::Number(b)) => b.cmp(a),
            (Self::Bytes(a), Self::Bytes(b)) => {
                let common = a.len().min(b.len());
                a[..common]
                    .cmp(&b[..common])
                    .then_with(|| b.len().cmp(&a.len()))
            }
            (Self::Number(_), Self::Bytes(_)) => Ordering::Less,
            (Self::Bytes(_), Self::Number(_)) => Ordering::Greater,
        }
    }
}
impl PartialOrd for MapKey<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
enum Value<'a> {
    Scalar(Scalar<'a>),
    Child(Box<Message<'a>>),
    Scalars(Vec<Scalar<'a>>, usize),
    Children(Vec<Message<'a>>),
    Map(BTreeMap<MapKey<'a>, Message<'a>>),
}
#[derive(Default)]
struct Message<'a> {
    fields: BTreeMap<u32, (Field, Value<'a>)>,
    unknown: Vec<&'a [u8]>,
    len: usize,
}

impl<'a> Message<'a> {
    fn merge(&mut self, id: usize, data: &'a [u8], depth: usize, budget: &mut usize) -> Option<()> {
        if depth > MAX_DEPTH {
            return None;
        }
        let fields = SCHEMA[id];
        let mut input = Input(data);
        while !input.0.is_empty() {
            spend(budget)?;
            let start = input.0;
            let (number, wire) = input.tag()?;
            let field = fields
                .binary_search_by_key(&number, |f| f.0)
                .ok()
                .map(|i| fields[i]);
            let Some(field @ Field(_, kind, card)) =
                field.filter(|f| f.1.wire() == wire || (f.2 == Cardinality::Packed && wire == 2))
            else {
                input.skip(number, wire, depth, budget)?;
                self.unknown.push(&start[..start.len() - input.0.len()]);
                continue;
            };
            if let Cardinality::Oneof(group) = card {
                for sibling in fields {
                    if sibling.0 != number && sibling.2 == Cardinality::Oneof(group) {
                        self.fields.remove(&sibling.0);
                    }
                }
            }
            if let Kind::Message(child_id) = kind {
                let bytes = input.bytes()?;
                match card {
                    Cardinality::Map => {
                        let mut member = Message::default();
                        member.merge(child_id, bytes, depth + 1, budget)?;
                        member.unknown.clear();
                        let [key_field, value_field] = SCHEMA[child_id] else {
                            unreachable!("map schema")
                        };
                        let key = member.force_map_field(*key_field)?;
                        member.force_map_field(*value_field);
                        let key = match key {
                            Scalar::Bytes(b) => MapKey::Bytes(b),
                            Scalar::Number(n) => MapKey::Number(n),
                        };
                        let (_, Value::Map(map)) = self
                            .fields
                            .entry(number)
                            .or_insert_with(|| (field, Value::Map(BTreeMap::new())))
                        else {
                            unreachable!()
                        };
                        map.insert(key, member);
                    }
                    Cardinality::Repeated => {
                        let (_, Value::Children(list)) = self
                            .fields
                            .entry(number)
                            .or_insert_with(|| (field, Value::Children(Vec::new())))
                        else {
                            unreachable!()
                        };
                        let mut child = Message::default();
                        child.merge(child_id, bytes, depth + 1, budget)?;
                        list.push(child);
                    }
                    _ => {
                        let (_, Value::Child(child)) = self
                            .fields
                            .entry(number)
                            .or_insert_with(|| (field, Value::Child(Box::default())))
                        else {
                            unreachable!()
                        };
                        child.merge(child_id, bytes, depth + 1, budget)?;
                    }
                }
            } else if matches!(card, Cardinality::Repeated | Cardinality::Packed) {
                let (_, Value::Scalars(list, _)) = self
                    .fields
                    .entry(number)
                    .or_insert_with(|| (field, Value::Scalars(Vec::new(), 0)))
                else {
                    unreachable!()
                };
                if card == Cardinality::Packed && wire == 2 {
                    let mut packed = Input(input.bytes()?);
                    while !packed.0.is_empty() {
                        spend(budget)?;
                        list.push(packed.scalar(kind)?);
                    }
                } else {
                    list.push(input.scalar(kind)?);
                }
            } else {
                let value = input.scalar(kind)?;
                self.fields.insert(number, (field, Value::Scalar(value)));
            }
        }
        Some(())
    }

    fn force_map_field(&mut self, Field(number, kind, _): Field) -> Option<Scalar<'a>> {
        let value = self.fields.entry(number).or_insert_with(|| {
            let value = match kind {
                Kind::Text | Kind::Bytes => Value::Scalar(Scalar::Bytes(&[])),
                Kind::Message(_) => Value::Child(Box::default()),
                _ => Value::Scalar(Scalar::Number(0)),
            };
            (Field(number, kind, Cardinality::Present), value)
        });
        value.0.2 = Cardinality::Present;
        match &value.1 {
            Value::Scalar(scalar) => Some(*scalar),
            Value::Child(_) => None,
            _ => unreachable!("map field cardinality"),
        }
    }

    fn measure(&mut self) {
        self.len = self.unknown.iter().map(|b| b.len()).sum();
        for (Field(number, kind, card), value) in self.fields.values_mut() {
            let tag_len = varint_len(u64::from(*number) << 3);
            self.len += match value {
                Value::Scalar(scalar) => {
                    if *card != Cardinality::Implicit || !scalar.is_default() {
                        tag_len + scalar.len(*kind)
                    } else {
                        0
                    }
                }
                Value::Child(child) => tag_len + child.measure_child(),
                Value::Children(list) => list.iter_mut().map(|m| tag_len + m.measure_child()).sum(),
                Value::Map(map) => map.values_mut().map(|m| tag_len + m.measure_child()).sum(),
                Value::Scalars(list, packed_len) => {
                    let len: usize = list.iter().map(|s| s.len(*kind)).sum();
                    if list.is_empty() {
                        0
                    } else if *card == Cardinality::Packed {
                        *packed_len = len;
                        tag_len + varint_len(len as u64) + len
                    } else {
                        tag_len * list.len() + len
                    }
                }
            };
        }
    }

    fn measure_child(&mut self) -> usize {
        self.measure();
        varint_len(self.len as u64) + self.len
    }

    fn encode(&self, out: &mut Vec<u8>) {
        for (&number, &(Field(_, kind, card), ref value)) in &self.fields {
            let tag = (u64::from(number) << 3) | u64::from(kind.wire());
            match value {
                Value::Scalar(s) => {
                    if card != Cardinality::Implicit || !s.is_default() {
                        put_varint(tag, out);
                        s.encode(kind, out);
                    }
                }
                Value::Child(child) => child.encode_child(tag, out),
                Value::Children(list) => {
                    for child in list {
                        child.encode_child(tag, out);
                    }
                }
                Value::Map(map) => {
                    for child in map.values() {
                        child.encode_child(tag, out);
                    }
                }
                Value::Scalars(list, packed_len) => {
                    if list.is_empty() {
                        continue;
                    }
                    if card == Cardinality::Packed {
                        put_varint((tag & !7) | 2, out);
                        put_varint(*packed_len as u64, out);
                        for s in list {
                            s.encode(kind, out);
                        }
                    } else {
                        for s in list {
                            put_varint(tag, out);
                            s.encode(kind, out);
                        }
                    }
                }
            }
        }
        for raw in &self.unknown {
            out.extend_from_slice(raw);
        }
    }

    fn encode_child(&self, tag: u64, out: &mut Vec<u8>) {
        put_varint(tag, out);
        put_varint(self.len as u64, out);
        self.encode(out);
    }
}

struct Input<'a>(&'a [u8]);
impl<'a> Input<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        if count > self.0.len() {
            return None;
        }
        let (prefix, remaining) = self.0.split_at(count);
        self.0 = remaining;
        Some(prefix)
    }
    fn varint(&mut self, max_bytes: usize) -> Option<u64> {
        let mut value = 0u64;
        for i in 0..max_bytes {
            let (&byte, remaining) = self.0.split_first()?;
            self.0 = remaining;
            if (max_bytes == 5 && i == 4 && byte > 15) || (i == 9 && byte > 1) {
                return None;
            }
            value |= u64::from(byte & 127) << (i * 7);
            if byte < 128 {
                return Some(value);
            }
        }
        None
    }
    fn tag(&mut self) -> Option<(u32, u8)> {
        let tag = u32::try_from(self.varint(5)?).ok()?;
        let number = tag >> 3;
        (number != 0).then_some((number, (tag & 7) as u8))
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.varint(10)?).ok()?;
        self.take(len)
    }
    fn scalar(&mut self, kind: Kind) -> Option<Scalar<'a>> {
        let number = match kind {
            Kind::Varint => self.varint(10)?,
            Kind::Int32 => self.varint(10)? as i32 as i64 as u64,
            Kind::Uint32 => u64::from(self.varint(10)? as u32),
            Kind::SInt64 => {
                let n = self.varint(10)?;
                (n >> 1) ^ (0u64.wrapping_sub(n & 1))
            }
            Kind::Bool => u64::from(self.varint(10)? != 0),
            Kind::Fixed32 => u64::from(u32::from_le_bytes(self.take(4)?.try_into().ok()?)),
            Kind::Fixed64 => u64::from_le_bytes(self.take(8)?.try_into().ok()?),
            Kind::Text | Kind::Bytes => {
                let bytes = self.bytes()?;
                if matches!(kind, Kind::Text) {
                    std::str::from_utf8(bytes).ok()?;
                }
                return Some(Scalar::Bytes(bytes));
            }
            Kind::Message(_) => unreachable!(),
        };
        Some(Scalar::Number(number))
    }
    fn skip(&mut self, number: u32, wire: u8, depth: usize, budget: &mut usize) -> Option<()> {
        match wire {
            0 => {
                self.varint(10)?;
            }
            1 => {
                self.take(8)?;
            }
            2 => {
                self.bytes()?;
            }
            3 if depth < MAX_DEPTH => loop {
                spend(budget)?;
                let (field, wire) = self.tag()?;
                if wire == 4 {
                    return (field == number).then_some(());
                }
                self.skip(field, wire, depth + 1, budget)?;
            },
            5 => {
                self.take(4)?;
            }
            _ => return None,
        }
        Some(())
    }
}

fn spend(budget: &mut usize) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    Some(())
}
fn varint_len(n: u64) -> usize {
    (64 - n.leading_zeros()).max(1).div_ceil(7) as usize
}
fn put_varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

#[cfg(test)]
mod tests {
    use super::graph_from_meta;

    #[test]
    fn derives_graph_with_unknown_tensor_dimension() {
        // GraphDef.node.attr["shape"].shape.dim.size = -1.
        let graph = b"\x0a\x1a\x2a\x18\x0a\x05shape\x12\x0f\x3a\x0d\x12\x0b\x08\
                      \xff\xff\xff\xff\xff\xff\xff\xff\xff\x01";
        let mut meta = vec![0x12, graph.len() as u8];
        meta.extend_from_slice(graph);
        assert_eq!(graph_from_meta(&meta).as_deref(), Some(graph.as_slice()));
    }
}
