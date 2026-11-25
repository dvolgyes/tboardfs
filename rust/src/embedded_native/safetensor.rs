use std::{borrow::Cow, collections::HashSet, fmt};

use serde_core::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

use super::HEADER_LIMIT;

type Extent = (u64, u64);

pub(super) fn matches(data: &[u8]) -> bool {
    if data.get(8) != Some(&b'{') {
        return false;
    }
    let size = u64::from_le_bytes(data[..8].try_into().unwrap());
    if !(2..=HEADER_LIMIT as u64).contains(&size) {
        return false;
    }
    let Some(header) = data.get(8..8 + size as usize) else {
        return false;
    };
    let payload = &data[8 + size as usize..];
    let Ok(Header(mut extents)) = serde_json::from_slice(header) else {
        return false;
    };
    if extents.is_empty() {
        return false;
    }
    extents.sort_unstable();
    let mut pos = 0;
    for (start, end) in extents {
        if start != pos {
            return false;
        }
        pos = end;
    }
    pos == payload.len() as u64
}

#[derive(Eq, Hash, PartialEq)]
struct Text<'a>(Cow<'a, str>);

struct TextVisitor;

impl<'de> Visitor<'de> for TextVisitor {
    type Value = Text<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON string")
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(Text(Cow::Borrowed(value)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Text(Cow::Owned(value.to_owned())))
    }
}

impl<'de> Deserialize<'de> for Text<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_str(TextVisitor)
    }
}

struct Header(Vec<Extent>);

impl<'de> Visitor<'de> for Header {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Safetensors header object")
    }

    fn visit_map<M: MapAccess<'de>>(mut self, mut map: M) -> Result<Self, M::Error> {
        let mut names = HashSet::new();
        while let Some(name) = map.next_key::<Text<'de>>()? {
            let metadata = name.0 == "__metadata__";
            if !names.insert(name) {
                return Err(de::Error::custom("duplicate Safetensors header key"));
            }
            if metadata {
                map.next_value::<Metadata>()?;
            } else {
                self.0.push(map.next_value::<Tensor>()?.0);
            }
        }
        Ok(self)
    }
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(Self(Vec::new()))
    }
}

struct Metadata;

impl<'de> Visitor<'de> for Metadata {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Safetensors metadata object with string values")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self, M::Error> {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<Text<'de>>()? {
            if !keys.insert(key) {
                return Err(de::Error::custom("duplicate Safetensors metadata key"));
            }
            map.next_value::<Text<'de>>()?;
        }
        Ok(self)
    }
}

impl<'de> Deserialize<'de> for Metadata {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(Self)
    }
}

struct Tensor(Extent);
struct TensorVisitor;

impl<'de> Visitor<'de> for TensorVisitor {
    type Value = Tensor;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Safetensors tensor descriptor")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Tensor, M::Error> {
        let (mut width, mut shape, mut offsets) = (None, None, None);
        while let Some(key) = map.next_key::<Text<'de>>()? {
            match key.0.as_ref() {
                "dtype" if width.is_none() => {
                    let dtype = map.next_value::<Text<'de>>()?;
                    width = Some(match dtype.0.as_ref() {
                        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
                        "I16" | "U16" | "F16" | "BF16" => 2,
                        "I32" | "U32" | "F32" => 4,
                        "I64" | "U64" | "F64" => 8,
                        _ => return Err(de::Error::custom("unknown Safetensors dtype")),
                    });
                }
                "shape" if shape.is_none() => shape = Some(map.next_value::<Shape>()?.0),
                "data_offsets" if offsets.is_none() => {
                    offsets = Some(map.next_value::<[i128; 2]>()?)
                }
                _ => {
                    return Err(de::Error::custom(
                        "unknown or duplicate Safetensors descriptor key",
                    ));
                }
            }
        }
        let width = width.ok_or_else(|| de::Error::missing_field("dtype"))?;
        let elements = shape.ok_or_else(|| de::Error::missing_field("shape"))?;
        let [start, end] = offsets.ok_or_else(|| de::Error::missing_field("data_offsets"))?;
        let (Ok(start), Ok(end)) = (u64::try_from(start), u64::try_from(end)) else {
            return Err(de::Error::custom("invalid Safetensors data offset"));
        };
        let size = end.checked_sub(start);
        if size.is_none() || elements.checked_mul(width) != size {
            return Err(de::Error::custom(
                "Safetensors extent does not match shape and dtype",
            ));
        }
        Ok(Tensor((start, end)))
    }
}

impl<'de> Deserialize<'de> for Tensor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(TensorVisitor)
    }
}

struct Shape(u64);
struct ShapeVisitor;

impl<'de> Visitor<'de> for ShapeVisitor {
    type Value = Shape;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an array of at most 64 nonnegative Safetensors dimensions")
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Shape, S::Error> {
        let mut product = Some(1_u64);
        let mut rank = 0;
        while let Some(dim) = seq.next_element::<i128>()? {
            rank += 1;
            if rank > 64 || !(0..=i128::from(i64::MAX)).contains(&dim) {
                return Err(de::Error::custom("invalid Safetensors shape"));
            }
            product = if dim == 0 {
                Some(0)
            } else {
                product.and_then(|n| n.checked_mul(dim as u64))
            };
        }
        product
            .map(Shape)
            .ok_or_else(|| de::Error::custom("Safetensors shape overflows"))
    }
}

impl<'de> Deserialize<'de> for Shape {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_seq(ShapeVisitor)
    }
}
