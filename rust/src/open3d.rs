use std::borrow::Cow;
use std::io::Write;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::Value;

use crate::event::Wire;
use crate::table::write_json_string;

const MAX_INDEX_BYTES: usize = 1 << 16;
const RANGE_FIELDS: [&str; 6] = [
    "start",
    "size",
    "masked_crc32c",
    "aux_start",
    "aux_size",
    "aux_masked_crc32c",
];

pub(crate) fn manifest(
    json: &[u8],
    step: i64,
    asset: impl FnOnce(&str, u64) -> Option<String>,
) -> Option<Vec<u8>> {
    if json.len() > MAX_INDEX_BYTES * 2 {
        return None;
    }
    let payload: Value = serde_json::from_slice(json).ok()?;
    let data = tensor_bytes(&payload)?;
    let mut wire = Wire::new(&data);
    let mut version = 0;
    let mut filename = "";
    let mut references = Vec::new();
    let mut seen = 0u128;
    let mut end = Some(0);
    let mut output = b"{\"start_size\":[".to_vec();
    let rows_start = output.len();
    while let Some(tag) = wire.next().ok()? {
        match tag {
            8 => version = wire.varint().ok()? as i32,
            18 => {
                let (property, step_ref) = reference(wire.bytes().ok()?)?;
                let name = property_name(property)?;
                let bit = 1u128 << property;
                if seen & bit != 0 || step_ref >= u64::try_from(step).ok()? {
                    return None;
                }
                seen |= bit;
                references.push((name, step_ref));
            }
            26 => {
                let mut batch = Wire::new(wire.bytes().ok()?);
                while let Some(field) = batch.next().ok()? {
                    match field {
                        10 => filename = batch.string().ok()?,
                        18 => {
                            let row = range(batch.bytes().ok()?)?;
                            end = end.zip(range_end(row)).map(|(a, b)| a.max(b));
                            if output.len() != rows_start {
                                output.push(b',');
                            }
                            append_range(&mut output, row).ok()?;
                        }
                        _ => batch.skip(field, 0).ok()?,
                    }
                }
            }
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    if version != 14
        || output.len() == rows_start
        || !filename.ends_with(".msgpack")
        || filename.contains('/')
        || filename.contains('\0')
    {
        return None;
    }
    output.extend_from_slice(b"],\"filename\":");
    write_json_string(&mut output, filename).ok()?;
    output.extend_from_slice(b",\"property_references\":{");
    for (index, (name, step_ref)) in references.into_iter().enumerate() {
        if index != 0 {
            output.push(b',');
        }
        write!(output, "\"{name}\":{step_ref}").ok()?;
    }
    output.extend_from_slice(b"},\"version\":14,\"asset\":");
    if let Some(path) = end.and_then(|end| asset(filename, end)) {
        write_json_string(&mut output, &path).ok()?;
    } else {
        output.extend_from_slice(b"null");
    }
    output.extend_from_slice(b"}\n");
    Some(output)
}

fn tensor_bytes(payload: &Value) -> Option<Cow<'_, [u8]>> {
    if payload.get("plugin_name")?.as_str()? != "Open3D" {
        return None;
    }
    let tensor = payload.get("tensor")?.as_object()?;
    if tensor.get("dtype")?.as_u64()? != 7
        || !tensor.get("shape")?.as_array()?.is_empty()
        || !matches!(tensor.get("unknown_rank"), None | Some(Value::Bool(false)))
        || tensor.contains_key("tensor_content")
    {
        return None;
    }
    let [value] = tensor.get("string_val")?.as_array()?.as_slice() else {
        return None;
    };
    let data = match value {
        Value::String(text) => Cow::Borrowed(text.as_bytes()),
        Value::Object(object) if object.len() == 1 => {
            let encoded = object.get("base64")?.as_str()?;
            if encoded.len() > MAX_INDEX_BYTES.div_ceil(3) * 4 {
                return None;
            }
            Cow::Owned(STANDARD.decode(encoded).ok()?)
        }
        _ => return None,
    };
    (!data.is_empty() && data.len() <= MAX_INDEX_BYTES).then_some(data)
}

fn reference(data: &[u8]) -> Option<(u32, u64)> {
    let (mut property, mut step) = (0, 0);
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next().ok()? {
        match tag {
            8 => property = wire.varint().ok()? as u32,
            16 => step = wire.varint().ok()?,
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    Some((property, step))
}

fn range(data: &[u8]) -> Option<[u64; 6]> {
    let mut values = [0; 6];
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next().ok()? {
        match tag {
            8 | 16 | 32 | 40 => values[(tag / 8 - 1) as usize] = wire.varint().ok()?,
            24 | 48 => values[(tag / 8 - 1) as usize] = wire.varint().ok()? as u32 as u64,
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    (values[1] != 0).then_some(values)
}

fn range_end([start, size, _, aux_start, aux_size, _]: [u64; 6]) -> Option<u64> {
    let end = start.checked_add(size)?;
    if aux_size == 0 {
        Some(end)
    } else {
        Some(end.max(aux_start.checked_add(aux_size)?))
    }
}

fn append_range(output: &mut Vec<u8>, values: [u64; 6]) -> std::io::Result<()> {
    output.push(b'{');
    for (index, (name, value)) in RANGE_FIELDS.into_iter().zip(values).enumerate() {
        if index != 0 {
            output.push(b',');
        }
        write!(output, "\"{name}\":{value}")?;
    }
    output.push(b'}');
    Ok(())
}

fn property_name(property: u32) -> Option<&'static str> {
    Some(match property {
        0 => "vertex_positions",
        1 => "vertex_normals",
        2 => "vertex_colors",
        3 => "vertex_texture_uvs",
        4 => "triangle_indices",
        5 => "triangle_colors",
        6 => "triangle_normals",
        7 => "triangle_texture_uvs",
        8 => "line_indices",
        9 => "line_colors",
        64 => "material_scalar_metallic",
        65 => "material_scalar_roughness",
        66 => "material_scalar_reflectance",
        68 => "material_scalar_clear_coat",
        69 => "material_scalar_clear_coat_roughness",
        70 => "material_scalar_anisotropy",
        71 => "material_scalar_ambient_occlusion",
        73 => "material_scalar_transmission",
        75 => "material_scalar_thickness",
        76 => "material_scalar_absorption_distance",
        80 => "material_vector_base_color",
        83 => "material_vector_normal",
        88 => "material_vector_absorption_color",
        96 => "material_texture_map_metallic",
        97 => "material_texture_map_roughness",
        98 => "material_texture_map_reflectance",
        100 => "material_texture_map_clear_coat",
        101 => "material_texture_map_clear_coat_roughness",
        102 => "material_texture_map_anisotropy",
        103 => "material_texture_map_ambient_occlusion",
        105 => "material_texture_map_transmission",
        107 => "material_texture_map_thickness",
        108 => "material_texture_map_albedo",
        111 => "material_texture_map_normal",
        116 => "material_texture_map_absorption_color",
        117 => "material_texture_map_ao_rough_metal",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn field(output: &mut Vec<u8>, value: u64) {
        let mut value = value;
        while value >= 128 {
            output.push(value as u8 | 0x80);
            value >>= 7;
        }
        output.push(value as u8);
    }

    fn message(output: &mut Vec<u8>, tag: u8, data: &[u8]) {
        output.push(tag);
        field(output, data.len() as u64);
        output.extend_from_slice(data);
    }

    fn row(values: &[u64]) -> Vec<u8> {
        let mut output = Vec::new();
        for (index, &value) in values.iter().enumerate() {
            output.push((index as u8 + 1) << 3);
            field(&mut output, value);
        }
        output
    }

    fn index(filename: &str, rows: &[&[u64]], refs: &[&[u64]]) -> Vec<u8> {
        let mut batch = Vec::new();
        message(&mut batch, 10, filename.as_bytes());
        for values in rows {
            message(&mut batch, 18, &row(values));
        }
        let mut output = vec![8, 14];
        for values in refs {
            message(&mut output, 18, &row(values));
        }
        message(&mut output, 26, &batch);
        output
    }

    fn fallback(data: &[u8]) -> Value {
        let value = match std::str::from_utf8(data) {
            Ok(text) => json!(text),
            Err(_) => json!({"base64": STANDARD.encode(data)}),
        };
        json!({"plugin_name": "Open3D", "tensor": {"dtype": 7, "shape": [], "string_val": [value]}})
    }

    fn render(payload: Value, asset: impl FnOnce(&str, u64) -> Option<String>) -> Option<Value> {
        let output = manifest(&serde_json::to_vec(&payload).unwrap(), 5, asset)?;
        Some(serde_json::from_slice(&output).unwrap())
    }

    #[test]
    fn emits_manifest_with_present_or_missing_asset() {
        let data = index(
            "mesh.msgpack",
            &[&[1, 2, 300, 5, 10, 7], &[2, 9]],
            &[&[0, 4]],
        );
        let payload = fallback(&data);
        assert!(payload["tensor"]["string_val"][0].is_object());
        let path = "plugins/Open3D/~assets/mesh.msgpack";
        let mut expected = json!({
            "asset": path,
            "filename": "mesh.msgpack",
            "version": 14,
            "property_references": {"vertex_positions": 4},
            "start_size": [
                {"start": 1, "size": 2, "masked_crc32c": 300, "aux_start": 5, "aux_size": 10, "aux_masked_crc32c": 7},
                {"start": 2, "size": 9, "masked_crc32c": 0, "aux_start": 0, "aux_size": 0, "aux_masked_crc32c": 0}
            ]
        });
        let present = render(payload.clone(), |name, end| {
            assert_eq!((name, end), ("mesh.msgpack", 15));
            Some(path.to_owned())
        });
        assert_eq!(present, Some(expected.clone()));
        expected["asset"] = Value::Null;
        assert_eq!(render(payload, |_, _| None), Some(expected));
    }

    #[test]
    fn rejects_bad_references_and_ranges_before_asset_lookup() {
        for data in [
            index("mesh.msgpack", &[&[0, 1]], &[&[10, 4]]),
            index("mesh.msgpack", &[&[0, 1]], &[&[1, 5]]),
            index("mesh.msgpack", &[&[0, 1]], &[&[1, 4], &[1, 3]]),
            index("mesh.msgpack", &[], &[]),
            index("mesh.msgpack", &[&[1, 0]], &[]),
            index("../mesh.msgpack", &[&[1, 2]], &[]),
            index("bad\0name.msgpack", &[&[1, 2]], &[]),
        ] {
            assert!(
                render(fallback(&data), |_, _| panic!(
                    "invalid index reached resolver"
                ))
                .is_none()
            );
        }
    }

    #[test]
    fn preserves_overflowing_ranges_without_an_asset() {
        for values in [[u64::MAX, 1, 0, 0, 0], [0, 1, 0, u64::MAX, 1]] {
            let data = index("mesh.msgpack", &[&values], &[]);
            let manifest = render(fallback(&data), |_, _| panic!("unrepresentable end")).unwrap();
            assert!(manifest["asset"].is_null());
            assert_eq!(
                manifest["start_size"][0][RANGE_FIELDS[if values[0] == 0 { 3 } else { 0 }]],
                u64::MAX
            );
        }
        let data = index("mesh.msgpack", &[&[u64::MAX - 1, 1, 0, u64::MAX, 0]], &[]);
        render(fallback(&data), |_, end| {
            assert_eq!(end, u64::MAX);
            None
        })
        .unwrap();
    }

    #[test]
    fn validates_fallback_tensor_and_protobuf() {
        let data = index("mesh.msgpack", &[&[0, 1]], &[]);
        let payload = fallback(&data);
        assert!(payload["tensor"]["string_val"][0].is_string());
        assert!(render(payload.clone(), |_, _| None).is_some());
        for (key, value) in [
            ("dtype", json!(1)),
            ("shape", json!([1])),
            ("unknown_rank", json!(true)),
            ("tensor_content", json!("not empty")),
            ("string_val", json!([{"base64": "!"}])),
            ("string_val", json!(["", ""])),
        ] {
            let mut invalid = payload.clone();
            invalid["tensor"][key] = value;
            assert!(render(invalid, |_, _| panic!("invalid tensor reached resolver")).is_none());
        }
        let mut invalid = payload;
        invalid["plugin_name"] = json!("open3d");
        assert!(render(invalid, |_, _| panic!("wrong plugin reached resolver")).is_none());
        let mut wrong_version = data.clone();
        wrong_version[1] = 13;
        for data in [
            &data[..data.len() - 1],
            &wrong_version,
            &[0],
            &vec![b'x'; MAX_INDEX_BYTES + 1],
        ] {
            assert!(
                render(fallback(data), |_, _| panic!(
                    "invalid protobuf reached resolver"
                ))
                .is_none()
            );
        }
        assert!(manifest(b"{", 5, |_, _| panic!("invalid JSON reached resolver")).is_none());
    }
}
