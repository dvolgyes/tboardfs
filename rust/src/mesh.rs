use std::io::{self, Cursor, Write};

use crate::event::{Array, Cell, Number, Wire};
use crate::table::write_json_string;

const COMPONENTS: [&str; 3] = ["vertices", "faces", "colors"];
const SUFFIXES: [&str; 3] = ["_VERTEX", "_FACE", "_COLOR"];
const MAX_METADATA: usize = 1024 * 1024;
const MAX_SHAPE: usize = 65_536;
const MAX_OUTPUT: usize = 128 * 1024 * 1024;

pub(crate) struct Part {
    component: Option<usize>,
    name: String,
    config: String,
    shape: Vec<i32>,
}

impl Part {
    pub(crate) fn parse(content: &[u8], tag: &str) -> Option<(String, Self)> {
        if content.len() > MAX_METADATA {
            return None;
        }
        let mut wire = Wire::new(content);
        let (mut kind, mut name, mut config) = (0, "", "");
        let mut shape = Vec::new();
        while let Some(field) = wire.next().ok()? {
            match field {
                18 => name = wire.string().ok()?,
                24 => kind = wire.varint().ok()? as i32,
                42 => config = wire.string().ok()?,
                48 => {
                    if shape.len() == MAX_SHAPE {
                        return None;
                    }
                    shape.push(wire.varint().ok()? as i32);
                }
                50 => {
                    let bytes = wire.bytes().ok()?;
                    let mut packed = Wire::new(bytes);
                    while !packed.rest().is_empty() {
                        if shape.len() == MAX_SHAPE {
                            return None;
                        }
                        shape.push(packed.varint().ok()? as i32);
                    }
                }
                _ => wire.skip(field, 0).ok()?,
            }
        }
        let component = match kind {
            0 => return None,
            1..=3 => Some(kind as usize - 1),
            _ => None,
        };
        let base = component
            .and_then(|i| tag.strip_suffix(SUFFIXES[i]))
            .unwrap_or(if name.is_empty() { tag } else { name });
        Some((
            base.to_owned(),
            Self {
                component,
                name: name.to_owned(),
                config: config.to_owned(),
                shape,
            },
        ))
    }
}

#[derive(Default)]
pub(crate) struct Group {
    metadata: Option<Part>,
    arrays: [Option<Array<'static>>; 3],
}

impl Group {
    pub(crate) fn push(&mut self, part: Part, array: Array<'static>) {
        if array.len() == 0 {
            return;
        }
        if let Some(i) = part.component {
            self.arrays[i] = Some(array);
        }
        if self.metadata.is_none() {
            self.metadata = Some(part);
        }
    }

    pub(crate) fn render(self) -> io::Result<Vec<(&'static str, Vec<u8>)>> {
        let [Some(vertices), faces, colors] = &self.arrays else {
            return Ok(Vec::new());
        };
        let mut files = Vec::with_capacity(4);
        let mut remaining = MAX_OUTPUT;
        if let Some(vertices) = Batched::new(vertices) {
            let faces = faces.as_ref().and_then(Batched::new).filter(|faces| {
                (0..faces.array.len())
                    .all(|i| whole(faces.array.cell(i), vertices.count - 1, true).is_some())
            });
            let colors = colors.as_ref().and_then(Batched::new).filter(|colors| {
                (colors.batch, colors.count) == (vertices.batch, vertices.count)
                    && (0..colors.array.len())
                        .all(|i| whole(colors.array.cell(i), 255, false).is_some())
            });
            let obj = obj(vertices, faces, colors, remaining)?;
            take_budget(&mut remaining, obj.len())?;
            files.push(("obj", obj));
            if !vertices.array.dtype_name().starts_with("complex") {
                let ply = ply(vertices, faces, colors, remaining)?;
                take_budget(&mut remaining, ply.len())?;
                files.push(("ply", ply));
            }
        }
        let metadata = self.metadata.as_ref().unwrap();
        let mut json = b"{\"name\":".to_vec();
        write_json_string(&mut json, &metadata.name)?;
        json.extend_from_slice(b",\"content_types\":[");
        let mut first = true;
        for (name, _) in COMPONENTS
            .iter()
            .zip(&self.arrays)
            .filter(|(_, a)| a.is_some())
        {
            comma(&mut json, &mut first);
            write_json_string(&mut json, name)?;
        }
        json.extend_from_slice(b"],\"shape\":[");
        first = true;
        for dim in &metadata.shape {
            comma(&mut json, &mut first);
            write!(json, "{dim}")?;
        }
        json.extend_from_slice(b"],\"json_config\":");
        write_json_string(&mut json, &metadata.config)?;
        json.push(b'}');
        take_budget(&mut remaining, json.len())?;
        files.push(("npz", npz(self.arrays, remaining)?));
        files.push(("json", json));
        Ok(files)
    }
}

fn comma(output: &mut Vec<u8>, first: &mut bool) {
    if !std::mem::replace(first, false) {
        output.push(b',');
    }
}

fn output_limit() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "mesh projection exceeds output limit",
    )
}

fn take_budget(remaining: &mut usize, size: usize) -> io::Result<()> {
    *remaining = remaining.checked_sub(size).ok_or_else(output_limit)?;
    Ok(())
}

fn npz(arrays: [Option<Array<'static>>; 3], budget: usize) -> io::Result<Vec<u8>> {
    let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let mut remaining = budget;
    take_budget(&mut remaining, 1024)?;
    for (name, array) in ["vertices.npy", "faces.npy", "colors.npy"]
        .into_iter()
        .zip(arrays)
    {
        let Some(array) = array else { continue };
        let header = array.npy_header()?;
        let bytes = array.into_bytes();
        take_budget(&mut remaining, header.len() + bytes.len())?;
        archive
            .start_file(name, options)
            .map_err(io::Error::other)?;
        archive.write_all(&header)?;
        archive.write_all(&bytes)?;
    }
    let output = archive.finish().map_err(io::Error::other)?.into_inner();
    if output.len() > budget {
        return Err(output_limit());
    }
    Ok(output)
}

#[derive(Clone, Copy)]
struct Batched<'a> {
    array: &'a Array<'static>,
    batch: usize,
    count: usize,
}

impl<'a> Batched<'a> {
    fn new(array: &'a Array<'static>) -> Option<Self> {
        let (batch, count) = match *array.shape() {
            [count, 3] => (1, count),
            [batch, count, 3] => (batch, count),
            _ => return None,
        };
        let (batch, count) = (usize::try_from(batch).ok()?, usize::try_from(count).ok()?);
        if batch == 0 || count == 0 || batch.checked_mul(count)?.checked_mul(3)? != array.len() {
            return None;
        }
        Some(Self {
            array,
            batch,
            count,
        })
    }

    fn small_float(self) -> bool {
        matches!(self.array.dtype_name(), "float16" | "float32")
    }
}

fn whole(cell: Cell<'_>, max: usize, allow_bool: bool) -> Option<usize> {
    let value = match cell {
        Cell::Real(Number::Int(n)) => usize::try_from(n).ok()?,
        Cell::Real(Number::Uint(n)) => usize::try_from(n).ok()?,
        Cell::Real(Number::Bool(n)) if allow_bool => usize::from(n),
        Cell::Real(Number::Float(n)) if n >= 0.0 && n <= max as f64 && n.fract() == 0.0 => {
            n as usize
        }
        _ => return None,
    };
    (value <= max).then_some(value)
}

fn obj(
    vertices: Batched<'_>,
    faces: Option<Batched<'_>>,
    colors: Option<Batched<'_>>,
    budget: usize,
) -> io::Result<Vec<u8>> {
    let mut out = b"# TensorBoard mesh export\n".to_vec();
    for batch in 0..vertices.batch {
        if vertices.batch > 1 {
            writeln!(out, "o mesh_{batch}")?;
        }
        let offset = batch * vertices.count;
        for row in offset..offset + vertices.count {
            out.push(b'v');
            for i in row * 3..(row + 1) * 3 {
                out.push(b' ');
                obj_coordinate(&mut out, vertices.array.cell(i))?;
            }
            if let Some(colors) = colors {
                for i in row * 3..(row + 1) * 3 {
                    let value = whole(colors.array.cell(i), 255, false).unwrap();
                    out.push(b' ');
                    if value == 0 || value == 255 {
                        out.push(if value == 0 { b'0' } else { b'1' });
                    } else {
                        let digits = if value < 3 {
                            8
                        } else if value < 26 {
                            7
                        } else {
                            6
                        };
                        let start = out.len();
                        write!(out, "{:.*}", digits, value as f64 / 255.0)?;
                        while out.len() > start && out.last() == Some(&b'0') {
                            out.pop();
                        }
                    }
                }
            }
            out.push(b'\n');
            if out.len() > budget {
                return Err(output_limit());
            }
        }
        if let Some(faces) = faces.filter(|faces| batch < faces.batch) {
            for row in batch * faces.count..(batch + 1) * faces.count {
                out.push(b'f');
                for i in row * 3..(row + 1) * 3 {
                    let index = whole(faces.array.cell(i), vertices.count - 1, true).unwrap();
                    write!(out, " {}", offset + index + 1)?;
                }
                out.push(b'\n');
                if out.len() > budget {
                    return Err(output_limit());
                }
            }
        }
    }
    Ok(out)
}

fn obj_coordinate(out: &mut Vec<u8>, cell: Cell<'_>) -> io::Result<()> {
    match cell {
        Cell::Real(Number::Int(n)) => write!(out, "{n}"),
        Cell::Real(Number::Uint(n)) => write!(out, "{n}"),
        Cell::Real(Number::Bool(n)) => out.write_all(if n { b"True" } else { b"False" }),
        Cell::Real(Number::Float(n)) => write_float(out, n, false),
        Cell::Complex { real, imag, .. } => {
            let real_present = real != 0.0 || real.is_sign_negative();
            if real_present {
                out.push(b'(');
                write_float(out, real, true)?;
                if !imag.is_sign_negative() || imag.is_nan() {
                    out.push(b'+');
                }
            }
            write_float(out, imag, true)?;
            out.push(b'j');
            if real_present {
                out.push(b')');
            }
            Ok(())
        }
        Cell::Text(_) => unreachable!("mesh arrays are numeric"),
    }
}

fn write_float(out: &mut Vec<u8>, n: f64, complex: bool) -> io::Result<()> {
    if n.is_nan() {
        return out.write_all(b"nan");
    }
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format(n);
    if let Some((value, power)) = text.split_once('e') {
        let power: i16 = power.parse().expect("float exponent");
        write!(out, "{value}e{power:+03}")
    } else if n != 0.0 && n.abs() < 1e-4 {
        let (sign, text) = text.strip_prefix('-').map_or(("", text), |s| ("-", s));
        let fraction = text.strip_prefix("0.").expect("fixed-point fraction");
        let digits = fraction.trim_start_matches('0');
        let power = (fraction.len() - digits.len() + 1) as i16;
        let (first, rest) = digits.split_at(1);
        write!(out, "{sign}{first}")?;
        if !rest.is_empty() {
            write!(out, ".{rest}")?;
        }
        write!(out, "e-{power:02}")
    } else {
        let text = if complex {
            text.strip_suffix(".0").unwrap_or(text)
        } else {
            text
        };
        out.write_all(text.as_bytes())
    }
}

fn ply(
    vertices: Batched<'_>,
    faces: Option<Batched<'_>>,
    colors: Option<Batched<'_>>,
    budget: usize,
) -> io::Result<Vec<u8>> {
    let mut out =
        b"ply\nformat binary_little_endian 1.0\ncomment TensorBoard mesh export\n".to_vec();
    let rows = vertices.batch * vertices.count;
    let face_rows = faces.map_or(0, |f| f.batch.min(vertices.batch) * f.count);
    let small = vertices.small_float();
    let width = (if small { 12 } else { 24 }) + if colors.is_some() { 3 } else { 0 };
    let mut remaining = budget;
    take_budget(
        &mut remaining,
        rows.checked_mul(width).ok_or_else(output_limit)?,
    )?;
    take_budget(
        &mut remaining,
        face_rows.checked_mul(13).ok_or_else(output_limit)?,
    )?;
    for batch in 0..vertices.batch {
        if vertices.batch > 1 {
            writeln!(
                out,
                "comment mesh_{batch} vertices {} {}",
                batch * vertices.count,
                vertices.count
            )?;
            if out.len() > remaining {
                return Err(output_limit());
            }
        }
    }
    writeln!(out, "element vertex {rows}")?;
    let typename = if small { "float" } else { "double" };
    for axis in ['x', 'y', 'z'] {
        writeln!(out, "property {typename} {axis}")?;
    }
    if colors.is_some() {
        out.extend_from_slice(b"property uchar red\nproperty uchar green\nproperty uchar blue\n");
    }
    if faces.is_some() {
        writeln!(out, "element face {face_rows}")?;
        out.extend_from_slice(b"property list uchar int vertex_indices\n");
    }
    out.extend_from_slice(b"end_header\n");
    take_budget(&mut remaining, out.len())?;
    out.reserve_exact(budget - remaining - out.len());
    for row in 0..rows {
        for i in row * 3..(row + 1) * 3 {
            let n = match vertices.array.cell(i) {
                Cell::Real(Number::Int(n)) => n as f64,
                Cell::Real(Number::Uint(n)) => n as f64,
                Cell::Real(Number::Bool(n)) => f64::from(u8::from(n)),
                Cell::Real(Number::Float(n)) => n,
                _ => unreachable!("PLY coordinates are real"),
            };
            if small {
                out.extend_from_slice(&(n as f32).to_le_bytes());
            } else {
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        if let Some(colors) = colors {
            for i in row * 3..(row + 1) * 3 {
                out.push(whole(colors.array.cell(i), 255, false).unwrap() as u8);
            }
        }
    }
    if let Some(faces) = faces {
        for row in 0..face_rows {
            let offset = row / faces.count * vertices.count;
            out.push(3);
            for i in row * 3..(row + 1) * 3 {
                let index = whole(faces.array.cell(i), vertices.count - 1, true).unwrap();
                let index = i32::try_from(offset + index).map_err(|_| output_limit())?;
                out.extend_from_slice(&index.to_le_bytes());
            }
        }
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use std::io::Read;

    use crate::event::{Item, decode};

    use super::{Group, Part};

    fn varint(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while value >= 0x80 {
            out.push(value as u8 | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
        out
    }

    fn field(number: u8, value: &[u8]) -> Vec<u8> {
        let mut out = varint(u64::from(number * 8 + 2));
        out.extend(varint(value.len() as u64));
        out.extend_from_slice(value);
        out
    }

    fn number(number: u8, value: u64) -> Vec<u8> {
        let mut out = varint(u64::from(number * 8));
        out.extend(varint(value));
        out
    }

    fn metadata(kind: u64, shape: &[u64]) -> Vec<u8> {
        let mut out = number(3, kind);
        for &dim in shape {
            out.extend(number(6, dim));
        }
        out.extend(field(2, b"mesh"));
        out.extend(field(5, br#"{"unit":"m"}"#));
        out
    }

    fn array(dtype: u64, shape: &[u64], content: &[u8]) -> crate::event::Array<'static> {
        let mut tensor_shape = Vec::new();
        for &size in shape {
            tensor_shape.extend(field(2, &number(1, size)));
        }
        let mut tensor = number(1, dtype);
        tensor.extend(field(2, &tensor_shape));
        tensor.extend(field(4, content));
        let mut plugin_data = field(1, b"mesh");
        plugin_data.extend(field(2, &metadata(1, shape)));
        let mut plugin_metadata = field(1, &plugin_data);
        plugin_metadata.extend(field(2, b"mesh"));
        let mut value = field(1, b"mesh_VERTEX");
        value.extend(field(8, &tensor));
        value.extend(field(9, &plugin_metadata));
        let summary = field(1, &value);
        let event = field(5, &summary);
        let mut items = decode(&event).unwrap().items.into_iter();
        let Some(Item::Mesh { array, .. }) = items.next() else {
            panic!("expected mesh tensor array");
        };
        array.into_owned()
    }

    fn f32s(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn parse_canonicalizes_suffix_and_preserves_metadata() {
        let (tag, part) = Part::parse(&metadata(1, &[2, 3]), "scope/mesh_VERTEX").unwrap();
        assert_eq!(tag, "scope/mesh");
        assert_eq!(part.name, "mesh");
        assert_eq!(part.shape, [2, 3]);
        assert_eq!(part.config, r#"{"unit":"m"}"#);

        let (tag, _) = Part::parse(&metadata(2, &[]), "scope/tag").unwrap();
        assert_eq!(tag, "mesh");
        let mut packed_shape = number(3, 1);
        packed_shape.extend(field(2, b"mesh"));
        let mut dimensions = varint(4);
        dimensions.extend(varint(5));
        packed_shape.extend(field(6, &dimensions));
        let (_, packed_part) = Part::parse(&packed_shape, "mesh_VERTEX").unwrap();
        assert_eq!(packed_part.shape, [4, 5]);
        assert!(Part::parse(&metadata(0, &[]), "ignored").is_none());
    }

    #[test]
    fn parse_rejects_truncated_or_excessive_metadata() {
        assert!(Part::parse(&[0x12, 4, b'x'], "mesh").is_none());
        assert!(Part::parse(&vec![0; 1024 * 1024 + 1], "mesh").is_none());
    }

    #[test]
    fn group_without_vertices_has_no_files() {
        let mut group = Group::default();
        group.push(
            Part::parse(&metadata(2, &[1, 1, 3]), "mesh_FACE")
                .unwrap()
                .1,
            array(3, &[1, 1, 3], &i32s(&[0, 0, 0])),
        );
        assert!(group.render().unwrap().is_empty());
    }

    fn i32s(values: &[i32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn renders_obj_ply_npz_and_metadata_for_batched_mesh() {
        let vertices = array(
            1,
            &[2, 2, 3],
            &f32s(&[0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.]),
        );
        let faces = array(3, &[2, 1, 3], &i32s(&[0, 1, 0, 1, 0, 1]));
        let colors = array(4, &[2, 2, 3], &[0, 127, 255, 255, 0, 0, 1, 2, 3, 4, 5, 6]);
        let (tag, vertices_part) = Part::parse(&metadata(1, &[2, 2, 3]), "mesh_VERTEX").unwrap();
        assert_eq!(tag, "mesh");

        let mut group = Group::default();
        group.push(vertices_part, vertices);
        group.push(
            Part::parse(&metadata(2, &[2, 1, 3]), "mesh_FACE")
                .unwrap()
                .1,
            faces,
        );
        group.push(
            Part::parse(&metadata(3, &[2, 2, 3]), "mesh_COLOR")
                .unwrap()
                .1,
            colors,
        );
        let files = group.render().unwrap();
        assert_eq!(
            files.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            ["obj", "ply", "npz", "json"]
        );

        let obj = std::str::from_utf8(&files[0].1).unwrap();
        assert!(obj.contains("o mesh_1\n"));
        assert!(obj.contains("v 0.0 0.0 0.0 0 0.498039 1\n"));
        assert!(obj.contains("f 1 2 1\n"));
        assert!(obj.contains("f 4 3 4\n"));
        assert!(obj.ends_with('\n'));
        let ply = &files[1].1;
        assert!(ply.starts_with(b"ply\nformat binary_little_endian 1.0\n"));
        assert!(
            ply.windows(b"property float x".len())
                .any(|w| w == b"property float x")
        );
        assert!(
            ply.windows(b"property uchar red".len())
                .any(|w| w == b"property uchar red")
        );
        let body = ply
            .windows(b"end_header\n".len())
            .position(|w| w == b"end_header\n")
            .unwrap()
            + b"end_header\n".len();
        assert_eq!(&ply[body + 12..body + 15], &[0, 127, 255]);
        let face_body = body + 4 * 15;
        assert_eq!(ply[face_body], 3);
        assert_eq!(
            &ply[face_body + 1..face_body + 13],
            &[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(ply[face_body + 13], 3);
        assert_eq!(
            &ply[face_body + 14..face_body + 26],
            &[3, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]
        );
        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(&files[2].1)).unwrap();
        let mut npy = Vec::new();
        archive
            .by_name("vertices.npy")
            .unwrap()
            .read_to_end(&mut npy)
            .unwrap();
        assert!(npy.starts_with(b"\x93NUMPY"));
        assert!(archive.by_name("faces.npy").is_ok());
        assert!(archive.by_name("colors.npy").is_ok());
        let json = std::str::from_utf8(&files[3].1).unwrap();
        assert!(json.contains(r#""content_types":["vertices","faces","colors"]"#));
        assert!(json.contains(r#""json_config":"{\"unit\":\"m\"}""#));
    }
    #[test]
    fn invalid_optional_components_are_omitted_from_rendered_formats() {
        let mut group = Group::default();
        group.push(
            Part::parse(&metadata(1, &[1, 2, 3]), "mesh_VERTEX")
                .unwrap()
                .1,
            array(1, &[1, 2, 3], &f32s(&[0., 0., 0., 1., 1., 1.])),
        );
        group.push(
            Part::parse(&metadata(2, &[1, 1, 3]), "mesh_FACE")
                .unwrap()
                .1,
            array(3, &[1, 1, 3], &i32s(&[0, 1, 2])),
        );
        group.push(
            Part::parse(&metadata(3, &[1, 1, 3]), "mesh_COLOR")
                .unwrap()
                .1,
            array(4, &[1, 1, 3], &[0, 1, 2]),
        );

        let files = group.render().unwrap();
        let obj = std::str::from_utf8(&files[0].1).unwrap();
        assert!(!obj.contains("\nf "));
        let ply = &files[1].1;
        assert!(
            !ply.windows(b"property uchar red".len())
                .any(|w| w == b"property uchar red")
        );
        assert!(
            !ply.windows(b"element face".len())
                .any(|w| w == b"element face")
        );
    }

    #[test]
    fn ply_keeps_double_precision_coordinates() {
        let values = [1.0000000000000002f64, -2.5, 3.25];
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut group = Group::default();
        group.push(
            Part::parse(&metadata(1, &[1, 1, 3]), "mesh_VERTEX")
                .unwrap()
                .1,
            array(2, &[1, 1, 3], &bytes),
        );
        let files = group.render().unwrap();
        let ply = &files[1].1;
        assert!(
            ply.windows(b"property double x".len())
                .any(|w| w == b"property double x")
        );
        let body = ply
            .windows(b"end_header\n".len())
            .position(|w| w == b"end_header\n")
            .unwrap()
            + b"end_header\n".len();
        assert_eq!(&ply[body..body + 24], &bytes);
    }
}
