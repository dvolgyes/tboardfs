const HDF_MAGIC: &[u8] = b"\x89HDF\r\n\x1a\n";
const HEADER_LIMIT: usize = 65_536;

mod safetensor;

pub(crate) fn extension(data: &[u8]) -> Option<&'static str> {
    for (magic, detect, suffix) in SIGNATURES {
        if data.starts_with(magic) {
            return detect(data).then_some(suffix);
        }
    }
    if data.starts_with(b"SQLite format 3\0") {
        return sqlite(data);
    }
    if hdf(data) {
        return Some("h5");
    }
    if safetensor::matches(data) {
        return Some("safetensors");
    }
    if stl(data) {
        return Some("stl");
    }
    obj(data).then_some("obj")
}

type Detector = (&'static [u8], fn(&[u8]) -> bool, &'static str);
const SIGNATURES: &[Detector] = &[
    (b"glTF", glb, "glb"),
    (b"ply", ply, "ply"),
    (b"%PDF-", pdf, "pdf"),
    (b"PAR1", parquet, "parquet"),
    (b"ARROW1\0\0", arrow, "arrow"),
    (b"MATLAB 5.0 MAT-file", mat, "mat"),
    (b"CDF", netcdf, "nc"),
    (b"\x1f\x8b\x08", |data| gzip(data).is_some(), "gz"),
    (b"BZh", bzip, "bz2"),
    (b"\xfd7zXZ\0", xz, "xz"),
];

fn le32(data: &[u8]) -> u32 {
    u32::from_le_bytes(data.try_into().unwrap())
}

fn newline(line: &[u8]) -> Option<&[u8]> {
    let line = line.strip_suffix(b"\n")?;
    Some(line.strip_suffix(b"\r").unwrap_or(line))
}

fn ply(data: &[u8]) -> bool {
    let mut lines = data[..data.len().min(16 * 1024)].split_inclusive(|&b| b == b'\n');
    if lines.next().and_then(newline) != Some(b"ply")
        || !matches!(
            lines.next().and_then(newline),
            Some(
                b"format ascii 1.0"
                    | b"format binary_little_endian 1.0"
                    | b"format binary_big_endian 1.0"
            )
        )
    {
        return false;
    }
    let (mut element, mut schema) = (false, false);
    for line in lines.map_while(newline) {
        if line == b"end_header" {
            return schema;
        }
        if element
            && line
                .strip_prefix(b"property ")
                .is_some_and(|p| !p.is_empty() && !p.contains(&b'\r'))
        {
            schema = true;
        }
        element = line.strip_prefix(b"element ").is_some_and(|fields| {
            let mut fields = fields.split(|&b| b == b' ');
            matches!((fields.next(), fields.next(), fields.next()), (Some(name), Some(count), None)
                if !name.is_empty() && name.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_')
                    && !count.is_empty() && count.iter().all(u8::is_ascii_digit))
        });
    }
    false
}

fn glb(data: &[u8]) -> bool {
    if data.len() < 24 || &data[16..20] != b"JSON" || le32(&data[4..8]) != 2 {
        return false;
    }
    let size = le32(&data[12..16]) as usize;
    le32(&data[8..12]) as usize == data.len()
        && data.len().is_multiple_of(4)
        && (4..=data.len() - 20).contains(&size)
        && size.is_multiple_of(4)
        && data[20..20 + size.min(64)]
            .trim_ascii_start()
            .starts_with(b"{")
}

fn pdf(data: &[u8]) -> bool {
    if !matches!(
        data.get(5..9),
        Some([b'1', b'.', b'0'..=b'7', b'\r' | b'\n'] | [b'2', b'.', b'0', b'\r' | b'\n'])
    ) {
        return false;
    }
    let tail = data.len().saturating_sub(1024);
    let tail_bytes = data[tail..].trim_ascii_end();
    let Some(before_eof) = tail_bytes.strip_suffix(b"%%EOF") else {
        return false;
    };
    let before_number_end = before_eof.trim_ascii_end();
    if before_number_end.len() == before_eof.len() {
        return false;
    }
    let Some((digit_start, _)) = before_number_end
        .iter()
        .enumerate()
        .rev()
        .find(|(_, byte)| !byte.is_ascii_digit())
    else {
        return false;
    };
    let digit_start = digit_start + 1;
    let digits = &before_number_end[digit_start..];
    let before_digits = before_number_end[..digit_start].trim_ascii_end();
    if digits.is_empty()
        || digits.len() > 20
        || before_digits.len() == digit_start
        || !before_digits.ends_with(b"startxref")
    {
        return false;
    }
    let start_xref = tail + before_digits.len() - b"startxref".len();
    std::str::from_utf8(digits)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .is_some_and(|offset| (1..start_xref).contains(&offset))
}

fn parquet(data: &[u8]) -> bool {
    if data.len() < 15 || !data.ends_with(b"PAR1") {
        return false;
    }
    let end = data.len() - 8;
    let size = le32(&data[end..end + 4]) as usize;
    (3..=end - 4).contains(&size) && data[end - size] == 0x15 && data[end - 1] == 0
}

fn arrow(data: &[u8]) -> bool {
    if data.len() < 26 || !data.ends_with(b"ARROW1") {
        return false;
    }
    let end = data.len() - 10;
    let size = le32(&data[end..end + 4]) as usize;
    if !(8..=end - 8).contains(&size) || !(end - size).is_multiple_of(8) {
        return false;
    }
    let start = end - size;
    let root = le32(&data[start..start + 4]) as usize;
    (4..=size - 4).contains(&root) && root.is_multiple_of(4)
}

fn hdf(data: &[u8]) -> bool {
    let mut pos = 0;
    while let Some(header) = data.get(pos..).and_then(|suffix| suffix.get(..24)) {
        if header.starts_with(HDF_MAGIC) && header[8] <= 3 {
            let widths = if header[8] < 2 { 13 } else { 9 };
            if header[widths..widths + 2]
                .iter()
                .all(|n| matches!(n, 2 | 4 | 8 | 16))
            {
                return true;
            }
        }
        pos = if pos == 0 { 512 } else { pos * 2 };
    }
    false
}

fn sqlite(data: &[u8]) -> Option<&'static str> {
    if data.len() < 512 {
        return None;
    }
    let page_size = match u16::from_be_bytes([data[16], data[17]]) {
        1 => 65_536,
        size => usize::from(size),
    };
    if page_size < 512
        || !page_size.is_power_of_two()
        || !data.len().is_multiple_of(page_size)
        || !matches!(data[18], 1 | 2)
        || !matches!(data[19], 1 | 2)
        || usize::from(data[20]) > page_size - 480
        || data[21..24] != [64, 32, 32]
        || !matches!(data[100], 5 | 13)
    {
        return None;
    }
    Some(match &data[68..72] {
        b"GPKG" | b"GP10" | b"GP11" => "gpkg",
        _ => "sqlite",
    })
}

fn mat(data: &[u8]) -> bool {
    if data.len() < 136 {
        return false;
    }
    let word: fn(&[u8]) -> u32 = match &data[124..128] {
        b"\x00\x01IM" => le32,
        b"\x01\x00MI" => |data: &[u8]| u32::from_be_bytes(data.try_into().unwrap()),
        _ => return false,
    };
    let kind = word(&data[128..132]);
    let size = word(&data[132..136]) as usize;
    size <= data.len() - 136
        && match kind {
            14 => size >= 16 && size.is_multiple_of(8),
            15 => size >= 8 && data[136] == 0x78,
            _ => false,
        }
}

struct Cdf<'a> {
    header: &'a [u8],
    width: usize,
    offset_width: usize,
    file_len: u64,
}

fn padded(size: u64) -> Option<u64> {
    Some(size.checked_add(3)? & !3)
}

impl<'a> Cdf<'a> {
    fn take(&mut self, size: u64) -> Option<&'a [u8]> {
        let (value, rest) = self.header.split_at_checked(usize::try_from(size).ok()?)?;
        self.header = rest;
        Some(value)
    }

    fn number(&mut self, width: usize) -> Option<u64> {
        let bytes = self.take(width as u64)?;
        Some(match width {
            4 => u64::from(u32::from_be_bytes(bytes.try_into().unwrap())),
            8 => u64::from_be_bytes(bytes.try_into().unwrap()),
            _ => unreachable!(),
        })
    }

    fn count(&mut self, expected: u64) -> Option<u64> {
        let tag = self.number(4)?;
        let count = self.number(self.width)?;
        if tag == 0 && count == 0 {
            Some(0)
        } else {
            (tag == expected
                && (1..=(self.header.len() / (2 * self.width)) as u64).contains(&count))
            .then_some(count)
        }
    }

    fn name(&mut self) -> Option<()> {
        let size = self.number(self.width)?;
        let name = self.take(padded(size)?)?;
        (size > 0 && !name[..size as usize].contains(&0)).then_some(())
    }

    fn type_size(&mut self) -> Option<u64> {
        Some(match self.number(4)? {
            1 | 2 => 1,
            3 => 2,
            4 | 5 => 4,
            6 => 8,
            7 if self.width == 8 => 1,
            8 if self.width == 8 => 2,
            9 if self.width == 8 => 4,
            10 | 11 if self.width == 8 => 8,
            _ => return None,
        })
    }

    fn attributes(&mut self) -> Option<()> {
        for _ in 0..self.count(12)? {
            self.name()?;
            let bytes = self.type_size()?.checked_mul(self.number(self.width)?)?;
            self.take(padded(bytes)?)?;
        }
        Some(())
    }

    fn variable(&mut self, dimensions: &[u64], records: u64) -> Option<u64> {
        self.name()?;
        let rank = self.number(self.width)?;
        if rank > (self.header.len() / self.width) as u64 {
            return None;
        }
        let mut elements = 1u64;
        let mut record = false;
        for axis in 0..rank {
            let length = *dimensions.get(usize::try_from(self.number(self.width)?).ok()?)?;
            if length > 0 {
                elements = elements.saturating_mul(length).min(self.file_len + 1);
            } else if axis == 0 {
                record = true;
            } else {
                return None;
            }
        }
        self.attributes()?;
        let data_size = self.type_size()?.checked_mul(elements)?;
        let advertised = self.number(self.width)?;
        let begin = self.number(self.offset_width)?;
        if record {
            if records != 0 && begin.checked_add(data_size)? > self.file_len {
                return None;
            }
        } else {
            let size = padded(data_size)?;
            let expected = if self.width == 4 {
                size.min(u64::from(u32::MAX))
            } else {
                size
            };
            if advertised != expected || begin.checked_add(size)? > self.file_len {
                return None;
            }
        }
        (begin % 4 == 0).then_some(begin)
    }

    fn parse(&mut self) -> Option<()> {
        let total_header = self.header.len() + 4;
        let records = self.number(self.width)?;
        let count = self.count(10)?;
        let mut dimensions = Vec::with_capacity(count as usize);
        for _ in 0..count {
            self.name()?;
            dimensions.push(self.number(self.width)?);
        }
        self.attributes()?;
        let mut first_data = u64::MAX;
        for _ in 0..self.count(11)? {
            first_data = first_data.min(self.variable(&dimensions, records)?);
        }
        ((total_header - self.header.len()) as u64 <= first_data).then_some(())
    }
}

fn netcdf(data: &[u8]) -> bool {
    if data.len() < 32 || !matches!(data[3], 1 | 2 | 5) {
        return false;
    }
    Cdf {
        header: &data[4..data.len().min(HEADER_LIMIT)],
        width: if data[3] == 5 { 8 } else { 4 },
        offset_width: if data[3] == 1 { 4 } else { 8 },
        file_len: data.len() as u64,
    }
    .parse()
    .is_some()
}

fn gzip(data: &[u8]) -> Option<()> {
    if data.len() < 20 || data[3] & 0xe0 != 0 {
        return None;
    }
    let flags = data[3];
    let limit = data.len() - 8;
    let mut position = 10usize;
    if flags & 4 != 0 {
        let size = usize::from(u16::from_le_bytes(
            data.get(position..position + 2)?.try_into().ok()?,
        ));
        position = position.checked_add(2 + size)?;
    }
    for flag in [8, 16] {
        if flags & flag != 0 {
            let end = data
                .get(position..limit.min(HEADER_LIMIT))?
                .iter()
                .position(|&b| b == 0)?;
            position = position.checked_add(end + 1)?;
        }
    }
    if flags & 2 != 0 {
        position = position.checked_add(2)?;
    }
    (position.checked_add(2)? <= limit && data[position] & 6 != 6).then_some(())
}

fn bzip(data: &[u8]) -> bool {
    data.len() >= 14
        && matches!(data[3], b'1'..=b'9')
        && matches!(&data[4..10], b"1AY&SY" | b"\x17rE8P\x90")
}

fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

fn xz(data: &[u8]) -> bool {
    let mut end = data.len();
    let limit = end.saturating_sub(HEADER_LIMIT).max(32);
    while end >= limit && data[end - 4..end] == [0; 4] {
        end -= 4;
    }
    if end < 32 || !end.is_multiple_of(4) || &data[end - 2..end] != b"YZ" {
        return false;
    }
    let flags = &data[6..8];
    let footer = &data[end - 8..end - 2];
    flags[0] == 0
        && flags[1] < 16
        && flags == &footer[4..]
        && ieee_crc32(flags) == le32(&data[8..12])
        && ieee_crc32(footer) == le32(&data[end - 12..end - 8])
        && (u64::from(le32(&footer[..4])) + 1) * 4 <= (end - 24) as u64
}

fn stl(data: &[u8]) -> bool {
    if data.len() < 134 {
        return false;
    }
    let count = le32(&data[80..84]) as usize;
    if !(1..=HEADER_LIMIT).contains(&count) || data.len() != 84 + count * 50 {
        return false;
    }
    let mut nondegenerate = false;
    for facet in data[84..].as_chunks::<50>().0 {
        let mut coords = [0.0; 12];
        for (value, word) in coords.iter_mut().zip(facet.as_chunks::<4>().0) {
            let float = f32::from_bits(le32(word));
            if !float.is_finite() {
                return false;
            }
            *value = f64::from(float);
        }
        let [_, _, _, ax, ay, az, bx, by, bz, cx, cy, cz] = coords;
        let (ux, uy, uz) = (bx - ax, by - ay, bz - az);
        let (vx, vy, vz) = (cx - ax, cy - ay, cz - az);
        nondegenerate |=
            uy * vz - uz * vy != 0.0 || uz * vx - ux * vz != 0.0 || ux * vy - uy * vx != 0.0;
    }
    nondegenerate
}

fn obj_index(field: &str, vertices: usize) -> Option<usize> {
    let digits = field.strip_prefix('-').unwrap_or(field);
    if digits.starts_with('0') || digits.len() > 9 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let value: i32 = field.parse().ok()?;
    let index = if value < 0 {
        vertices as i32 + value + 1
    } else {
        value
    };
    (1..=vertices)
        .contains(&(index as usize))
        .then_some(index as usize)
}

fn obj(data: &[u8]) -> bool {
    const MAX_LINE: usize = 1024;
    if data.len() > 256 * 1024 || !data.is_ascii() || data.contains(&0) {
        return false;
    }
    let Ok(text) = std::str::from_utf8(data) else {
        return false;
    };
    let mut vertices = 0;
    let mut faces = false;
    let mut indices = [0; MAX_LINE / 2];
    for line in text.split(['\r', '\n']) {
        let line = line.split('#').next().unwrap_or_default().trim_ascii();
        if line.len() > MAX_LINE {
            return false;
        }
        let mut fields = line.split_ascii_whitespace();
        match fields.next() {
            None => (),
            Some("v") => {
                if !(&mut fields)
                    .take(3)
                    .filter(|field| field.parse::<f64>().is_ok_and(f64::is_finite))
                    .count()
                    .eq(&3)
                    || fields.next().is_some()
                {
                    return false;
                }
                vertices += 1;
            }
            Some("f") => {
                let mut count = 0;
                for field in fields {
                    let Some(index) = obj_index(field, vertices) else {
                        return false;
                    };
                    indices[count] = index;
                    count += 1;
                }
                let face = &mut indices[..count];
                if count < 3 {
                    return false;
                }
                face.sort_unstable();
                if face.windows(2).any(|pair| pair[0] == pair[1]) {
                    return false;
                }
                faces = true;
            }
            _ => return false,
        }
    }
    faces
}

#[cfg(test)]
mod tests {
    use super::extension;

    #[test]
    fn ply_requires_complete_bounded_header() {
        let header =
            b"ply\r\nformat binary_big_endian 1.0\r\nelement vertex 1\r\nproperty float x\r\n";
        let mut data = header.to_vec();
        data.extend_from_slice(b"end_header\r\n\xff");
        assert_eq!(extension(&data), Some("ply"));
        data.truncate(header.len());
        data.resize(16 * 1024, b'\n');
        data.extend_from_slice(b"end_header\n");
        assert_eq!(extension(&data), None);
    }

    #[test]
    fn glb_and_table_lengths_cannot_escape_the_file() {
        let mut glb = *b"glTF\x02\0\0\0\x18\0\0\0\x04\0\0\0JSON{}  ";
        assert_eq!(extension(&glb), Some("glb"));
        glb[12] = 8;
        assert_eq!(extension(&glb), None);
        let mut parquet = *b"PAR1\x15\x02\0\x03\0\0\0PAR1";
        assert_eq!(extension(&parquet), Some("parquet"));
        parquet[7..11].fill(255);
        assert_eq!(extension(&parquet), None);
        let mut arrow = *b"ARROW1\0\0\x04\0\0\0\0\0\0\0\x08\0\0\0ARROW1";
        assert_eq!(extension(&arrow), Some("arrow"));
        arrow[8] = 8;
        assert_eq!(extension(&arrow), None);
    }

    #[test]
    fn sqlite_requires_page_geometry_before_using_application_id() {
        let mut data = [0; 512];
        data[..24].copy_from_slice(b"SQLite format 3\0\x02\0\x01\x01\0\x40\x20\x20");
        data[100] = 13;
        assert_eq!(extension(&data), Some("sqlite"));
        data[68..72].copy_from_slice(b"GPKG");
        assert_eq!(extension(&data), Some("gpkg"));
        data[17] = 1;
        assert_eq!(extension(&data), None);
    }

    #[test]
    fn cdf5_rejects_overflowing_list_lengths() {
        let mut data = [0; 48];
        data[..4].copy_from_slice(b"CDF\x05");
        assert_eq!(extension(&data), Some("nc"));
        data[15] = 10;
        data[16..24].fill(255);
        assert_eq!(extension(&data), None);
    }

    #[test]
    fn mesh_requires_a_valid_triangle_or_distinct_references() {
        let mut stl = [0; 134];
        stl[80] = 1;
        assert_eq!(extension(&stl), None);
        stl[108..112].copy_from_slice(&1f32.to_le_bytes());
        stl[124..128].copy_from_slice(&1f32.to_le_bytes());
        assert_eq!(extension(&stl), Some("stl"));
        stl[84..88].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(extension(&stl), None);
        let vertices = b"v 0 0 0\nv 0 1 0\nv 0 0 1\n";
        let obj = |face: &[u8]| [vertices.as_slice(), face].concat();
        assert_eq!(extension(&obj(b"f -3 2 -1\n")), Some("obj"));
        assert_eq!(extension(&obj(b"f -3 1 3\n")), None);
        assert_eq!(extension(&obj(b"f 1 2 4\n")), None);
    }

    #[test]
    fn gzip_optional_strings_cannot_read_into_trailer_or_past_cap() {
        let mut data = vec![b'x'; 65_552];
        data[..4].copy_from_slice(b"\x1f\x8b\x08\x08");
        data[65_536] = 0;
        assert_eq!(extension(&data), None);
        data[65_535] = 0;
        assert_eq!(extension(&data), Some("gz"));
        data[65_536] = 6;
        assert_eq!(extension(&data), None);
    }

    #[test]
    fn pdf_and_mat_require_valid_terminal_or_first_element_framing() {
        let pdf = b"%PDF-1.7\nbody\nstartxref\n9\n%%EOF\n";
        assert_eq!(extension(pdf), Some("pdf"));
        let corrupt_pdf = b"%PDF-1.7\nbody\nstartxref\n0\n%%EOF\n";
        assert_eq!(extension(corrupt_pdf), None);

        let mut mat = [0; 152];
        mat[..19].copy_from_slice(b"MATLAB 5.0 MAT-file");
        mat[124..128].copy_from_slice(b"\x00\x01IM");
        mat[128..132].copy_from_slice(&14u32.to_le_bytes());
        mat[132..136].copy_from_slice(&16u32.to_le_bytes());
        assert_eq!(extension(&mat), Some("mat"));
        mat[132..136].copy_from_slice(&17u32.to_le_bytes());
        assert_eq!(extension(&mat), None);
    }

    #[test]
    fn hdf5_signature_checks_user_block_geometry_and_superblock_widths() {
        let mut hdf = [0; 536];
        hdf[512..520].copy_from_slice(b"\x89HDF\r\n\x1a\n");
        hdf[520] = 2;
        hdf[521] = 8;
        hdf[522] = 8;
        assert_eq!(extension(&hdf), Some("h5"));
        hdf[522] = 3;
        assert_eq!(extension(&hdf), None);
        hdf[522] = 4;
        hdf[520] = 4;
        assert_eq!(extension(&hdf), None);
    }

    #[test]
    fn compression_signatures_are_framed_without_decoding() {
        let mut bzip_file = [0; 14];
        bzip_file[..10].copy_from_slice(b"BZh9\x17rE8P\x90");
        assert_eq!(extension(&bzip_file), Some("bz2"));
        bzip_file[3] = b'0';
        assert_eq!(extension(&bzip_file), None);
        assert_eq!(extension(b"\xfd7zXZ\0"), None);
    }

    fn safetensors_file(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend_from_slice(header.as_bytes());
        data.extend_from_slice(payload);
        data
    }

    #[test]
    fn safetensors_requires_bounded_unambiguous_header_and_complete_layout() {
        let valid = safetensors_file(
            r#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0; 8],
        );
        assert_eq!(extension(&valid), Some("safetensors"));

        let duplicate_tensor_key = safetensors_file(
            r#"{"weight":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[0],
        );
        assert_eq!(extension(&duplicate_tensor_key), None);
        let duplicate_metadata_key = safetensors_file(
            r#"{"__metadata__":{"format":"a","format":"b"},"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[0],
        );
        assert_eq!(extension(&duplicate_metadata_key), None);

        let mut oversized = vec![b' '; 8 + 65_537];
        oversized[..8].copy_from_slice(&65_537_u64.to_le_bytes());
        oversized[8] = b'{';
        assert_eq!(extension(&oversized), None);

        let gap = safetensors_file(
            r#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
            &[0, 0],
        );
        assert_eq!(extension(&gap), None);
        let wrong_shape = safetensors_file(
            r#"{"weight":{"dtype":"U16","shape":[2],"data_offsets":[0,3]}}"#,
            &[0; 3],
        );
        assert_eq!(extension(&wrong_shape), None);
        let empty_tensor = safetensors_file(
            r#"{"weight":{"dtype":"F32","shape":[0,5],"data_offsets":[0,0]}}"#,
            &[],
        );
        assert_eq!(extension(&empty_tensor), Some("safetensors"));
    }

    #[test]
    fn safetensors_rejects_excessive_rank_and_shape_overflow() {
        let mut dimensions = "0,".repeat(64);
        dimensions.push('0');
        let rank =
            format!(r#"{{"x":{{"dtype":"U8","shape":[{dimensions}],"data_offsets":[0,0]}}}}"#);
        assert_eq!(extension(&safetensors_file(&rank, &[])), None);
        let overflow = safetensors_file(
            r#"{"x":{"dtype":"U8","shape":[9223372036854775807,2],"data_offsets":[0,0]}}"#,
            &[],
        );
        assert_eq!(extension(&overflow), None);
    }
}
