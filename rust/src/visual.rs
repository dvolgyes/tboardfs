pub(crate) fn extension(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if data.starts_with(b"\xff\xd8\xff") {
        Some("jpg")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("gif")
    } else if data.starts_with(b"RIFF") {
        match data.get(8..12)? {
            b"WEBP" => Some("webp"),
            b"AVI " if (4..=data.len() - 8).contains(&le::<4>(data, 4)?) => Some("avi"),
            _ => None,
        }
    } else if data.starts_with(b"BM") {
        Some("bmp")
    } else if data.get(4..8) == Some(b"ftyp") {
        iso_brand(data)
    } else if matches!(
        data.get(..4),
        Some(b"II*\0" | b"MM\0*" | b"II+\0" | b"MM\0+")
    ) {
        tiff(data)
    } else if data.starts_with(b"\x00\x00\x00\x0cjP  \r\n\x87\n") {
        Some("jp2")
    } else if data.starts_with(b"\xff\x4f\xff\x51") {
        jpeg2000(data)
    } else if data.starts_with(b"\xff\x0a") || data.starts_with(b"\x00\x00\x00\x0cJXL \r\n\x87\n") {
        Some("jxl")
    } else if data.starts_with(b"\x76\x2f\x31\x01") {
        Some("exr")
    } else if data.starts_with(b"qoif") {
        (data.len() >= 23
            && data[4..8] != [0; 4]
            && data[8..12] != [0; 4]
            && matches!(data[12], 3 | 4)
            && data[13] <= 1
            && data.ends_with(b"\0\0\0\0\0\0\0\x01"))
        .then_some("qoi")
    } else if data.starts_with(b"#?RADIANCE") || data.starts_with(b"#?RGBE") {
        radiance(data)
    } else if data.starts_with(b"\0\0\x01\0") {
        let count = le::<2>(data, 4)?;
        (count > 0 && 6 + count * 16 <= data.len()).then_some("ico")
    } else if data.starts_with(b"\x1a\x45\xdf\xa3") {
        ebml(data)
    } else if data.starts_with(b"OggS") {
        ogg(data)
    } else if data.starts_with(b"\0\0\x01\xba") {
        mpeg_program(data)
    } else if data.starts_with(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c")
    {
        (data.get(28..30) == Some(b"\x01\x02") && (30..=data.len()).contains(&le::<8>(data, 16)?))
            .then_some("asf")
    } else if data.first() == Some(&0x47) || data.get(4) == Some(&0x47) {
        transport_stream(data).then_some("ts")
    } else if matches!(
        data.get(4..8),
        Some(b"moov" | b"mdat" | b"wide" | b"free" | b"skip")
    ) {
        quicktime(data)
    } else {
        svg(data)
    }
}

fn integer<const N: usize>(data: &[u8], offset: usize, little: bool) -> Option<u64> {
    let field = data.get(offset..)?.first_chunk::<N>()?;
    let mut bytes = [0; 8];
    if little {
        bytes[..N].copy_from_slice(field);
        Some(u64::from_le_bytes(bytes))
    } else {
        bytes[8 - N..].copy_from_slice(field);
        Some(u64::from_be_bytes(bytes))
    }
}

fn le<const N: usize>(data: &[u8], offset: usize) -> Option<usize> {
    integer::<N>(data, offset, true)?.try_into().ok()
}

fn be<const N: usize>(data: &[u8], offset: usize) -> Option<usize> {
    integer::<N>(data, offset, false)?.try_into().ok()
}

fn box_bounds(data: &[u8]) -> Option<(usize, usize)> {
    let (head, size) = match be::<4>(data, 0)? {
        0 => (8, data.len()),
        1 => (16, be::<8>(data, 8)?),
        size => (8, size),
    };
    (head <= size && size <= data.len()).then_some((head, size))
}

fn iso_brand(data: &[u8]) -> Option<&'static str> {
    let (head, size) = box_bounds(data)?;
    if size < head + 8 || size > 4096 || size % 4 != 0 {
        return None;
    }
    let (mut avif, mut heic, mut heif, mut audio, mut mov, mut mp4) =
        (false, false, false, false, false, false);
    let major = data[head..].first_chunk::<4>()?;
    let brands = std::iter::once(major).chain(data[head + 8..size].as_chunks::<4>().0);
    for brand in brands {
        match brand {
            b"avif" | b"avis" => avif = true,
            b"heic" | b"heix" | b"heim" | b"heis" | b"hevc" | b"hevx" | b"hevm" | b"hevs" => {
                heic = true
            }
            b"mif1" | b"msf1" => heif = true,
            b"M4A " | b"M4B " | b"M4P " | b"F4A " | b"F4B " => audio = true,
            b"qt  " => mov = true,
            b"isom" | b"iso2" | b"iso3" | b"iso4" | b"iso5" | b"iso6" | b"iso7" | b"iso8"
            | b"iso9" | b"mp41" | b"mp42" | b"avc1" | b"dash" | b"M4V " | b"MSNV" => mp4 = true,
            _ => (),
        }
    }
    match (avif, heic, heif, audio, mov, mp4) {
        (true, true, ..) => None,
        (true, false, ..) => Some("avif"),
        (false, true, ..) => Some("heic"),
        (_, _, true, ..) => Some("heif"),
        (_, _, _, true, ..) => None,
        (_, _, _, _, true, _) => Some("mov"),
        (_, _, _, _, _, true) => Some("mp4"),
        _ => None,
    }
}

fn quicktime(mut data: &[u8]) -> Option<&'static str> {
    for _ in 0..8 {
        let (head, size) = box_bounds(data)?;
        match data.get(4..8)? {
            b"moov" | b"mdat" if size > head => return Some("mov"),
            b"wide" | b"free" | b"skip" => data = &data[size..],
            _ => return None,
        }
    }
    None
}

fn tiff(data: &[u8]) -> Option<&'static str> {
    let little = data.starts_with(b"II");
    let (minimum, offset, count_size, entry_size, next_size) = match integer::<2>(data, 2, little)?
    {
        42 => (8, integer::<4>(data, 4, little)?, 2, 12, 4),
        43 if integer::<2>(data, 4, little)? == 8 && data.get(6..8) == Some(b"\0\0") => {
            (16, integer::<8>(data, 8, little)?, 8, 20, 8)
        }
        _ => return None,
    };
    let offset = usize::try_from(offset).ok()?;
    if offset < minimum {
        return None;
    }
    let ifd = data.get(offset..)?;
    let count = if count_size == 2 {
        integer::<2>(ifd, 0, little)?
    } else {
        integer::<8>(ifd, 0, little)?
    };
    let available = ifd.len().checked_sub(count_size + next_size)? / entry_size;
    (count > 0 && usize::try_from(count).ok()? <= available).then_some("tiff")
}

fn jpeg2000(data: &[u8]) -> Option<&'static str> {
    let size = be::<2>(data, 4)?;
    let components = be::<2>(data, 40)?;
    if components == 0 || size != 38 + 3 * components || 4 + size > data.len() {
        return None;
    }
    let x = be::<4>(data, 16)?;
    let y = be::<4>(data, 20)?;
    (be::<4>(data, 8)? > x
        && be::<4>(data, 12)? > y
        && be::<4>(data, 24)? > 0
        && be::<4>(data, 28)? > 0
        && be::<4>(data, 32)? <= x
        && be::<4>(data, 36)? <= y)
        .then_some("j2k")
}

fn radiance(data: &[u8]) -> Option<&'static str> {
    let mut lines = data[..data.len().min(4096)].split(|&byte| byte == b'\n');
    fn line(bytes: &[u8]) -> &[u8] {
        bytes.strip_suffix(b"\r").unwrap_or(bytes)
    }
    if !matches!(line(lines.next()?), b"#?RADIANCE" | b"#?RGBE") {
        return None;
    }
    let mut format = false;
    loop {
        match line(lines.next()?) {
            b"" => break,
            b"FORMAT=32-bit_rle_rgbe" | b"FORMAT=32-bit_rle_xyze" => format = true,
            _ => (),
        }
    }
    let mut fields = line(lines.next()?).split(|&byte| byte == b' ');
    let first = fields.next()?;
    let width = fields.next()?;
    let second = fields.next()?;
    let height = fields.next()?;
    let axis = |bytes: &[u8]| matches!(bytes, [b'+' | b'-', b'X' | b'Y']);
    let dimension = |bytes: &[u8]| {
        matches!(bytes.first(), Some(b'1'..=b'9')) && bytes.iter().all(u8::is_ascii_digit)
    };
    (format
        && axis(first)
        && axis(second)
        && first[1] != second[1]
        && dimension(width)
        && dimension(height)
        && fields.next().is_none()
        && lines
            .next()
            .is_some_and(|pixels| !pixels.is_empty() || lines.next().is_some()))
    .then_some("hdr")
}

fn svg(data: &[u8]) -> Option<&'static str> {
    let mut head = &data[..data.len().min(4096)];
    head = head.strip_prefix(b"\xef\xbb\xbf").unwrap_or(head);
    loop {
        head = head.trim_ascii_start();
        if let Some(tag) = head.strip_prefix(b"<svg") {
            return matches!(
                tag.first(),
                Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')
            )
            .then_some("svg");
        }
        let (remainder, terminator): (&[u8], &[u8]) = if let Some(rest) = head.strip_prefix(b"<!--")
        {
            (rest, b"-->")
        } else {
            (head.strip_prefix(b"<?")?, b"?>")
        };
        let end = remainder
            .windows(terminator.len())
            .position(|window| window == terminator)?;
        head = &remainder[end + terminator.len()..];
    }
}

fn ebml_vint(data: &[u8], max_width: usize, is_size: bool) -> Option<(usize, usize)> {
    let first = *data.first()?;
    let width = first.leading_zeros() as usize + 1;
    if width > max_width {
        return None;
    }
    let marker = 0x80 >> (width - 1);
    let mut value = u64::from(if is_size { first ^ marker } else { first });
    for &byte in data.get(1..width)? {
        value = (value << 8) | u64::from(byte);
    }
    if is_size && value == (1_u64 << (width * 7)) - 1 {
        return None;
    }
    Some((value.try_into().ok()?, width))
}

fn ebml(data: &[u8]) -> Option<&'static str> {
    let (size, width) = ebml_vint(data.get(4..)?, 8, true)?;
    if size > 4096 {
        return None;
    }
    let mut header = data.get(4 + width..4 + width + size)?;
    let mut doc_type = None;
    while !header.is_empty() {
        let (id, id_width) = ebml_vint(header, 4, false)?;
        let (length, size_width) = ebml_vint(header.get(id_width..)?, 8, true)?;
        let tail = header.get(id_width + size_width..)?;
        let payload = tail.get(..length)?;
        if id == 0x4282 {
            if doc_type.is_some() {
                return None;
            }
            doc_type = Some(match payload {
                b"webm" => "webm",
                b"matroska" => "mkv",
                _ => return None,
            });
        }
        header = &tail[length..];
    }
    doc_type
}

fn ogg(data: &[u8]) -> Option<&'static str> {
    let count = *data.get(26)? as usize;
    if data[4] != 0 || data[5] & !7 != 0 {
        return None;
    }
    let size: usize = data
        .get(27..27 + count)?
        .iter()
        .map(|&byte| usize::from(byte))
        .sum();
    (size <= data.len() - 27 - count).then_some("ogg")
}

fn mpeg_program(data: &[u8]) -> Option<&'static str> {
    let end = if data.len() >= 14 && data[4] & 0xc4 == 0x44 {
        if [(6, 4), (8, 4), (9, 1), (12, 3), (13, 248)]
            .into_iter()
            .any(|(i, mask)| data[i] & mask != mask)
        {
            return None;
        }
        let end = 14 + usize::from(data[13] & 7);
        if !data.get(14..end)?.iter().all(|&byte| byte == 0xff) {
            return None;
        }
        end
    } else if data.len() >= 12
        && data[4] & 0xf1 == 0x21
        && [(6, 1), (8, 1), (9, 128), (11, 1)]
            .into_iter()
            .all(|(i, mask)| data[i] & mask != 0)
    {
        12
    } else {
        return None;
    };
    let packet = data.get(end..)?;
    (packet.len() >= 6
        && packet.starts_with(b"\0\0\x01")
        && packet[3] >= 0xbb
        && be::<2>(packet, 4)? <= packet.len() - 6)
        .then_some("mpg")
}

fn transport_stream(data: &[u8]) -> bool {
    [(188, 0), (192, 4), (204, 0)]
        .into_iter()
        .any(|(stride, offset)| {
            data.len() >= 5 * stride
                && (0..5).all(|i| {
                    let start = offset + stride * i;
                    data[start] == 0x47
                        && match data[start + 3] & 0x30 {
                            0x10 => true,
                            0x20 => data[start + 4] == 183,
                            0x30 => data[start + 4] <= 182,
                            _ => false,
                        }
                })
        })
}

#[cfg(test)]
mod tests {
    use super::extension;

    #[test]
    fn iso_brands_exclude_minor_version_trailing_bytes_and_audio() {
        assert_eq!(extension(b"\0\0\0\x14ftypmif1heicheic"), Some("heic"));
        assert_eq!(extension(b"\0\0\0\x10ftypmif1avifheic"), Some("heif"));
        assert_eq!(extension(b"\0\0\0\x14ftypheic\0\0\0\0avif"), None);
        assert_eq!(extension(b"\0\0\0\x14ftypisom\0\0\0\0M4A "), None);
        assert_eq!(extension(b"\0\0\0\x13ftypheic\0\0\0\0abc"), None);
        assert_eq!(
            extension(b"\0\0\0\x01ftyp\0\0\0\0\0\0\0\x1cmif1\0\0\0\0avis"),
            Some("avif")
        );
    }

    #[test]
    fn tiff_requires_a_complete_nonempty_directory() {
        let mut classic = [0; 26];
        classic[..10].copy_from_slice(b"MM\0*\0\0\0\x08\0\x01");
        assert_eq!(extension(&classic), Some("tiff"));
        assert_eq!(extension(&classic[..25]), None);
        classic[9] = 0;
        assert_eq!(extension(&classic), None);
        let mut big = [0xff; 52];
        big[..16].copy_from_slice(b"II+\0\x08\0\0\0\x10\0\0\0\0\0\0\0");
        assert_eq!(extension(&big), None);
        big[16..24].copy_from_slice(&1_u64.to_le_bytes());
        assert_eq!(extension(&big), Some("tiff"));
        big[8..16].fill(0xff);
        assert_eq!(extension(&big), None);
    }

    #[test]
    fn ebml_requires_a_complete_document_type_element() {
        assert_eq!(
            extension(b"\x1a\x45\xdf\xa3\x87\x42\x82\x84webm"),
            Some("webm")
        );
        assert_eq!(
            extension(b"\x1a\x45\xdf\xa3\x8b\x42\x82\x88matroska"),
            Some("mkv")
        );
        assert_eq!(extension(b"\x1a\x45\xdf\xa3\x86\x42\x82\x84webm"), None);
        assert_eq!(extension(b"\x1a\x45\xdf\xa3\x87\x42\x81\x84webm"), None);
        assert_eq!(extension(b"\x1a\x45\xdf\xa3\xff\x42\x82\x84webm"), None);
    }

    #[test]
    fn mpeg_requires_multiplexed_framing() {
        let mut ps = *b"\0\0\x01\xba\x21\0\x01\0\x01\x80\0\x01\0\0\x01\xe0\0\x01x";
        assert_eq!(extension(&ps), Some("mpg"));
        assert_eq!(extension(&ps[..18]), None);
        ps[3] = 0xb3;
        assert_eq!(extension(&ps), None);
        let mut ts = [0; 5 * 192];
        for packet in ts.as_chunks_mut::<192>().0 {
            packet[4] = 0x47;
            packet[7] = 0x10;
        }
        assert_eq!(extension(&ts), Some("ts"));
        ts[4 * 192 + 7] = 0x20;
        assert_eq!(extension(&ts), None);
    }
}
