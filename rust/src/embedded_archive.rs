use std::io::{self, Read};

use flate2::bufread::DeflateDecoder;

mod office;

const NPY: &[u8] = b"\x93NUMPY";
const LOCAL: &[u8] = b"PK\x03\x04";
const CENTRAL: &[u8] = b"PK\x01\x02";
const END: &[u8] = b"PK\x05\x06";
const END64: &[u8] = b"PK\x06\x06";
const LOCATOR: &[u8] = b"PK\x06\x07";
const MAX_ENTRIES: usize = 128;
const MAX_DIRECTORY: usize = 1 << 16;
const MAX_NPY_HEADER: usize = 4096;
const MAX_NPY_PREFIX: usize = 12 + MAX_NPY_HEADER;
const MAX_NPY_INPUT: usize = 8192;

pub(crate) fn extension(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(NPY) {
        npy_header(data).map(|_| "npy")
    } else if [LOCAL, END, END64]
        .iter()
        .any(|magic| data.starts_with(magic))
    {
        zip_extension(data)
    } else {
        None
    }
}

fn u16_at(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        data.get(offset..)?.get(..2)?.try_into().ok()?,
    ))
}

fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        data.get(offset..)?.get(..4)?.try_into().ok()?,
    ))
}

fn u64_at(data: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        data.get(offset..)?.get(..8)?.try_into().ok()?,
    ))
}

fn npy_header(data: &[u8]) -> Option<(usize, &[u8])> {
    if !data.starts_with(NPY) {
        return None;
    }
    let (start, length) = match data.get(6..8)? {
        [1, 0] => (10usize, usize::from(u16_at(data, 8)?)),
        [2 | 3, 0] => (12, usize::try_from(u32_at(data, 8)?).ok()?),
        _ => return None,
    };
    if length == 0 || length > MAX_NPY_HEADER {
        return None;
    }
    let end = start.checked_add(length)?;
    let header = data.get(start..end)?.strip_suffix(b"\n")?;
    Some((end, header))
}

fn npz_header(data: &[u8]) -> Option<()> {
    let (end, header) = npy_header(data)?;
    if end % 16 != 0 {
        return None;
    }
    if data[6] == 3 {
        std::str::from_utf8(header).ok()?;
    }
    let mut parser = Header(header);
    parser.take(b"{")?;
    let mut fields = 0;
    loop {
        let field = parser.string()?;
        parser.take(b":")?;
        let bit = match field {
            b"descr" => {
                parser.dtype(0)?;
                1
            }
            b"fortran_order" => {
                parser.take(b"True").or_else(|| parser.take(b"False"))?;
                2
            }
            b"shape" => {
                parser.shape()?;
                4
            }
            _ => return None,
        };
        if fields & bit != 0 {
            return None;
        }
        fields |= bit;
        if parser.take(b"}").is_some() {
            break;
        }
        parser.take(b",")?;
        if parser.take(b"}").is_some() {
            break;
        }
    }
    (fields == 7 && parser.rest().is_empty()).then_some(())
}

struct Header<'a>(&'a [u8]);

impl<'a> Header<'a> {
    fn rest(&mut self) -> &'a [u8] {
        while self.0.first().is_some_and(u8::is_ascii_whitespace) {
            self.0 = &self.0[1..];
        }
        self.0
    }

    fn take(&mut self, token: &[u8]) -> Option<()> {
        self.0 = self.rest().strip_prefix(token)?;
        Some(())
    }

    fn string(&mut self) -> Option<&'a [u8]> {
        let (&quote, text) = self.rest().split_first()?;
        if !matches!(quote, b'\'' | b'"') {
            return None;
        }
        let mut escaped = false;
        for (i, &byte) in text.iter().enumerate() {
            if matches!(byte, b'\n' | b'\r' | 0) {
                return None;
            }
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == quote {
                self.0 = &text[i + 1..];
                return Some(&text[..i]);
            }
        }
        None
    }

    fn shape(&mut self) -> Option<()> {
        self.take(b"(")?;
        if self.take(b")").is_some() {
            return Some(());
        }
        let mut first = true;
        loop {
            let text = self.rest();
            let end = text.iter().take_while(|b| b.is_ascii_digit()).count();
            if end == 0 || (end > 1 && text[0] == b'0' && text[..end].iter().any(|&b| b != b'0')) {
                return None;
            }
            self.0 = &text[end..];
            if !first && self.take(b")").is_some() {
                return Some(());
            }
            self.take(b",")?;
            if self.take(b")").is_some() {
                return Some(());
            }
            first = false;
        }
    }

    fn dtype(&mut self, depth: usize) -> Option<()> {
        if self.string().is_some() {
            return Some(());
        }
        if depth == 16 {
            return None;
        }
        self.take(b"[")?;
        while self.take(b"]").is_none() {
            self.take(b"(")?;
            if self.take(b"(").is_some() {
                self.string()?;
                self.take(b",")?;
                self.string()?;
                self.take(b")")?;
            } else {
                self.string()?;
            }
            self.take(b",")?;
            self.dtype(depth + 1)?;
            if self.take(b",").is_some() && self.take(b")").is_none() {
                self.shape()?;
                self.take(b",").or(Some(()))?;
                self.take(b")")?;
            } else if !self.rest().starts_with(b",") && !self.rest().starts_with(b"]") {
                self.take(b")")?;
            }
            if self.take(b",").is_none() {
                return self.take(b"]");
            }
        }
        Some(())
    }
}

fn deflated_npy(payload: &[u8], limit: usize) -> io::Result<bool> {
    let mut decoder = DeflateDecoder::new(&payload[..payload.len().min(MAX_NPY_INPUT)]);
    let mut prefix = [0; MAX_NPY_PREFIX];
    let mut len = 0;
    while len < limit {
        let read = decoder.read(&mut prefix[len..limit])?;
        if read == 0 {
            break;
        }
        len += read;
    }
    Ok(npz_header(&prefix[..len]).is_some())
}

fn zip_extension(data: &[u8]) -> Option<&'static str> {
    let (directory_at, directory_end, count, canonical) = directory(data)?;
    let directory = data.get(directory_at..directory_end)?;
    if count == 0 {
        return (directory_at == 0 && directory.is_empty()).then_some("zip");
    }
    if count > directory.len() / 46 || !directory.starts_with(CENTRAL) || !data.starts_with(LOCAL) {
        return None;
    }
    if !canonical || count > MAX_ENTRIES || directory.len() > MAX_DIRECTORY {
        return Some("zip");
    }
    let mut names = [&[][..]; MAX_ENTRIES];
    let mut records = directory;
    let mut inspectable = true;
    let mut all_npy = true;
    let mut npy_headers = true;
    let mut office = office::Evidence::default();
    for i in 0..count {
        if !records.starts_with(CENTRAL) {
            return None;
        }
        let name_end = 46 + usize::from(u16_at(records, 28)?);
        let extra_end = name_end + usize::from(u16_at(records, 30)?);
        let record_end = extra_end + usize::from(u16_at(records, 32)?);
        let name = records.get(46..name_end)?;
        let extra = records.get(name_end..extra_end)?;
        let member = member(data.get(..directory_at)?, records, name, extra)?;
        inspectable = inspectable
            && member.flags & 0x2041 == 0
            && matches!(member.method, 0 | 8)
            && !name.contains(&0)
            && !names[..i].contains(&name);
        all_npy &= name.ends_with(b".npy");
        if inspectable {
            office.record(name, member);
            if all_npy && npy_headers {
                let limit = member.size.min(MAX_NPY_PREFIX as u64) as usize;
                npy_headers = if member.method == 0 {
                    npz_header(&member.payload[..limit]).is_some()
                } else {
                    deflated_npy(member.payload, limit).unwrap_or(false)
                };
            }
        }
        names[i] = name;
        records = records.get(record_end..)?;
    }
    if !records.is_empty() {
        return None;
    }
    if !inspectable {
        Some("zip")
    } else if all_npy {
        Some(if npy_headers { "npz" } else { "zip" })
    } else {
        Some(office.extension(&names[..count]).unwrap_or("zip"))
    }
}

fn directory(data: &[u8]) -> Option<(usize, usize, usize, bool)> {
    let last = data.len().checked_sub(22)?;
    let first = last.saturating_sub(usize::from(u16::MAX));
    let end = (first..=last).rev().find(|&i| {
        data[i..].starts_with(END) && u16_at(&data[i..], 20) == Some((last - i) as u16)
    })?;
    let eocd = &data[end..];
    let count = u16_at(eocd, 10)?;
    let size = u32_at(eocd, 12)?;
    let offset = u32_at(eocd, 16)?;
    if u32_at(eocd, 4)? != 0 || u16_at(eocd, 8)? != count {
        return None;
    }
    let (start, size, stop, count, canonical) = if let Some(locator) = data[..end]
        .len()
        .checked_sub(20)
        .filter(|&at| data[at..].starts_with(LOCATOR))
    {
        let loc = &data[locator..end];
        if u32_at(loc, 4)? != 0 || u32_at(loc, 16)? != 1 {
            return None;
        }
        let at = usize::try_from(u64_at(loc, 8)?).ok()?;
        let entry = data.get(at..locator)?;
        if !entry.starts_with(END64)
            || entry.len() < 56
            || u32_at(entry, 16)? != 0
            || u32_at(entry, 20)? != 0
        {
            return None;
        }
        let count64 = u64_at(entry, 32)?;
        let size64 = u64_at(entry, 40)?;
        let start64 = u64_at(entry, 48)?;
        if u64_at(entry, 4)? != (entry.len() - 12) as u64 || u64_at(entry, 24)? != count64 {
            return None;
        }
        let canonical = entry.len() == 56
            && (count == u16::MAX || u64::from(count) == count64)
            && (size == u32::MAX || u64::from(size) == size64)
            && (offset == u32::MAX || u64::from(offset) == start64);
        (start64, size64, at, count64, canonical)
    } else {
        (
            u64::from(offset),
            u64::from(size),
            end,
            u64::from(count),
            true,
        )
    };
    if start.checked_add(size)? != stop as u64 {
        return None;
    }
    Some((
        usize::try_from(start).ok()?,
        stop,
        usize::try_from(count).ok()?,
        canonical,
    ))
}

#[derive(Clone, Copy)]
struct Member<'a> {
    payload: &'a [u8],
    size: u64,
    compressed: usize,
    offset: usize,
    crc: u32,
    method: u16,
    flags: u16,
}

fn member<'a>(data: &'a [u8], record: &[u8], name: &[u8], mut extra: &[u8]) -> Option<Member<'a>> {
    let size = u32_at(record, 24)?;
    let compressed = u32_at(record, 20)?;
    let offset = u32_at(record, 42)?;
    let disk = u16_at(record, 34)?;
    if size == u32::MAX || compressed == u32::MAX || offset == u32::MAX || disk == u16::MAX {
        loop {
            let tag = u16_at(extra, 0)?;
            let end = 4 + usize::from(u16_at(extra, 2)?);
            if tag == 1 {
                extra = extra.get(4..end)?;
                break;
            }
            extra = extra.get(end..)?;
        }
    }
    let (size, extra) = zip64_value(size, extra)?;
    let (compressed, extra) = zip64_value(compressed, extra)?;
    let (offset, extra) = zip64_value(offset, extra)?;
    let offset = usize::try_from(offset).ok()?;
    if disk != 0 && (disk != u16::MAX || u32_at(extra, 0)? != 0) {
        return None;
    }
    let local = data.get(offset..)?;
    let flags = u16_at(record, 8)?;
    let method = u16_at(record, 10)?;
    let crc = u32_at(record, 16)?;
    if !local.starts_with(LOCAL) || u16_at(local, 6)? != flags || u16_at(local, 8)? != method {
        return None;
    }
    if flags & 8 == 0 {
        let local_compressed = u32_at(local, 18)?;
        let local_size = u32_at(local, 22)?;
        if u32_at(local, 14)? != crc
            || (local_compressed != u32::MAX && u64::from(local_compressed) != compressed)
            || (local_size != u32::MAX && u64::from(local_size) != size)
        {
            return None;
        }
    }
    let name_end = 30 + usize::from(u16_at(local, 26)?);
    let start = name_end + usize::from(u16_at(local, 28)?);
    if local.get(30..name_end)? != name {
        return None;
    }
    if method == 0 && flags & 0x2041 == 0 && size != compressed {
        return None;
    }
    let compressed = usize::try_from(compressed).ok()?;
    let payload = local.get(start..)?.get(..compressed)?;
    Some(Member {
        payload,
        size,
        compressed,
        offset,
        crc,
        method,
        flags,
    })
}
fn zip64_value(value: u32, extra: &[u8]) -> Option<(u64, &[u8])> {
    if value == u32::MAX {
        Some((u64_at(extra, 0)?, extra.get(8..)?))
    } else {
        Some((u64::from(value), extra))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARRAY: &[u8] = b"\x93NUMPY\x01\x00\x46\x00{'descr': '<i2', 'fortran_order': False, 'shape': (1,), }            \n\x01\x00";

    #[test]
    fn numpy_framing() {
        assert_eq!(extension(ARRAY), Some("npy"));
        assert!(npz_header(ARRAY).is_some());
        assert_eq!(extension(&ARRAY[..50]), None);
        let mut invalid = ARRAY.to_vec();
        invalid[7] = 1;
        assert_eq!(extension(&invalid), None);
        let mut invalid = ARRAY.to_vec();
        invalid[79] = b' ';
        assert_eq!(extension(&invalid), None);
    }

    #[test]
    fn zip_metadata() {
        use std::io::{Cursor, Write};
        use zip::write::SimpleFileOptions;

        let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
        writer
            .start_file(
                "a.npy",
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        writer.write_all(ARRAY).unwrap();
        let mut archive = writer.finish().unwrap().into_inner();
        assert_eq!(extension(&archive), Some("npz"));
        archive[30] = b'b';
        assert_eq!(extension(&archive), None);
        assert_eq!(extension(LOCAL), None);
        assert_eq!(
            extension(b"PK\x05\x06\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"),
            Some("zip")
        );
    }
}
