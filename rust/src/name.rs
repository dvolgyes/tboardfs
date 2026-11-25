use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

use xxhash_rust::xxh3::xxh3_128;

pub(crate) type Map = BTreeMap<String, OsString>;
pub(crate) const FILE: &str = ".tboardfs-names.json";

pub(crate) fn component(name: &OsStr, map: &mut Map) -> String {
    #[cfg(unix)]
    let bytes = name.as_bytes();
    #[cfg(not(unix))]
    let bytes = name.to_str().unwrap_or_default().as_bytes();

    if bytes.is_empty() {
        return "~empty".to_owned();
    }
    if bytes == b"." || bytes == b".." || bytes == FILE.as_bytes() {
        let mut result = String::with_capacity(bytes.len() + 2);
        result.push_str("%2E");
        for &byte in &bytes[1..] {
            if byte == b'.' {
                result.push_str("%2E");
            } else {
                result.push(byte as char);
            }
        }
        return result;
    }
    if bytes.len() <= 255
        && bytes.iter().all(|&byte| {
            (0x20..=0x7e).contains(&byte) && !matches!(byte, b'\\' | b'/' | b'%' | b'~')
        })
    {
        return name
            .to_str()
            .expect("printable ASCII is valid UTF-8")
            .to_owned();
    }

    let mut encoded = String::with_capacity(bytes.len());
    let mut remaining = bytes;
    while !remaining.is_empty() {
        match std::str::from_utf8(remaining) {
            Ok(valid) => {
                for ch in valid.chars() {
                    if is_unsafe(ch) {
                        push_percent(&mut encoded, ch as u32);
                    } else {
                        encoded.push(ch);
                    }
                }
                break;
            }
            Err(error) => {
                let valid = std::str::from_utf8(&remaining[..error.valid_up_to()])
                    .expect("valid UTF-8 prefix");
                for ch in valid.chars() {
                    if is_unsafe(ch) {
                        push_percent(&mut encoded, ch as u32);
                    } else {
                        encoded.push(ch);
                    }
                }
                let invalid_len = error
                    .error_len()
                    .unwrap_or(remaining.len() - error.valid_up_to());
                for &byte in &remaining[error.valid_up_to()..error.valid_up_to() + invalid_len] {
                    push_percent(&mut encoded, byte as u32);
                }
                remaining = &remaining[error.valid_up_to() + invalid_len..];
            }
        }
    }
    fit(encoded, name, map)
}

fn is_unsafe(ch: char) -> bool {
    matches!(ch, '\u{0}'..='\u{1f}' | '\u{7f}' | '\\' | '/' | '%' | '~')
}

fn push_percent(output: &mut String, value: u32) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    output.push('%');
    if value > 0xff {
        output.push(HEX[((value >> 8) & 0xf) as usize] as char);
        output.push(HEX[((value >> 4) & 0xf) as usize] as char);
        output.push(HEX[(value & 0xf) as usize] as char);
    } else {
        output.push(HEX[(value >> 4) as usize] as char);
        output.push(HEX[(value & 0xf) as usize] as char);
    }
}

pub(crate) fn fit(encoded: String, original: &OsStr, map: &mut Map) -> String {
    if encoded.len() <= 255 {
        return encoded;
    }
    let (stem_end, dot, extension_start) = match encoded.rfind('.') {
        Some(index) if encoded[index + 1..].chars().take(9).count() <= 8 => (index, ".", index + 1),
        _ => (encoded.len(), "", encoded.len()),
    };
    let hash = format!("{:032x}", xxh3_128(encoded.as_bytes()));
    let tail_len = 1 + hash.len() + dot.len() + encoded.len() - extension_start;
    let budget = 255 - tail_len;
    let mut stem_end = stem_end.min(budget);
    while !encoded.is_char_boundary(stem_end) {
        stem_end -= 1;
    }
    let mut shortened = String::with_capacity(stem_end + tail_len);
    shortened.push_str(&encoded[..stem_end]);
    shortened.push('~');
    shortened.push_str(&hash);
    shortened.push_str(dot);
    shortened.push_str(&encoded[extension_start..]);
    if let Some(previous) = map.get(&shortened) {
        assert_eq!(
            previous, original,
            "conflicting originals for shortened name {shortened:?}"
        );
    } else {
        map.insert(shortened.clone(), original.to_os_string());
    }
    shortened
}

pub(crate) fn render(map: &Map) -> Vec<u8> {
    let mut output = Vec::new();
    output.extend_from_slice(b"{\n");
    for (index, (encoded, original)) in map.iter().enumerate() {
        if index > 0 {
            output.extend_from_slice(b",\n");
        }
        output.extend_from_slice(b"  ");
        push_json_string(&mut output, encoded.as_bytes(), false);
        output.extend_from_slice(b": ");
        #[cfg(unix)]
        let bytes = original.as_os_str().as_bytes();
        #[cfg(not(unix))]
        let bytes = original.to_str().unwrap_or_default().as_bytes();
        push_json_string(&mut output, bytes, true);
    }
    output.push(b'}');
    output
}

fn push_json_string(output: &mut Vec<u8>, bytes: &[u8], surrogateescape: bool) {
    output.push(b'"');
    let mut remaining = bytes;
    while !remaining.is_empty() {
        match std::str::from_utf8(remaining) {
            Ok(valid) => {
                for ch in valid.chars() {
                    push_json_char(output, ch);
                }
                break;
            }
            Err(error) => {
                let valid = std::str::from_utf8(&remaining[..error.valid_up_to()])
                    .expect("valid UTF-8 prefix");
                for ch in valid.chars() {
                    push_json_char(output, ch);
                }
                let invalid_len = error
                    .error_len()
                    .unwrap_or(remaining.len() - error.valid_up_to());
                for &byte in &remaining[error.valid_up_to()..error.valid_up_to() + invalid_len] {
                    if surrogateescape && (0x80..=0xff).contains(&byte) {
                        output.extend_from_slice(format!("\\udc{byte:02x}").as_bytes());
                    } else {
                        push_json_char(output, char::from(byte));
                    }
                }
                remaining = &remaining[error.valid_up_to() + invalid_len..];
            }
        }
    }
    output.push(b'"');
}

fn push_json_char(output: &mut Vec<u8>, ch: char) {
    match ch {
        '"' => output.extend_from_slice(b"\\\""),
        '\\' => output.extend_from_slice(b"\\\\"),
        '\u{8}' => output.extend_from_slice(b"\\b"),
        '\u{c}' => output.extend_from_slice(b"\\f"),
        '\n' => output.extend_from_slice(b"\\n"),
        '\r' => output.extend_from_slice(b"\\r"),
        '\t' => output.extend_from_slice(b"\\t"),
        ch if ch <= '\u{1f}' => {
            output.extend_from_slice(format!("\\u{:04x}", ch as u32).as_bytes())
        }
        ch if ch.is_ascii() => output.push(ch as u8),
        ch if (ch as u32) <= 0xffff => {
            output.extend_from_slice(format!("\\u{:04x}", ch as u32).as_bytes())
        }
        ch => {
            let code = ch as u32 - 0x1_0000;
            output.extend_from_slice(
                format!(
                    "\\u{:04x}\\u{:04x}",
                    0xd800 + (code >> 10),
                    0xdc00 + (code & 0x3ff)
                )
                .as_bytes(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn xxh3_matches_python_vector() {
        assert_eq!(
            format!("{:032x}", xxh3_128(b"")),
            "99aa06d3014798d86001c324468d497f"
        );
    }

    #[test]
    fn invalid_original_bytes_round_trip_in_json_mapping() {
        let mut bytes = b"leading-".to_vec();
        bytes.extend(std::iter::repeat_n(b'a', 250));
        bytes.extend_from_slice(b"\xff-and-\xc3\x28");
        let original = OsString::from_vec(bytes);
        let mut map = Map::new();
        let virtual_name = component(&original, &mut map);
        assert!(virtual_name.starts_with("leading-"));
        assert!(virtual_name.ends_with("~27b60169549df0b50e67ad7168a2722b"));
        assert_eq!(map.get(&virtual_name), Some(&original));
        let json = render(&map);
        assert!(json.windows(6).any(|window| window == b"\\udcff"));
        assert!(json.windows(6).any(|window| window == b"\\udcc3"));
    }

    #[test]
    fn long_unicode_names_keep_extension_and_record_original() {
        let mut bytes = vec![b'a'; 250];
        bytes.extend_from_slice("é漢".as_bytes());
        bytes.extend_from_slice(b"\xff.tail");
        let original = OsString::from_vec(bytes);
        let mut map = Map::new();
        let virtual_name = component(&original, &mut map);
        assert!(virtual_name.len() <= 255);
        assert!(virtual_name.ends_with(".tail"));
        assert!(map.contains_key(&virtual_name));
        assert_eq!(map.get(&virtual_name), Some(&original));
    }
}
