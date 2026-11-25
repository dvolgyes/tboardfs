use std::borrow::Cow;
use std::io::Read;
use std::ops::Range;

use flate2::{Crc, read::DeflateDecoder};
use roxmltree::{Document, Node, ParsingOptions};

use super::Member;

const MAX_XML: usize = 1 << 16;
const TYPES_NS: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
const RELS_NS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const OFFICE_REL: [&str; 2] = [
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
    "http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument",
];
const MANIFEST_NS: &str = "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0";

#[derive(Default)]
pub(super) struct Evidence<'a> {
    content_types: Option<Member<'a>>,
    relationships: Option<Member<'a>>,
    main_part: Option<(Member<'a>, &'static str, &'static str)>,
    mimetype: Option<Member<'a>>,
    content: Option<Member<'a>>,
    manifest: Option<Member<'a>>,
    duplicate: bool,
}

impl<'a> Evidence<'a> {
    pub(super) fn record(&mut self, name: &[u8], member: Member<'a>) {
        let slot = match name {
            b"[Content_Types].xml" => Some(&mut self.content_types),
            b"_rels/.rels" => Some(&mut self.relationships),
            b"mimetype" => Some(&mut self.mimetype),
            b"content.xml" => Some(&mut self.content),
            b"META-INF/manifest.xml" => Some(&mut self.manifest),
            b"word/document.xml" => {
                self.set_main(member, "wordprocessingml.document", "docx");
                return;
            }
            b"xl/workbook.xml" => {
                self.set_main(member, "spreadsheetml.sheet", "xlsx");
                return;
            }
            b"ppt/presentation.xml" => {
                self.set_main(member, "presentationml.presentation", "pptx");
                return;
            }
            _ => return,
        };
        if let Some(slot) = slot {
            if slot.replace(member).is_some() {
                self.duplicate = true;
            }
        }
    }

    fn set_main(&mut self, member: Member<'a>, kind: &'static str, extension: &'static str) {
        if self.main_part.replace((member, kind, extension)).is_some() {
            self.duplicate = true;
        }
    }

    pub(super) fn extension(&self, names: &[&[u8]]) -> Option<&'static str> {
        if self.duplicate {
            return None;
        }
        match self.mimetype {
            Some(mime) => self.opendocument(names, mime),
            None => self.openxml(names),
        }
    }

    fn openxml(&self, names: &[&[u8]]) -> Option<&'static str> {
        let (part, kind, extension) = self.main_part?;
        if part.size == 0
            || names.iter().any(|name| {
                ends_ascii_case(name, b".npy") || ends_ascii_case(name, b"/vbaproject.bin")
            })
        {
            return None;
        }
        let rels = self.relationships?;
        let types = self.content_types?;
        let expected_part = names_for_main(kind);
        let expected_type = expected_type(kind);
        with_xml(rels, |doc| {
            let root = doc.root_element();
            if !tag(root, RELS_NS, "Relationships") || !shallow(root) {
                return None;
            }
            let mut count = 0;
            let mut target_matches = false;
            for node in root.children().filter(Node::is_element) {
                if !tag(node, RELS_NS, "Relationship")
                    || !attr(node, "Type").is_some_and(|value| OFFICE_REL.contains(&value))
                {
                    continue;
                }
                count += 1;
                target_matches = attr(node, "TargetMode").unwrap_or("Internal") == "Internal"
                    && attr(node, "Target").is_some_and(|target| {
                        target.as_bytes() == expected_part
                            || target.as_bytes().strip_prefix(b"/") == Some(expected_part)
                    });
            }
            (count == 1 && target_matches).then_some(())
        })?;
        with_xml(types, |doc| {
            let root = doc.root_element();
            if !tag(root, TYPES_NS, "Types") || !shallow(root) {
                return None;
            }
            let mut count = 0;
            let mut type_matches = false;
            for node in root.children().filter(Node::is_element) {
                if !tag(node, TYPES_NS, "Override")
                    || !attr(node, "PartName").is_some_and(|value| {
                        value.as_bytes().strip_prefix(b"/") == Some(expected_part)
                    })
                {
                    continue;
                }
                count += 1;
                type_matches = attr(node, "ContentType") == Some(expected_type);
            }
            (count == 1 && type_matches).then_some(extension)
        })
    }

    fn opendocument(&self, names: &[&[u8]], mime: Member<'a>) -> Option<&'static str> {
        if self.content_types.is_some()
            || self.relationships.is_some()
            || names.iter().any(|name| ends_ascii_case(name, b".npy"))
            || mime.offset != 0
            || mime.method != 0
            || mime.size > 64
            || mime.compressed != usize::try_from(mime.size).ok()?
            || self.content?.size == 0
        {
            return None;
        }
        let media = read_metadata(mime)?;
        let extension = match media.as_slice() {
            b"application/vnd.oasis.opendocument.text" => "odt",
            b"application/vnd.oasis.opendocument.spreadsheet" => "ods",
            b"application/vnd.oasis.opendocument.presentation" => "odp",
            _ => return None,
        };
        let media = std::str::from_utf8(&media).ok()?;
        with_xml(self.manifest?, |doc| {
            let root = doc.root_element();
            if !tag(root, MANIFEST_NS, "manifest") || !shallow(root) {
                return None;
            }
            let mut root_count = 0;
            let mut content_count = 0;
            for node in root.children().filter(Node::is_element) {
                if !tag(node, MANIFEST_NS, "file-entry") {
                    continue;
                }
                match (
                    manifest_attr(node, "full-path"),
                    manifest_attr(node, "media-type"),
                ) {
                    (Some("/"), Some(value)) if value == media => root_count += 1,
                    (Some("content.xml"), Some("text/xml")) => content_count += 1,
                    _ => {}
                }
            }
            (root_count == 1 && content_count == 1).then_some(extension)
        })
    }
}

fn names_for_main(kind: &str) -> &'static [u8] {
    match kind {
        "wordprocessingml.document" => b"word/document.xml",
        "spreadsheetml.sheet" => b"xl/workbook.xml",
        _ => b"ppt/presentation.xml",
    }
}

fn expected_type(kind: &str) -> &'static str {
    match kind {
        "wordprocessingml.document" => {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
        }
        "spreadsheetml.sheet" => {
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
        }
        _ => "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
    }
}

fn read_metadata(member: Member<'_>) -> Option<Vec<u8>> {
    if member.size > MAX_XML as u64 || member.compressed > MAX_XML {
        return None;
    }
    let expected = usize::try_from(member.size).ok()?;
    let data = match member.method {
        0 => {
            if member.compressed != expected {
                return None;
            }
            member.payload.to_vec()
        }
        8 => {
            let mut decoder = DeflateDecoder::new(member.payload);
            let mut output = Vec::with_capacity(expected.min(MAX_XML));
            decoder
                .by_ref()
                .take((MAX_XML + 1) as u64)
                .read_to_end(&mut output)
                .ok()?;
            if output.len() > MAX_XML
                || decoder.total_in() != member.compressed as u64
                || decoder.total_out() != member.size
            {
                return None;
            }
            output
        }
        _ => return None,
    };
    if data.len() != expected || crc32(&data) != member.crc {
        return None;
    }
    Some(data)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(data);
    crc.sum()
}

fn with_xml<R>(member: Member<'_>, check: impl FnOnce(&Document<'_>) -> Option<R>) -> Option<R> {
    let bytes = read_metadata(member)?;
    let xml = xml_utf8(&bytes)?;
    let doc = Document::parse_with_options(
        &xml,
        ParsingOptions {
            allow_dtd: false,
            nodes_limit: 1024,
            entity_resolver: None,
        },
    )
    .ok()?;
    check(&doc)
}

fn xml_utf8(bytes: &[u8]) -> Option<Cow<'_, str>> {
    if let Some(bytes) = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]) {
        return std::str::from_utf8(bytes).ok().map(Cow::Borrowed);
    }
    let utf16 = if let Some(body) = bytes.strip_prefix(&[0xff, 0xfe]) {
        Some((body, true))
    } else if let Some(body) = bytes.strip_prefix(&[0xfe, 0xff]) {
        Some((body, false))
    } else if bytes.starts_with(&[b'<', 0]) {
        Some((bytes, true))
    } else if bytes.starts_with(&[0, b'<', 0]) {
        Some((bytes, false))
    } else {
        None
    };
    if let Some((body, little)) = utf16 {
        if body.len() % 2 != 0 {
            return None;
        }
        let units = body.chunks_exact(2).map(|pair| {
            if little {
                u16::from_le_bytes([pair[0], pair[1]])
            } else {
                u16::from_be_bytes([pair[0], pair[1]])
            }
        });
        let xml = char::decode_utf16(units)
            .collect::<Result<String, _>>()
            .ok()?;
        return Some(Cow::Owned(xml));
    }
    let range = encoding(bytes);
    let Some(label) = range.map(|range| &bytes[range]) else {
        return std::str::from_utf8(bytes).ok().map(Cow::Borrowed);
    };
    if label.eq_ignore_ascii_case(b"UTF-8")
        || (label.eq_ignore_ascii_case(b"US-ASCII") && bytes.is_ascii())
    {
        return std::str::from_utf8(bytes).ok().map(Cow::Borrowed);
    }
    if label.eq_ignore_ascii_case(b"ISO-8859-1") {
        return Some(Cow::Owned(bytes.iter().copied().map(char::from).collect()));
    }
    None
}

fn encoding(bytes: &[u8]) -> Option<Range<usize>> {
    if !bytes.starts_with(b"<?xml") {
        return None;
    }
    let end = bytes.windows(2).position(|pair| pair == b"?>")?;
    let head = std::str::from_utf8(&bytes[..end]).ok()?;
    let name_end = head.find("encoding")? + "encoding".len();
    let value = head
        .get(name_end..)?
        .trim_start()
        .strip_prefix('=')?
        .trim_start();
    let quote = *value.as_bytes().first()?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let start = end - value.len() + 1;
    let len = bytes[start..end].iter().position(|&byte| byte == quote)?;
    Some(start..start + len)
}

fn ends_ascii_case(value: &[u8], suffix: &[u8]) -> bool {
    value.len() >= suffix.len() && value[value.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

fn shallow(root: Node<'_, '_>) -> bool {
    root.children()
        .filter(Node::is_element)
        .all(|child| child.children().all(|node| !node.is_element()))
}

fn tag(node: Node<'_, '_>, namespace: &str, local: &str) -> bool {
    node.tag_name().namespace() == Some(namespace) && node.tag_name().name() == local
}

fn attr<'a>(node: Node<'a, '_>, name: &str) -> Option<&'a str> {
    node.attributes()
        .find(|attribute| attribute.namespace().is_none() && attribute.name() == name)
        .map(|attribute| attribute.value())
}

fn manifest_attr<'a>(node: Node<'a, '_>, local: &str) -> Option<&'a str> {
    node.attributes()
        .find(|attribute| attribute.namespace() == Some(MANIFEST_NS) && attribute.name() == local)
        .map(|attribute| attribute.value())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf16_without_declaration_decodes() {
        assert_eq!(
            xml_utf8(&[
                b'<', 0, b'r', 0, b'o', 0, b'o', 0, b't', 0, b'/', 0, b'>', 0
            ])
            .as_deref(),
            Some("<root/>")
        );
    }

    #[test]
    fn metadata_dtd_is_rejected() {
        let data = b"<!DOCTYPE r [<!ENTITY e 'x'>]><r>&e;</r>";
        let member = Member {
            payload: data,
            size: data.len() as u64,
            compressed: data.len(),
            offset: 0,
            crc: crc32(data),
            method: 0,
            flags: 0,
        };
        assert!(with_xml(member, |_| Some(())).is_none());
    }
}
