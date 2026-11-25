use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use crate::source::{Listing, Root, Source};

const CONFIG: &str = "projector_config.pbtxt";
const MAX_CONFIG_BYTES: u64 = 1 << 20;

#[derive(Clone)]
pub(super) struct Asset {
    pub tab: &'static str,
    pub parts: Vec<OsString>,
    pub source: Arc<Source>,
    confined: bool,
}

impl PartialEq for Asset {
    fn eq(&self, other: &Self) -> bool {
        self.tab == other.tab
            && self.parts == other.parts
            && self.confined == other.confined
            && self.source.stamp() == other.source.stamp()
    }
}

pub(super) type Assets = BTreeMap<PathBuf, Asset>;

pub(super) fn collect(root: &Root, run: &Path) -> io::Result<Assets> {
    let Some(listing) = optional(root.list(run))? else {
        return Ok(Assets::new());
    };
    let root_identity = listing.identity;
    let mut candidates = Vec::new();
    let mut dedicated_seen = HashSet::from([root_identity]);
    let mut group_seen = HashSet::new();
    let mut pending = Vec::new();
    let mut assets = BTreeMap::new();
    let mut references = Vec::new();
    candidates.extend(listing.files.into_iter().filter_map(|path| {
        let kind = tab(run, &path)?;
        Some((path, kind))
    }));
    for branch in listing.dirs {
        let name = branch.file_name().unwrap().as_encoded_bytes();
        let dedicated = [b"plugins".as_slice(), b"profile", b"projector"]
            .iter()
            .any(|key| name.eq_ignore_ascii_case(key));
        let seen = if dedicated {
            &mut dedicated_seen
        } else {
            group_seen.clear();
            group_seen.insert(root_identity);
            &mut group_seen
        };
        let start = candidates.len();
        pending.push(branch);
        while let Some(dir) = pending.pop() {
            let Some(children) = optional(root.list(&dir))? else {
                continue;
            };
            if !seen.insert(children.identity) {
                continue;
            }
            if !children.events.is_empty() {
                if dedicated {
                    continue;
                }
                candidates.truncate(start);
                pending.clear();
                break;
            }
            candidates.extend(children.files.into_iter().filter_map(|path| {
                let kind = tab(run, &path)?;
                Some((path, kind))
            }));
            pending.extend(children.dirs.into_iter().rev());
        }
    }
    for (path, kind) in candidates {
        add(root, run, path, kind, &mut assets, &mut references)?;
    }

    let mut cache = HashMap::new();
    while let Some((base, rel)) = references.pop() {
        if let Some(path) = resolve(root, run, &base, &rel, &mut cache)? {
            let Some(source) = open(root, run, &path, true)? else {
                continue;
            };
            let kind = tab(run, &path).unwrap_or("projector");
            add_source(run, path, kind, source, true, &mut assets, &mut references);
        }
    }
    Ok(assets)
}

pub(super) fn restat(root: &Root, run: &Path, assets: &Assets) -> io::Result<Option<Assets>> {
    let mut changes = Vec::new();
    for (path, asset) in assets {
        let source = open(root, run, path, asset.confined)?;
        if source
            .as_ref()
            .is_none_or(|source| source.stamp() != asset.source.stamp())
        {
            changes.push((path, source));
        }
    }
    if changes.is_empty() {
        return Ok(None);
    }
    let mut next = assets.clone();
    for (path, source) in changes {
        if let Some(source) = source {
            next.get_mut(path).expect("known sidecar").source = Arc::new(source);
        } else {
            next.remove(path);
        }
    }
    Ok(Some(next))
}

fn open(root: &Root, run: &Path, path: &Path, confined: bool) -> io::Result<Option<Source>> {
    let source = if confined {
        root.open_file_beneath(run, path.strip_prefix(run).expect("sidecar within run"))
    } else {
        root.open_file(path)
    };
    Ok(optional(source)?.flatten())
}

fn optional<T>(result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound
                    | io::ErrorKind::PermissionDenied
                    | io::ErrorKind::NotADirectory
            ) || [
                rustix::io::Errno::LOOP,
                rustix::io::Errno::XDEV,
                rustix::io::Errno::STALE,
            ]
            .iter()
            .any(|code| err.raw_os_error() == Some(code.raw_os_error())) =>
        {
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

fn tab(run: &Path, path: &Path) -> Option<&'static str> {
    let relative = path.strip_prefix(run).ok()?;
    let name = relative.file_name()?;
    let name_bytes = name.as_encoded_bytes();
    if name_bytes.starts_with(b"events.out.tfevents") {
        return None;
    }
    if relative.parent() == Some(Path::new("plugins/Open3D")) {
        return name_bytes.ends_with(b".msgpack").then_some("open3d");
    }
    if relative == Path::new("hparams.yaml") {
        return Some("hparams");
    }
    if has_component(relative, "profile") {
        return Some("profile");
    }
    if name == CONFIG || has_component(relative, "projector") {
        return Some("projector");
    }
    None
}

fn has_component(path: &Path, name: &str) -> bool {
    path.iter().any(|part| {
        part.as_encoded_bytes()
            .eq_ignore_ascii_case(name.as_bytes())
    })
}

fn add(
    root: &Root,
    run: &Path,
    path: PathBuf,
    tab: &'static str,
    assets: &mut Assets,
    references: &mut Vec<(PathBuf, PathBuf)>,
) -> io::Result<()> {
    if assets.contains_key(&path) {
        return Ok(());
    }
    let confined = tab == "open3d";
    if let Some(source) = open(root, run, &path, confined)? {
        add_source(run, path, tab, source, confined, assets, references);
    }
    Ok(())
}

fn add_source(
    run: &Path,
    path: PathBuf,
    tab: &'static str,
    source: Source,
    confined: bool,
    assets: &mut Assets,
    references: &mut Vec<(PathBuf, PathBuf)>,
) {
    if assets.contains_key(&path) {
        return;
    }
    if path.file_name() == Some(OsStr::new(CONFIG)) {
        let mut text = vec![0; source.len.min(MAX_CONFIG_BYTES) as usize];
        if source.read(&mut text, 0).is_ok() {
            let base = path.parent().unwrap();
            references.extend(named_paths(&text).map(|relative| (base.to_owned(), relative)));
        }
    }
    let relative = path.strip_prefix(run).unwrap();
    let mut parts = relative.iter().collect::<Vec<_>>();
    if tab == "open3d" {
        parts.drain(..2);
    } else if let Some(index) = parts[..parts.len() - 1]
        .iter()
        .position(|part| part.as_encoded_bytes().eq_ignore_ascii_case(tab.as_bytes()))
    {
        parts.drain(..=index);
    }
    let parts = parts.into_iter().map(OsStr::to_owned).collect();
    assets.insert(
        path,
        Asset {
            tab,
            parts,
            source: Arc::new(source),
            confined,
        },
    );
}

fn resolve(
    root: &Root,
    run: &Path,
    base: &Path,
    relative: &Path,
    cache: &mut HashMap<PathBuf, Option<Listing>>,
) -> io::Result<Option<PathBuf>> {
    let mut suffix = PathBuf::new();
    let mut parts = base
        .strip_prefix(run)
        .unwrap()
        .iter()
        .chain(relative.iter())
        .peekable();
    while let Some(part) = parts.next() {
        let listing = match cache.entry(suffix.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let listing = optional(root.list_beneath(run, &suffix))?
                    .filter(|result| suffix.as_os_str().is_empty() || result.events.is_empty());
                entry.insert(listing)
            }
        };
        let Some(listing) = listing else {
            return Ok(None);
        };
        suffix.push(part);
        let candidate = run.join(&suffix);
        if parts.peek().is_none() {
            return Ok(listing.files.contains(&candidate).then_some(candidate));
        }
        if !listing.dirs.contains(&candidate) {
            return Ok(None);
        }
    }
    Ok(None)
}

fn named_paths(mut text: &[u8]) -> impl Iterator<Item = PathBuf> + '_ {
    std::iter::from_fn(move || {
        while let Some((&first, rest)) = text.split_first() {
            if first == b'#' {
                text = rest
                    .iter()
                    .position(|&byte| byte == b'\n')
                    .map_or(&[], |end| &rest[end + 1..]);
            } else if matches!(first, b'"' | b'\'') {
                (text, _) = quoted(rest, first);
            } else if identifier(first) {
                let end = text
                    .iter()
                    .position(|&byte| !identifier(byte))
                    .unwrap_or(text.len());
                let (field, rest) = text.split_at(end);
                text = rest;
                if !matches!(
                    field,
                    b"tensor_path" | b"metadata_path" | b"image_path" | b"bookmarks_path"
                ) {
                    continue;
                }
                let Some(rest) = trim_space(rest).strip_prefix(b":") else {
                    continue;
                };
                let Some(rest) = trim_space(rest).strip_prefix(b"\"") else {
                    continue;
                };
                let value;
                (text, value) = quoted(rest, b'"');
                if let Some(path) = value.and_then(relative_path) {
                    return Some(path.to_owned());
                }
            } else {
                text = rest;
            }
        }
        None
    })
}

fn identifier(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn trim_space(bytes: &[u8]) -> &[u8] {
    &bytes[bytes
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(bytes.len())..]
}

fn quoted(bytes: &[u8], quote: u8) -> (&[u8], Option<&[u8]>) {
    let mut clean = true;
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            byte if byte == quote => {
                return (&bytes[index + 1..], clean.then_some(&bytes[..index]));
            }
            b'\\' => {
                clean = false;
                index += 1;
            }
            b'\n' | 0 => clean = false,
            _ => {}
        }
        index += 1;
    }
    (&[], None)
}

fn relative_path(bytes: &[u8]) -> Option<&Path> {
    let path = Path::new(OsStr::from_bytes(bytes));
    let mut components = path.components();
    if components.clone().next() == Some(Component::CurDir) {
        components.next();
    }
    let Component::Normal(_) = components.next()? else {
        return None;
    };
    (!bytes.contains(&0) && components.all(|part| matches!(part, Component::Normal(_))))
        .then_some(path)
}

#[cfg(test)]
mod tests {
    use super::named_paths;
    use std::path::PathBuf;

    #[test]
    fn projector_paths_select_only_safe_literal_references() {
        let text = b"
            # tensor_path: \"ignored.tsv\"
            tensor_name: 'image_path: \"ignored.png\"'
            other_tensor_path: \"ignored.tsv\"
            image_path: \"/absolute.png\"
            image_path: \"step/../other.png\"
            image_path: \"step/esc\\aped.png\"
            image_path: \"step/nul\0.png\"
            image_path: \"\"
            tensor_path: \"./00001/a%2fb/tensors.tsv\"
            metadata_path : \"00001/a%2fb/metadata.tsv\"
            sprite { image_path: \"00001/a%2fb/sprite.png\" }
            bookmarks_path: \"unfinished";
        assert_eq!(
            named_paths(text).collect::<Vec<_>>(),
            [
                PathBuf::from("./00001/a%2fb/tensors.tsv"),
                PathBuf::from("00001/a%2fb/metadata.tsv"),
                PathBuf::from("00001/a%2fb/sprite.png"),
            ]
        );
    }
}
