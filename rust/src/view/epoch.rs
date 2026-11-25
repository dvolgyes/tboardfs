use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use super::{Content, Dir, Entry, Leaf, Markers, epochs};
use crate::scalar::Row;

#[derive(Clone, Default)]
pub(super) enum Projection {
    #[default]
    None,
    Whole(i64),
    Step(i64),
    Slices(Box<[(i64, Vec<u8>)]>),
}

pub(super) fn ranges(
    rows: &[Row],
    epoch: &impl Fn(i64) -> Option<i64>,
) -> BTreeMap<i64, Vec<Range<usize>>> {
    let mut ranges: BTreeMap<i64, Vec<_>> = BTreeMap::new();
    let mut start = 0;
    let mut previous = None;
    for (i, row) in rows.iter().enumerate() {
        let id = epoch(row.step);
        if id != previous {
            if let Some(id) = previous {
                ranges.entry(id).or_default().push(start..i);
            }
            previous = id;
            start = i;
        }
    }
    if let Some(id) = previous {
        ranges.entry(id).or_default().push(start..rows.len());
    }
    ranges
}

pub(super) fn add(dir: &mut Dir, markers: &Markers) {
    let mut groups = BTreeMap::new();
    visit(dir, markers, &mut Vec::new(), &mut groups);
    if !groups.is_empty() {
        let breakdown = dir.dir("epoch-breakdown".into());
        for (epoch, group) in groups {
            breakdown
                .0
                .insert(format!("epoch-{epoch}"), Entry::Dir(group));
        }
    }
}

fn visit<'a>(
    dir: &'a mut Dir,
    markers: &Markers,
    path: &mut Vec<&'a str>,
    groups: &mut BTreeMap<i64, Dir>,
) {
    let epoch = dir.1.as_deref().map(|tag| epochs(markers, tag));
    for (name, entry) in &mut dir.0 {
        match entry {
            Entry::Dir(child) => {
                if path.is_empty() && matches!(name.as_str(), "raw" | "hparams" | "custom_scalars")
                {
                    continue;
                }
                path.push(name);
                visit(child, markers, path, groups);
                path.pop();
            }
            Entry::File(file) => match std::mem::take(&mut file.projection) {
                Projection::None => {}
                Projection::Whole(id) => insert(
                    groups,
                    id,
                    path,
                    name,
                    share(&mut file.content),
                    file.modified_ns,
                ),
                Projection::Step(step) => {
                    if let Some(id) = epoch.as_ref().and_then(|epoch| epoch(step)) {
                        insert(
                            groups,
                            id,
                            path,
                            name,
                            share(&mut file.content),
                            file.modified_ns,
                        );
                    }
                }
                Projection::Slices(slices) => {
                    for (id, bytes) in slices.into_vec() {
                        insert(
                            groups,
                            id,
                            path,
                            name,
                            Content::Bytes(Arc::new(bytes)),
                            file.modified_ns,
                        );
                    }
                }
            },
        }
    }
}

fn insert(
    groups: &mut BTreeMap<i64, Dir>,
    id: i64,
    path: &[&str],
    name: &str,
    content: Content,
    modified_ns: u64,
) {
    insert_file(
        groups.entry(id).or_default(),
        path,
        name,
        content,
        modified_ns,
    );
}

fn insert_file(dir: &mut Dir, path: &[&str], name: &str, content: Content, modified_ns: u64) {
    let Some((part, rest)) = path.split_first() else {
        dir.0.insert(
            name.into(),
            Entry::File(Leaf {
                content,
                modified_ns,
                projection: Projection::None,
                scalar_tag: None,
            }),
        );
        return;
    };
    let child = match dir.0.get_mut(*part) {
        Some(Entry::Dir(child)) => child,
        Some(Entry::File(_)) => unreachable!("canonical directory in epoch projection"),
        None => dir.dir((*part).into()),
    };
    insert_file(child, rest, name, content, modified_ns);
}

fn share(content: &mut Content) -> Content {
    match content {
        Content::Npy(_) => {
            let data = Arc::new(std::mem::replace(content, Content::Static(&[])));
            *content = Content::Shared(data.clone());
            Content::Shared(data)
        }
        _ => content.clone(),
    }
}
