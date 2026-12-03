use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};

use serde_json::{Value, json};

use super::{Dir, Entry, Markers, Projection, Scalars, epochs};

pub(super) struct Reports {
    pub catalog: Vec<u8>,
    pub epochs: Option<EpochReports>,
}

pub(super) struct EpochReports {
    pub json: Vec<u8>,
    pub tsv: Vec<u8>,
}

type Groups<'a> = BTreeMap<(&'a str, &'a str, Option<&'a str>), Group<'a>>;
type Coverage<'a> = BTreeMap<(i64, &'a str), CoverageRow>;

#[derive(Default)]
struct Group<'a> {
    file_count: usize,
    formats: BTreeSet<&'a str>,
    paths: BTreeMap<&'a str, String>,
    directories: Vec<String>,
    steps: BTreeSet<i64>,
}

#[derive(Default)]
struct Inventory<'a> {
    groups: Groups<'a>,
    files: Vec<String>,
}

impl<'a> Inventory<'a> {
    fn visit(&mut self, dir: &'a Dir, path: &mut Vec<&'a str>) {
        let mut added_directory = false;
        for (name, entry) in &dir.0 {
            if path.is_empty()
                && matches!(
                    name.as_str(),
                    "raw"
                        | "epoch-breakdown"
                        | "llms.txt"
                        | ".tboardfs-names.json"
                        | "catalog.json"
                        | "epochs.json"
                        | "epochs.tsv"
                )
            {
                continue;
            }
            let Entry::File(leaf) = entry else {
                if let Entry::Dir(child) = entry {
                    path.push(name);
                    self.visit(child, path);
                    path.pop();
                }
                continue;
            };
            let kind = path.first().copied().unwrap_or(name);
            let step = match &leaf.projection {
                Projection::Step(step) => Some(*step),
                _ => None,
            };
            let scalar_tag = leaf.scalar_tag.as_deref();
            let tag = scalar_tag.or_else(|| step.and(dir.1.as_deref()));
            let Some(tag) = tag else {
                self.files.push(file_path(path, name));
                continue;
            };
            let namespace = if kind == "plugins" {
                path.get(1).copied()
            } else {
                None
            };
            let group = self.groups.entry((kind, tag, namespace)).or_default();
            group.file_count += 1;
            if let Some(format) = leaf_format(name) {
                group.formats.insert(format);
                if scalar_tag.is_some() {
                    group.paths.insert(format, file_path(path, name));
                }
            }
            if let Some(step) = step {
                group.steps.insert(step);
                if !added_directory {
                    group.directories.push(path.join("/"));
                    added_directory = true;
                }
            }
        }
    }
}

fn file_path(path: &[&str], name: &str) -> String {
    let mut full =
        String::with_capacity(path.iter().map(|part| part.len() + 1).sum::<usize>() + name.len());
    for part in path {
        full.push_str(part);
        full.push('/');
    }
    full.push_str(name);
    full
}

fn leaf_format(name: &str) -> Option<&str> {
    name.rsplit_once('.').map(|(_, extension)| extension)
}

struct CoverageRow {
    low: i64,
    high: i64,
    metrics: usize,
    steps: BTreeMap<&'static str, BTreeSet<i64>>,
}

impl CoverageRow {
    fn at<'r, 'a>(rows: &'r mut Coverage<'a>, key: (i64, &'a str), step: i64) -> &'r mut Self {
        let row = rows.entry(key).or_insert_with(|| Self {
            low: step,
            high: step,
            metrics: 0,
            steps: BTreeMap::new(),
        });
        row.low = row.low.min(step);
        row.high = row.high.max(step);
        row
    }

    fn count(&self, name: &str) -> usize {
        if name == "metric_rows" {
            self.metrics
        } else {
            self.steps.get(name).map_or(0, BTreeSet::len)
        }
    }
}

#[derive(Default)]
struct EpochRows<'a> {
    real: Coverage<'a>,
    markers: Coverage<'a>,
}

impl<'a> EpochRows<'a> {
    fn insert(&mut self, observation: Observation, epoch: i64, scope: &'a str, step: i64) {
        let key = (epoch, scope);
        match observation {
            Observation::Marker => {
                CoverageRow::at(&mut self.markers, key, step);
            }
            Observation::Metric => {
                CoverageRow::at(&mut self.real, key, step).metrics += 1;
            }
            Observation::Typed(column) => {
                CoverageRow::at(&mut self.real, key, step)
                    .steps
                    .entry(column)
                    .or_default()
                    .insert(step);
            }
        }
    }

    fn render(mut self) -> io::Result<Option<EpochReports>> {
        for (key, row) in self.markers {
            self.real.entry(key).or_insert(row);
        }
        if self.real.is_empty() {
            return Ok(None);
        }
        let mut optional = BTreeSet::new();
        for row in self.real.values() {
            optional.extend(row.steps.keys().copied());
            if row.metrics != 0 {
                optional.insert("metric_rows");
            }
        }
        let mut tsv = b"epoch\tscope\tstep_min\tstep_max\tepoch_dir".to_vec();
        for column in &optional {
            write!(tsv, "\t{column}")?;
        }
        tsv.extend_from_slice(b"\r\n");
        let mut rows = Vec::with_capacity(self.real.len());
        for ((epoch, scope), row) in self.real {
            let dir = format!("epoch-breakdown/epoch-{epoch}/");
            let mut values = json!({
                "epoch": epoch,
                "scope": scope,
                "step_min": row.low,
                "step_max": row.high,
                "epoch_dir": dir,
            });
            write!(tsv, "{epoch}\t")?;
            write_scope(&mut tsv, scope);
            write!(tsv, "\t{}\t{}\t{dir}", row.low, row.high)?;
            for &name in &optional {
                let count = row.count(name);
                values[name] = json!(count);
                write!(tsv, "\t{count}")?;
            }
            tsv.extend_from_slice(b"\r\n");
            rows.push(values);
        }
        Ok(Some(EpochReports {
            json: json_document(&Value::Array(rows))?,
            tsv,
        }))
    }
}

#[derive(Clone, Copy)]
enum Observation {
    Marker,
    Metric,
    Typed(&'static str),
}

fn step_column(kind: &str) -> Option<Observation> {
    Some(Observation::Typed(match kind {
        "audio" => "audio_steps",
        "distributions" => "distribution_steps",
        "graphs" => "graph_steps",
        "histograms" => "histogram_steps",
        "images" => "image_steps",
        "meshes" => "mesh_steps",
        "plugins" => "plugin_steps",
        "pr_curves" => "pr_curve_steps",
        "tensors" => "tensor_steps",
        "text" => "text_steps",
        "videos" => "video_steps",
        _ => return None,
    }))
}

fn write_scope(out: &mut Vec<u8>, scope: &str) {
    if !scope
        .bytes()
        .any(|byte| matches!(byte, b'\t' | b'\r' | b'\n' | b'"'))
    {
        out.extend_from_slice(scope.as_bytes());
        return;
    }
    out.push(b'"');
    for byte in scope.bytes() {
        out.push(byte);
        if byte == b'"' {
            out.push(byte);
        }
    }
    out.push(b'"');
}

#[derive(Default)]
struct Stats {
    first: Option<i64>,
    last: Option<i64>,
    distinct: usize,
    missing: usize,
    ids: BTreeSet<i64>,
}

impl Stats {
    fn add(&mut self, step: i64, epoch: Option<i64>) {
        self.first.get_or_insert(step);
        if self.last != Some(step) {
            self.distinct += 1;
        }
        self.last = Some(step);
        if let Some(id) = epoch {
            self.ids.insert(id);
        } else {
            self.missing += 1;
        }
    }

    fn ranges(self) -> Vec<[i64; 2]> {
        let mut ranges: Vec<[i64; 2]> = Vec::new();
        for id in self.ids {
            match ranges.last_mut() {
                Some([_, high]) if high.checked_add(1) == Some(id) => *high = id,
                _ => ranges.push([id, id]),
            }
        }
        ranges
    }
}

fn tag_entry<'a>(
    kind: &str,
    tag: &'a str,
    mut group: Group<'_>,
    scalars: &Scalars,
    markers: &Markers,
    coverage: Option<&mut EpochRows<'a>>,
) -> Value {
    let mut entry = json!({
        "tag": tag,
        "kind": kind,
        "formats": group.formats,
        "file_count": group.file_count,
    });
    let mut stats = Stats::default();
    let epoch = epochs(markers, tag);
    let (scope, tail) = tag.split_once('/').unwrap_or((tag, ""));
    let (steps, observation): (_, Option<Observation>) =
        if let Some(series) = (kind == "scalars").then(|| scalars.get(tag)).flatten() {
            entry["paths"] = json!(group.paths);
            entry["observations"] = json!(series.rows.len());
            let marker = tag == "epoch" || (tail == "epoch" && tag.matches('/').count() == 1);
            (
                Some(series.rows.iter().map(|row| row.step)),
                Some(if marker {
                    Observation::Marker
                } else {
                    Observation::Metric
                }),
            )
        } else {
            group.directories.sort_unstable();
            group.directories.dedup();
            entry["directories"] = json!(group.directories);
            (None, step_column(kind))
        };
    let mut coverage = coverage.zip(observation);
    let mut add = |step| {
        let id = epoch(step);
        stats.add(step, id);
        if let (Some(id), Some((rows, observation))) = (id, &mut coverage) {
            rows.insert(*observation, id, scope, step);
        }
    };
    if let Some(steps) = steps {
        for step in steps {
            add(step);
        }
    } else {
        for step in group.steps {
            add(step);
        }
    }
    if let (Some(first), Some(last)) = (stats.first, stats.last) {
        entry["step_min"] = json!(first);
        entry["step_max"] = json!(last);
        entry["distinct_steps"] = json!(stats.distinct);
        if kind == "scalars" {
            entry["observations_without_epoch"] = json!(stats.missing);
        }
        entry["known_epoch_ranges"] = json!(stats.ranges());
    }
    entry
}

fn json_document(value: &Value) -> io::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

pub(super) fn collect(
    dir: &Dir,
    scalars: &Scalars,
    markers: &Markers,
    breakdown: bool,
) -> io::Result<Reports> {
    let mut inventory = Inventory::default();
    inventory.visit(dir, &mut Vec::new());
    inventory.files.sort_unstable();
    let mut coverage = breakdown.then(EpochRows::default);
    let tags: Vec<_> = inventory
        .groups
        .into_iter()
        .map(|((kind, tag, _), group)| {
            tag_entry(kind, tag, group, scalars, markers, coverage.as_mut())
        })
        .collect();
    let epochs = match coverage {
        Some(rows) => rows.render()?,
        None => None,
    };
    let reports = if epochs.is_some() {
        json!({"epochs": {"json": "epochs.json", "tsv": "epochs.tsv"}})
    } else {
        json!({})
    };
    let catalog = json_document(
        &json!({"version": 1, "tags": tags, "files": inventory.files, "reports": reports}),
    )?;
    Ok(Reports { catalog, epochs })
}

#[cfg(test)]
mod tests {
    use super::leaf_format;

    #[test]
    fn graph_formats_are_file_extensions() {
        for (name, format) in [
            ("000007.conceptual.pb", "pb"),
            ("000007.json", "json"),
            ("000000.run_metadata.pb", "pb"),
            ("000000.run_metadata.pbtxt", "pbtxt"),
        ] {
            assert_eq!(leaf_format(name), Some(format), "{name}");
        }
    }
}
