use serde_json::{Map, Value, json};
use std::sync::Arc;

use crate::event::{Number, Wire};

type Object = Map<std::string::String, Value>;
type Session<'a> = (Option<&'a Value>, Option<&'a Value>);

#[derive(Clone)]
struct Record {
    step: i64,
    time: f64,
    cost: usize,
    value: Option<(u32, Arc<Value>)>,
}

#[derive(Clone, Default)]
pub(crate) struct Hparams {
    cost: usize,
    records: Vec<Record>,
}

impl Hparams {
    pub(crate) fn add(&mut self, step: i64, time: f64, content: &[u8]) {
        let size = content.len().saturating_add(64);
        let Some(cost) = self
            .cost
            .checked_add(size)
            .filter(|&cost| cost <= 16 * 1024 * 1024)
        else {
            return;
        };
        let Some(record) = Self::parse(content) else {
            return;
        };
        self.records.push(Record {
            step,
            time,
            cost: size,
            value: record.map(|(tag, value)| (tag, Arc::new(value))),
        });
        self.cost = cost;
    }

    pub(crate) fn modified_time(&self) -> f64 {
        self.records
            .iter()
            .map(|record| record.time)
            .reduce(|old, time| if time > old { time } else { old })
            .unwrap_or(0.0)
    }

    pub(crate) fn purge(&mut self, step: i64) {
        self.records.retain(|record| {
            if record.step < step {
                true
            } else {
                self.cost -= record.cost;
                false
            }
        });
    }

    fn sessions(&self) -> (Option<&Value>, Vec<Session<'_>>) {
        let mut experiment = None;
        let mut sessions = Vec::new();
        for record in &self.records {
            let Some((tag, value)) = &record.value else {
                continue;
            };
            let value = value.as_ref();
            match tag {
                18 => {
                    experiment.get_or_insert(value);
                }
                26 => sessions.push((Some(value), None)),
                34 => match sessions.last_mut() {
                    Some((_, end @ None)) => *end = Some(value),
                    _ => sessions.push((None, Some(value))),
                },
                _ => {}
            }
        }
        (experiment, sessions)
    }

    fn parse(content: &[u8]) -> Option<Option<(u32, Value)>> {
        let mut wire = Wire::new(content);
        let mut record = None;
        let mut fields = 0;
        while let Some(tag) = next(&mut wire, &mut fields)? {
            let schema = match tag {
                18 => EXPERIMENT,
                26 => START,
                34 => END,
                _ => {
                    wire.skip(tag, 0).ok()?;
                    continue;
                }
            };
            let entry = match record.as_mut() {
                Some((old, value)) if *old == tag => value,
                _ => &mut record.insert((tag, object(schema))).1,
            };
            merge(wire.bytes().ok()?, schema, entry, &mut fields)?;
        }
        Some(record)
    }

    pub(crate) fn render<'a>(
        &self,
        metrics: impl Iterator<Item = (&'a str, Number)>,
    ) -> Option<Vec<u8>> {
        if self.records.is_empty() {
            return None;
        }
        let (experiment, sessions) = self.sessions();
        let metrics: std::collections::BTreeMap<_, _> = metrics.collect();
        let output_metrics: std::collections::BTreeMap<_, _> = if let Some(exp) = experiment {
            exp.get("metric_infos")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|info| {
                    let name = info.get("name");
                    let part = |key| {
                        name.and_then(|value| value.get(key))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                    };
                    part("group").is_empty().then(|| part("tag"))
                })
                .map(|tag| {
                    (
                        tag,
                        metrics.get(tag).copied().map(metric).unwrap_or(Value::Null),
                    )
                })
                .collect()
        } else {
            metrics
                .into_iter()
                .map(|(tag, value)| (tag, metric(value)))
                .collect()
        };
        let empty = Value::Object(Object::new());
        let first_start = sessions.iter().find_map(|&(start, _)| start);
        let first_end = sessions.iter().find_map(|&(_, end)| end);
        let mut output = b"{\"experiment\":".to_vec();
        serde_json::to_writer(&mut output, experiment.unwrap_or(&empty)).ok()?;
        output.extend_from_slice(b",");
        write_session(&mut output, first_start, first_end, &empty)?;
        output.extend_from_slice(b",\"sessions\":[");
        for (index, &(start, end)) in sessions.iter().enumerate() {
            if index != 0 {
                output.push(b',');
            }
            output.push(b'{');
            write_session(&mut output, start, end, &empty)?;
            output.push(b'}');
        }
        output.extend_from_slice(b"],\"metrics\":");
        serde_json::to_writer(&mut output, &output_metrics).ok()?;
        output.extend_from_slice(b"}\n");
        Some(output)
    }
}

fn write_session(
    output: &mut Vec<u8>,
    start: Option<&Value>,
    end: Option<&Value>,
    empty: &Value,
) -> Option<()> {
    output.extend_from_slice(b"\"session_start\":");
    serde_json::to_writer(&mut *output, start.unwrap_or(empty)).ok()?;
    output.extend_from_slice(b",\"session_end\":");
    serde_json::to_writer(output, end.unwrap_or(empty)).ok()
}

fn metric(number: Number) -> Value {
    match number {
        Number::Float(value) => float(value, Value::Null),
        Number::Int(value) => Value::from(value),
        Number::Uint(value) => Value::from(value),
        Number::Bool(value) => Value::from(value),
    }
}

fn float(value: f64, nan: Value) -> Value {
    if value.is_nan() {
        nan
    } else if value.is_infinite() {
        Value::from(if value.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        })
    } else {
        Value::from(value)
    }
}

fn double(wire: &mut Wire<'_>) -> Option<Value> {
    let bits = wire.rest().get(..8)?.try_into().ok()?;
    wire.skip(1, 0).ok()?;
    let value = f64::from_le_bytes(bits);
    Some(if value.is_nan() {
        Value::from("NaN")
    } else {
        float(value, Value::Null)
    })
}

fn next(wire: &mut Wire<'_>, fields: &mut usize) -> Option<Option<u32>> {
    let tag = wire.next().ok()?;
    if tag.is_some() {
        *fields += 1;
        if *fields > 262_144 {
            return None;
        }
    }
    Some(tag)
}

#[derive(Clone, Copy)]
enum Kind {
    String,
    Double,
    Bool,
    Enum(&'static [&'static str]),
    Message(Schema),
    Repeated(Schema),
    Struct,
    List,
    Interval,
    IgnoredString,
}

type Schema = &'static [(u32, &'static str, Kind)];
use Kind::*;

const EXPERIMENT: Schema = &[
    (10, "description", String),
    (18, "user", String),
    (25, "time_created_secs", Double),
    (34, "hparam_infos", Repeated(HPARAM)),
    (42, "metric_infos", Repeated(METRIC)),
    (50, "name", String),
];
const HPARAM: Schema = &[
    (10, "name", String),
    (18, "display_name", String),
    (26, "description", String),
    (
        32,
        "type",
        Enum(&[
            "DATA_TYPE_UNSET",
            "DATA_TYPE_STRING",
            "DATA_TYPE_BOOL",
            "DATA_TYPE_FLOAT64",
        ]),
    ),
    (42, "domain_discrete", List),
    (50, "domain_interval", Interval),
    (56, "differs", Bool),
];
const INTERVAL: Schema = &[(9, "min_value", Double), (17, "max_value", Double)];
const METRIC: Schema = &[
    (
        10,
        "name",
        Message(&[(10, "group", String), (18, "tag", String)]),
    ),
    (26, "display_name", String),
    (34, "description", String),
    (
        40,
        "dataset_type",
        Enum(&["DATASET_UNKNOWN", "DATASET_TRAINING", "DATASET_VALIDATION"]),
    ),
];
const START: Schema = &[
    (10, "hparams", Struct),
    (18, "model_uri", IgnoredString),
    (26, "monitor_url", IgnoredString),
    (34, "group_name", String),
    (41, "start_time_secs", Double),
];
const END: Schema = &[
    (
        8,
        "status",
        Enum(&[
            "STATUS_UNKNOWN",
            "STATUS_SUCCESS",
            "STATUS_FAILURE",
            "STATUS_RUNNING",
        ]),
    ),
    (17, "end_time_secs", Double),
];

fn object(schema: Schema) -> Value {
    Value::Object(
        schema
            .iter()
            .filter_map(|&(_, name, kind)| {
                let value = match kind {
                    String => Value::from(""),
                    Double => Value::from(0.0),
                    Bool => Value::from(false),
                    Enum(names) => Value::from(names[0]),
                    Repeated(_) => Value::Array(Vec::new()),
                    Struct => Value::Object(Object::new()),
                    Message(_) | List | Interval | IgnoredString => return None,
                };
                Some((name.to_owned(), value))
            })
            .collect(),
    )
}

fn merge(content: &[u8], schema: Schema, target: &mut Value, fields: &mut usize) -> Option<()> {
    let mut wire = Wire::new(content);
    let target = target.as_object_mut()?;
    while let Some(tag) = next(&mut wire, fields)? {
        let Some(&(_, name, kind)) = schema.iter().find(|field| field.0 == tag) else {
            wire.skip(tag, 0).ok()?;
            continue;
        };
        let wire_type = match kind {
            String | IgnoredString | Message(_) | Repeated(_) | Struct | List | Interval => 2,
            Double => 1,
            Bool | Enum(_) => 0,
        };
        if tag & 7 != wire_type {
            return None;
        }
        let value = match kind {
            String => Value::from(wire.string().ok()?),
            Double => double(&mut wire)?,
            Bool => Value::from(wire.varint().ok()? != 0),
            Enum(names) => {
                let number = wire.varint().ok()? as i32;
                names
                    .get(number as usize)
                    .map_or_else(|| Value::from(number), |&name| Value::from(name))
            }
            Repeated(nested) => {
                let mut value = object(nested);
                merge(wire.bytes().ok()?, nested, &mut value, fields)?;
                target.get_mut(name)?.as_array_mut()?.push(value);
                continue;
            }
            Struct => {
                map_entry(
                    wire.bytes().ok()?,
                    target.get_mut(name)?.as_object_mut()?,
                    fields,
                    0,
                )?;
                continue;
            }
            Message(nested) => {
                let value = target.entry(name).or_insert_with(|| object(nested));
                merge(wire.bytes().ok()?, nested, value, fields)?;
                continue;
            }
            Interval => {
                target.remove("domain_discrete");
                let value = target.entry(name).or_insert_with(|| object(INTERVAL));
                merge(wire.bytes().ok()?, INTERVAL, value, fields)?;
                continue;
            }
            List => {
                target.remove("domain_interval");
                let value = target
                    .entry(name)
                    .or_insert_with(|| Value::Array(Vec::new()));
                list(wire.bytes().ok()?, value.as_array_mut()?, fields, 0)?;
                continue;
            }
            IgnoredString => {
                wire.string().ok()?;
                continue;
            }
        };
        *target.get_mut(name)? = value;
    }
    Some(())
}

fn map_entry(content: &[u8], target: &mut Object, fields: &mut usize, depth: u8) -> Option<()> {
    let mut wire = Wire::new(content);
    let mut key = "";
    let mut value = Value::Null;
    while let Some(tag) = next(&mut wire, fields)? {
        match tag {
            10 => key = wire.string().ok()?,
            18 => merge_value(wire.bytes().ok()?, &mut value, fields, depth)?,
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    target.insert(key.to_owned(), value);
    Some(())
}

fn list(content: &[u8], target: &mut Vec<Value>, fields: &mut usize, depth: u8) -> Option<()> {
    let mut wire = Wire::new(content);
    while let Some(tag) = next(&mut wire, fields)? {
        if tag == 10 {
            let mut value = Value::Null;
            merge_value(wire.bytes().ok()?, &mut value, fields, depth)?;
            target.push(value);
        } else {
            wire.skip(tag, 0).ok()?;
        }
    }
    Some(())
}

fn merge_value(content: &[u8], target: &mut Value, fields: &mut usize, depth: u8) -> Option<()> {
    if depth >= 32 {
        return None;
    }
    let mut wire = Wire::new(content);
    while let Some(tag) = next(&mut wire, fields)? {
        match tag {
            8 => {
                wire.varint().ok()?;
                *target = Value::Null;
            }
            17 => *target = double(&mut wire)?,
            26 => *target = Value::from(wire.string().ok()?),
            32 => *target = Value::from(wire.varint().ok()? != 0),
            42 => {
                if !target.is_object() {
                    *target = Value::Object(Object::new());
                }
                let target = target.as_object_mut()?;
                let mut structure = Wire::new(wire.bytes().ok()?);
                while let Some(tag) = next(&mut structure, fields)? {
                    if tag == 10 {
                        map_entry(structure.bytes().ok()?, target, fields, depth + 1)?;
                    } else {
                        structure.skip(tag, 0).ok()?;
                    }
                }
            }
            50 => {
                if !target.is_array() {
                    *target = json!([]);
                }
                list(
                    wire.bytes().ok()?,
                    target.as_array_mut()?,
                    fields,
                    depth + 1,
                )?;
            }
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    Some(())
}
