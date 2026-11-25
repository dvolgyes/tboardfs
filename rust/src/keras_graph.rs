use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;

const MAX_INPUT: usize = 16 * 1024 * 1024;
const MAX_OUTPUT: usize = 64 * 1024 * 1024;
const MAX_NODES: usize = 100_000;
const MAX_DEPTH: usize = 64;

pub(crate) fn conceptual(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() > MAX_INPUT {
        return None;
    }
    let model: Value = serde_json::from_slice(data).ok()?;
    let mut state = Links {
        remaining: MAX_OUTPUT,
        ..Links::default()
    };
    let mut nodes = Vec::new();
    walk(&model, "", 0, &mut state, &mut nodes)?;
    let mut graph = Vec::new();
    for node in nodes {
        let mut body = Vec::new();
        text_field(1, &node.name, &mut body);
        for input in node.inputs {
            text_field(3, &input, &mut body);
        }
        let mut attrs = BTreeMap::new();
        if let Some(class) = node.class {
            attrs.insert("keras_class", Attr::Bytes(class));
        }
        if let Some(dtype) = node.dtype {
            attrs.insert("dtype", Attr::Type(dtype));
        }
        for (key, attr) in attrs {
            let mut entry = Vec::new();
            text_field(1, key, &mut entry);
            let mut value = Vec::new();
            match attr {
                Attr::Bytes(bytes) => bytes_field(2, &bytes, &mut value),
                Attr::Type(dtype) => varint_field(6, dtype, &mut value),
            }
            bytes_field(2, &value, &mut entry);
            bytes_field(5, &entry, &mut body);
        }
        bytes_field(1, &body, &mut graph);
        if graph.len() > MAX_OUTPUT {
            return None;
        }
    }
    Some(graph)
}

#[derive(Default)]
struct Links {
    input_to_layer: BTreeMap<String, String>,
    model_outputs: BTreeMap<String, Vec<String>>,
    remaining: usize,
    previous: Option<String>,
}

struct Node {
    name: String,
    inputs: Vec<String>,
    class: Option<Vec<u8>>,
    dtype: Option<u64>,
}

enum Attr {
    Bytes(Vec<u8>),
    Type(u64),
}

fn walk(
    layer: &Value,
    scope: &str,
    depth: usize,
    state: &mut Links,
    nodes: &mut Vec<Node>,
) -> Option<()> {
    if depth > MAX_DEPTH || nodes.len() > MAX_NODES {
        return None;
    }
    let layer = layer.as_object()?;
    let config = layer.get("config")?.as_object()?;
    let layers = config.get("layers");
    if layers.is_some_and(|value| !value.is_null()) {
        add_model(scope, layer, config, state)?;
    } else {
        if nodes.len() == MAX_NODES {
            return None;
        }
        let name = scoped_label(scope, config.get("name").unwrap_or(&Value::Null))?;
        let mut inputs = Vec::new();
        let inbound = layer.get("inbound_nodes");
        if inbound.is_some_and(|value| !value.is_null()) {
            for (source, index) in inbound_names(inbound?)? {
                let source = scoped(scope, &source)?;
                let outputs = state.model_outputs.get(&source);
                let outputs = outputs
                    .map(Vec::as_slice)
                    .unwrap_or(std::slice::from_ref(&source));
                let selected = if index >= outputs.len() as f64 {
                    outputs.last()?
                } else {
                    if index.fract() != 0.0 {
                        return None;
                    }
                    let index = if index < 0.0 {
                        let offset = outputs.len() as f64 + index;
                        if offset < 0.0 {
                            return None;
                        }
                        offset as usize
                    } else {
                        index as usize
                    };
                    outputs.get(index)?
                };
                state.remaining = state.remaining.checked_sub(selected.len())?;
                inputs.push(selected.clone());
            }
        } else if let Some(previous) = &state.previous {
            state.remaining = state.remaining.checked_sub(previous.len())?;
            inputs.push(previous.clone());
        }
        if let Some(mapped) = state.input_to_layer.get(&name) {
            state.remaining = state.remaining.checked_sub(mapped.len())?;
            inputs.push(mapped.clone());
        }
        let class = match layer.get("class_name") {
            None | Some(Value::Null) => None,
            Some(Value::String(class)) => Some(class.as_bytes().to_vec()),
            Some(_) => return None,
        };
        if class.as_ref().is_some_and(|value| !value.is_ascii()) {
            return None;
        }
        state.charge(name.len() + class.as_ref().map_or(0, Vec::len))?;
        nodes.push(Node {
            name: name.clone(),
            inputs,
            class,
            dtype: config.get("dtype").and_then(dtype_enum),
        });
        state.previous = Some(name);
    }
    if let Some(layers) = layers.filter(|value| !value.is_null() && truthy(value)) {
        let child = scoped_label(scope, config.get("name").unwrap_or(&Value::Null))?;
        for sublayer in iter_items(layers)? {
            walk(&sublayer, &child, depth + 1, state, nodes)?;
        }
    }
    Some(())
}
fn add_model(
    scope: &str,
    layer: &serde_json::Map<String, Value>,
    config: &serde_json::Map<String, Value>,
    state: &mut Links,
) -> Option<()> {
    let layers = config.get("layers")?;
    if !truthy(layers) {
        return None;
    }
    let name = scoped_label(scope, config.get("name").unwrap_or(&Value::Null))?;
    let inputs = config.get("input_layers");
    let outputs = config.get("output_layers");
    let inbound = inbound_names(layer.get("inbound_nodes").unwrap_or(&Value::Null))?;
    let functional = inputs.is_some_and(truthy) && outputs.is_some_and(truthy);
    if !inbound.is_empty() && functional {
        for (input, (source, _)) in iter_items(inputs?)?.zip(inbound.iter()) {
            let key = scoped_label(&name, &input)?;
            let source = scoped(scope, source)?;
            state.charge(key.len() + source.len())?;
            state.input_to_layer.insert(key, source);
        }
    } else if let Some((source, _)) = inbound.first() {
        state.previous = Some(scoped(scope, source)?);
    } else if state.previous.is_some() && functional {
        let input = inputs?;
        if history_size(input)? != 1 && !is_history(input) {
            return None;
        }
        let first = input.get(0)?;
        let key = scoped_label(&name, first)?;
        let previous = state.previous.as_ref()?;
        state.remaining = state.remaining.checked_sub(key.len() + previous.len())?;
        state.input_to_layer.insert(key, previous.clone());
    }
    if functional {
        let mut items = iter_items(outputs?)?;
        let first = items.next()?;
        let mut result = Vec::new();
        if first.is_array() {
            for output in std::iter::once(first).chain(items) {
                result.push(scoped_label(&name, output.get(0)?)?);
                state.charge(result.last()?.len())?;
            }
        } else {
            result.push(scoped_label(&name, &first)?);
            state.charge(result.last()?.len())?;
        }
        state.charge(name.len())?;
        state.model_outputs.insert(name, result);
    } else {
        let last = layers.as_array()?.last()?.get("config")?.as_object()?;
        let output = scoped(&name, last.get("name")?.as_str()?)?;
        state.charge(name.len() + output.len())?;
        state.model_outputs.insert(name, vec![output]);
    }
    Some(())
}

fn inbound_names(value: &Value) -> Option<Vec<(String, f64)>> {
    if value.is_null() {
        return Some(Vec::new());
    }
    let mut result = Vec::new();
    if matches!(value, Value::Object(_) | Value::String(_)) {
        return Some(Vec::new());
    }
    for node in iter_items(value)? {
        let Some(node) = node.as_object() else {
            continue;
        };
        let Some(args) = node.get("args") else {
            continue;
        };
        for arg in iter_items(args)? {
            let args = arg
                .as_array()
                .map_or_else(|| std::slice::from_ref(arg.as_ref()), Vec::as_slice);
            for arg in args {
                let config = arg.get("config").and_then(Value::as_object);
                let Some(history) = config.and_then(|c| c.get("keras_history")) else {
                    continue;
                };
                if history_size(history)? < 3 {
                    continue;
                }
                if !history.is_array() && !history.is_string() {
                    return None;
                }
                let source = history.get(0)?;
                let index = history.get(2)?.as_f64()?;
                result.push((value_text(source)?.to_owned(), index));
                if result.len() > MAX_NODES {
                    return None;
                }
            }
        }
    }
    Some(result)
}

fn history_size(value: &Value) -> Option<usize> {
    match value {
        Value::Array(v) => Some(v.len()),
        Value::Object(v) => Some(v.len()),
        Value::String(v) => Some(v.chars().count()),
        _ => None,
    }
}

fn is_history(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|v| v.len() == 3 && v.first().is_some_and(Value::is_string))
}

fn iter_items(value: &Value) -> Option<impl Iterator<Item = Cow<'_, Value>>> {
    if !matches!(value, Value::Array(_) | Value::Object(_) | Value::String(_)) {
        return None;
    }
    Some(
        value
            .as_array()
            .into_iter()
            .flatten()
            .map(Cow::Borrowed)
            .chain(
                value
                    .as_str()
                    .into_iter()
                    .flat_map(str::chars)
                    .map(|c| Cow::Owned(Value::String(c.to_string()))),
            )
            .chain(
                value
                    .as_object()
                    .into_iter()
                    .flat_map(|map| map.keys())
                    .map(|s| Cow::Owned(Value::String(s.clone()))),
            ),
    )
}

fn value_text(value: &Value) -> Option<&str> {
    value.as_str()
}

fn scoped(scope: &str, name: &str) -> Option<String> {
    let len = scope.len() + name.len() + usize::from(!scope.is_empty());
    if len > MAX_INPUT {
        return None;
    }
    Some(if scope.is_empty() {
        name.to_owned()
    } else {
        format!("{scope}/{name}")
    })
}

impl Links {
    fn charge(&mut self, bytes: usize) -> Option<()> {
        self.remaining = self.remaining.checked_sub(bytes)?;
        Some(())
    }
}

fn scoped_label(scope: &str, name: &Value) -> Option<String> {
    if let Some(name) = name.as_str() {
        return scoped(scope, name);
    }
    if scope.is_empty() {
        return None;
    }
    let mut full = format!("{scope}/");
    repr(name, &mut full)?;
    Some(full)
}

fn repr(value: &Value, out: &mut String) -> Option<()> {
    match value {
        Value::Null => out.push_str("None"),
        Value::Bool(value) => out.push_str(if *value { "True" } else { "False" }),
        Value::Number(value) => {
            use std::fmt::Write;
            write!(out, "{value}").ok()?;
        }
        Value::String(value) => {
            let quote = if value.contains('\'') && !value.contains('"') {
                '"'
            } else {
                '\''
            };
            out.push(quote);
            for c in value.chars() {
                match c {
                    '\\' | '\t' | '\r' | '\n' => out.extend(c.escape_default()),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
        }
        Value::Array(values) => {
            out.push('[');
            for (i, value) in values.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                repr(value, out)?;
            }
            out.push(']');
        }
        Value::Object(_) => return None,
    }
    (out.len() <= MAX_INPUT).then_some(())
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|n| n != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn dtype_enum(value: &Value) -> Option<u64> {
    let value = value
        .as_object()
        .and_then(|policy| {
            policy
                .get("config")
                .and_then(Value::as_object)
                .and_then(|config| config.get("name"))
        })
        .unwrap_or(value);
    if value.as_bool() == Some(true) {
        return Some(1);
    }
    if let Some(number) = value.as_u64() {
        if valid_dtype(number) {
            return Some(number);
        }
    }
    if let Some(number) = value.as_f64() {
        if number.fract() == 0.0 && number >= 0.0 && valid_dtype(number as u64) {
            return Some(number as u64);
        }
    }
    let name = value.as_str()?;
    let (base, is_ref) = name
        .strip_suffix("_ref")
        .map_or((name, false), |base| (base, true));
    let dtype = match base {
        "float32" | "float" => 1,
        "float64" | "double" => 2,
        "int32" => 3,
        "uint8" => 4,
        "int16" => 5,
        "int8" => 6,
        "string" => 7,
        "complex64" => 8,
        "int64" => 9,
        "bool" => 10,
        "qint8" => 11,
        "quint8" => 12,
        "qint32" => 13,
        "bfloat16" => 14,
        "qint16" => 15,
        "quint16" => 16,
        "uint16" => 17,
        "complex128" => 18,
        "float16" | "half" => 19,
        "resource" => 20,
        "variant" => 21,
        "uint32" => 22,
        "uint64" => 23,
        _ => return None,
    };
    Some(dtype + if is_ref { 100 } else { 0 })
}

fn valid_dtype(value: u64) -> bool {
    matches!(value, 1..=23 | 101..=123)
}

fn varint_field(number: u64, value: u64, out: &mut Vec<u8>) {
    put_varint(number << 3, out);
    put_varint(value, out);
}

fn text_field(number: u64, value: &str, out: &mut Vec<u8>) {
    bytes_field(number, value.as_bytes(), out);
}

fn bytes_field(number: u64, value: &[u8], out: &mut Vec<u8>) {
    put_varint((number << 3) | 2, out);
    put_varint(value.len() as u64, out);
    out.extend_from_slice(value);
}

fn put_varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}
