//! Bounded TF2 RunMetadata graph and profile rendering.

use prost_reflect::prost::Message as ProstMessage;
use prost_reflect::{DescriptorPool, DynamicMessage, MapKey, ReflectMessage, Value};

use crate::graph_proto::{self, MAX_BYTES};
use crate::profile_text;

const MAX_VALUES: usize = 1_000_000;
pub(crate) struct Renderer(DescriptorPool);

impl Renderer {
    pub(crate) fn new() -> Self {
        let pool = DescriptorPool::decode(include_bytes!("run_metadata_descriptor.bin").as_slice())
            .expect("valid bundled RunMetadata descriptors");
        Self(pool)
    }

    pub(crate) fn render(
        &self,
        data: &[u8],
        graph: bool,
        profile: bool,
    ) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
        if data.len() > MAX_BYTES || (!graph && !profile) {
            return (None, None);
        }
        let descriptor = self
            .0
            .get_message_by_name("tboardfs.vendored.tensorboard.RunMetadata")
            .expect("bundled RunMetadata descriptor");
        let Ok(message) = DynamicMessage::decode(descriptor, data) else {
            return (None, None);
        };
        let text = if profile {
            profile_text::render(&message, MAX_BYTES)
        } else {
            None
        };
        let graph_bytes = if graph {
            graph_projection(message)
        } else {
            None
        };
        (graph_bytes, text)
    }
}

fn graph_projection(mut message: DynamicMessage) -> Option<Vec<u8>> {
    let functions = take_list(&mut message, "function_graphs")?;
    if functions.len() > MAX_VALUES {
        return None;
    }
    let mut graphs = Vec::with_capacity(functions.len());
    for function in functions {
        let Value::Message(mut function) = function else {
            return None;
        };
        graphs.push(take_message(&mut function, "pre_optimization_graph")?);
    }
    match graphs.len() {
        0 => Some(Vec::new()),
        1 => graph_proto::normalize_graph(&graphs.pop()?.encode_to_vec()),
        _ => merge_graphs(graphs),
    }
}

fn merge_graphs(mut graphs: Vec<DynamicMessage>) -> Option<Vec<u8>> {
    let expected_producer = producer(&graphs[0])?;
    if graphs
        .iter()
        .any(|g| producer(g) != Some(expected_producer))
    {
        return None;
    }
    let mut merged = DynamicMessage::new(graphs[0].descriptor());
    if expected_producer != 0 {
        let versions = take_message(&mut graphs[0], "versions")?;
        merged.set_field_by_name("versions", Value::Message(versions));
    }
    for (index, mut graph) in graphs.into_iter().enumerate() {
        let prefix = format!("graph_{}/", index + 1);
        let functions_prefix = format!("graph_{}_", index + 1);
        let mut nodes = take_list(&mut graph, "node")?;
        for node in &mut nodes {
            let Value::Message(node) = node else {
                return None;
            };
            prefix_string(node, "name", &prefix)?;
            prefix_strings(node, "input", &prefix)?;
            if matches!(node.get_field_by_name("op").as_deref(), Some(Value::String(op)) if op == "PartitionedCall")
            {
                prefix_function_attr(node, &functions_prefix)?;
            }
        }
        append_list(&mut merged, "node", nodes)?;
        let mut library = take_message(&mut graph, "library")?;
        let mut functions = take_list(&mut library, "function")?;
        for function in &mut functions {
            let Value::Message(function) = function else {
                return None;
            };
            let signature = field_message_mut(function, "signature")?;
            prefix_string(signature, "name", &functions_prefix)?;
        }
        let mut gradients = take_list(&mut library, "gradient")?;
        for gradient in &mut gradients {
            let Value::Message(gradient) = gradient else {
                return None;
            };
            prefix_string(gradient, "function_name", &functions_prefix)?;
            prefix_string(gradient, "gradient_func", &functions_prefix)?;
        }
        if !functions.is_empty() || !gradients.is_empty() {
            let target = field_message_mut(&mut merged, "library")?;
            append_list(target, "function", functions)?;
            append_list(target, "gradient", gradients)?;
        }
    }
    if merged.encoded_len() > MAX_BYTES {
        return None;
    }
    graph_proto::normalize_graph(&merged.encode_to_vec())
}

fn producer(graph: &DynamicMessage) -> Option<i32> {
    let versions = field_message(graph, "versions")?;
    integer_field(&versions, "producer")
}

fn take_list(message: &mut DynamicMessage, name: &str) -> Option<Vec<Value>> {
    match message.get_field_by_name_mut(name)? {
        Value::List(values) => Some(std::mem::take(values)),
        _ => None,
    }
}

fn append_list(message: &mut DynamicMessage, name: &str, mut values: Vec<Value>) -> Option<()> {
    match message.get_field_by_name_mut(name)? {
        Value::List(target) => {
            target.append(&mut values);
            Some(())
        }
        _ => None,
    }
}

fn field_message(message: &DynamicMessage, name: &str) -> Option<DynamicMessage> {
    match message.get_field_by_name(name)?.into_owned() {
        Value::Message(value) => Some(value),
        _ => None,
    }
}

fn field_message_mut<'a>(
    message: &'a mut DynamicMessage,
    name: &str,
) -> Option<&'a mut DynamicMessage> {
    match message.get_field_by_name_mut(name)? {
        Value::Message(value) => Some(value),
        _ => None,
    }
}

fn take_message(message: &mut DynamicMessage, name: &str) -> Option<DynamicMessage> {
    let field = message.descriptor().get_field_by_name(name)?;
    match message
        .take_field(&field)
        .unwrap_or_else(|| field.default_value())
    {
        Value::Message(value) => Some(value),
        _ => None,
    }
}

fn prefix_string(message: &mut DynamicMessage, field: &str, prefix: &str) -> Option<()> {
    match message.get_field_by_name_mut(field)? {
        Value::String(value) => {
            value.insert_str(0, prefix);
            Some(())
        }
        _ => None,
    }
}

fn prefix_strings(message: &mut DynamicMessage, field: &str, prefix: &str) -> Option<()> {
    match message.get_field_by_name_mut(field)? {
        Value::List(values) => {
            for value in values {
                match value {
                    Value::String(value) => value.insert_str(0, prefix),
                    _ => return None,
                }
            }
            Some(())
        }
        _ => None,
    }
}

fn integer_field(message: &DynamicMessage, field: &str) -> Option<i32> {
    match message.get_field_by_name(field)?.into_owned() {
        Value::I32(value) => Some(value),
        _ => None,
    }
}

fn prefix_function_attr(node: &mut DynamicMessage, prefix: &str) -> Option<()> {
    let attr_type = node
        .descriptor()
        .parent_pool()
        .get_message_by_name("tboardfs.vendored.tensorboard.AttrValue")?;
    let Value::Map(attrs) = node.get_field_by_name_mut("attr")? else {
        return None;
    };
    let Value::Message(attr) = attrs
        .entry(MapKey::String("f".into()))
        .or_insert_with(|| Value::Message(DynamicMessage::new(attr_type)))
    else {
        return None;
    };
    let function = field_message_mut(attr, "func")?;
    prefix_string(function, "name", prefix)
}
