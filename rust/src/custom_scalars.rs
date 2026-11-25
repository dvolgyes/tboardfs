use crate::event::Wire;
use serde_json::{Map, Value};

const MAX_LAYOUT_BYTES: usize = 1024 * 1024;
const MAX_ITEMS: usize = 16 * 1024;

type Object = Map<String, Value>;

pub(crate) fn parse(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() > MAX_LAYOUT_BYTES {
        return None;
    }
    let mut budget = MAX_ITEMS;
    let mut version = 0;
    let mut categories = Vec::new();
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next().ok()? {
        match tag {
            8 => version = wire.varint().ok()? as i32,
            18 => {
                charge(&mut budget)?;
                categories.push(category(wire.bytes().ok()?, &mut budget)?);
            }
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    let mut layout = Object::new();
    if version != 0 {
        layout.insert("version".into(), version.into());
    }
    put_array(&mut layout, "category", categories);
    serde_json::to_vec(&layout).ok()
}

fn charge(budget: &mut usize) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    Some(())
}

fn put_string(object: &mut Object, key: &str, value: &str) {
    if !value.is_empty() {
        object.insert(key.into(), value.into());
    }
}

fn put_array(object: &mut Object, key: &str, values: Vec<Value>) {
    if !values.is_empty() {
        object.insert(key.into(), Value::Array(values));
    }
}

fn category(data: &[u8], budget: &mut usize) -> Option<Value> {
    let mut title = "";
    let mut closed = false;
    let mut charts = Vec::new();
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next().ok()? {
        match tag {
            10 => title = wire.string().ok()?,
            18 => {
                charge(budget)?;
                charts.push(chart(wire.bytes().ok()?, budget)?);
            }
            24 => closed = wire.varint().ok()? != 0,
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    let mut object = Object::new();
    put_string(&mut object, "title", title);
    put_array(&mut object, "chart", charts);
    if closed {
        object.insert("closed".into(), Value::Bool(true));
    }
    Some(Value::Object(object))
}

fn chart(data: &[u8], budget: &mut usize) -> Option<Value> {
    let mut title = "";
    let mut content_tag = 0;
    let mut items = Vec::new();
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next().ok()? {
        match tag {
            10 => title = wire.string().ok()?,
            18 | 26 => {
                if content_tag != tag {
                    items.clear();
                    content_tag = tag;
                }
                let mut content = Wire::new(wire.bytes().ok()?);
                while let Some(field) = content.next().ok()? {
                    if field == 10 {
                        charge(budget)?;
                        let item = if tag == 18 {
                            content.string().ok()?.into()
                        } else {
                            series(content.bytes().ok()?)?
                        };
                        items.push(item);
                    } else {
                        content.skip(field, 0).ok()?;
                    }
                }
            }
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    let mut object = Object::new();
    put_string(&mut object, "title", title);
    if content_tag != 0 {
        let (name, item_name) = if content_tag == 18 {
            ("multiline", "tag")
        } else {
            ("margin", "series")
        };
        let mut content = Object::new();
        put_array(&mut content, item_name, items);
        object.insert(name.into(), Value::Object(content));
    }
    Some(Value::Object(object))
}

fn series(data: &[u8]) -> Option<Value> {
    let mut value = "";
    let mut lower = "";
    let mut upper = "";
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next().ok()? {
        match tag {
            10 => value = wire.string().ok()?,
            18 => lower = wire.string().ok()?,
            26 => upper = wire.string().ok()?,
            _ => wire.skip(tag, 0).ok()?,
        }
    }
    let mut object = Object::new();
    put_string(&mut object, "value", value);
    put_string(&mut object, "lower", lower);
    put_string(&mut object, "upper", upper);
    Some(Value::Object(object))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn field(tag: u8, data: &[u8]) -> Vec<u8> {
        assert!(data.len() < 128);
        let mut field = vec![tag, data.len() as u8];
        field.extend(data);
        field
    }

    #[test]
    fn projects_ordered_layout_with_oneof_merge_and_replacement() {
        let multiline = [
            field(10, b"first"),
            field(18, &field(10, b"a")),
            field(18, &field(10, b"")),
            field(18, &field(10, b"b")),
        ]
        .concat();
        let series = [field(10, b"x"), field(18, b""), field(26, b"hi")].concat();
        let margin = [
            field(18, &field(10, b"discarded")),
            field(26, &field(10, &series)),
        ]
        .concat();
        let category = [
            field(10, b"training"),
            field(18, &multiline),
            field(18, &margin),
            field(18, &field(18, b"")),
            vec![24, 1],
        ]
        .concat();
        let data = [vec![8, 3], field(18, &category), field(18, b"")].concat();
        let projected: Value = serde_json::from_slice(&parse(&data).unwrap()).unwrap();
        assert_eq!(
            projected,
            json!({"version": 3, "category": [{
                "title": "training",
                "closed": true,
                "chart": [
                    {"title": "first", "multiline": {"tag": ["a", "", "b"]}},
                    {"margin": {"series": [{"value": "x", "upper": "hi"}]}},
                    {"multiline": {}},
                ]
            }, {}]})
        );
    }

    #[test]
    fn distinguishes_empty_layout_from_malformed_input() {
        for input in [&b""[..], &[8, 0, 40, 1], &[43, 44]] {
            assert_eq!(parse(input).as_deref(), Some(&b"{}"[..]));
        }
        assert!(parse(&[18, 2, 10]).is_none());
        assert!(parse(&field(18, &field(10, &[0xff]))).is_none());
        assert!(parse(&[43, 52]).is_none());
    }

    #[test]
    fn rejects_layouts_above_size_or_item_limits() {
        assert!(parse(&vec![0; MAX_LAYOUT_BYTES + 1]).is_none());
        assert!(parse(&[18, 0].repeat(MAX_ITEMS)).is_some());
        assert!(parse(&[18, 0].repeat(MAX_ITEMS + 1)).is_none());
    }
}
