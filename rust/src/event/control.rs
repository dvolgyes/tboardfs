use quick_protobuf::Result;

use super::Wire;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Control {
    Version(f64),
    Start,
}

pub(super) fn version(text: &str) -> f64 {
    text.rsplit_once("brain.Event:")
        .map_or(text, |(_, suffix)| suffix)
        .trim()
        .parse()
        .unwrap_or(-1.0)
}

pub(super) fn validate_message(data: &[u8]) -> Result<()> {
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next()? {
        wire.skip(tag, 0)?;
    }
    Ok(())
}

pub(super) fn session_status(data: &[u8], mut status: i32) -> Result<i32> {
    let mut wire = Wire::new(data);
    while let Some(tag) = wire.next()? {
        if tag == 8 {
            let value = wire.varint()? as i32;
            if (0..=3).contains(&value) {
                status = value;
            }
        } else {
            wire.skip(tag, 0)?;
        }
    }
    Ok(status)
}
