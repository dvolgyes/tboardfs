//! Shortest decimals of floats, with no more digits than their own type holds.

const HALF_DIGITS: usize = 5;
const BRAIN_DIGITS: usize = 4;

/// The binary format that a float value comes from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Precision {
    Half,
    Brain,
    Single,
    Double,
}

/// Return the f64 nearest to the shortest decimal that reads back as `value`
/// in its own format, so that the f64 text of the result is that decimal.
///
/// `value` must be exact in `precision`. Of several shortest decimals, the
/// one nearest to `value` wins. A bfloat16 decimal reads back through f32,
/// as bfloat16 readers do.
pub(crate) fn shortest(value: f64, precision: Precision) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    match precision {
        Precision::Double => value,
        Precision::Single => ryu::Buffer::new()
            .format_finite(value as f32)
            .parse()
            .expect("ryu writes a valid float"),
        Precision::Half => nearest(value, HALF_DIGITS, |candidate| {
            half_bits(candidate) == half_bits(value)
        }),
        Precision::Brain => nearest(value, BRAIN_DIGITS, |candidate| {
            brain_bits(candidate) == brain_bits(value)
        }),
    }
}

fn nearest(value: f64, most: usize, same: impl Fn(f64) -> bool) -> f64 {
    for precision in 0..most {
        let text = format!("{value:.precision$e}");
        let (mantissa, exponent) = text.split_once('e').expect("scientific float");
        let whole: i64 = mantissa.replace('.', "").parse().expect("valid mantissa");
        let scale = exponent.parse::<i32>().expect("valid exponent") - precision as i32;
        let mut best: Option<f64> = None;
        for step in [0, -1, 1] {
            let candidate: f64 = format!("{}e{scale}", whole + step)
                .parse()
                .expect("valid float");
            if same(candidate)
                && best.is_none_or(|best| (candidate - value).abs() < (best - value).abs())
            {
                best = Some(candidate);
            }
        }
        if let Some(best) = best {
            return best;
        }
    }
    unreachable!("{most} significant digits identify every value of the format")
}

fn brain_bits(value: f64) -> u16 {
    let single = u64::from((value as f32).to_bits());
    ((single + 0x7fff + ((single >> 16) & 1)) >> 16) as u16
}

/// Write a finite f64 as orjson does: ryu's shortest text, with a sign on
/// a positive exponent.
pub(crate) fn write_json(output: &mut Vec<u8>, value: f64) {
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format_finite(value);
    match text.split_once('e') {
        Some((mantissa, exponent)) if !exponent.starts_with('-') => {
            output.extend_from_slice(mantissa.as_bytes());
            output.extend_from_slice(b"e+");
            output.extend_from_slice(exponent.as_bytes());
        }
        _ => output.extend_from_slice(text.as_bytes()),
    }
}

pub(crate) fn half_bits(value: f64) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 48) as u16) & 0x8000;
    let exponent_bits = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    if exponent_bits == 0x7ff {
        return sign | if fraction == 0 { 0x7c00 } else { 0x7e00 };
    }
    let exponent = exponent_bits - 1023;
    if exponent > 15 {
        return sign | 0x7c00;
    }
    if exponent < -25 {
        return sign;
    }
    let significand = (1 << 52) | fraction;
    if exponent < -14 {
        let shift = (28 - exponent) as u32;
        let truncated = significand >> shift;
        let remainder = significand & ((1 << shift) - 1);
        let midpoint = 1 << (shift - 1);
        let round = remainder > midpoint || (remainder == midpoint && truncated & 1 != 0);
        let mantissa = truncated + u64::from(round);
        return sign | mantissa as u16;
    }
    let truncated = significand >> 42;
    let remainder = significand & ((1 << 42) - 1);
    let midpoint = 1 << 41;
    let round = remainder > midpoint || (remainder == midpoint && truncated & 1 != 0);
    let rounded = truncated + u64::from(round);
    let exponent = exponent + 15 + if rounded == 2048 { 1 } else { 0 };
    if exponent >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exponent as u16) << 10) | (rounded as u16 & 0x03ff)
    }
}
