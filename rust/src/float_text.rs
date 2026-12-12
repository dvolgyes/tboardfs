//! Shortest decimals of floats, with no more digits than their own type holds.

const HALF_DIGITS: usize = 5;
const BRAIN_DIGITS: usize = 4;
const SINGLE_DIGITS: usize = 9;

/// The binary format that a float value comes from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Precision {
    Half,
    Brain,
    Single,
    Double,
    Mini(Minifloat),
}

impl Precision {
    /// Return the format of a TensorProto dtype id whose values come as f32,
    /// such as bfloat16 or a minifloat.
    pub(crate) fn narrow(dtype: u32) -> Option<Self> {
        match dtype {
            14 => Some(Self::Brain),
            dtype => Minifloat::of(dtype).map(Self::Mini),
        }
    }

    /// Return the format of a TensorProto dtype id whose values a float64
    /// table widens: float32, float16, or a narrow format.
    pub(crate) fn widened(dtype: u32) -> Option<Self> {
        match dtype {
            1 => Some(Self::Single),
            19 => Some(Self::Half),
            dtype => Self::narrow(dtype),
        }
    }
}

/// The values that a minifloat keeps at the top or bottom of its patterns.
///
/// `Ieee` has infinities and NaNs at the largest exponent, `Fn` has one NaN
/// magnitude at the top and no infinity, `Fnuz` has one NaN at the pattern of
/// negative zero, and `Finite` has none.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Specials {
    Ieee,
    Fn,
    Fnuz,
    Finite,
}

/// A float format of at most 8 bits whose values widen exactly to f32.
///
/// A format without mantissa bits has no subnormals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Minifloat {
    pub(crate) name: &'static str,
    exponent: u32,
    mantissa: u32,
    bias: i32,
    specials: Specials,
    signed: bool,
}

impl Minifloat {
    /// Return the format of a TensorProto dtype id, if it is a minifloat.
    pub(crate) fn of(dtype: u32) -> Option<Self> {
        let (name, exponent, mantissa, bias, specials, signed) = match dtype {
            24 => ("float8_e5m2", 5, 2, 15, Specials::Ieee, true),
            25 => ("float8_e4m3fn", 4, 3, 7, Specials::Fn, true),
            26 => ("float8_e4m3fnuz", 4, 3, 8, Specials::Fnuz, true),
            27 => ("float8_e4m3b11fnuz", 4, 3, 11, Specials::Fnuz, true),
            28 => ("float8_e5m2fnuz", 5, 2, 16, Specials::Fnuz, true),
            33 => ("float4_e2m1fn", 2, 1, 1, Specials::Finite, true),
            34 => ("float8_e8m0fnu", 8, 0, 127, Specials::Fn, false),
            _ => return None,
        };
        Some(Self {
            name,
            exponent,
            mantissa,
            bias,
            specials,
            signed,
        })
    }

    fn magnitude_bits(self) -> u32 {
        self.exponent + self.mantissa
    }

    /// Return the value of a pattern; the bits above the format are ignored.
    ///
    /// A NaN keeps the sign bit of its pattern, as IEEE widening does.
    pub(crate) fn value(self, pattern: u8) -> f32 {
        let bits = self.magnitude_bits();
        let pattern = u32::from(pattern) & ((1 << (bits + u32::from(self.signed))) - 1);
        let magnitude = pattern & ((1 << bits) - 1);
        let negative = pattern != magnitude;
        let exponent = magnitude >> self.mantissa;
        let fraction = magnitude & ((1 << self.mantissa) - 1);
        let top = exponent == (1 << self.exponent) - 1;
        let scale = |whole: u32, power: i32| (f64::from(whole) * 2f64.powi(power)) as f32;
        let value = match self.specials {
            Specials::Ieee if top => {
                if fraction == 0 {
                    f32::INFINITY
                } else {
                    f32::NAN
                }
            }
            Specials::Fn if top && fraction == (1 << self.mantissa) - 1 => f32::NAN,
            Specials::Fnuz if negative && magnitude == 0 => f32::NAN,
            _ if exponent == 0 && self.mantissa > 0 => {
                scale(fraction, 1 - self.bias - self.mantissa as i32)
            }
            _ => scale(
                (1 << self.mantissa) | fraction,
                exponent as i32 - self.bias - self.mantissa as i32,
            ),
        };
        if negative { -value } else { value }
    }

    /// Return the shortest decimal that reads back as `value`, as an f64.
    ///
    /// A decimal reads back as the format value nearest to it, with ties to
    /// the even pattern. The largest finite magnitude, and the smallest one
    /// of a format without zero, round as if the gap on their open side were
    /// the gap on their other side.
    fn shortest(self, value: f64) -> f64 {
        let size = value.abs();
        let magnitudes: Vec<f64> = (0..1u32 << self.magnitude_bits())
            .map(|pattern| f64::from(self.value(pattern as u8)))
            .take_while(|magnitude| magnitude.is_finite())
            .collect();
        let index = magnitudes
            .iter()
            .position(|&magnitude| magnitude == size)
            .expect("value is exact in its format");
        let lower = index.checked_sub(1).map(|below| size - magnitudes[below]);
        let upper = magnitudes.get(index + 1).map(|above| above - size);
        let below = lower.or(upper).unwrap_or(0.0) / 2.0;
        let above = upper.unwrap_or(below * 2.0) / 2.0;
        let even = index % 2 == 0;
        nearest(value, SINGLE_DIGITS, |candidate| {
            let offset = candidate.abs() - size;
            candidate != 0.0
                && (candidate < 0.0) == (value < 0.0)
                && (-below < offset && offset < above
                    || even && (offset == -below || offset == above))
        })
    }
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
        Precision::Mini(format) => format.shortest(value),
    }
}

/// Return the decimals of some digits nearest to `value`, nearest first.
fn near(value: f64, digits: usize) -> [f64; 3] {
    let precision = digits - 1;
    let text = format!("{value:.precision$e}");
    let (mantissa, exponent) = text.split_once('e').expect("scientific float");
    let whole: i64 = mantissa.replace('.', "").parse().expect("valid mantissa");
    let scale = exponent.parse::<i32>().expect("valid exponent") - precision as i32;
    [0, -1, 1].map(|step| {
        format!("{}e{scale}", whole + step)
            .parse()
            .expect("valid float")
    })
}

fn nearest(value: f64, most: usize, same: impl Fn(f64) -> bool) -> f64 {
    for digits in 1..=most {
        let mut best: Option<f64> = None;
        for candidate in near(value, digits) {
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

/// Write a finite f64 as meteorjson does: ryu's shortest text, with a sign on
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
