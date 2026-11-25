use std::io::{self, BufWriter, Cursor, Write};

use zip::write::SimpleFileOptions;

use crate::event::{Cell, Number, half, npy_prefix};
use crate::table::{self, Format};

const COLUMNS: [(&str, &str, Dtype); 5] = [
    ("epoch", "epoch.npy", Dtype::F64),
    ("step", "step.npy", Dtype::I64),
    ("wall_time", "wall_time.npy", Dtype::F64),
    ("relative_time", "relative_time.npy", Dtype::F64),
    ("value", "value.npy", Dtype::F64),
];

#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub step: i64,
    pub time: f64,
    pub relative: f64,
    pub value: Number,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Dtype {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F16,
    F32,
    F64,
}

#[derive(Default)]
pub(crate) struct Dtypes(u16);

impl Dtypes {
    pub(crate) fn add(&mut self, dtype: Dtype) {
        self.0 |= 1 << dtype as u8;
    }

    pub(crate) fn common(&self) -> Dtype {
        use Dtype::*;
        let all = [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F16, F32, F64];
        let dtypes = all
            .into_iter()
            .filter(|&dtype| self.0 & (1 << dtype as u8) != 0);
        if let Some(float) = dtypes
            .clone()
            .rfind(|dtype| matches!(dtype, F16 | F32 | F64))
        {
            dtypes
                .map(|dtype| float.promote(dtype))
                .max_by_key(|&dtype| dtype as u8)
                .expect("at least one scalar dtype")
        } else {
            dtypes
                .reduce(Dtype::promote)
                .expect("at least one scalar dtype")
        }
    }
}

impl Dtype {
    pub(crate) fn tensor(id: u32) -> Option<Self> {
        Some(match id {
            1 | 14 => Self::F32,
            2 => Self::F64,
            3 | 13 => Self::I32,
            4 | 12 => Self::U8,
            5 | 15 => Self::I16,
            6 | 11 => Self::I8,
            9 => Self::I64,
            10 => Self::Bool,
            16 | 17 => Self::U16,
            19 => Self::F16,
            22 => Self::U32,
            23 => Self::U64,
            _ => return None,
        })
    }

    fn promote(self, other: Self) -> Self {
        use Dtype::*;
        match (self, other) {
            (Bool, ty) | (ty, Bool) => ty,
            (F64 | I32 | U32 | I64 | U64, F16 | F32 | F64)
            | (F16 | F32 | F64, F64 | I32 | U32 | I64 | U64) => F64,
            (F32 | I16 | U16, F16 | F32) | (F16 | F32, F32 | I16 | U16) => F32,
            (F16, _) | (_, F16) => F16,
            (left, right) => {
                let (ls, lw) = left.integer();
                let (rs, rw) = right.integer();
                if ls == rs {
                    if lw >= rw { left } else { right }
                } else {
                    let (signed, unsigned) = if ls { (lw, rw) } else { (rw, lw) };
                    match signed.max(unsigned + 1) {
                        2 => I16,
                        3 => I32,
                        4 => I64,
                        _ => F64,
                    }
                }
            }
        }
    }

    fn integer(self) -> (bool, u8) {
        match self {
            Self::I8 => (true, 1),
            Self::I16 => (true, 2),
            Self::I32 => (true, 3),
            Self::I64 => (true, 4),
            Self::U8 => (false, 1),
            Self::U16 => (false, 2),
            Self::U32 => (false, 3),
            Self::U64 => (false, 4),
            _ => unreachable!("expected integer dtype"),
        }
    }

    pub(crate) fn cast(self, value: Number) -> Number {
        match self {
            Self::F64 => Number::Float(as_f64(value)),
            Self::F32 => Number::Float(f64::from(as_f32(value))),
            Self::F16 => Number::Float(half(half_bits(as_f64(value)))),
            Self::Bool => Number::Bool(match value {
                Number::Float(n) => n != 0.0,
                Number::Int(n) => n != 0,
                Number::Uint(n) => n != 0,
                Number::Bool(n) => n,
            }),
            Self::I8 | Self::I16 | Self::I32 | Self::I64 => {
                let n = match value {
                    Number::Float(n) => n as i64,
                    Number::Int(n) => n,
                    Number::Uint(n) => n as i64,
                    Number::Bool(n) => i64::from(n),
                };
                Number::Int(match self {
                    Self::I8 => i64::from(n as i8),
                    Self::I16 => i64::from(n as i16),
                    Self::I32 => i64::from(n as i32),
                    _ => n,
                })
            }
            Self::U8 | Self::U16 | Self::U32 | Self::U64 => {
                let n = match value {
                    Number::Float(n) => n as u64,
                    Number::Int(n) => n as u64,
                    Number::Uint(n) => n,
                    Number::Bool(n) => u64::from(n),
                };
                Number::Uint(match self {
                    Self::U8 => u64::from(n as u8),
                    Self::U16 => u64::from(n as u16),
                    Self::U32 => u64::from(n as u32),
                    _ => n,
                })
            }
        }
    }

    fn descr(self) -> &'static str {
        match self {
            Self::Bool => "|b1",
            Self::I8 => "|i1",
            Self::I16 => "<i2",
            Self::I32 => "<i4",
            Self::I64 => "<i8",
            Self::U8 => "|u1",
            Self::U16 => "<u2",
            Self::U32 => "<u4",
            Self::U64 => "<u8",
            Self::F16 => "<f2",
            Self::F32 => "<f4",
            Self::F64 => "<f8",
        }
    }

    fn write_binary(self, out: &mut impl Write, value: Number) -> io::Result<()> {
        if self == Self::F16 {
            return out.write_all(&half_bits(as_f64(value)).to_le_bytes());
        }
        let width = usize::from(self.descr().as_bytes()[2] - b'0');
        let bits = match self.cast(value) {
            Number::Float(n) if self == Self::F32 => u64::from((n as f32).to_bits()),
            Number::Float(n) => n.to_bits(),
            Number::Int(n) => n as u64,
            Number::Uint(n) => n,
            Number::Bool(n) => u64::from(n),
        };
        out.write_all(&bits.to_le_bytes()[..width])
    }
}

fn half_bits(value: f64) -> u16 {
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
fn as_f64(value: Number) -> f64 {
    match value {
        Number::Float(n) => n,
        Number::Int(n) => n as f64,
        Number::Uint(n) => n as f64,
        Number::Bool(n) => f64::from(u8::from(n)),
    }
}

fn as_f32(value: Number) -> f32 {
    match value {
        Number::Float(n) => n as f32,
        Number::Int(n) => n as f32,
        Number::Uint(n) => n as f32,
        Number::Bool(n) => f32::from(u8::from(n)),
    }
}

fn cell(row: &Row, epoch: &impl Fn(i64) -> Option<i64>, column: usize) -> Number {
    match column {
        0 => Number::Float(epoch(row.step).map_or(f64::NAN, |n| n as f64)),
        1 => Number::Int(row.step),
        2 => Number::Float(row.time),
        3 => Number::Float(row.relative),
        4 => row.value,
        _ => unreachable!(),
    }
}

pub(crate) fn render(
    rows: &[Row],
    dtype: Dtype,
    epoch: impl Fn(i64) -> Option<i64>,
    format: Format,
) -> io::Result<Vec<u8>> {
    match format {
        Format::Json => table::render_rows(
            COLUMNS.iter().map(|&(name, _, _)| name),
            rows.len(),
            format,
            |row, column| {
                let value = cell(&rows[row], &epoch, column);
                Cell::Real(if column == 4 {
                    dtype.cast(value)
                } else {
                    value
                })
            },
        ),
        Format::Tsv | Format::Csv => render_text(rows, dtype, &epoch, format),
        Format::Npz => render_npz(rows, dtype, &epoch),
    }
}

fn render_text(
    rows: &[Row],
    dtype: Dtype,
    epoch: &impl Fn(i64) -> Option<i64>,
    format: Format,
) -> io::Result<Vec<u8>> {
    let sep = if format == Format::Tsv { b'\t' } else { b',' };
    let mut out = Vec::new();
    for (column, &(name, _, _)) in COLUMNS.iter().enumerate() {
        if column > 0 {
            out.push(sep);
        }
        out.extend_from_slice(name.as_bytes());
    }
    out.push(b'\n');
    let mut ryu = ryu::Buffer::new();
    for row in rows {
        for column in 0..COLUMNS.len() {
            if column > 0 {
                out.push(sep);
            }
            let value = cell(row, epoch, column);
            let value = if column == 4 {
                dtype.cast(value)
            } else {
                value
            };
            match value {
                Number::Int(n) => write!(out, "{n}")?,
                Number::Uint(n) => write!(out, "{n}")?,
                Number::Bool(n) => out.extend_from_slice(if n { b"True" } else { b"False" }),
                Number::Float(n) if !n.is_finite() => out.extend_from_slice(if n.is_nan() {
                    b"nan"
                } else if n.is_sign_negative() {
                    b"-inf"
                } else {
                    b"inf"
                }),
                Number::Float(n) => {
                    if column == 4 && dtype == Dtype::F16 {
                        write_half(&mut out, n)?;
                    } else if column == 4 && dtype == Dtype::F32 {
                        out.extend_from_slice(ryu.format_finite(n as f32).as_bytes());
                    } else {
                        out.extend_from_slice(ryu.format_finite(n).as_bytes());
                    }
                }
            }
        }
        out.push(b'\n');
    }
    Ok(out)
}

fn write_half(out: &mut Vec<u8>, value: f64) -> io::Result<()> {
    let bits = half_bits(value);
    let start = out.len();
    for precision in 0..=4 {
        out.truncate(start);
        write!(out, "{value:.precision$e}")?;
        let text = std::str::from_utf8(&out[start..]).expect("ASCII float");
        let rounded: f64 = text.parse().expect("valid float");
        if half_bits(rounded) == bits {
            let (_, exponent) = text.split_once('e').expect("scientific float");
            let exponent: i32 = exponent.parse().expect("valid exponent");
            if exponent >= -4 {
                out.truncate(start);
                let places = (precision as i32 - exponent).max(1) as usize;
                write!(out, "{rounded:.places$}")?;
            }
            return Ok(());
        }
    }
    unreachable!("five significant digits round-trip through binary16")
}

fn render_npz(
    rows: &[Row],
    dtype: Dtype,
    epoch: &impl Fn(i64) -> Option<i64>,
) -> io::Result<Vec<u8>> {
    let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    {
        let mut out = BufWriter::new(&mut archive);
        for (column, &(_, name, column_dtype)) in COLUMNS.iter().enumerate() {
            let column_dtype = if column == 4 { dtype } else { column_dtype };
            out.get_mut()
                .start_file(name, options)
                .map_err(io::Error::other)?;
            out.write_all(&npy_prefix(column_dtype.descr(), &[rows.len() as u64], 0)?)?;
            for row in rows {
                column_dtype.write_binary(&mut out, cell(row, epoch, column))?;
            }
            out.flush()?;
        }
    }
    archive
        .finish()
        .map(Cursor::into_inner)
        .map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn promotes_scalar_dtypes_like_numpy() {
        use Dtype::*;
        for (left, right, expected) in [
            (Bool, Bool, Bool),
            (Bool, U64, U64),
            (U64, I64, F64),
            (U64, I8, F64),
            (I16, U8, I16),
            (I8, U8, I16),
            (I16, U16, I32),
            (I32, U32, I64),
            (U32, U8, U32),
            (F16, F16, F16),
            (F16, U8, F16),
            (F16, I16, F32),
            (F16, U16, F32),
            (F16, I32, F64),
            (F16, F32, F32),
            (F32, U32, F64),
            (F32, U16, F32),
            (F64, F64, F64),
        ] {
            assert_eq!(left.promote(right), expected);
            assert_eq!(right.promote(left), expected);
        }
        assert_eq!(Dtype::tensor(14), Some(F32));
        assert_eq!(Dtype::tensor(19), Some(F16));
        assert_eq!(Dtype::tensor(8), None);
    }

    #[test]
    fn half_cast_preserves_values_and_rounds_ties_to_even() {
        for bits in 0..=u16::MAX {
            let value = half(bits);
            if !value.is_nan() {
                assert_eq!(half_bits(value), bits);
            }
        }
        assert_eq!(half_bits(1.0 + 2.0f64.powi(-11)), 0x3c00);
        assert_eq!(half_bits(1.0 + 3.0 * 2.0f64.powi(-11)), 0x3c02);
        assert_eq!(half_bits(2.0f64.powi(-25)), 0);
        assert_eq!(half_bits(65520.0), 0x7c00);
    }

    #[test]
    fn text_preserves_dtype_and_missing_epoch() {
        let mut row = Row {
            step: i64::MAX,
            time: 1.0,
            relative: 0.0,
            value: Number::Float(0.1),
        };
        let text = |row, dtype, format| {
            String::from_utf8(render(&[row], dtype, |_| None, format).unwrap()).unwrap()
        };
        assert_eq!(
            text(row, Dtype::F32, Format::Tsv),
            "epoch\tstep\twall_time\trelative_time\tvalue\nnan\t9223372036854775807\t1.0\t0.0\t0.1\n"
        );
        let json = text(row, Dtype::F32, Format::Json);
        assert!(json.contains("\"value\": 0.10000000149011612"));
        assert!(json.contains("\"epoch\": null"));
        row.value = Number::Float(std::f64::consts::PI);
        assert!(text(row, Dtype::F16, Format::Csv).ends_with(",3.14\n"));
        row.value = Number::Uint(u64::MAX);
        assert!(text(row, Dtype::U64, Format::Csv).ends_with(",18446744073709551615\n"));
        row.value = Number::Bool(true);
        assert!(text(row, Dtype::Bool, Format::Csv).ends_with(",True\n"));
    }

    #[test]
    fn npz_stores_exact_typed_columns_in_order() {
        let row = Row {
            step: i64::MIN,
            time: 1.0,
            relative: 0.25,
            value: Number::Uint(u64::MAX),
        };
        let bytes = render(&[row], Dtype::U64, |_| None, Format::Npz).unwrap();
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
        assert_eq!(archive.len(), COLUMNS.len());
        for (index, (_, name, dtype)) in COLUMNS.into_iter().enumerate() {
            let mut entry = archive.by_index(index).unwrap();
            assert_eq!(entry.name(), name);
            assert_eq!(entry.compression(), zip::CompressionMethod::Stored);
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            let dtype = if index == 4 { Dtype::U64 } else { dtype };
            let start = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
            let header = std::str::from_utf8(&bytes[10..start]).unwrap();
            assert!(header.contains(&format!("'descr': '{}'", dtype.descr())));
            assert!(header.contains("'shape': (1,)"));
            let payload = bytes[start..].try_into().unwrap();
            match index {
                0 => assert!(f64::from_le_bytes(payload).is_nan()),
                1 => assert_eq!(i64::from_le_bytes(payload), i64::MIN),
                2 => assert_eq!(f64::from_le_bytes(payload), 1.0),
                3 => assert_eq!(f64::from_le_bytes(payload), 0.25),
                _ => assert_eq!(u64::from_le_bytes(payload), u64::MAX),
            }
        }
    }
}
