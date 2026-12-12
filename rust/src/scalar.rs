use std::io::{self, BufWriter, Cursor, Write};

use zip::write::SimpleFileOptions;

use crate::event::{Cell, Number, half, npy_prefix};
use crate::float_text::{Precision, half_bits, shortest};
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
    /// TensorProto dtype of a narrow float source, such as bfloat16, or 0.
    pub narrow: u8,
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

#[derive(Clone, Copy, Default)]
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
            1 | 14 | 24..=28 | 33 | 34 => Self::F32,
            2 => Self::F64,
            3 | 13 => Self::I32,
            4 | 12 | 30 | 32 => Self::U8,
            5 | 15 => Self::I16,
            6 | 11 | 29 | 31 => Self::I8,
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
            (F64, _)
            | (_, F64)
            | (I32 | U32 | I64 | U64, F16 | F32)
            | (F16 | F32, I32 | U32 | I64 | U64) => F64,
            (F32, _) | (_, F32) | (I16 | U16, F16) | (F16, I16 | U16) => F32,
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

    fn precision(self) -> Precision {
        match self {
            Self::F16 => Precision::Half,
            Self::F32 => Precision::Single,
            _ => Precision::Double,
        }
    }

    /// Return the value of a row in this column type for JSON: a float has the
    /// shortest digits of its source format and of this type.
    pub(crate) fn text(self, row: &Row) -> Number {
        match self.cast(text_value(row)) {
            Number::Float(n) => Number::Float(shortest(n, self.precision())),
            value => value,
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

/// Return the value of a row for text: a narrow float source gives the
/// shortest decimal of its own format.
fn text_value(row: &Row) -> Number {
    match (row.value, Precision::narrow(u32::from(row.narrow))) {
        (Number::Float(n), Some(precision)) => Number::Float(shortest(n, precision)),
        (value, _) => value,
    }
}

fn cell(row: &Row, epoch: &impl Fn(&Row) -> Option<i64>, column: usize) -> Number {
    match column {
        0 => Number::Float(epoch(row).map_or(f64::NAN, |n| n as f64)),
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
    render_ordered(
        rows.iter(),
        rows.len(),
        dtype,
        |row| epoch(row.step),
        format,
    )
}

pub(crate) fn render_slice(
    rows: &[Row],
    spans: &[std::ops::Range<usize>],
    dtype: Dtype,
    epoch: i64,
    format: Format,
) -> io::Result<Vec<u8>> {
    for span in spans {
        if span.start > span.end || span.end > rows.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "scalar span out of bounds",
            ));
        }
    }
    let row_count = spans.iter().map(|span| span.end - span.start).sum();
    render_ordered(
        spans.iter().flat_map(|span| rows[span.clone()].iter()),
        row_count,
        dtype,
        |_| Some(epoch),
        format,
    )
}

fn render_ordered<'a>(
    rows: impl Iterator<Item = &'a Row> + Clone,
    row_count: usize,
    dtype: Dtype,
    epoch: impl Fn(&Row) -> Option<i64>,
    format: Format,
) -> io::Result<Vec<u8>> {
    match format {
        Format::Json => table::render_json(
            COLUMNS.iter().map(|&(name, _, _)| name),
            rows,
            row_count,
            |row, column| {
                Cell::Real(if column == 4 {
                    dtype.text(row)
                } else {
                    cell(row, &epoch, column)
                })
            },
        ),
        Format::Tsv | Format::Csv => render_text(rows, dtype, &epoch, format),
        Format::Npz => render_npz(rows, row_count, dtype, &epoch),
    }
}

fn render_text<'a>(
    rows: impl Iterator<Item = &'a Row>,
    dtype: Dtype,
    epoch: &impl Fn(&Row) -> Option<i64>,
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
            let value = if column == 4 {
                dtype.cast(text_value(row))
            } else {
                cell(row, epoch, column)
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
                        let single = shortest(n, Precision::Single);
                        out.extend_from_slice(ryu.format_finite(single).as_bytes());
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

fn render_npz<'a>(
    rows: impl Iterator<Item = &'a Row> + Clone,
    row_count: usize,
    dtype: Dtype,
    epoch: &impl Fn(&Row) -> Option<i64>,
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
            out.write_all(&npy_prefix(column_dtype.descr(), &[row_count as u64], 0)?)?;
            for row in rows.clone() {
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
            (F32, I8, F32),
            (F32, U8, F32),
            (F64, F64, F64),
            (F64, I8, F64),
            (F64, U16, F64),
            (F64, F16, F64),
        ] {
            assert_eq!(left.promote(right), expected);
            assert_eq!(right.promote(left), expected);
        }
        let all = [Bool, I8, I16, I32, I64, U8, U16, U32, U64, F16, F32, F64];
        for left in all {
            for right in all {
                assert_eq!(left.promote(right), right.promote(left));
            }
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
            narrow: 0,
        };
        let text = |row, dtype, format| {
            String::from_utf8(render(&[row], dtype, |_| None, format).unwrap()).unwrap()
        };
        assert_eq!(
            text(row, Dtype::F32, Format::Tsv),
            "epoch\tstep\twall_time\trelative_time\tvalue\nnan\t9223372036854775807\t1.0\t0.0\t0.1\n"
        );
        let json = text(row, Dtype::F32, Format::Json);
        assert!(json.contains("\"value\": 0.1\n"));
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
            narrow: 0,
        };
        let bytes = render(&[row], Dtype::U64, |_| None, Format::Npz).unwrap();
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
        assert_eq!(archive.len(), COLUMNS.len());
        for (index, (_, name, dtype)) in COLUMNS.into_iter().enumerate() {
            let mut entry = archive.by_index(index).unwrap();
            assert_eq!(entry.name().unwrap(), name);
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

    #[test]
    fn a_narrow_row_has_short_text_and_an_exact_npz_value() {
        let rows = [(0.100_097_656_25, 14), (f64::from(0.2_f32), 0)].map(|(value, narrow)| Row {
            step: 1,
            time: 1.0,
            relative: 0.0,
            value: Number::Float(value),
            narrow,
        });
        let tsv = render(&rows, Dtype::F32, |_| None, Format::Tsv).unwrap();
        assert!(tsv.ends_with(b"\t0.1\nnan\t1\t1.0\t0.0\t0.2\n"));
        let bytes = render(&rows, Dtype::F32, |_| None, Format::Npz).unwrap();
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
        let mut bytes = Vec::new();
        archive
            .by_name("value.npy")
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        let values: Vec<f32> = npyz::NpyFile::new(&bytes[..]).unwrap().into_vec().unwrap();
        assert_eq!(values, [f32::from_bits(0x3dcd_0000), 0.2]);
    }

    #[test]
    fn disjoint_scalar_slices_preserve_order_and_export_epoch() {
        let rows = [
            Row {
                step: 0,
                time: 1.0,
                relative: 0.0,
                value: Number::Float(9.0),
                narrow: 0,
            },
            Row {
                step: 9_007_199_254_740_993,
                time: 2.5,
                relative: 0.25,
                value: Number::Float(0.1),
                narrow: 0,
            },
            Row {
                step: 2,
                time: 3.0,
                relative: 0.5,
                value: Number::Float(8.0),
                narrow: 0,
            },
            Row {
                step: i64::MAX,
                time: 4.5,
                relative: 0.75,
                value: Number::Float(2.5),
                narrow: 0,
            },
        ];
        let spans = [3..4, 1..2];
        let json =
            String::from_utf8(render_slice(&rows, &spans, Dtype::F32, 7, Format::Json).unwrap())
                .unwrap();
        assert!(json.contains("\"epoch\": 7.0,\n    \"step\": 9223372036854775807"));
        assert!(json.contains("\"epoch\": 7.0,\n    \"step\": 9007199254740993"));
        assert!(json.contains("\"value\": 0.1\n"));
        assert!(
            json.find("\"step\": 9223372036854775807").unwrap()
                < json.find("\"step\": 9007199254740993").unwrap()
        );
        assert_eq!(
            render_slice(&rows, &spans, Dtype::F32, 7, Format::Csv).unwrap(),
            b"epoch,step,wall_time,relative_time,value\n7.0,9223372036854775807,4.5,0.75,2.5\n7.0,9007199254740993,2.5,0.25,0.1\n"
        );
    }

    #[test]
    fn empty_scalar_slices_keep_format_contracts() {
        let rows = [Row {
            step: 1,
            time: 1.0,
            relative: 0.0,
            value: Number::Int(1),
            narrow: 0,
        }];
        let spans = [];
        assert_eq!(
            render_slice(&rows, &spans, Dtype::I64, 0, Format::Json).unwrap(),
            b"[]\n"
        );
        assert_eq!(
            render_slice(&rows, &spans, Dtype::I64, 0, Format::Csv).unwrap(),
            b"epoch,step,wall_time,relative_time,value\n"
        );
        let bytes = render_slice(&rows, &spans, Dtype::I64, 0, Format::Npz).unwrap();
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
        for (_, name, _) in COLUMNS {
            let mut entry = archive.by_name(name).unwrap();
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            assert_eq!(npyz::NpyFile::new(&bytes[..]).unwrap().shape(), &[0]);
        }
    }

    #[test]
    fn invalid_scalar_spans_are_rejected() {
        let rows = [];
        let span = 1..2;
        assert_eq!(
            render_slice(
                &rows,
                std::slice::from_ref(&span),
                Dtype::I64,
                0,
                Format::Json
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidInput
        );
    }
}
