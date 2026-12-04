use std::io::{self, Write};

use clap::ValueEnum;
use npyz::WriterBuilder;
use zip::write::SimpleFileOptions;

use crate::event::{Cell, Number};
use crate::float_text::write_json;

#[derive(Clone)]
pub(crate) enum Column {
    Int(&'static str, Vec<i64>),
    Float(&'static str, Vec<f64>),
}

#[derive(ValueEnum, Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum Format {
    Json,
    Tsv,
    Csv,
    Npz,
}

impl Format {
    pub(crate) fn ext(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Tsv => "tsv",
            Self::Csv => "csv",
            Self::Npz => "npz",
        }
    }
}

impl Column {
    fn name(&self) -> &'static str {
        match self {
            Self::Int(name, _) | Self::Float(name, _) => name,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Int(_, values) => values.len(),
            Self::Float(_, values) => values.len(),
        }
    }

    fn number(&self, row: usize) -> Number {
        match self {
            Self::Int(_, values) => Number::Int(values[row]),
            Self::Float(_, values) => Number::Float(values[row]),
        }
    }
}

pub(crate) fn render(columns: &[Column], format: Format) -> io::Result<Vec<u8>> {
    let rows = columns.first().map_or(0, Column::len);
    if columns.iter().any(|column| column.len() != rows) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "table columns have unequal lengths",
        ));
    }
    if format == Format::Npz {
        return render_npz(columns);
    }
    render_rows(
        columns.iter().map(Column::name),
        rows,
        format,
        |row, col| Cell::Real(columns[col].number(row)),
    )
}

pub(crate) fn render_rows<'n, 'v>(
    names: impl Iterator<Item = &'n str> + Clone,
    rows: usize,
    format: Format,
    value: impl Fn(usize, usize) -> Cell<'v>,
) -> io::Result<Vec<u8>> {
    match format {
        Format::Json => render_json(names, 0..rows, rows, value),
        Format::Tsv | Format::Csv => render_text(names, rows, format, value),
        Format::Npz => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "NPZ requires typed NumPy columns",
        )),
    }
}

pub(crate) fn render_json<'n, 'v, R: Copy>(
    names: impl Iterator<Item = &'n str> + Clone,
    rows: impl Iterator<Item = R>,
    row_count: usize,
    value: impl Fn(R, usize) -> Cell<'v>,
) -> io::Result<Vec<u8>> {
    let mut output = Vec::new();
    if row_count == 0 {
        output.extend_from_slice(b"[]\n");
        return Ok(output);
    }
    output.extend_from_slice(b"[\n");
    for (row_index, row) in rows.enumerate() {
        output.extend_from_slice(b"  {");
        for (index, name) in names.clone().enumerate() {
            if index > 0 {
                output.extend_from_slice(b",\n");
            } else {
                output.push(b'\n');
            }
            output.extend_from_slice(b"    ");
            write_json_string(&mut output, name)?;
            output.extend_from_slice(b": ");
            write_cell(&mut output, value(row, index), true)?;
        }
        output.extend_from_slice(b"\n  }");
        if row_index + 1 < row_count {
            output.push(b',');
        }
        output.push(b'\n');
    }
    output.extend_from_slice(b"]\n");
    Ok(output)
}

pub(crate) fn write_json_string(output: &mut Vec<u8>, value: &str) -> io::Result<()> {
    output.push(b'"');
    if !value
        .bytes()
        .any(|byte| byte < 0x20 || matches!(byte, b'"' | b'\\'))
    {
        output.extend_from_slice(value.as_bytes());
        output.push(b'"');
        return Ok(());
    }
    for character in value.chars() {
        match character {
            '"' => output.extend_from_slice(b"\\\""),
            '\\' => output.extend_from_slice(b"\\\\"),
            '\u{08}' => output.extend_from_slice(b"\\b"),
            '\u{0c}' => output.extend_from_slice(b"\\f"),
            '\n' => output.extend_from_slice(b"\\n"),
            '\r' => output.extend_from_slice(b"\\r"),
            '\t' => output.extend_from_slice(b"\\t"),
            c if c <= '\u{1f}' => write!(output, "\\u{:04x}", c as u32)?,
            c => {
                let mut encoded = [0; 4];
                output.extend_from_slice(c.encode_utf8(&mut encoded).as_bytes());
            }
        }
    }
    output.push(b'"');
    Ok(())
}

fn write_cell(output: &mut Vec<u8>, value: Cell<'_>, json: bool) -> io::Result<()> {
    match value {
        Cell::Real(value) => write_number(output, value, json),
        Cell::Text(value) => write_json_string(output, value),
        Cell::Complex { real, imag, .. } if json => {
            output.push(b'[');
            write_float(output, real, true)?;
            output.extend_from_slice(b", ");
            write_float(output, imag, true)?;
            output.push(b']');
            Ok(())
        }
        Cell::Complex { real, imag, single } => {
            if real.is_nan() || imag.is_nan() {
                output.extend_from_slice(b"nan");
                return Ok(());
            }
            let include_real = real != 0.0 || real.is_sign_negative();
            if include_real {
                output.push(b'(');
                write_component(output, real, single);
            }
            if imag.is_sign_negative() {
                output.push(b'-');
            } else if include_real {
                output.push(b'+');
            }
            write_component(output, imag.abs(), single);
            output.push(b'j');
            if include_real {
                output.push(b')');
            }
            Ok(())
        }
    }
}

fn write_component(output: &mut Vec<u8>, value: f64, single: bool) {
    let mut buffer = ryu::Buffer::new();
    let text = if single {
        buffer.format(value as f32)
    } else {
        buffer.format(value)
    };
    output.extend_from_slice(text.strip_suffix(".0").unwrap_or(text).as_bytes());
}

fn write_number(output: &mut Vec<u8>, value: Number, json: bool) -> io::Result<()> {
    match value {
        Number::Int(value) => write!(output, "{value}"),
        Number::Uint(value) => write!(output, "{value}"),
        Number::Float(value) => write_float(output, value, json),
        Number::Bool(value) => output.write_all(match (value, json) {
            (true, true) => b"true",
            (false, true) => b"false",
            (true, false) => b"True",
            (false, false) => b"False",
        }),
    }
}

fn write_float(output: &mut Vec<u8>, value: f64, json: bool) -> io::Result<()> {
    if value.is_finite() && json {
        write_json(output, value);
        return Ok(());
    }
    if value.is_finite() {
        output.extend_from_slice(ryu::Buffer::new().format_finite(value).as_bytes());
        return Ok(());
    }
    output.extend_from_slice(match (json, value.is_nan(), value.is_sign_positive()) {
        (true, true, _) => b"null",
        (true, false, true) => b"\"Infinity\"",
        (true, false, false) => b"\"-Infinity\"",
        (false, true, _) => b"nan",
        (false, false, true) => b"inf",
        (false, false, false) => b"-inf",
    });
    Ok(())
}

fn render_text<'n, 'v>(
    names: impl Iterator<Item = &'n str> + Clone,
    rows: usize,
    format: Format,
    value: impl Fn(usize, usize) -> Cell<'v>,
) -> io::Result<Vec<u8>> {
    let separator = if format == Format::Tsv { b'\t' } else { b',' };
    let mut output = Vec::new();
    for (index, name) in names.clone().enumerate() {
        if index > 0 {
            output.push(separator);
        }
        output.extend_from_slice(name.as_bytes());
    }
    output.push(b'\n');
    let single = names.clone().nth(1).is_none();
    for row in 0..rows {
        for (index, _) in names.clone().enumerate() {
            if index > 0 {
                output.push(separator);
            }
            match value(row, index) {
                Cell::Text(text) => write_delimited(&mut output, text, separator, single),
                value => write_cell(&mut output, value, false)?,
            }
        }
        output.push(b'\n');
    }
    Ok(output)
}

fn write_delimited(output: &mut Vec<u8>, text: &str, separator: u8, single: bool) {
    if (single && text.is_empty())
        || text
            .bytes()
            .any(|b| b == separator || matches!(b, b'\n' | b'\r' | b'"'))
    {
        output.push(b'"');
        for part in text.split_inclusive('"') {
            output.extend_from_slice(part.as_bytes());
            if part.ends_with('"') {
                output.push(b'"');
            }
        }
        output.push(b'"');
    } else {
        output.extend_from_slice(text.as_bytes());
    }
}

fn render_npz(columns: &[Column]) -> io::Result<Vec<u8>> {
    let mut archive = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for column in columns {
        archive
            .start_file(format!("{}.npy", column.name()), options)
            .map_err(zip_error)?;
        match column {
            Column::Int(_, values) => write_array(&mut archive, "<i8", values)?,
            Column::Float(_, values) => write_array(&mut archive, "<f8", values)?,
        }
    }
    archive
        .finish()
        .map(|cursor| cursor.into_inner())
        .map_err(zip_error)
}

fn write_array<T: npyz::Serialize + Copy>(
    output: impl Write,
    dtype: &str,
    values: &[T],
) -> io::Result<()> {
    let dtype = npyz::DType::new_scalar(dtype.parse().expect("valid numeric dtype"));
    let mut writer = npyz::WriteOptions::new()
        .dtype(dtype)
        .shape(&[values.len() as u64])
        .writer(output)
        .begin_nd()?;
    writer.extend(values.iter().copied())?;
    writer.finish()
}

fn zip_error(error: zip::result::ZipError) -> io::Error {
    io::Error::other(error)
}

#[cfg(test)]
mod tests {
    use super::{Column, Format, render};

    #[test]
    fn text_and_json_preserve_numeric_table_values() {
        let columns = [
            Column::Int("step", vec![9_007_199_254_740_993, -2]),
            Column::Float("value", vec![f64::NAN, f64::INFINITY]),
        ];
        assert_eq!(
            render(&columns, Format::Json).unwrap(),
            b"[\n  {\n    \"step\": 9007199254740993,\n    \"value\": null\n  },\n  {\n    \"step\": -2,\n    \"value\": \"Infinity\"\n  }\n]\n"
        );
        assert_eq!(
            render(&columns, Format::Tsv).unwrap(),
            b"step\tvalue\n9007199254740993\tnan\n-2\tinf\n"
        );
        assert_eq!(
            render(&columns, Format::Csv).unwrap(),
            b"step,value\n9007199254740993,nan\n-2,inf\n"
        );
    }

    #[test]
    fn empty_and_nonfinite_tables_keep_schema() {
        assert_eq!(render(&[], Format::Json).unwrap(), b"[]\n");
        assert_eq!(render(&[], Format::Csv).unwrap(), b"\n");
        let columns = [Column::Float("x", vec![f64::NEG_INFINITY, -0.0])];
        assert_eq!(
            render(&columns, Format::Json).unwrap(),
            b"[\n  {\n    \"x\": \"-Infinity\"\n  },\n  {\n    \"x\": -0.0\n  }\n]\n"
        );
        assert_eq!(render(&columns, Format::Csv).unwrap(), b"x\n-inf\n-0.0\n");
    }

    #[test]
    fn unequal_columns_are_rejected_before_rendering() {
        let columns = [Column::Int("step", vec![1]), Column::Float("x", vec![])];
        assert_eq!(
            render(&columns, Format::Json).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn npz_contains_stored_little_endian_arrays() {
        let columns = [
            Column::Int("step", vec![4, -5]),
            Column::Float("value", vec![1.5, f64::NEG_INFINITY]),
        ];
        let bytes = render(&columns, Format::Npz).unwrap();
        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
        assert_eq!(archive.len(), 2);
        for (name, dtype) in [("step.npy", "'<i8'"), ("value.npy", "'<f8'")] {
            let mut file = archive.by_name(name).unwrap();
            assert_eq!(file.compression(), zip::CompressionMethod::Stored);
            let mut npy = Vec::new();
            std::io::Read::read_to_end(&mut file, &mut npy).unwrap();
            let array = npyz::NpyFile::new(&npy[..]).unwrap();
            assert_eq!(array.shape(), &[2]);
            assert_eq!(array.order(), npyz::Order::C);
            assert_eq!(array.header().dtype().descr(), dtype);
            if name == "step.npy" {
                assert_eq!(array.into_vec::<i64>().unwrap(), vec![4, -5]);
            } else {
                assert_eq!(
                    array.into_vec::<f64>().unwrap(),
                    vec![1.5, f64::NEG_INFINITY]
                );
            }
        }
    }
}
