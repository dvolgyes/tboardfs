use std::io::{self, Write};

use crate::event::{Array, Cell, Number};
use crate::table::write_json_string;

const MAX_EMPTY_ARRAY_NODES: usize = 65_536;

pub(crate) fn json(array: &Array<'_>) -> io::Result<Option<Vec<u8>>> {
    let dtype = array.dtype_name();
    let shape = array.shape();
    let len = array.len();
    let bytes = array.as_bytes();
    match dtype {
        "float32" => json_values(dtype, shape, len, |output, i| {
            let start = i * size_of::<f32>();
            let value = f32::from_le_bytes(bytes[start..][..4].try_into().unwrap());
            write_float(output, f64::from(value));
            Ok(())
        }),
        "float64" => json_values(dtype, shape, len, |output, i| {
            let start = i * size_of::<f64>();
            let value = f64::from_le_bytes(bytes[start..][..8].try_into().unwrap());
            write_float(output, value);
            Ok(())
        }),
        _ => json_array(dtype, shape, len, |i| array.cell(i)),
    }
}

pub(crate) fn json_array<'a>(
    dtype: &str,
    shape: &[u64],
    len: usize,
    cell: impl Fn(usize) -> Cell<'a>,
) -> io::Result<Option<Vec<u8>>> {
    json_values(dtype, shape, len, |output, i| write_cell(output, cell(i)))
}

fn json_values(
    dtype: &str,
    shape: &[u64],
    len: usize,
    write_value: impl Fn(&mut Vec<u8>, usize) -> io::Result<()>,
) -> io::Result<Option<Vec<u8>>> {
    let zero = shape.iter().position(|&dim| dim == 0);
    if !valid_shape(shape, zero) {
        return Ok(None);
    }

    let mut output = Vec::new();
    output.extend_from_slice(b"{\"shape\":[");
    for (index, dim) in shape.iter().enumerate() {
        comma(&mut output, index != 0);
        write!(output, "{dim}")?;
    }
    output.extend_from_slice(b"],\"dtype\":\"");
    output.extend_from_slice(dtype.as_bytes());
    output.extend_from_slice(b"\",\"values\":");
    let mut index = 0;
    write_values(&mut output, &write_value, shape, &mut index)?;
    debug_assert_eq!(index, len);
    output.extend_from_slice(b"}\n");
    Ok(Some(output))
}

fn valid_shape(shape: &[u64], zero: Option<usize>) -> bool {
    let (prefix, limit) = if let Some(zero) = zero {
        (&shape[..zero], MAX_EMPTY_ARRAY_NODES)
    } else {
        (&shape[..shape.len().saturating_sub(1)], 64 * 1024 * 1024)
    };
    let mut width = 1usize;
    let mut nodes = 1usize;
    for &dim in prefix {
        let Some((next_width, next_nodes)) = usize::try_from(dim)
            .ok()
            .and_then(|dim| width.checked_mul(dim))
            .and_then(|width| nodes.checked_add(width).map(|nodes| (width, nodes)))
            .filter(|&(_, nodes)| nodes <= limit)
        else {
            return false;
        };
        width = next_width;
        nodes = next_nodes;
    }
    true
}

fn comma(output: &mut Vec<u8>, needed: bool) {
    if needed {
        output.push(b',');
    }
}

fn write_values(
    output: &mut Vec<u8>,
    write_value: &impl Fn(&mut Vec<u8>, usize) -> io::Result<()>,
    shape: &[u64],
    index: &mut usize,
) -> io::Result<()> {
    let Some((&dim, rest)) = shape.split_first() else {
        write_value(output, *index)?;
        *index += 1;
        return Ok(());
    };
    output.push(b'[');
    for child in 0..dim {
        comma(output, child != 0);
        write_values(output, write_value, rest, index)?;
    }
    output.push(b']');
    Ok(())
}

fn write_cell(output: &mut Vec<u8>, cell: Cell<'_>) -> io::Result<()> {
    match cell {
        Cell::Text(value) => write_json_string(output, value)?,
        Cell::Real(Number::Int(value)) => write!(output, "{value}")?,
        Cell::Real(Number::Uint(value)) => write!(output, "{value}")?,
        Cell::Real(Number::Bool(value)) => {
            output.extend_from_slice(if value { b"true" } else { b"false" });
        }
        Cell::Real(Number::Float(value)) => write_float(output, value),
        Cell::Complex { real, imag, .. } => {
            output.push(b'[');
            write_float(output, real);
            output.push(b',');
            write_float(output, imag);
            output.push(b']');
        }
    }
    Ok(())
}

fn write_float(output: &mut Vec<u8>, value: f64) {
    if value.is_finite() {
        output.extend_from_slice(ryu::Buffer::new().format_finite(value).as_bytes());
    } else {
        output.extend_from_slice(if value.is_nan() {
            b"\"NaN\""
        } else if value.is_sign_positive() {
            b"\"Infinity\""
        } else {
            b"\"-Infinity\""
        });
    }
}
