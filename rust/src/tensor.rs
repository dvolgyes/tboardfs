use std::io::{self, Write};

use crate::event::{Array, Cell, Number};

const MAX_EMPTY_ARRAY_NODES: usize = 65_536;

pub(crate) fn json(array: &Array<'_>) -> io::Result<Option<Vec<u8>>> {
    let shape = array.shape();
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
    output.extend_from_slice(array.dtype_name().as_bytes());
    output.extend_from_slice(b"\",\"values\":");
    let mut index = 0;
    write_values(&mut output, array, shape, &mut index)?;
    debug_assert_eq!(index, array.len());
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
    array: &Array<'_>,
    shape: &[u64],
    index: &mut usize,
) -> io::Result<()> {
    let Some((&dim, rest)) = shape.split_first() else {
        write_cell(output, array.cell(*index))?;
        *index += 1;
        return Ok(());
    };
    output.push(b'[');
    for child in 0..dim {
        comma(output, child != 0);
        write_values(output, array, rest, index)?;
    }
    output.push(b']');
    Ok(())
}

fn write_cell(output: &mut Vec<u8>, cell: Cell) -> io::Result<()> {
    match cell {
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
