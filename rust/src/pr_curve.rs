use std::fmt::Write;
use std::io;

use crate::event::{Array, Cell, Number};
use crate::table::{Format, render_rows};
use crate::text::Strings;

const NAMES: [&str; 7] = [
    "threshold",
    "true_positives",
    "false_positives",
    "true_negatives",
    "false_negatives",
    "precision",
    "recall",
];

pub(crate) fn render(array: &Array<'_>) -> io::Result<[(Format, Vec<u8>); 2]> {
    render_array(array.shape(), array.len(), |i| array.text_cell(i))
}

pub(crate) fn render_strings(array: &Strings<'_>) -> io::Result<[(Format, Vec<u8>); 2]> {
    render_array(array.shape(), array.len(), |i| {
        Cell::Text(array.cell(i).trim_end_matches('\0'))
    })
}

fn render_array<'a>(
    shape: &[u64],
    len: usize,
    cell: impl Fn(usize) -> Cell<'a>,
) -> io::Result<[(Format, Vec<u8>); 2]> {
    if let [6, width] = shape {
        let width = *width as usize;
        let spacing = if width > 1 {
            1.0 / (width - 1) as f64
        } else {
            0.0
        };
        views(NAMES.into_iter(), width, |row, col| {
            if col == 0 {
                Cell::Real(Number::Float(if width > 1 && row == width - 1 {
                    1.0
                } else {
                    row as f64 * spacing
                }))
            } else {
                cell((col - 1) * width + row)
            }
        })
    } else {
        let width = match shape {
            [_, _, ..] => *shape.last().unwrap() as usize,
            _ => 1,
        };
        let mut names = String::new();
        for col in 0..width {
            writeln!(names, "value_{col}").expect("formatting a string");
        }
        views(names.lines(), len / width, |row, col| {
            cell(row * width + col)
        })
    }
}

fn views<'n, 'v>(
    names: impl Iterator<Item = &'n str> + Clone,
    rows: usize,
    value: impl Fn(usize, usize) -> Cell<'v>,
) -> io::Result<[(Format, Vec<u8>); 2]> {
    Ok([
        (
            Format::Json,
            render_rows(names.clone(), rows, Format::Json, &value)?,
        ),
        (Format::Tsv, render_rows(names, rows, Format::Tsv, &value)?),
    ])
}
