use std::fmt::Write;
use std::io;

use crate::event::{Array, Cell, Number};
use crate::table::{Format, render_rows};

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
    if let [6, width] = array.shape() {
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
                array.cell((col - 1) * width + row)
            }
        })
    } else {
        let width = match array.shape() {
            [_, _, ..] => *array.shape().last().unwrap() as usize,
            _ => 1,
        };
        let mut names = String::new();
        for col in 0..width {
            writeln!(names, "value_{col}").expect("formatting a string");
        }
        views(names.lines(), array.len() / width, |row, col| {
            array.cell(row * width + col)
        })
    }
}

fn views<'a>(
    names: impl Iterator<Item = &'a str> + Clone,
    rows: usize,
    value: impl Fn(usize, usize) -> Cell,
) -> io::Result<[(Format, Vec<u8>); 2]> {
    Ok([
        (
            Format::Json,
            render_rows(names.clone(), rows, Format::Json, &value)?,
        ),
        (Format::Tsv, render_rows(names, rows, Format::Tsv, &value)?),
    ])
}
