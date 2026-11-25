use std::borrow::Cow;
use std::io;

pub(crate) struct Strings<'a> {
    shape: Vec<u64>,
    cells: Vec<Cow<'a, str>>,
    len: usize,
    width: usize,
}

impl<'a> Strings<'a> {
    pub(crate) fn new(shape: Vec<u64>, raw: Vec<&'a [u8]>, budget: &mut usize) -> Option<Self> {
        if shape.len() > 64 {
            return None;
        }
        let nonzero = shape
            .iter()
            .filter(|&&dim| dim != 0)
            .try_fold(1usize, |n, &dim| n.checked_mul(usize::try_from(dim).ok()?))?;
        let len = if shape.contains(&0) { 0 } else { nonzero };
        if (raw.len() != len && raw.len() != 1) || len > *budget / 4 {
            return None;
        }
        let mut width = 1;
        let mut cells = Vec::with_capacity(raw.len());
        for bytes in raw {
            let cell = String::from_utf8_lossy(bytes);
            width = width.max(cell.chars().count());
            cells.push(cell);
        }
        let itemsize = width.checked_mul(4)?;
        if nonzero > isize::MAX as usize / itemsize.max(std::mem::size_of::<usize>()) {
            return None;
        }
        let bytes = len.checked_mul(itemsize)?;
        if (cells.len() == 1 && len != 1 && bytes > 1024) || bytes > *budget {
            return None;
        }
        *budget -= bytes;
        Some(Self {
            shape,
            cells,
            len,
            width,
        })
    }

    pub(crate) fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn cell(&self, index: usize) -> &str {
        assert!(index < self.len);
        &self.cells[if self.cells.len() == 1 { 0 } else { index }]
    }

    pub(crate) fn dtype(&self) -> String {
        format!("<U{}", self.width)
    }

    pub(crate) fn markdown(&self) -> Vec<u8> {
        let rank = self.shape.len();
        if self.len == 1 {
            return self.cell(0).as_bytes().to_vec();
        }
        if self.len == 0 {
            return if rank > 2 {
                format!("**Warning:** this text summary has {rank} dimensions and its first 2-D slice is empty.\n").into_bytes()
            } else {
                Vec::new()
            };
        }
        let mut out = if rank > 2 {
            format!("**Warning:** this text summary has {rank} dimensions, but only 2-D tables are supported. This table shows the [0, ..., 0, :, :] slice; the .json file has every value.\n\n").into_bytes()
        } else {
            Vec::new()
        };
        let (rows, columns) = if rank == 1 {
            (self.len, 1)
        } else {
            (self.shape[rank - 2] as usize, self.shape[rank - 1] as usize)
        };
        for header in [b" ".as_slice(), b"---"] {
            for _ in 0..columns {
                out.extend_from_slice(b"| ");
                out.extend_from_slice(header);
                out.push(b' ');
            }
            out.extend_from_slice(b"|\n");
        }
        for row in 0..rows {
            for col in 0..columns {
                out.extend_from_slice(b"| ");
                markdown_cell(&mut out, self.cell(row * columns + col).as_bytes());
                out.push(b' ');
            }
            out.extend_from_slice(b"|\n");
        }
        out
    }

    pub(crate) fn npy(&self) -> io::Result<Vec<u8>> {
        let itemsize = self.width * 4;
        let mut out = crate::event::npy_prefix(&self.dtype(), &self.shape, self.len * itemsize)?;
        for index in 0..self.len {
            let cell = self.cell(index);
            let end = out.len() + itemsize;
            for ch in cell.chars() {
                out.extend_from_slice(&(ch as u32).to_le_bytes());
            }
            out.resize(end, 0);
        }
        Ok(out)
    }
}

fn markdown_cell(out: &mut Vec<u8>, cell: &[u8]) {
    let mut start = 0;
    for (index, &byte) in cell.iter().enumerate() {
        match byte {
            b'|' => {
                out.extend_from_slice(&cell[start..index]);
                out.extend_from_slice(b"\\|");
                start = index + 1;
            }
            b'\n' => {
                let end = if index > start && cell[index - 1] == b'\r' {
                    index - 1
                } else {
                    index
                };
                out.extend_from_slice(&cell[start..end]);
                out.extend_from_slice(b"<br>");
                start = index + 1;
            }
            _ => {}
        }
    }
    out.extend_from_slice(&cell[start..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_npy_keeps_cell_boundaries_and_markdown_escapes_table_cells() {
        let cells: [&[u8]; 4] = [b"line\r\nbreak", b"a|b", b"\xff\0", "😀".as_bytes()];
        let array = Strings::new(vec![2, 2], cells.to_vec(), &mut 1024).unwrap();
        assert_eq!(
            array.markdown(),
            b"|   |   |\n| --- | --- |\n| line<br>break | a\\|b |\n| \xef\xbf\xbd\0 | \xf0\x9f\x98\x80 |\n"
        );
        let npy = array.npy().unwrap();
        let prefix = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
        let stride = 44;
        assert_eq!(npy.len() - prefix, 4 * stride);
        assert_eq!(&npy[prefix + 2 * stride..][..8], b"\xfd\xff\0\0\0\0\0\0");
        assert_eq!(&npy[prefix + 3 * stride..][..4], b"\0\xf6\x01\0");
    }
}
