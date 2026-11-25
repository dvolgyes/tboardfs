use std::fs::File;
use std::io::{self, BufReader, Read};
use std::ops::Range;
use std::os::unix::fs::FileExt;

use rayon::prelude::*;

const HEADER_BYTES: u64 = 12;
const TRAILER_BYTES: u64 = 4;
const MAX_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;
const BATCH_BYTES: u64 = 8 * 1024 * 1024;
const BATCH_FRAMES: usize = 4096;
const DECODE_BYTES: usize = 1024 * 1024;

pub(crate) struct Frame<'a> {
    pub offset: u64,
    pub data: &'a [u8],
}

struct FrameMeta {
    offset: u64,
    range: Range<usize>,
    expected_crc: u32,
}

impl FrameMeta {
    fn validate<'a>(&self, batch: &'a [u8]) -> io::Result<Frame<'a>> {
        let data = &batch[self.range.clone()];
        if masked_crc(data) != self.expected_crc {
            return Err(frame_error(
                io::ErrorKind::InvalidData,
                self.offset,
                "payload CRC mismatch",
            ));
        }
        Ok(Frame {
            offset: self.offset,
            data,
        })
    }
}

pub(crate) struct Batch<'a> {
    data: &'a [u8],
    frames: &'a [FrameMeta],
}

impl<'a> Batch<'a> {
    /// Bound the input behind queued decode results, with one exception for a large frame.
    pub(crate) fn decode<T: Send>(
        self,
        pool: &rayon::ThreadPool,
        decode: impl Fn(Frame<'a>) -> io::Result<T> + Send + Sync,
        mut consume: impl FnMut(T) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut frames = self.frames;
        while let Some(first) = frames.first() {
            let end = first.range.start + DECODE_BYTES;
            let count = frames
                .partition_point(|frame| frame.range.end <= end)
                .max(1);
            let (chunk, rest) = frames.split_at(count);
            let decoded: Vec<_> = pool.install(|| {
                chunk
                    .par_iter()
                    .map(|frame| decode(frame.validate(self.data)?))
                    .collect()
            });
            for value in decoded {
                consume(value?)?;
            }
            frames = rest;
        }
        Ok(())
    }
}

struct PositionalReader<'a> {
    file: &'a File,
    offset: u64,
}

impl Read for PositionalReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let count = self.file.read_at(buf, self.offset)?;
        self.offset += count as u64;
        Ok(count)
    }
}

fn masked_crc(data: &[u8]) -> u32 {
    crc32c::crc32c(data)
        .rotate_right(15)
        .wrapping_add(0xa282_ead8)
}

fn frame_error(kind: io::ErrorKind, offset: u64, message: &str) -> io::Error {
    io::Error::new(kind, format!("TFRecord at byte {offset}: {message}"))
}

fn read_part(reader: &mut impl Read, bytes: &mut [u8], offset: u64, part: &str) -> io::Result<()> {
    reader.read_exact(bytes).map_err(|err| {
        let message = if err.kind() == io::ErrorKind::UnexpectedEof {
            format!("truncated {part}")
        } else {
            format!("reading {part}: {err}")
        };
        frame_error(err.kind(), offset, &message)
    })
}

fn read_frame(
    reader: &mut impl Read,
    offset: u64,
    remaining: u64,
    data: &mut Vec<u8>,
    start: usize,
) -> io::Result<FrameMeta> {
    let mut length = [0; 8];
    let mut crc = [0; 4];
    read_part(reader, &mut length, offset, "length")?;
    read_part(reader, &mut crc, offset, "length CRC")?;
    if masked_crc(&length) != u32::from_le_bytes(crc) {
        return Err(frame_error(
            io::ErrorKind::InvalidData,
            offset,
            "length CRC mismatch",
        ));
    }

    let size = u64::from_le_bytes(length);
    if size > MAX_PAYLOAD_BYTES {
        return Err(frame_error(
            io::ErrorKind::InvalidData,
            offset,
            "payload exceeds 64 MiB",
        ));
    }
    if remaining < HEADER_BYTES + size {
        return Err(frame_error(
            io::ErrorKind::UnexpectedEof,
            offset,
            "truncated payload",
        ));
    }
    if remaining < HEADER_BYTES + size + TRAILER_BYTES {
        return Err(frame_error(
            io::ErrorKind::UnexpectedEof,
            offset,
            "truncated payload CRC",
        ));
    }

    let range = start..start + size as usize;
    if data.len() < range.end {
        data.resize(range.end, 0);
    }
    read_part(reader, &mut data[range.clone()], offset, "payload")?;
    read_part(reader, &mut crc, offset, "payload CRC")?;
    Ok(FrameMeta {
        offset,
        range,
        expected_crc: u32::from_le_bytes(crc),
    })
}

pub(crate) fn scan(
    file: &File,
    len: u64,
    mut consume: impl FnMut(Batch<'_>) -> io::Result<()>,
) -> io::Result<()> {
    let source = PositionalReader { file, offset: 0 }.take(len);
    let mut reader = BufReader::with_capacity(64 * 1024, source);
    let mut offset = 0;
    let mut data = Vec::new();
    let mut frames = Vec::new();
    while offset < len {
        let start = offset;
        let mut used = 0;
        let mut framing = Ok(());
        while offset < len && offset - start < BATCH_BYTES && frames.len() < BATCH_FRAMES {
            match read_frame(&mut reader, offset, len - offset, &mut data, used) {
                Ok(frame) => {
                    offset += HEADER_BYTES + frame.range.len() as u64 + TRAILER_BYTES;
                    used = frame.range.end;
                    frames.push(frame);
                }
                Err(err) => {
                    framing = Err(err);
                    break;
                }
            }
        }
        if !frames.is_empty() {
            consume(Batch {
                data: &data,
                frames: &frames,
            })?;
            frames.clear();
        }
        framing?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{OpenOptions, remove_file};
    use std::io::{Seek, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn input(bytes: &[u8]) -> File {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "tboardfs-record-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    remove_file(path).unwrap();
                    file.write_all(bytes).unwrap();
                    return file;
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("creating test file: {err}"),
            }
        }
    }

    fn pool() -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
    }

    fn header(size: u64) -> Vec<u8> {
        let length = size.to_le_bytes();
        let mut bytes = length.to_vec();
        bytes.extend_from_slice(&masked_crc(&length).to_le_bytes());
        bytes
    }

    fn frame(data: &[u8]) -> Vec<u8> {
        let mut bytes = header(data.len() as u64);
        bytes.extend_from_slice(data);
        bytes.extend_from_slice(&masked_crc(data).to_le_bytes());
        bytes
    }

    fn scan_frames<T: Send>(
        file: &File,
        len: u64,
        pool: &rayon::ThreadPool,
        decode: impl Fn(Frame<'_>) -> io::Result<T> + Send + Sync,
        mut consume: impl FnMut(T) -> io::Result<()>,
    ) -> io::Result<()> {
        scan(file, len, |batch| batch.decode(pool, &decode, &mut consume))
    }

    fn bad_input(bytes: &[u8], len: u64, kind: io::ErrorKind, offset: u64, reason: &str) {
        let err = scan_frames(&input(bytes), len, &pool(), |_| Ok(()), |_| Ok(())).unwrap_err();
        assert_eq!(err.kind(), kind);
        assert_eq!(
            err.to_string(),
            format!("TFRecord at byte {offset}: {reason}")
        );
    }

    #[test]
    fn ordered_snapshot_preserves_file_position() {
        let count = BATCH_FRAMES + 9;
        let mut bytes = Vec::new();
        for n in 0..count as u32 {
            bytes.extend(frame(&n.to_le_bytes()));
        }
        let len = bytes.len() as u64;
        bytes.extend(frame(b"ignored"));
        let mut file = input(&bytes);
        let mut seen = 0;
        scan_frames(
            &file,
            len,
            &pool(),
            |frame| {
                assert!(rayon::current_thread_index().is_some());
                Ok((
                    frame.offset,
                    u32::from_le_bytes(frame.data.try_into().unwrap()),
                ))
            },
            |(offset, n)| {
                assert_eq!(offset, seen as u64 * (HEADER_BYTES + 4 + TRAILER_BYTES));
                assert_eq!(n, seen as u32);
                seen += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, count);
        assert_eq!(file.stream_position().unwrap(), bytes.len() as u64);
        scan_frames(
            &file,
            0,
            &pool(),
            |_| Ok(()),
            |_| panic!("empty snapshot decoded a frame"),
        )
        .unwrap();
    }

    #[test]
    fn large_frame_keeps_its_payload_when_the_scan_continues() {
        let large = vec![0xa7; BATCH_BYTES as usize + 9];
        let expected = [b"before".as_slice(), &large, b"after"];
        let bytes: Vec<_> = expected.iter().flat_map(|data| frame(data)).collect();
        let mut seen = 0;
        let mut offset = 0;
        let pool = pool();
        scan(&input(&bytes), bytes.len() as u64, |batch| {
            batch.decode(&pool, Ok, |frame| {
                assert_eq!(frame.offset, offset);
                assert_eq!(frame.data, expected[seen]);
                offset += HEADER_BYTES + frame.data.len() as u64 + TRAILER_BYTES;
                seen += 1;
                Ok(())
            })
        })
        .unwrap();
        assert_eq!(seen, expected.len());
    }

    #[test]
    fn consumes_decoded_frames_before_queueing_more_input() {
        let payload = [0x29; DECODE_BYTES / 16];
        let count = 64;
        let bytes = frame(&payload).repeat(count);
        let queued = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let mut seen = 0;
        scan_frames(
            &input(&bytes),
            bytes.len() as u64,
            &pool(),
            |frame| {
                let len = frame.data.len();
                let total = queued.fetch_add(len, Ordering::Relaxed) + len;
                peak.fetch_max(total, Ordering::Relaxed);
                Ok((frame.offset, len))
            },
            |(offset, len)| {
                assert_eq!(offset as usize, seen * (payload.len() + 16));
                queued.fetch_sub(len, Ordering::Relaxed);
                seen += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, count);
        assert!(peak.into_inner() <= DECODE_BYTES);
    }

    #[test]
    fn rejects_bad_length_crc_before_using_length() {
        let mut bytes = frame(b"first");
        let offset = bytes.len();
        bytes.extend(header(u64::MAX));
        bytes[offset + 8] ^= 1;
        bad_input(
            &bytes,
            bytes.len() as u64,
            io::ErrorKind::InvalidData,
            offset as u64,
            "length CRC mismatch",
        );
    }

    #[test]
    fn rejects_bad_payload_crc_before_decode() {
        let mut bytes = frame(b"payload");
        bytes[HEADER_BYTES as usize] ^= 1;
        let err = scan_frames(
            &input(&bytes),
            bytes.len() as u64,
            &pool(),
            |_| -> io::Result<()> { panic!("invalid frame reached decode") },
            |_| panic!("invalid frame reached consume"),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(err.to_string(), "TFRecord at byte 0: payload CRC mismatch");
    }

    #[test]
    fn rejects_truncated_frames_in_snapshot_or_on_disk() {
        let bytes = frame(b"abc");
        for (cut, reason) in [
            (7, "length"),
            (10, "length CRC"),
            (14, "payload"),
            (18, "payload CRC"),
        ] {
            let message = format!("truncated {reason}");
            bad_input(
                &bytes,
                cut as u64,
                io::ErrorKind::UnexpectedEof,
                0,
                &message,
            );
            bad_input(
                &bytes[..cut],
                bytes.len() as u64,
                io::ErrorKind::UnexpectedEof,
                0,
                &message,
            );
        }
    }
    #[test]
    fn rejects_huge_declared_record() {
        let bytes = header(u64::MAX);
        bad_input(
            &bytes,
            bytes.len() as u64,
            io::ErrorKind::InvalidData,
            0,
            "payload exceeds 64 MiB",
        );
    }
}
