use std::fs::File;
use std::io::{self, BufReader, Read};
use std::ops::Range;
use std::os::unix::fs::FileExt;

use rayon::prelude::*;

const HEADER_BYTES: u64 = 12;
const TRAILER_BYTES: u64 = 4;
const MAX_PAYLOAD_BYTES: u64 = 1 << 30;
const BATCH_BYTES: u64 = 8 * 1024 * 1024;
const BATCH_FRAMES: usize = 4096;
const DECODE_BYTES: usize = 1024 * 1024;

pub(crate) struct Frame<'a> {
    pub offset: u64,
    expected_crc: u32,
    pub data: &'a [u8],
}

impl Frame<'_> {
    pub(crate) fn crc(&self) -> u32 {
        self.expected_crc
    }

    pub(crate) fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            offset: self.offset,
            end: self.offset + HEADER_BYTES + self.data.len() as u64 + TRAILER_BYTES,
            expected_crc: self.expected_crc,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Checkpoint {
    offset: u64,
    pub end: u64,
    expected_crc: u32,
}

impl Checkpoint {
    /// Revalidate only the last frame of an assumed append-only prefix.
    pub(crate) fn matches(self, file: &File, len: u64) -> io::Result<bool> {
        if self.end > len {
            return Ok(false);
        }
        let remaining = self.end - self.offset;
        let mut reader = PositionalReader {
            file,
            offset: self.offset,
        }
        .take(remaining);
        let mut data = Vec::new();
        let result = read_frame(&mut reader, self.offset, remaining, &mut data, 0)
            .and_then(|meta| Ok(meta.validate(&data)?.checkpoint()));
        match result {
            Ok(actual) => Ok(actual.end == self.end && actual.expected_crc == self.expected_crc),
            Err(err) if is_tail(&err) => Ok(false),
            Err(err) => Err(err),
        }
    }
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
                "payload checksum mismatch",
            ));
        }
        Ok(Frame {
            offset: self.offset,
            expected_crc: self.expected_crc,
            data,
        })
    }
}

pub(crate) struct Batch<'a> {
    data: &'a [u8],
    frames: &'a [FrameMeta],
}

impl<'a> Batch<'a> {
    pub(crate) fn replay(
        self,
        mut consume: impl FnMut(Frame<'a>) -> io::Result<()>,
    ) -> io::Result<()> {
        for frame in self.frames {
            consume(frame.validate(self.data)?)?;
        }
        Ok(())
    }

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

#[derive(Debug)]
struct FramingError {
    offset: u64,
    message: String,
}

impl std::fmt::Display for FramingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TFRecord at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for FramingError {}

pub(crate) fn is_tail(err: &io::Error) -> bool {
    err.get_ref()
        .is_some_and(|cause| cause.is::<FramingError>())
}

/// Return where corrupt data starts and why, unless the error is an incomplete tail.
pub(crate) fn corruption(err: &io::Error) -> Option<(u64, &str)> {
    let cause = err.get_ref()?.downcast_ref::<FramingError>()?;
    (err.kind() == io::ErrorKind::InvalidData).then_some((cause.offset, cause.message.as_str()))
}

fn frame_error(kind: io::ErrorKind, offset: u64, message: &str) -> io::Error {
    io::Error::new(
        kind,
        FramingError {
            offset,
            message: message.to_owned(),
        },
    )
}

fn read_part(reader: &mut impl Read, bytes: &mut [u8], offset: u64, part: &str) -> io::Result<()> {
    reader.read_exact(bytes).map_err(|err| {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            frame_error(err.kind(), offset, &format!("truncated {part}"))
        } else {
            err
        }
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
            "length checksum mismatch",
        ));
    }

    let size = u64::from_le_bytes(length);
    if size > MAX_PAYLOAD_BYTES {
        return Err(frame_error(
            io::ErrorKind::InvalidData,
            offset,
            &format!("length {size} exceeds maximum {MAX_PAYLOAD_BYTES}"),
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

#[cfg(test)]
pub(crate) fn scan(
    file: &File,
    len: u64,
    consume: impl FnMut(Batch<'_>) -> io::Result<()>,
) -> io::Result<()> {
    scan_from(file, 0, len, consume)
}

/// Scan a snapshot ending at `len`, starting at a known frame boundary.
pub(crate) fn scan_from(
    file: &File,
    start: u64,
    len: u64,
    consume: impl FnMut(Batch<'_>) -> io::Result<()>,
) -> io::Result<()> {
    scan_with_checkpoint(file, start, len, || Ok(()), consume)
}

pub(crate) fn scan_with_checkpoint(
    file: &File,
    start: u64,
    len: u64,
    mut checkpoint: impl FnMut() -> io::Result<()>,
    mut consume: impl FnMut(Batch<'_>) -> io::Result<()>,
) -> io::Result<()> {
    let Some(remaining) = len.checked_sub(start) else {
        return Err(frame_error(
            io::ErrorKind::UnexpectedEof,
            start,
            "scan start exceeds snapshot length",
        ));
    };
    let source = PositionalReader {
        file,
        offset: start,
    }
    .take(remaining);
    let mut reader = BufReader::with_capacity(64 * 1024, source);
    let mut offset = start;
    let mut data = Vec::new();
    let mut frames = Vec::new();
    while offset < len {
        checkpoint()?;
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
        assert!(is_tail(&err));
    }

    fn checkpoint(file: &File, len: u64) -> Checkpoint {
        let mut result = None;
        scan(file, len, |batch| {
            batch.decode(
                &pool(),
                |frame| Ok(frame.checkpoint()),
                |checkpoint| {
                    result = Some(checkpoint);
                    Ok(())
                },
            )
        })
        .unwrap();
        result.unwrap()
    }

    #[test]
    fn scan_from_resumes_without_reading_earlier_corruption() {
        let mut bytes = frame(b"earlier");
        let boundary = bytes.len() as u64;
        bytes.extend(frame(b"checkpoint"));
        bytes.extend(frame(b"appended"));
        let file = input(&bytes);
        let point = checkpoint(&file, boundary + frame(b"checkpoint").len() as u64);
        assert_eq!(point.end, boundary + frame(b"checkpoint").len() as u64);

        file.write_at(b"x", HEADER_BYTES).unwrap();
        let mut seen = Vec::new();
        scan_from(&file, point.end, bytes.len() as u64, |batch| {
            batch.decode(&pool(), Ok, |frame| {
                seen.push(frame.data.to_vec());
                Ok(())
            })
        })
        .unwrap();
        assert_eq!(seen, [b"appended".to_vec()]);
    }

    #[test]
    fn checkpoint_rejects_replaced_crc_valid_frame() {
        let original = frame(b"original");
        let file = input(&original);
        let point = checkpoint(&file, original.len() as u64);
        let replacement = frame(b"replaced");
        assert_eq!(replacement.len(), original.len());
        file.write_at(&replacement, 0).unwrap();
        assert!(!point.matches(&file, replacement.len() as u64).unwrap());
    }

    #[test]
    fn checkpoint_matches_its_validated_frame() {
        let bytes = frame(b"checkpoint");
        let file = input(&bytes);
        let point = checkpoint(&file, bytes.len() as u64);
        assert!(point.matches(&file, bytes.len() as u64).unwrap());
        assert!(!point.matches(&file, bytes.len() as u64 - 1).unwrap());
    }

    #[test]
    fn scan_delivers_valid_prefix_before_bad_crc_or_incomplete_tail() {
        let good = frame(b"valid");
        let mut bad_crc = frame(b"bad");
        bad_crc[HEADER_BYTES as usize] ^= 1;
        let incomplete = frame(b"tail");
        for tail in [&bad_crc[..], &incomplete[..incomplete.len() - 1]] {
            let mut bytes = good.clone();
            bytes.extend_from_slice(tail);
            let mut seen = Vec::new();
            let err = scan(&input(&bytes), bytes.len() as u64, |batch| {
                batch.decode(&pool(), Ok, |frame| {
                    seen.push(frame.data.to_vec());
                    Ok(())
                })
            })
            .unwrap_err();
            assert_eq!(seen, [b"valid".to_vec()]);
            assert!(is_tail(&err));
        }
    }

    #[test]
    fn consumer_errors_are_not_mistaken_for_framing_errors() {
        let bytes = frame(b"valid");
        let err = scan(&input(&bytes), bytes.len() as u64, |_| {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "consumer failed",
            ))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!is_tail(&err));
    }

    #[test]
    fn strict_framing_errors_have_distinct_provenance() {
        let mut bad = frame(b"payload");
        bad[HEADER_BYTES as usize] ^= 1;
        let err = scan(&input(&bad), bad.len() as u64, |batch| {
            batch.decode(&pool(), Ok, |_| Ok(()))
        })
        .unwrap_err();
        assert!(is_tail(&err));
        let consumer = io::Error::new(io::ErrorKind::UnexpectedEof, "renderer EOF");
        assert!(!is_tail(&consumer));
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
            "length checksum mismatch",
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
        assert_eq!(
            err.to_string(),
            "TFRecord at byte 0: payload checksum mismatch"
        );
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
            "length 18446744073709551615 exceeds maximum 1073741824",
        );
    }
}
