use std::fs::File;
use std::io::{self, BufReader, Read};
use std::os::unix::fs::FileExt;

use rayon::prelude::*;

const HEADER_BYTES: u64 = 12;
const TRAILER_BYTES: u64 = 4;
const MAX_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;
const BATCH_BYTES: u64 = 8 * 1024 * 1024;
const BATCH_FRAMES: usize = 4096;

pub(crate) struct Frame {
    pub offset: u64,
    pub data: Vec<u8>,
    expected_crc: u32,
}

impl Frame {
    pub(crate) fn validate(&self) -> io::Result<()> {
        if masked_crc(&self.data) != self.expected_crc {
            return Err(frame_error(
                io::ErrorKind::InvalidData,
                self.offset,
                "payload CRC mismatch",
            ));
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

fn read_frame(reader: &mut impl Read, offset: u64, remaining: u64) -> io::Result<Frame> {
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

    let mut data = vec![0; size as usize];
    read_part(reader, &mut data, offset, "payload")?;
    read_part(reader, &mut crc, offset, "payload CRC")?;
    Ok(Frame {
        offset,
        data,
        expected_crc: u32::from_le_bytes(crc),
    })
}

pub(crate) fn scan<T: Send>(
    file: &File,
    len: u64,
    pool: &rayon::ThreadPool,
    decode: impl Fn(Frame) -> io::Result<T> + Send + Sync,
    mut consume: impl FnMut(T) -> io::Result<()>,
) -> io::Result<()> {
    let source = PositionalReader { file, offset: 0 }.take(len);
    let mut reader = BufReader::with_capacity(64 * 1024, source);
    let mut offset = 0;
    let mut frames = Vec::new();
    let mut decoded = Vec::new();
    while offset < len {
        let start = offset;
        let mut framing = Ok(());
        while offset < len && offset - start < BATCH_BYTES && frames.len() < BATCH_FRAMES {
            match read_frame(&mut reader, offset, len - offset) {
                Ok(frame) => {
                    offset += HEADER_BYTES + frame.data.len() as u64 + TRAILER_BYTES;
                    frames.push(frame);
                }
                Err(err) => {
                    framing = Err(err);
                    break;
                }
            }
        }
        if !frames.is_empty() {
            pool.install(|| {
                frames
                    .par_drain(..)
                    .map(|frame| {
                        frame.validate()?;
                        decode(frame)
                    })
                    .collect_into_vec(&mut decoded);
            });
            for value in decoded.drain(..) {
                consume(value?)?;
            }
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

    fn bad_input(bytes: &[u8], len: u64, kind: io::ErrorKind, offset: u64, reason: &str) {
        let err = scan(&input(bytes), len, &pool(), |_| Ok(()), |_| Ok(())).unwrap_err();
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
        scan(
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
        scan(
            &file,
            0,
            &pool(),
            |_| Ok(()),
            |_| panic!("empty snapshot decoded a frame"),
        )
        .unwrap();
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
        let err = scan(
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
