//! Diagnostics on stderr and in an optional log file, in the format of the Python mount.

use std::fs::File;
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::ValueEnum;
use log::{Level, LevelFilter, Log, Metadata, Record};

/// Target of messages that a background mount still shows on the terminal.
pub(crate) const NOTICE: &str = "tboardfs::notice";

/// The Python mount's log levels; the Rust mount emits no SUCCESS or CRITICAL messages.
#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum LogLevel {
    Trace,
    Debug,
    Info,
    Success,
    Warning,
    Error,
    Critical,
}

impl LogLevel {
    fn filter(self) -> LevelFilter {
        match self {
            Self::Trace => LevelFilter::Trace,
            Self::Debug => LevelFilter::Debug,
            Self::Info => LevelFilter::Info,
            Self::Success | Self::Warning => LevelFilter::Warn,
            Self::Error => LevelFilter::Error,
            Self::Critical => LevelFilter::Off,
        }
    }
}

struct Logger {
    file: Option<Mutex<File>>,
    foreground: bool,
}

impl Log for Logger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let line = format!(
            "{} | {} | {}\n",
            timestamp(),
            name(record.level()),
            record.args()
        );
        if self.foreground || record.level() <= Level::Warn || record.target() == NOTICE {
            let _ = io::stderr().write_all(line.as_bytes());
        }
        if let Some(file) = &self.file {
            let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = file.write_all(line.as_bytes());
        }
    }

    fn flush(&self) {}
}

/// Installs the process logger.
///
/// A background mount shows only warnings, errors and notices on the terminal, and the
/// terminal stops receiving them once the mount detaches. The log file receives every
/// message at or above `level`.
pub(crate) fn init(level: LogLevel, logfile: Option<&Path>, foreground: bool) -> io::Result<()> {
    let file = logfile
        .map(|path| File::options().create(true).append(true).open(path))
        .transpose()
        .map_err(|err| io::Error::new(err.kind(), format!("opening the log file: {err}")))?;
    let logger = Logger {
        file: file.map(Mutex::new),
        foreground,
    };
    log::set_boxed_logger(Box::new(logger)).map_err(io::Error::other)?;
    log::set_max_level(level.filter());
    Ok(())
}

fn name(level: Level) -> &'static str {
    match level {
        Level::Error => "ERROR",
        Level::Warn => "WARNING",
        Level::Info => "INFO",
        Level::Debug => "DEBUG",
        Level::Trace => "TRACE",
    }
}

fn timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = now.as_secs() as libc::time_t;
    let mut tm = MaybeUninit::<libc::tm>::uninit();
    // SAFETY: both pointers are valid for the call, and localtime_r initializes `tm` when
    // it returns a non-null pointer.
    let tm = unsafe {
        if libc::localtime_r(&seconds, tm.as_mut_ptr()).is_null() {
            return format!("@{}.{:03}", now.as_secs(), now.subsec_millis());
        }
        tm.assume_init()
    };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        now.subsec_millis()
    )
}
