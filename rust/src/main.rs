mod custom_scalars;
mod detach;
mod disk_index;
mod embedded_archive;
mod embedded_native;
mod event;
mod float_text;
#[cfg(test)]
mod fuzz;
mod graph_proto;
mod histogram;
mod hparams;
mod keras_graph;
mod logging;
mod mesh;
mod mount;
mod name;
mod open3d;
mod pr_curve;
mod profile_text;
mod record;
mod run_metadata;
mod scalar;
mod source;
mod table;
mod tensor;
mod text;
mod view;
mod visual;

use std::io;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

use clap::error::ErrorKind;
use clap::{CommandFactory, Parser, ValueEnum};

use crate::detach::Detached;
use crate::logging::LogLevel;
use crate::table::Format;

#[derive(Clone)]
struct Formats(Vec<Format>);

impl FromStr for Formats {
    type Err = String;

    fn from_str(list: &str) -> Result<Self, Self::Err> {
        let mut formats = Vec::new();
        for name in list
            .split(',')
            .map(|name| name.trim().trim_start_matches('.'))
        {
            if name.is_empty() {
                continue;
            }
            let format = Format::from_str(name, true)?;
            if !formats.contains(&format) {
                formats.push(format);
            }
        }
        Ok(Self(formats))
    }
}

#[derive(Parser)]
#[command(
    name = "tboardfs",
    version = concat!(env!("CARGO_PKG_VERSION"), " (rust backend)"),
    about = "Mount a read-only snapshot of TensorBoard logs (Linux)"
)]
struct Args {
    source: PathBuf,
    mountpoint: PathBuf,
    #[arg(short = 'j', long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
    index_workers: u8,
    #[arg(
        long,
        help = "Build and reuse verified event indexes in the disk cache"
    )]
    disk_index: bool,
    #[arg(
        long,
        default_value_t = 2048,
        requires = "disk_index",
        value_parser = clap::value_parser!(u64).range(1..=17_592_186_044_415),
        help = "Disk budget for persistent indexes in MiB"
    )]
    disk_index_size_mb: u64,
    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u8).range(1..=20))]
    step_digits: u8,
    #[arg(short, long, help = "Include exact TFRecord frames under raw/")]
    raw: bool,
    #[arg(long, help = "Omit ordinary source files from the mount")]
    no_passthrough: bool,
    #[arg(
        short = 'S',
        long,
        default_value = "json,tsv",
        value_name = "LIST",
        help = "Replace formats for scalar tables: json,tsv,csv,npz"
    )]
    scalar_format: Formats,
    #[arg(
        short = 'H',
        long,
        default_value = "json,tsv,npz",
        value_name = "LIST",
        help = "Replace formats for histograms and distributions: json,tsv,csv,npz"
    )]
    histogram_format: Formats,
    #[arg(short = 'P', long, help = "Include original PR curve arrays as NPY")]
    pr_curve_npy: bool,
    #[arg(
        short = 'E',
        long,
        overrides_with = "no_epoch_breakdown",
        help = "Include epoch views (default)"
    )]
    epoch_breakdown: bool,
    #[arg(
        short = 'e',
        long,
        overrides_with = "epoch_breakdown",
        help = "Omit epoch views; keep canonical epoch columns"
    )]
    no_epoch_breakdown: bool,
    #[arg(long, default_value = "150", value_parser = scan_age, help = "Seconds between local scans for new sources; inf disables rescans")]
    refresh_age_seconds: ScanAge,
    #[arg(long, default_value = "120", value_parser = check_age, help = "Seconds between checks of known logfiles")]
    source_check_seconds: Duration,
    #[arg(
        long,
        value_name = "MB",
        help = "Accepted for the Python mount; rendered files stay in the Rust tree"
    )]
    cache_size_mb: Option<u64>,
    #[arg(
        long,
        overrides_with = "background",
        help = "Stay attached to the terminal"
    )]
    foreground: bool,
    #[arg(
        long,
        overrides_with = "foreground",
        help = "Detach once the mount is ready (default)"
    )]
    background: bool,
    #[arg(
        long,
        overrides_with = "user_owner",
        help = "Show root as the owner of every file and directory (default)"
    )]
    root_owner: bool,
    #[arg(
        long,
        overrides_with = "root_owner",
        help = "Show the mounting user as the owner"
    )]
    user_owner: bool,
    #[arg(long, value_name = "FILE", help = "Append diagnostics to FILE")]
    logfile: Option<PathBuf>,
    #[arg(short, long, help = "Hide the disk index recommendation")]
    quiet: bool,
    #[arg(long, value_enum, ignore_case = true, default_value_t = LogLevel::Info)]
    loglevel: LogLevel,
    #[arg(
        long,
        value_enum,
        ignore_case = true,
        default_value_t = Backend::Auto,
        help = "Mount implementation; auto uses rust when the installed wheel bundles it"
    )]
    backend: Backend,
}

/// The mounts that the tboardfs command can run; this binary is the Rust one.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Backend {
    Auto,
    Python,
    Rust,
}

#[derive(Clone)]
struct ScanAge(Option<Duration>);

fn scan_age(value: &str) -> Result<ScanAge, String> {
    if value.eq_ignore_ascii_case("inf") {
        Ok(ScanAge(None))
    } else {
        check_age(value).map(|age| ScanAge(Some(age)))
    }
}

fn check_age(value: &str) -> Result<Duration, String> {
    value
        .parse::<f64>()
        .ok()
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .ok_or_else(|| "expected a finite, nonnegative number of seconds".into())
}

fn start(args: Args, detached: &mut Option<Detached>) -> io::Result<()> {
    if !args.foreground {
        *detached = Some(detach::detach()?);
    }
    run(args, || detached.as_mut().map_or(Ok(()), Detached::ready))
}

fn run(args: Args, ready: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    let source = args.source.canonicalize()?;
    let mountpoint = args.mountpoint.canonicalize()?;
    if source.starts_with(&mountpoint) || mountpoint.starts_with(&source) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "source and mount point must not overlap",
        ));
    }
    if mountpoint.read_dir()?.next().transpose()?.is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "mount point must be empty",
        ));
    }
    log::info!("mounting {} at {}", source.display(), mountpoint.display());
    let mut root = source::Root::new(&source, &mountpoint)?;
    let disk_index = if args.disk_index {
        let cache = disk_index::DiskIndex::open(
            &source,
            &mountpoint,
            args.disk_index_size_mb * (1024 * 1024),
        )?;
        root.exclude(cache.directory())?;
        Some(cache)
    } else {
        None
    };
    let mut scalars = args.scalar_format.0;
    if scalars.is_empty() {
        scalars.extend([Format::Json, Format::Tsv]);
    }
    let mut histograms = args.histogram_format.0;
    if histograms.is_empty() {
        histograms.extend([Format::Json, Format::Tsv, Format::Npz]);
    }
    let options = view::Options {
        raw: args.raw,
        scalars,
        step_digits: args.step_digits.into(),
        histograms,
        pr_curve_npy: args.pr_curve_npy,
        epoch_breakdown: !args.no_epoch_breakdown,
    };
    let refresh = mount::Refresh {
        scan: args.refresh_age_seconds.0,
        check: args.source_check_seconds,
    };
    let owner = if args.user_owner {
        (
            rustix::process::geteuid().as_raw(),
            rustix::process::getegid().as_raw(),
        )
    } else {
        (0, 0)
    };
    let settings = mount::Settings {
        workers: args.index_workers.into(),
        options,
        refresh,
        passthrough: !args.no_passthrough,
        owner,
    };
    mount::mount(root, &mountpoint, settings, disk_index, ready)
}

fn main() -> ExitCode {
    let args = Args::parse();
    if args.backend == Backend::Python {
        Args::command()
            .error(
                ErrorKind::InvalidValue,
                "the Rust mount cannot run the Python backend; use the tboardfs command",
            )
            .exit();
    }
    if let Err(err) = logging::init(args.loglevel, args.logfile.as_deref(), args.foreground) {
        eprintln!("tboardfs-rust: {err}");
        return ExitCode::FAILURE;
    }
    if args.cache_size_mb.is_some() {
        log::warn!(
            "--cache-size-mb has no effect: the Rust mount keeps rendered files in its tree"
        );
    }
    if !args.disk_index && !args.quiet {
        log::info!(
            target: logging::NOTICE,
            "Use --disk-index to reuse verified indexes and significantly speed up indexing on later mounts."
        );
    }
    let mut detached = None;
    match start(args, &mut detached) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            if log::log_enabled!(log::Level::Error) {
                log::error!("{err}");
            } else {
                eprintln!("tboardfs-rust: {err}");
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, Parser};

    use super::{Args, LogLevel};

    fn parse(options: &[&str]) -> Args {
        let words = ["tboardfs-rust"]
            .iter()
            .chain(options)
            .chain(&["src", "mnt"]);
        Args::try_parse_from(words).expect("valid arguments")
    }

    #[test]
    fn defaults_match_the_python_mount() {
        let args = parse(&[]);
        assert!(!args.foreground);
        assert!(!args.user_owner);
        assert!(!args.quiet);
        assert!(args.logfile.is_none() && args.cache_size_mb.is_none());
        assert!(matches!(args.loglevel, LogLevel::Info));
    }

    #[test]
    fn last_mode_and_owner_flags_win() {
        let args = parse(&[
            "--background",
            "--foreground",
            "--root-owner",
            "--user-owner",
        ]);
        assert!(args.foreground && args.user_owner);
        let args = parse(&[
            "--foreground",
            "--background",
            "--user-owner",
            "--root-owner",
        ]);
        assert!(!args.foreground && !args.user_owner);
    }

    #[test]
    fn python_logging_and_cache_options_parse() {
        let args = parse(&[
            "--cache-size-mb",
            "0",
            "--logfile",
            "mount.log",
            "-q",
            "--loglevel",
            "WARNING",
        ]);
        assert_eq!(args.cache_size_mb, Some(0));
        assert!(args.quiet);
        assert!(matches!(args.loglevel, LogLevel::Warning));
    }

    #[test]
    fn version_names_the_command_and_the_backend() {
        let version = Args::command().render_version();
        let expected = format!("tboardfs {} (rust backend)\n", env!("CARGO_PKG_VERSION"));
        assert_eq!(version, expected);
    }
}
