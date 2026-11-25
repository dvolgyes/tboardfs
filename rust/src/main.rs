mod custom_scalars;
mod disk_index;
mod embedded_archive;
mod embedded_native;
mod event;
mod graph_proto;
mod histogram;
mod hparams;
mod keras_graph;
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

use clap::{Parser, ValueEnum};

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
    version,
    about = "Mount a read-only snapshot of TensorBoard logs (Linux, foreground)"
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

fn run(args: Args) -> io::Result<()> {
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
    mount::mount(
        root,
        &mountpoint,
        args.index_workers.into(),
        options,
        refresh,
        !args.no_passthrough,
        disk_index,
    )
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("tboardfs-rust: {err}");
            ExitCode::FAILURE
        }
    }
}
