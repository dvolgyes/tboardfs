mod event;
mod mount;
mod record;
mod source;
mod view;

use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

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
    #[arg(short, long, help = "Include exact TFRecord frames under raw/")]
    raw: bool,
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
    let root = source::Root::new(&source)?;
    mount::mount(root, &mountpoint, args.index_workers.into(), args.raw)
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
