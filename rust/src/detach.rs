//! Background mode: the terminal waits until the mount is ready, as with `fuse_daemonize`.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::process;

use rustix::fd::OwnedFd;

/// The child side of a detached mount, which reports readiness to the waiting parent.
pub(crate) struct Detached(Option<File>);

/// Forks the process; the parent exits 0 once the child reports a ready mount, or 1.
///
/// The child starts a new session and returns. It must call [`Detached::ready`] after
/// the mount exists, and the parent's exit status is 1 if the child exits first.
/// Forking requires a single thread, so the check refuses a process with more.
pub(crate) fn detach() -> io::Result<Detached> {
    if fs::read_dir("/proc/self/task")?.count() != 1 {
        return Err(io::Error::other(
            "background mode must fork before the process starts threads",
        ));
    }
    let (reader, writer) = rustix::pipe::pipe()?;
    // SAFETY: the process has one thread, so the child gets a consistent copy of it.
    match unsafe { libc::fork() } {
        -1 => Err(io::Error::last_os_error()),
        0 => {
            drop(reader);
            rustix::process::setsid()?;
            Ok(Detached(Some(File::from(writer))))
        }
        _ => {
            drop(writer);
            let mut ready = [0u8; 1];
            let code = match File::from(reader).read_exact(&mut ready) {
                Ok(()) => 0,
                Err(_) => 1,
            };
            process::exit(code)
        }
    }
}

impl Detached {
    /// Releases the terminal and the working directory, then lets the parent exit.
    pub(crate) fn ready(&mut self) -> io::Result<()> {
        let Some(mut parent) = self.0.take() else {
            return Ok(());
        };
        std::env::set_current_dir("/")?;
        let null: OwnedFd = File::options()
            .read(true)
            .write(true)
            .open("/dev/null")?
            .into();
        rustix::stdio::dup2_stdin(&null)?;
        rustix::stdio::dup2_stdout(&null)?;
        rustix::stdio::dup2_stderr(&null)?;
        parent.write_all(&[0])
    }
}
