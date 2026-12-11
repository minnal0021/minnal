//! Raising the process's open-file limit when a database opens.
//!
//! A database holds many files open for as long as it runs: each namespace
//! keeps one L1 file and one value-log segment per bucket (16 with the default
//! 8 buckets, even when empty), and up to 32 older segments per bucket once it
//! has data. A fresh API server, with only its system namespaces, held 142
//! descriptors; one semantic store added 112 more. The default *soft* limit is
//! 256 on macOS and usually 1024 on Linux, so the engine ran out of descriptors
//! on a Mac at its first semantic store.
//!
//! The soft limit is only a default: a process may raise it up to its hard
//! limit without privileges. So the first database to open in a process raises
//! it as far as the system allows, once. Only the soft limit moves, and never
//! down: a limit set higher before the open (`ulimit -n`) is kept.

use std::io;

use log::{info, warn};

/// Raise the open-file soft limit to the hard limit (on macOS, at most the
/// kernel's per-process maximum), once per process. A failure is logged, not
/// returned: the database may still fit under the current limit.
pub(crate) fn raise_open_file_limit() {
    static RAISED: parking_lot::Once = parking_lot::Once::new();
    RAISED.call_once(|| match raise() {
        Ok(limit) if limit.after > limit.before => {
            info!("raised the open-file limit from {} to {}", limit.before, limit.after)
        }
        Ok(_) => {}
        Err(e) => warn!(
            "could not raise the open-file limit: {e}; a database with many stores may fail to open \
             files (raise it with `ulimit -n`)"
        ),
    });
}

/// The soft limit before and after [`raise`].
#[derive(Debug, PartialEq, Eq)]
struct LimitChange {
    before: libc::rlim_t,
    after: libc::rlim_t,
}

/// Set the soft limit to [`target`], unless it is already at least that.
fn raise() -> io::Result<LimitChange> {
    let mut limit = current()?;
    let before = limit.rlim_cur;
    let wanted = target(limit.rlim_max);
    if wanted <= before {
        return Ok(LimitChange { before, after: before });
    }
    limit.rlim_cur = wanted;
    // SAFETY: `limit` is a valid, initialised `rlimit` for the call to read.
    if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(LimitChange { before, after: wanted })
}

/// The process's open-file limits.
fn current() -> io::Result<libc::rlimit> {
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: `limit` is a valid `rlimit` for the call to write.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(limit)
}

/// The highest soft limit the system accepts, given the hard limit.
///
/// An unlimited hard limit cannot be the soft limit for open files: Linux
/// refuses one above `fs.nr_open` (1,048,576 by default), so that is used.
#[cfg(not(target_os = "macos"))]
fn target(hard: libc::rlim_t) -> libc::rlim_t {
    const LINUX_DEFAULT_NR_OPEN: libc::rlim_t = 1 << 20;
    if hard == libc::RLIM_INFINITY { LINUX_DEFAULT_NR_OPEN } else { hard }
}

/// The highest soft limit the system accepts, given the hard limit.
///
/// macOS reports an unlimited hard limit but refuses a soft limit above
/// `kern.maxfilesperproc` (`EINVAL`), so the target is the lower of the two.
/// If the sysctl cannot be read, `OPEN_MAX` (10,240) is accepted everywhere.
#[cfg(target_os = "macos")]
fn target(hard: libc::rlim_t) -> libc::rlim_t {
    const OPEN_MAX: libc::rlim_t = 10_240;
    let mut per_process: libc::c_int = 0;
    let mut size = std::mem::size_of::<libc::c_int>();
    // SAFETY: the name is NUL-terminated, and `per_process` / `size` describe a
    // buffer of exactly the size the sysctl writes.
    let read = unsafe {
        libc::sysctlbyname(
            c"kern.maxfilesperproc".as_ptr(),
            (&mut per_process as *mut libc::c_int).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    let ceiling = if read == 0 && per_process > 0 {
        per_process as libc::rlim_t
    } else {
        OPEN_MAX
    };
    hard.min(ceiling)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_soft_limit_is_raised_as_far_as_the_system_allows() {
        let before = current().unwrap();
        let change = raise().unwrap();
        let after = current().unwrap();

        assert_eq!(change.before, before.rlim_cur);
        assert_eq!(after.rlim_cur, change.after, "the reported limit is the one in force");
        assert_eq!(after.rlim_cur, before.rlim_cur.max(target(before.rlim_max)));
        assert_eq!(after.rlim_max, before.rlim_max, "the hard limit is never touched");
        // Raising again changes nothing.
        assert_eq!(
            raise().unwrap(),
            LimitChange {
                before: after.rlim_cur,
                after: after.rlim_cur
            }
        );
    }

    #[test]
    fn the_target_never_exceeds_a_finite_hard_limit() {
        assert_eq!(target(256), 256);
        assert!(target(libc::RLIM_INFINITY) < libc::RLIM_INFINITY);
    }
}
