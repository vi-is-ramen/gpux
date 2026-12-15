//! Small internal helpers.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Mutex, MutexGuard, PoisonError},
};

use crate::error::{Error, ErrorKind, Result};

/// Locks a mutex, ignoring poisoning (gpux never leaves data half-updated).
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `f`, converting a panic into [`ErrorKind::Backend`].
pub(crate) fn shield<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_owned());
            Err(Error::new(
                ErrorKind::Backend,
                format!("backend panicked: {message}"),
            ))
        }
    }
}

/// Rounds `n` up to a multiple of four, or `None` on overflow.
pub(crate) fn round_up4(n: u64) -> Option<u64> {
    n.checked_add(3).map(|v| v & !3)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rounding behaves at boundaries.
    #[test]
    fn rounding() {
        assert_eq!(round_up4(0), Some(0));
        assert_eq!(round_up4(1), Some(4));
        assert_eq!(round_up4(4), Some(4));
        assert_eq!(round_up4(5), Some(8));
        assert_eq!(round_up4(u64::MAX), None);
    }

    /// Panics become errors.
    #[test]
    fn shield_catches_panics() {
        let err = shield::<()>(|| panic!("boom")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Backend);
    }
}
