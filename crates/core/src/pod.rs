//! Plain-old-data marker and byte casts, without external dependencies.
//!
//! Data crosses the CPU/GPU boundary in native byte order. GPUs are little
//! endian, so big-endian hosts are not supported.
#![allow(unsafe_code)]

use crate::error::{Error, ErrorKind, Result};

/// Marker for types that are plain bytes: safe to view as `&[u8]` and to
/// rebuild from any byte pattern.
///
/// # Safety
///
/// Implementors must guarantee all of the following:
///
/// * the type is `Copy` and `'static` (enforced by the supertraits);
/// * it has no padding bytes (use `repr(C)` and explicit padding fields);
/// * every bit pattern of its size is a valid value (so no `bool`, `char`,
///   enums, references, pointers, or niche types);
/// * it contains no interior mutability.
///
/// Prefer `#[derive(Pod)]`, which checks these rules at compile time (field
/// types, `repr`, padding) instead of trusting you.
pub unsafe trait Pod: Copy + 'static {}

/// Implements [`Pod`] for primitive numeric types.
macro_rules! impl_pod {
    ($($t:ty),* $(,)?) => {
        $(
            // SAFETY: primitive numbers have no padding and no invalid bit patterns.
            unsafe impl Pod for $t {}
        )*
    };
}

impl_pod!(u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, f32, f64);

// SAFETY: an array of `T` has the layout of `N` consecutive `T`, no padding.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// Views one value as bytes.
pub fn bytes_of<T: Pod>(value: &T) -> &[u8] {
    cast_slice(core::slice::from_ref(value))
}

/// Views a slice of values as bytes.
pub fn cast_slice<T: Pod>(values: &[T]) -> &[u8] {
    // SAFETY: `T: Pod` has no padding, so every byte is initialized; `u8`
    // has alignment 1; the length is the exact byte size of the slice.
    unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
    }
}

/// Copies bytes into a freshly allocated `Vec<T>` (alignment-safe, since it
/// copies instead of reinterpreting).
///
/// Fails with [`ErrorKind::Unsupported`] for zero-sized `T` and with
/// [`ErrorKind::Misaligned`] if the byte length is not a multiple of
/// `size_of::<T>()`. The checks run before any `unsafe` code.
pub fn vec_from_bytes<T: Pod>(bytes: &[u8]) -> Result<Vec<T>> {
    let size = core::mem::size_of::<T>();
    if size == 0 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "zero-sized types cannot be read back",
        ));
    }
    if !bytes.len().is_multiple_of(size) {
        return Err(Error::new(
            ErrorKind::Misaligned,
            format!(
                "{} bytes is not a multiple of the element size {size}",
                bytes.len()
            ),
        ));
    }
    let count = bytes.len() / size;
    let mut out: Vec<T> = Vec::with_capacity(count);
    // SAFETY: `size != 0` and `bytes.len() == count * size`, so the
    // allocation holds exactly `bytes.len()` bytes; the regions cannot
    // overlap; `T: Pod` accepts any bit pattern, so after the copy all
    // `count` elements are initialized and valid.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes.len());
        out.set_len(count);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two-word plain data.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Pair {
        /// First word.
        a: u32,
        /// Second word.
        b: u32,
    }

    // SAFETY: `repr(C)`, two `u32`, no padding, any bit pattern valid.
    unsafe impl Pod for Pair {}

    /// Zero-sized type.
    #[derive(Clone, Copy)]
    struct Unit;

    // SAFETY: zero-sized, trivially plain.
    unsafe impl Pod for Unit {}

    /// Single values view as their native bytes.
    #[test]
    fn bytes_of_matches_native() {
        assert_eq!(bytes_of(&0x0102_0304u32), 0x0102_0304u32.to_ne_bytes());
    }

    /// Slices view with the right length.
    #[test]
    fn cast_slice_length() {
        assert_eq!(cast_slice(&[1u16, 2, 3]).len(), 6);
        assert!(cast_slice::<u32>(&[]).is_empty());
    }

    /// Bytes decode back into values.
    #[test]
    fn decode_roundtrip() {
        let pairs = [Pair { a: 1, b: 2 }, Pair { a: 3, b: 4 }];
        let decoded = vec_from_bytes::<Pair>(cast_slice(&pairs)).unwrap();
        assert_eq!(decoded, pairs);
    }

    /// Odd byte lengths are rejected.
    #[test]
    fn decode_rejects_odd_length() {
        let err = vec_from_bytes::<u32>(&[1, 2, 3]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Misaligned);
    }

    /// Zero-sized types are rejected.
    #[test]
    fn decode_rejects_zero_sized() {
        let err = vec_from_bytes::<Unit>(&[]).map(|v| v.len()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);
    }

    /// TEMPORARY probe: does a panic crash the test process here? Delete it
    /// after the diagnosis.
    #[test]
    #[should_panic(expected = "probe")]
    fn probe_panic() {
        panic!("probe");
    }
}
