//! Integration tests for the `#[derive(Pod)]` macro.

use gpux_macros::Pod;

/// Stand-in for the real trait: the macros crate cannot depend on gpux-core.
mod fake {
    /// Plain-data marker used only by these tests.
    ///
    /// # Safety
    ///
    /// Test-only; implemented for types with no padding and no invalid bit patterns.
    pub unsafe trait Pod: Copy + 'static {}

    // SAFETY: primitive numbers have no padding and no invalid bit patterns.
    unsafe impl Pod for u32 {}
    // SAFETY: as above.
    unsafe impl Pod for f32 {}
    // SAFETY: arrays of plain data are plain data.
    unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}
}

/// Named-field struct.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Pod)]
#[pod(crate = fake)]
struct Pair {
    a: u32,
    b: u32,
}

/// Tuple struct with nested arrays.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Pod)]
#[pod(crate = fake)]
struct Matrix([[f32; 2]; 2]);

/// Transparent wrapper.
#[allow(dead_code)]
#[repr(transparent)]
#[derive(Clone, Copy, Pod)]
#[pod(crate = fake)]
struct Wrapper(u32);

/// Empty struct.
#[repr(C)]
#[derive(Clone, Copy, Pod)]
#[pod(crate = fake)]
struct Empty;

/// Statically checks that a type implements the stand-in trait.
fn assert_pod<T: fake::Pod>() {}

/// The derive produces working implementations.
#[test]
fn derived_types_are_pod() {
    assert_pod::<Pair>();
    assert_pod::<Matrix>();
    assert_pod::<Wrapper>();
    assert_pod::<Empty>();
}
