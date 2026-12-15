// crates/core/src/error.rs
//! The single error type of gpux.

use std::fmt;

/// Broad category of an [`Error`]. Match with a wildcard arm: new kinds may
/// be added in minor releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The requested operation is not available in this build or platform.
    Unsupported,
    /// No suitable GPU adapter was found.
    NoAdapter,
    /// The GPU device could not be created.
    NoDevice,
    /// The backend rejected a resource or command as invalid.
    Validation,
    /// An offset or length lies outside of a resource.
    OutOfBounds,
    /// An offset or length violates an alignment rule.
    Misaligned,
    /// Resources belonging to different [`Gpu`](crate::Gpu) handles were mixed.
    ForeignResource,
    /// Reading data back from the GPU failed.
    Mapping,
    /// The backend failed in a way gpux could not classify (including panics).
    Backend,
    /// The GPU device was lost (driver reset, removal, destruction). The
    /// [`Gpu`](crate::Gpu) and everything created from it is unusable; open
    /// a new one.
    DeviceLost,
    /// The window surface was lost and must be recreated with
    /// [`Canvas::open`](crate::Canvas::open). Existing buffers, images and
    /// pipelines stay valid.
    SurfaceLost,
    /// A gpux invariant was violated; this is a gpux bug.
    Internal,
}

impl ErrorKind {
    /// Short human readable description of the kind.
    fn describe(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::NoAdapter => "no suitable adapter",
            Self::NoDevice => "device creation failed",
            Self::Validation => "validation error",
            Self::OutOfBounds => "out of bounds",
            Self::Misaligned => "misaligned",
            Self::ForeignResource => "resource from another gpu handle",
            Self::Mapping => "readback failed",
            Self::Backend => "backend failure",
            Self::DeviceLost => "device lost",
            Self::SurfaceLost => "surface lost",
            Self::Internal => "internal error",
        }
    }
}

/// An error produced by gpux. Opaque: inspect it with [`Error::kind`] and
/// [`Error::detail`].
#[derive(Clone, Debug)]
pub struct Error {
    /// Category of the error.
    kind: ErrorKind,
    /// Free-form explanation; not stable, do not parse it.
    detail: String,
}

impl Error {
    /// Creates an error.
    pub(crate) fn new(kind: ErrorKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }

    /// Category of this error.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Human readable explanation. The text is not part of the stable API.
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.describe(), self.detail)
    }
}

impl std::error::Error for Error {}

/// Result alias used across gpux.
pub type Result<T, E = Error> = core::result::Result<T, E>;
