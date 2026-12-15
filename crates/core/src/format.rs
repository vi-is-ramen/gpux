//! Pixel formats owned by gpux.

use crate::gpu::Feature;

/// Layout of one pixel. Match with a wildcard arm: formats may be added in
/// minor releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// Four 8-bit unsigned normalized channels, RGBA order, linear.
    #[default]
    Rgba8,
    /// Like [`PixelFormat::Rgba8`], with sRGB encoding of color channels.
    Rgba8Srgb,
    /// Four 8-bit unsigned normalized channels, BGRA order, linear.
    Bgra8,
    /// Like [`PixelFormat::Bgra8`], with sRGB encoding of color channels.
    Bgra8Srgb,
    /// One 8-bit unsigned normalized channel.
    R8,
    /// Two 8-bit unsigned normalized channels.
    Rg8,
    /// One 16-bit floating point channel.
    R16Float,
    /// Four 16-bit floating point channels.
    Rgba16Float,
    /// Four 32-bit floating point channels.
    Rgba32Float,
    /// Two 32-bit floating point channels.
    Rg32Float,
    /// One 32-bit floating point channel.
    R32Float,
    /// One 32-bit unsigned integer channel. Read with `textureLoad` as
    /// `texture_2d<u32>`; integer formats cannot be filtered.
    R32Uint,
    /// One 32-bit signed integer channel.
    R32Sint,
    /// Four 8-bit unsigned integer channels.
    Rgba8Uint,
    /// Four 32-bit unsigned integer channels.
    Rgba32Uint,
    /// BC1 block compression with alpha, linear. Needs
    /// [`Feature::TextureCompressionBc`]. Compressed formats are sampled and
    /// copied only: they cannot be drawn into, stored to or given generated
    /// mips. Sizes and regions must be multiples of the 4x4 block.
    Bc1Rgba,
    /// Like [`PixelFormat::Bc1Rgba`], with sRGB encoding.
    Bc1RgbaSrgb,
    /// BC3 block compression, linear. Needs [`Feature::TextureCompressionBc`].
    Bc3Rgba,
    /// Like [`PixelFormat::Bc3Rgba`], with sRGB encoding.
    Bc3RgbaSrgb,
    /// BC7 block compression, linear. Needs [`Feature::TextureCompressionBc`].
    Bc7Rgba,
    /// Like [`PixelFormat::Bc7Rgba`], with sRGB encoding.
    Bc7RgbaSrgb,
    /// One 32-bit floating point depth channel. A depth target of draws,
    /// not a color target and not readable.
    Depth32Float,
    /// A depth channel and an 8-bit stencil channel. A depth/stencil target
    /// of draws, not a color target and not readable.
    Depth24PlusStencil8,
}

impl PixelFormat {
    /// Whether this is a block-compressed format.
    pub fn is_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1Rgba
                | Self::Bc1RgbaSrgb
                | Self::Bc3Rgba
                | Self::Bc3RgbaSrgb
                | Self::Bc7Rgba
                | Self::Bc7RgbaSrgb
        )
    }

    /// Whether the channels are integers (not filterable).
    pub fn is_integer(self) -> bool {
        matches!(
            self,
            Self::R32Uint | Self::R32Sint | Self::Rgba8Uint | Self::Rgba32Uint
        )
    }

    /// Size in pixels of one block: 4x4 for compressed formats, 1x1 else.
    pub fn block_extent(self) -> (u32, u32) {
        if self.is_compressed() { (4, 4) } else { (1, 1) }
    }

    /// Size of one block in bytes (one pixel for uncompressed formats). For
    /// depth formats this is nominal: their contents cannot be copied.
    pub fn block_bytes(self) -> u32 {
        match self {
            Self::R8 => 1,
            Self::Rg8 | Self::R16Float => 2,
            Self::Rgba8
            | Self::Rgba8Srgb
            | Self::Bgra8
            | Self::Bgra8Srgb
            | Self::R32Float
            | Self::R32Uint
            | Self::R32Sint
            | Self::Rgba8Uint
            | Self::Depth32Float
            | Self::Depth24PlusStencil8 => 4,
            Self::Rgba16Float | Self::Rg32Float | Self::Bc1Rgba | Self::Bc1RgbaSrgb => 8,
            Self::Rgba32Float
            | Self::Rgba32Uint
            | Self::Bc3Rgba
            | Self::Bc3RgbaSrgb
            | Self::Bc7Rgba
            | Self::Bc7RgbaSrgb => 16,
        }
    }

    /// Size of one pixel in bytes, rounded up for compressed formats (use
    /// [`PixelFormat::block_bytes`] for exact sizes).
    pub fn bytes_per_pixel(self) -> u32 {
        let (w, h) = self.block_extent();
        self.block_bytes().div_ceil(w * h)
    }

    /// Whether color channels are sRGB encoded.
    pub fn is_srgb(self) -> bool {
        matches!(
            self,
            Self::Rgba8Srgb
                | Self::Bgra8Srgb
                | Self::Bc1RgbaSrgb
                | Self::Bc3RgbaSrgb
                | Self::Bc7RgbaSrgb
        )
    }

    /// Whether this is a depth (or depth/stencil) format.
    pub fn is_depth(self) -> bool {
        matches!(self, Self::Depth32Float | Self::Depth24PlusStencil8)
    }

    /// Whether this format has a stencil channel.
    pub fn has_stencil(self) -> bool {
        matches!(self, Self::Depth24PlusStencil8)
    }

    /// Device feature the format needs, if any.
    pub(crate) fn feature(self) -> Option<Feature> {
        self.is_compressed()
            .then_some(Feature::TextureCompressionBc)
    }

    /// Backend format.
    pub(crate) fn to_wgpu(self) -> wgpu::TextureFormat {
        use wgpu::TextureFormat as T;
        match self {
            Self::Rgba8 => T::Rgba8Unorm,
            Self::Rgba8Srgb => T::Rgba8UnormSrgb,
            Self::Bgra8 => T::Bgra8Unorm,
            Self::Bgra8Srgb => T::Bgra8UnormSrgb,
            Self::R8 => T::R8Unorm,
            Self::Rg8 => T::Rg8Unorm,
            Self::R16Float => T::R16Float,
            Self::Rgba16Float => T::Rgba16Float,
            Self::Rgba32Float => T::Rgba32Float,
            Self::Rg32Float => T::Rg32Float,
            Self::R32Float => T::R32Float,
            Self::R32Uint => T::R32Uint,
            Self::R32Sint => T::R32Sint,
            Self::Rgba8Uint => T::Rgba8Uint,
            Self::Rgba32Uint => T::Rgba32Uint,
            Self::Bc1Rgba => T::Bc1RgbaUnorm,
            Self::Bc1RgbaSrgb => T::Bc1RgbaUnormSrgb,
            Self::Bc3Rgba => T::Bc3RgbaUnorm,
            Self::Bc3RgbaSrgb => T::Bc3RgbaUnormSrgb,
            Self::Bc7Rgba => T::Bc7RgbaUnorm,
            Self::Bc7RgbaSrgb => T::Bc7RgbaUnormSrgb,
            Self::Depth32Float => T::Depth32Float,
            Self::Depth24PlusStencil8 => T::Depth24PlusStencil8,
        }
    }

    /// Converts a backend format, if gpux knows it.
    pub(crate) fn from_wgpu(format: wgpu::TextureFormat) -> Option<Self> {
        use wgpu::TextureFormat as T;
        Some(match format {
            T::Rgba8Unorm => Self::Rgba8,
            T::Rgba8UnormSrgb => Self::Rgba8Srgb,
            T::Bgra8Unorm => Self::Bgra8,
            T::Bgra8UnormSrgb => Self::Bgra8Srgb,
            T::R8Unorm => Self::R8,
            T::Rg8Unorm => Self::Rg8,
            T::R16Float => Self::R16Float,
            T::Rgba16Float => Self::Rgba16Float,
            T::Rgba32Float => Self::Rgba32Float,
            T::Rg32Float => Self::Rg32Float,
            T::R32Float => Self::R32Float,
            T::R32Uint => Self::R32Uint,
            T::R32Sint => Self::R32Sint,
            T::Rgba8Uint => Self::Rgba8Uint,
            T::Rgba32Uint => Self::Rgba32Uint,
            T::Bc1RgbaUnorm => Self::Bc1Rgba,
            T::Bc1RgbaUnormSrgb => Self::Bc1RgbaSrgb,
            T::Bc3RgbaUnorm => Self::Bc3Rgba,
            T::Bc3RgbaUnormSrgb => Self::Bc3RgbaSrgb,
            T::Bc7RgbaUnorm => Self::Bc7Rgba,
            T::Bc7RgbaUnormSrgb => Self::Bc7RgbaSrgb,
            T::Depth32Float => Self::Depth32Float,
            T::Depth24PlusStencil8 => Self::Depth24PlusStencil8,
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every format converts to the backend and back.
    #[test]
    fn roundtrip() {
        for format in [
            PixelFormat::Rgba8,
            PixelFormat::Rgba8Srgb,
            PixelFormat::Bgra8,
            PixelFormat::Bgra8Srgb,
            PixelFormat::R8,
            PixelFormat::Rg8,
            PixelFormat::R16Float,
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba32Float,
            PixelFormat::Rg32Float,
            PixelFormat::R32Float,
            PixelFormat::R32Uint,
            PixelFormat::R32Sint,
            PixelFormat::Rgba8Uint,
            PixelFormat::Rgba32Uint,
            PixelFormat::Bc1Rgba,
            PixelFormat::Bc1RgbaSrgb,
            PixelFormat::Bc3Rgba,
            PixelFormat::Bc3RgbaSrgb,
            PixelFormat::Bc7Rgba,
            PixelFormat::Bc7RgbaSrgb,
            PixelFormat::Depth32Float,
            PixelFormat::Depth24PlusStencil8,
        ] {
            assert_eq!(PixelFormat::from_wgpu(format.to_wgpu()), Some(format));
        }
    }

    /// Pixel sizes and flags are consistent.
    #[test]
    fn sizes_and_flags() {
        assert_eq!(PixelFormat::R8.bytes_per_pixel(), 1);
        assert_eq!(PixelFormat::Rgba8.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::Rgba32Float.bytes_per_pixel(), 16);
        assert_eq!(PixelFormat::Bc1Rgba.block_bytes(), 8);
        assert_eq!(PixelFormat::Bc7Rgba.block_extent(), (4, 4));
        assert_eq!(PixelFormat::Bc1Rgba.bytes_per_pixel(), 1);
        assert!(PixelFormat::Bc3RgbaSrgb.is_srgb());
        assert!(PixelFormat::R32Uint.is_integer());
        assert!(PixelFormat::Bgra8Srgb.is_srgb());
        assert!(!PixelFormat::Bgra8.is_srgb());
        assert!(PixelFormat::Depth32Float.is_depth());
        assert!(PixelFormat::Depth24PlusStencil8.has_stencil());
        assert!(!PixelFormat::Depth32Float.has_stencil());
        assert!(!PixelFormat::Rgba8.is_depth());
    }
}
