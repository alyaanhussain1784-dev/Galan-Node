//! Lightweight image metadata and CPU-side tile storage, independent of `wgpu`.

use crate::core::rect::RectI;

/// Pixel format of internal images. All processing stays linear 32-bit float.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ImageFormat {
    #[default]
    Rgba32Float,
}

impl ImageFormat {
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            ImageFormat::Rgba32Float => 4 * std::mem::size_of::<f32>(),
        }
    }

    pub const fn channels(self) -> usize {
        match self {
            ImageFormat::Rgba32Float => 4,
        }
    }

    pub const fn is_linear(self) -> bool {
        match self {
            ImageFormat::Rgba32Float => true,
        }
    }
}

/// Mipmap/proxy level. Level `0` is full resolution; level `n` has half the
/// width and height of level `n - 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct ProxyLevel(u32);

impl ProxyLevel {
    pub const FULL: Self = Self(0);

    pub const fn new(level: u32) -> Self {
        Self(level)
    }

    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Integer divisor (2^level) applied to full-resolution dimensions.
    pub const fn divisor(self) -> u32 {
        if self.0 >= 32 {
            u32::MAX
        } else {
            1u32 << self.0
        }
    }

    /// Scale one dimension down for this proxy level, rounding up so the proxy
    /// is never smaller than needed to represent the full-resolution image.
    pub const fn scale_size(self, size: u32) -> u32 {
        if size == 0 {
            return 0;
        }
        if self.0 >= 32 {
            return 1;
        }
        let divisor = 1u64 << self.0;
        let scaled = (size as u64 + divisor - 1) / divisor;
        if scaled == 0 {
            1
        } else {
            scaled as u32
        }
    }

    pub const fn scale_dimensions(self, width: u32, height: u32) -> (u32, u32) {
        (self.scale_size(width), self.scale_size(height))
    }
}

impl From<u32> for ProxyLevel {
    fn from(level: u32) -> Self {
        Self(level)
    }
}

impl From<ProxyLevel> for u32 {
    fn from(level: ProxyLevel) -> Self {
        level.0
    }
}

/// Description of a tightly packed image buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub format: ImageFormat,
}

impl ImageDesc {
    pub const fn new(width: u32, height: u32, format: ImageFormat) -> Self {
        Self {
            width,
            height,
            format,
        }
    }

    pub const fn empty(format: ImageFormat) -> Self {
        Self::new(0, 0, format)
    }

    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    pub const fn pixel_count(self) -> u64 {
        self.width as u64 * self.height as u64
    }

    pub const fn row_bytes(self) -> usize {
        self.width as usize * self.format.bytes_per_pixel()
    }

    pub const fn byte_size(self) -> usize {
        self.pixel_count() as usize * self.format.bytes_per_pixel()
    }

    /// Description of the same image at a proxy level.
    pub const fn proxy(self, level: ProxyLevel) -> Self {
        let (width, height) = level.scale_dimensions(self.width, self.height);
        Self {
            width,
            height,
            format: self.format,
        }
    }
}

/// CPU-side pixels for one rectangular tile. The `desc` describes this tile's
/// own buffer; `rect` locates it in full-image pixel coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileData {
    pub rect: RectI,
    pub desc: ImageDesc,
    pub bytes: Vec<u8>,
}

impl TileData {
    pub fn new(rect: RectI, desc: ImageDesc, bytes: Vec<u8>) -> Self {
        Self { rect, desc, bytes }
    }

    /// Allocate a zero-filled tile matching `desc`.
    pub fn zeroed(rect: RectI, desc: ImageDesc) -> Self {
        Self {
            rect,
            desc,
            bytes: vec![0u8; desc.byte_size()],
        }
    }

    pub fn byte_size(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba32float_is_16_bytes_per_pixel() {
        let fmt = ImageFormat::Rgba32Float;
        assert_eq!(fmt.bytes_per_pixel(), 16);
        assert_eq!(fmt.channels(), 4);
        assert!(fmt.is_linear());
    }

    #[test]
    fn proxy_level_scales_ceil_and_min_one() {
        assert_eq!(ProxyLevel::FULL.scale_size(100), 100);
        assert_eq!(ProxyLevel::new(1).scale_size(101), 51);
        assert_eq!(ProxyLevel::new(2).scale_size(101), 26);
        assert_eq!(ProxyLevel::new(1).scale_size(1), 1);
        assert_eq!(ProxyLevel::new(30).scale_size(1), 1);
        assert_eq!(ProxyLevel::new(1).scale_size(0), 0);
    }

    #[test]
    fn image_desc_bytes_and_proxy() {
        let desc = ImageDesc::new(1920, 1080, ImageFormat::Rgba32Float);
        assert_eq!(desc.pixel_count(), 1920 * 1080);
        assert_eq!(desc.row_bytes(), 1920 * 16);
        assert_eq!(desc.byte_size(), 1920 * 1080 * 16);
        assert!(!desc.is_empty());

        let half = desc.proxy(ProxyLevel::new(1));
        assert_eq!(half.width, 960);
        assert_eq!(half.height, 540);
        assert_eq!(half.format, ImageFormat::Rgba32Float);
    }

    #[test]
    fn tile_data_zeroed_matches_desc_size() {
        let desc = ImageDesc::new(8, 4, ImageFormat::Rgba32Float);
        let tile = TileData::zeroed(RectI::new(0, 0, 8, 4), desc);
        assert_eq!(tile.byte_size(), 8 * 4 * 16);
        assert!(tile.bytes.iter().all(|&b| b == 0));
        assert!(!tile.is_empty());
    }
}
