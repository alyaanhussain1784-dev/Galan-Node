//! `Read` node: decodes PNG/JPEG/TIFF and EXR images into linear RGBA32F.
//!
//! 8-bit and 16-bit LDR images are treated as sRGB-encoded: RGB channels are
//! converted to linear light while alpha stays linear. 32-bit float images and
//! OpenEXR files are already linear and are copied/decoded without an sRGB
//! transfer function.

use std::fmt;
use std::path::Path;

use crate::core::image::{ImageDesc, ImageFormat, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::{append_pixel, hash_bytes, pixel_at, srgb_to_linear};

/// Errors produced while loading or validating a `Read` node.
#[derive(Debug)]
pub enum ReadError {
    Io(std::io::Error),
    Image(image::ImageError),
    Exr(exr::error::Error),
    InvalidDimensions { width: u32, height: u32 },
    InvalidBufferLength { expected: usize, actual: usize },
    ImageTooLarge { width: usize, height: usize },
    InvalidExrLayout(String),
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::Io(error) => write!(f, "failed to read image file: {error}"),
            ReadError::Image(error) => write!(f, "failed to decode image: {error}"),
            ReadError::Exr(error) => write!(f, "failed to decode EXR image: {error}"),
            ReadError::InvalidDimensions { width, height } => {
                write!(f, "invalid image dimensions {width}x{height}")
            }
            ReadError::InvalidBufferLength { expected, actual } => write!(
                f,
                "invalid linear RGBA32F buffer length: expected {expected} bytes, got {actual}"
            ),
            ReadError::ImageTooLarge { width, height } => {
                write!(
                    f,
                    "image dimensions {width}x{height} exceed supported range"
                )
            }
            ReadError::InvalidExrLayout(message) => {
                write!(f, "invalid EXR pixel layout: {message}")
            }
        }
    }
}

impl std::error::Error for ReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ReadError::Io(error) => Some(error),
            ReadError::Image(error) => Some(error),
            ReadError::Exr(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ReadError {
    fn from(error: std::io::Error) -> Self {
        ReadError::Io(error)
    }
}

impl From<image::ImageError> for ReadError {
    fn from(error: image::ImageError) -> Self {
        ReadError::Image(error)
    }
}

impl From<exr::error::Error> for ReadError {
    fn from(error: exr::error::Error) -> Self {
        ReadError::Exr(error)
    }
}

/// Source image node producing linear RGBA32F tiles.
pub struct ReadNode {
    id: NodeId,
    width: u32,
    height: u32,
    /// Full-resolution tightly packed linear RGBA32F bytes.
    pixels: Vec<u8>,
    param_hash: u64,
}

impl ReadNode {
    /// Build a node from already-linear RGBA32F bytes.
    pub fn from_linear_bytes(
        id: NodeId,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> Result<Self, ReadError> {
        if width == 0 || height == 0 {
            return Err(ReadError::InvalidDimensions { width, height });
        }
        let expected = (width as u64)
            .checked_mul(height as u64)
            .and_then(|count| count.checked_mul(16))
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(ReadError::InvalidDimensions { width, height })?;
        if pixels.len() != expected {
            return Err(ReadError::InvalidBufferLength {
                expected,
                actual: pixels.len(),
            });
        }
        let param_hash = hash_bytes(&pixels, &[0x52454144, u64::from(width), u64::from(height)]);
        Ok(Self {
            id,
            width,
            height,
            pixels,
            param_hash,
        })
    }

    /// Load a PNG, JPEG, TIFF or OpenEXR file into a linear RGBA32F node.
    pub fn from_file(id: NodeId, path: impl AsRef<Path>) -> Result<Self, ReadError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        if is_openexr(&bytes) {
            let (width, height, pixels) = decode_exr(path)?;
            Self::from_linear_bytes(id, width, height, pixels)
        } else {
            let (width, height, pixels) = decode_image_bytes(&bytes)?;
            Self::from_linear_bytes(id, width, height, pixels)
        }
    }

    /// Alias for [`ReadNode::from_file`].
    pub fn from_path(id: NodeId, path: impl AsRef<Path>) -> Result<Self, ReadError> {
        Self::from_file(id, path)
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub fn linear_bytes(&self) -> &[u8] {
        &self.pixels
    }
}

impl Node for ReadNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        self.param_hash
    }

    fn rod(&self) -> RectD {
        RectD::from_xywh(0.0, 0.0, self.width as f64, self.height as f64)
    }

    fn roi(&self, output_roi: RectI, _proxy: ProxyLevel) -> RectI {
        output_roi
    }

    fn evaluate(&self, ctx: &EvalContext, _inputs: &[TileData]) -> TileData {
        if ctx.desc.is_empty() {
            return TileData::zeroed(ctx.roi, ctx.desc);
        }

        let tile_width = ctx.desc.width as usize;
        let tile_height = ctx.desc.height as usize;
        let mut out = Vec::with_capacity(ctx.desc.byte_size());
        let divisor = u64::from(ctx.proxy.divisor());

        if divisor == 1 {
            // Full resolution: copy the requested region directly.
            for local_y in 0..tile_height {
                let source_y = ctx.roi.y as i64 + local_y as i64;
                for local_x in 0..tile_width {
                    let source_x = ctx.roi.x as i64 + local_x as i64;
                    if source_x >= 0
                        && source_y >= 0
                        && source_x < i64::from(self.width)
                        && source_y < i64::from(self.height)
                    {
                        let index = (source_y as usize) * (self.width as usize) + source_x as usize;
                        let start = index * 16;
                        out.extend_from_slice(&self.pixels[start..start + 16]);
                    } else {
                        append_pixel(&mut out, [0.0, 0.0, 0.0, 0.0]);
                    }
                }
            }
        } else {
            // Proxy level: box-average each in-bounds source block. Partial
            // edge blocks average only their valid pixels; outside pixels are
            // transparent black.
            for local_y in 0..tile_height {
                let proxy_y = ctx.roi.y as i64 + local_y as i64;
                let y_range = block_range(proxy_y, divisor, self.height);
                for local_x in 0..tile_width {
                    let proxy_x = ctx.roi.x as i64 + local_x as i64;
                    let x_range = block_range(proxy_x, divisor, self.width);
                    let pixel = match (x_range, y_range) {
                        (Some((x0, x1)), Some((y0, y1))) => {
                            let mut sum = [0.0f32; 4];
                            for source_y in y0..y1 {
                                let row_start = source_y * (self.width as usize);
                                for source_x in x0..x1 {
                                    let sample = pixel_at(&self.pixels, row_start + source_x);
                                    for channel in 0..4 {
                                        sum[channel] += sample[channel];
                                    }
                                }
                            }
                            let count = ((x1 - x0) * (y1 - y0)) as f32;
                            [
                                sum[0] / count,
                                sum[1] / count,
                                sum[2] / count,
                                sum[3] / count,
                            ]
                        }
                        _ => [0.0, 0.0, 0.0, 0.0],
                    };
                    append_pixel(&mut out, pixel);
                }
            }
        }

        TileData::new(ctx.roi, ctx.desc, out)
    }
}

fn block_range(coord: i64, divisor: u64, limit: u32) -> Option<(usize, usize)> {
    let start = (coord as i128) * (divisor as i128);
    let end = start + divisor as i128;
    let lo = start.max(0).min(limit as i128);
    let hi = end.max(0).min(limit as i128);
    if hi > lo {
        Some((lo as usize, hi as usize))
    } else {
        None
    }
}

fn is_openexr(bytes: &[u8]) -> bool {
    // OpenEXR magic number 20000630 (0x01312f76), little endian.
    bytes.len() >= 4 && bytes[0..4] == [0x76, 0x2f, 0x31, 0x01]
}

fn decode_image_bytes(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), ReadError> {
    let dynamic = image::load_from_memory(bytes)?;
    let linearize = !matches!(
        &dynamic,
        image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_)
    );
    let rgba = dynamic.to_rgba32f();
    let width = rgba.width();
    let height = rgba.height();
    if width == 0 || height == 0 {
        return Err(ReadError::InvalidDimensions { width, height });
    }
    let raw = rgba.into_raw();
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(ReadError::InvalidDimensions { width, height })?;
    if raw.len() != pixel_count * 4 {
        return Err(ReadError::InvalidExrLayout(format!(
            "decoded image has {} floats, expected {}",
            raw.len(),
            pixel_count * 4
        )));
    }
    let mut linear = Vec::with_capacity(pixel_count * 16);
    for chunk in raw.chunks_exact(4) {
        let mut pixel = [chunk[0], chunk[1], chunk[2], chunk[3]];
        if linearize {
            pixel[0] = srgb_to_linear(pixel[0]);
            pixel[1] = srgb_to_linear(pixel[1]);
            pixel[2] = srgb_to_linear(pixel[2]);
        }
        append_pixel(&mut linear, pixel);
    }
    Ok((width, height, linear))
}

fn decode_exr(path: &Path) -> Result<(u32, u32, Vec<u8>), ReadError> {
    use exr::prelude::*;

    let image = read_first_rgba_layer_from_file(
        path,
        |resolution, _channels: &RgbaChannels| -> Vec<Vec<[f32; 4]>> {
            vec![vec![[0.0f32; 4]; resolution.width()]; resolution.height()]
        },
        |rows: &mut Vec<Vec<[f32; 4]>>,
         position: Vec2<usize>,
         (r, g, b, a): (f32, f32, f32, f32)| {
            if let Some(row) = rows.get_mut(position.y()) {
                if let Some(pixel) = row.get_mut(position.x()) {
                    *pixel = [r, g, b, a];
                }
            }
        },
    )?;

    let size = image.layer_data.size;
    let width = size.width();
    let height = size.height();
    if width == 0 || height == 0 {
        return Err(ReadError::InvalidDimensions {
            width: width as u32,
            height: height as u32,
        });
    }
    let width_u32 = u32::try_from(width).map_err(|_| ReadError::ImageTooLarge { width, height })?;
    let height_u32 =
        u32::try_from(height).map_err(|_| ReadError::ImageTooLarge { width, height })?;
    let rows = image.layer_data.channel_data.pixels;
    if rows.len() != height || rows.iter().any(|row| row.len() != width) {
        return Err(ReadError::InvalidExrLayout(
            "pixel rows do not match the layer resolution".to_string(),
        ));
    }
    let pixel_count = width
        .checked_mul(height)
        .ok_or(ReadError::ImageTooLarge { width, height })?;
    let byte_len = pixel_count
        .checked_mul(16)
        .ok_or(ReadError::ImageTooLarge { width, height })?;
    let mut linear = Vec::with_capacity(byte_len);
    for row in rows {
        for pixel in row {
            append_pixel(&mut linear, pixel);
        }
    }
    Ok((width_u32, height_u32, linear))
}

/// Description of the full-resolution linear image held by a `ReadNode`.
pub fn read_desc(width: u32, height: u32) -> ImageDesc {
    ImageDesc::new(width, height, ImageFormat::Rgba32Float)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::ProxyLevel;
    use crate::graph::Node;
    use crate::nodes::{encode_pixels, linear_to_srgb, srgb_to_linear};

    #[test]
    fn srgb_round_trip_is_stable_for_known_values() {
        assert!((srgb_to_linear(0.0) - 0.0).abs() < 1e-7);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-7);
        assert!((srgb_to_linear(0.5) - 0.21404114).abs() < 1e-5);
        assert!((linear_to_srgb(0.21404114) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn evaluate_crops_and_proxy_averages_full_res_pixels() {
        let pixels = vec![
            [0.1, 0.2, 0.3, 1.0],
            [0.5, 0.6, 0.7, 1.0],
            [0.9, 0.8, 0.7, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ];
        let node = ReadNode::from_linear_bytes(NodeId::new(1), 2, 2, encode_pixels(&pixels))
            .expect("valid node");
        assert_eq!(node.width(), 2);
        assert_eq!(node.height(), 2);
        assert_eq!(node.rod().width(), 2.0);

        let roi = RectI::new(0, 0, 2, 2);
        let ctx = EvalContext {
            node_id: NodeId::new(1),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi,
            desc: ImageDesc::new(2, 2, ImageFormat::Rgba32Float),
        };
        let full = node.evaluate(&ctx, &[]);
        assert_eq!(full.bytes, encode_pixels(&pixels));

        let proxy_ctx = EvalContext {
            node_id: NodeId::new(1),
            frame: 0,
            proxy: ProxyLevel::new(1),
            roi: RectI::new(0, 0, 1, 1),
            desc: ImageDesc::new(1, 1, ImageFormat::Rgba32Float),
        };
        let proxy = node.evaluate(&proxy_ctx, &[]);
        let expected = [
            (0.1 + 0.5 + 0.9 + 1.0) / 4.0,
            (0.2 + 0.6 + 0.8 + 1.0) / 4.0,
            (0.3 + 0.7 + 0.7 + 1.0) / 4.0,
            1.0,
        ];
        let got = pixel_at(&proxy.bytes, 0);
        for channel in 0..4 {
            assert!((got[channel] - expected[channel]).abs() < 1e-6);
        }
    }

    #[test]
    fn from_linear_bytes_rejects_wrong_length() {
        assert!(matches!(
            ReadNode::from_linear_bytes(NodeId::new(1), 2, 2, vec![0; 16]),
            Err(ReadError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            ReadNode::from_linear_bytes(NodeId::new(1), 0, 4, Vec::new()),
            Err(ReadError::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn decodes_png_and_linearizes_rgb() {
        let mut png_bytes = Vec::new();
        {
            let encoder = image::codecs::png::PngEncoder::new(&mut png_bytes);
            let rgba = image::RgbaImage::from_pixel(1, 1, image::Rgba([188, 188, 188, 255]));
            image::ImageEncoder::write_image(
                encoder,
                rgba.as_raw(),
                1,
                1,
                image::ExtendedColorType::Rgba8,
            )
            .expect("encode png");
        }
        let path = std::env::temp_dir().join(format!(
            "galan-node-read-test-{}-{}.png",
            std::process::id(),
            0x5A17u32
        ));
        std::fs::write(&path, &png_bytes).expect("write png fixture");
        let node = ReadNode::from_file(NodeId::new(1), &path).expect("decode png");
        let _ = std::fs::remove_file(&path);

        let pixel = pixel_at(node.linear_bytes(), 0);
        // 188/255 is roughly sRGB 0.737 -> linear ~0.502886.
        assert!((pixel[0] - srgb_to_linear(188.0 / 255.0)).abs() < 1e-6);
        assert!((pixel[1] - pixel[0]).abs() < 1e-6);
        assert!((pixel[2] - pixel[0]).abs() < 1e-6);
        assert!((pixel[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn read_desc_helper_returns_rgba32f() {
        let desc = read_desc(3, 4);
        assert_eq!(desc, ImageDesc::new(3, 4, ImageFormat::Rgba32Float));
    }
}
