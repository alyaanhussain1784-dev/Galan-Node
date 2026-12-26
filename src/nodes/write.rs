//! `Write` node: export the current linear RGBA32F buffer to PNG or EXR.
//!
//! EXR output stores the raw linear 32-bit float RGBA values. PNG output is
//! 8-bit RGBA with RGB converted from linear light to sRGB for display
//! compatibility (matching how [`super::ReadNode`] interprets 8-bit PNGs).

use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::{hash_bytes, linear_to_srgb, pixel_at};

/// Supported write/export file formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WriteFormat {
    /// 8-bit sRGB PNG (alpha stays linear).
    #[default]
    Png,
    /// 32-bit float linear OpenEXR.
    Exr,
}

impl WriteFormat {
    pub const ALL: [Self; 2] = [Self::Png, Self::Exr];

    pub const fn label(self) -> &'static str {
        match self {
            WriteFormat::Png => "PNG",
            WriteFormat::Exr => "EXR",
        }
    }

    pub const fn extension(self) -> &'static str {
        match self {
            WriteFormat::Png => "png",
            WriteFormat::Exr => "exr",
        }
    }

    pub(crate) const fn as_u64(self) -> u64 {
        match self {
            WriteFormat::Png => 0,
            WriteFormat::Exr => 1,
        }
    }
}

/// Errors produced while exporting a linear buffer.
#[derive(Debug)]
pub enum WriteError {
    EmptyPath,
    InvalidDimensions { width: u32, height: u32 },
    InvalidBufferLength { expected: usize, actual: usize },
    Io(std::io::Error),
    Image(image::ImageError),
    Exr(exr::error::Error),
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WriteError::EmptyPath => write!(f, "output path is empty"),
            WriteError::InvalidDimensions { width, height } => {
                write!(f, "invalid output dimensions {width}x{height}")
            }
            WriteError::InvalidBufferLength { expected, actual } => write!(
                f,
                "invalid linear RGBA32F buffer length: expected at least {expected} bytes, got {actual}"
            ),
            WriteError::Io(error) => write!(f, "failed to write output file: {error}"),
            WriteError::Image(error) => write!(f, "failed to encode image: {error}"),
            WriteError::Exr(error) => write!(f, "failed to encode EXR image: {error}"),
        }
    }
}

impl std::error::Error for WriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WriteError::Io(error) => Some(error),
            WriteError::Image(error) => Some(error),
            WriteError::Exr(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for WriteError {
    fn from(error: std::io::Error) -> Self {
        WriteError::Io(error)
    }
}

impl From<image::ImageError> for WriteError {
    fn from(error: image::ImageError) -> Self {
        WriteError::Image(error)
    }
}

impl From<exr::error::Error> for WriteError {
    fn from(error: exr::error::Error) -> Self {
        WriteError::Exr(error)
    }
}

/// Linear RGBA32F export node. Input 0 passes through unchanged; when a path
/// is configured, evaluating the node also writes that tile to disk.
#[derive(Clone)]
pub struct WriteNode {
    id: NodeId,
    rod: RectD,
    path: String,
    format: WriteFormat,
}

impl WriteNode {
    pub fn new(id: NodeId, rod: RectD, path: impl Into<String>, format: WriteFormat) -> Self {
        Self {
            id,
            rod,
            path: path.into(),
            format,
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn format(&self) -> WriteFormat {
        self.format
    }

    pub fn export_tile(&self, tile: &TileData) -> Result<(), WriteError> {
        write_linear_bytes(
            &self.path,
            self.format,
            tile.desc.width,
            tile.desc.height,
            &tile.bytes,
        )
    }
}

impl Node for WriteNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        hash_bytes(self.path.as_bytes(), &[self.format.as_u64()])
    }

    fn rod(&self) -> RectD {
        self.rod
    }

    fn roi(&self, output_roi: RectI, _proxy: ProxyLevel) -> RectI {
        output_roi
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[TileData]) -> TileData {
        if ctx.desc.is_empty() {
            return TileData::zeroed(ctx.roi, ctx.desc);
        }
        let Some(input) = inputs.first() else {
            return TileData::zeroed(ctx.roi, ctx.desc);
        };
        if !self.path.trim().is_empty() {
            let _ = self.export_tile(input);
        }
        TileData::new(ctx.roi, ctx.desc, input.bytes.clone())
    }
}

/// Export linear RGBA32F bytes to `path` using `format`.
///
/// PNG writes 8-bit sRGB RGB + linear alpha; EXR writes raw 32-bit float
/// linear RGBA. Parent directories are created when missing.
pub fn write_linear_bytes(
    path: impl AsRef<Path>,
    format: WriteFormat,
    width: u32,
    height: u32,
    linear_bytes: &[u8],
) -> Result<(), WriteError> {
    let path = path.as_ref();
    if path.as_os_str().is_empty() || path.to_string_lossy().trim().is_empty() {
        return Err(WriteError::EmptyPath);
    }
    if width == 0 || height == 0 {
        return Err(WriteError::InvalidDimensions { width, height });
    }
    let expected = (width as u64)
        .checked_mul(height as u64)
        .and_then(|pixels| pixels.checked_mul(16))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or(WriteError::InvalidDimensions { width, height })?;
    if linear_bytes.len() < expected {
        return Err(WriteError::InvalidBufferLength {
            expected,
            actual: linear_bytes.len(),
        });
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    match format {
        WriteFormat::Png => write_png(path, width, height, &linear_bytes[..expected]),
        WriteFormat::Exr => write_exr(path, width, height, &linear_bytes[..expected]),
    }
}

/// Description helper for callers building a [`TileData`] export.
pub fn write_desc(width: u32, height: u32) -> ImageDesc {
    ImageDesc::new(width, height, crate::core::image::ImageFormat::Rgba32Float)
}

fn write_png(path: &Path, width: u32, height: u32, linear_bytes: &[u8]) -> Result<(), WriteError> {
    use image::ImageEncoder;

    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut rgba = Vec::with_capacity(pixel_count.saturating_mul(4));
    for index in 0..pixel_count {
        let pixel = pixel_at(linear_bytes, index);
        for channel in &pixel[0..3] {
            let encoded = linear_to_srgb(channel.clamp(0.0, 1.0));
            rgba.push((encoded.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        rgba.push((pixel[3].clamp(0.0, 1.0) * 255.0).round() as u8);
    }

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    image::codecs::png::PngEncoder::new(&mut writer).write_image(
        &rgba,
        width,
        height,
        image::ExtendedColorType::Rgba8,
    )?;
    writer.flush()?;
    Ok(())
}

fn write_exr(path: &Path, width: u32, height: u32, linear_bytes: &[u8]) -> Result<(), WriteError> {
    let width_usize = width as usize;
    let height_usize = height as usize;
    exr::prelude::write_rgba_file(path, width_usize, height_usize, |x: usize, y: usize| {
        let index = y.saturating_mul(width_usize).saturating_add(x);
        let pixel = pixel_at(linear_bytes, index);
        (pixel[0], pixel[1], pixel[2], pixel[3])
    })?;
    Ok(())
}

/// Convenience wrapper exporting a [`TileData`] to disk.
pub fn write_tile_to_file(
    path: impl AsRef<Path>,
    format: WriteFormat,
    tile: &TileData,
) -> Result<(), WriteError> {
    write_linear_bytes(path, format, tile.desc.width, tile.desc.height, &tile.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::ImageFormat;
    use crate::nodes::{append_pixel, decode_pixels, encode_pixels, pixel_at, ReadNode};

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "galan-node-write-test-{}-{}-{}.tmpdir",
            std::process::id(),
            name,
            0x5A17u32
        ))
    }

    #[test]
    fn png_export_is_display_encoded_srgb_and_round_trips_through_read() {
        let dir = temp_path("png");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("out.png");
        let pixels = vec![[0.5, 0.25, 0.0, 1.0], [1.0, 0.0, 0.75, 0.5]];
        let linear = encode_pixels(&pixels);

        write_linear_bytes(&path, WriteFormat::Png, 2, 1, &linear).expect("write png");

        let decoded = image::open(&path).expect("decode png").to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 1));
        assert_eq!(decoded.get_pixel(0, 0).0, [188, 137, 0, 255]);
        assert_eq!(decoded.get_pixel(1, 0).0[3], 128);

        let read = ReadNode::from_file(NodeId::new(1), &path).expect("read png");
        let read_pixels = decode_pixels(read.linear_bytes(), 2);
        assert!((read_pixels[0][0] - 0.5).abs() < 0.01);
        assert!((read_pixels[0][1] - 0.25).abs() < 0.01);
        assert!((read_pixels[0][2] - 0.0).abs() < 0.01);
        assert!((read_pixels[0][3] - 1.0).abs() < 0.01);
        assert!((read_pixels[1][3] - 0.5).abs() < 0.01);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exr_export_preserves_linear_float_values_and_round_trips_through_read() {
        let dir = temp_path("exr");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("out.exr");
        let pixels = vec![
            [0.5, 0.25, 0.75, 1.0],
            [2.0, 0.125, 0.0, 0.5],
            [0.1, 0.2, 0.3, 1.0],
            [0.9, 0.8, 0.7, 0.25],
        ];
        let linear = encode_pixels(&pixels);

        write_linear_bytes(&path, WriteFormat::Exr, 2, 2, &linear).expect("write exr");
        assert!(std::fs::metadata(&path).expect("exr exists").len() > 0);

        let read = ReadNode::from_file(NodeId::new(1), &path).expect("read exr");
        assert_eq!((read.width(), read.height()), (2, 2));
        let read_pixels = decode_pixels(read.linear_bytes(), 4);
        for (got, expected) in read_pixels.iter().zip(&pixels) {
            for channel in 0..4 {
                assert!(
                    (got[channel] - expected[channel]).abs() < 1e-5,
                    "expected {expected:?}, got {got:?}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_node_exports_tile_and_passes_it_through_unchanged() {
        let dir = temp_path("node");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("node.exr");
        let rod = RectD::from_xywh(0.0, 0.0, 1.0, 1.0);
        let node = WriteNode::new(
            NodeId::new(6),
            rod,
            path.to_string_lossy(),
            WriteFormat::Exr,
        );
        let desc = ImageDesc::new(1, 1, ImageFormat::Rgba32Float);
        let rect = RectI::new(0, 0, 1, 1);
        let input = TileData::new(rect, desc, encode_pixels(&[[0.125, 0.25, 0.5, 1.0]]));
        let ctx = EvalContext {
            node_id: NodeId::new(6),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi: rect,
            desc,
        };
        let out = node.evaluate(&ctx, std::slice::from_ref(&input));
        assert_eq!(out, input);
        assert!(path.exists());
        let loaded = ReadNode::from_file(NodeId::new(2), &path).expect("read written exr");
        let pixel = pixel_at(loaded.linear_bytes(), 0);
        assert!((pixel[0] - 0.125).abs() < 1e-5);
        assert!((pixel[1] - 0.25).abs() < 1e-5);
        assert!((pixel[2] - 0.5).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_empty_paths_and_short_buffers() {
        let err = write_linear_bytes("  ", WriteFormat::Png, 1, 1, &vec![0u8; 16]).unwrap_err();
        assert!(matches!(err, WriteError::EmptyPath));
        let err =
            write_linear_bytes("out.png", WriteFormat::Png, 2, 2, &vec![0u8; 16]).unwrap_err();
        assert!(matches!(
            err,
            WriteError::InvalidBufferLength {
                expected: 64,
                actual: 16
            }
        ));
        let mut out = Vec::new();
        append_pixel(&mut out, [0.0; 4]);
        assert_eq!(out.len(), 16);
    }
}
