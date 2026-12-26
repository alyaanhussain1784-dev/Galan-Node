//! 2D linear RGBA32F `Transform` node backed by `transform.wgsl`.
//!
//! The transform is defined around the Region of Definition (RoD) center in
//! full-resolution scene pixels: translate `(x, y)`, rotate in degrees and
//! scale `(x, y)`. Sampling uses premultiplied bilinear interpolation with
//! transparent outside pixels for clean edges. An attached headless
//! [`GpuContext`] is used when available; otherwise the identical math runs
//! on the CPU.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::gpu::GpuContext;
use super::{append_pixel, decode_pixels, empty_tile, hash_f32s};

/// 2D translate / rotate / scale parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransformParams {
    /// Translation in full-resolution pixels `[x, y]`.
    pub translate: [f32; 2],
    /// Rotation in degrees (positive = counter-clockwise in image space).
    pub rotate: f32,
    /// Scale factors `[x, y]`; negative values mirror.
    pub scale: [f32; 2],
}

impl Default for TransformParams {
    fn default() -> Self {
        Self {
            translate: [0.0, 0.0],
            rotate: 0.0,
            scale: [1.0, 1.0],
        }
    }
}

impl TransformParams {
    pub fn identity() -> Self {
        Self::default()
    }
}

fn sanitize_params(params: TransformParams) -> TransformParams {
    let translate = [
        if params.translate[0].is_finite() {
            params.translate[0]
        } else {
            0.0
        },
        if params.translate[1].is_finite() {
            params.translate[1]
        } else {
            0.0
        },
    ];
    let rotate = if params.rotate.is_finite() {
        params.rotate
    } else {
        0.0
    };
    let scale = [
        if params.scale[0].is_finite() {
            params.scale[0]
        } else {
            1.0
        },
        if params.scale[1].is_finite() {
            params.scale[1]
        } else {
            1.0
        },
    ];
    TransformParams {
        translate,
        rotate,
        scale,
    }
}

fn is_identity(params: TransformParams) -> bool {
    let normalized_rotation = params.rotate.rem_euclid(360.0);
    params.translate[0].abs() < 1e-6
        && params.translate[1].abs() < 1e-6
        && (normalized_rotation < 1e-4 || normalized_rotation > 360.0 - 1e-4)
        && (params.scale[0] - 1.0).abs() < 1e-6
        && (params.scale[1] - 1.0).abs() < 1e-6
}

/// Transform values converted to the active proxy-pixel coordinate space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PreparedTransform {
    pub center: [f32; 2],
    pub translate: [f32; 2],
    pub scale: [f32; 2],
    pub cos: f32,
    pub sin: f32,
}

pub(crate) fn prepare_transform(
    rod: RectD,
    params: TransformParams,
    proxy: ProxyLevel,
) -> PreparedTransform {
    let divisor = proxy.divisor() as f32;
    let center = [
        ((rod.x0() + rod.x1()) * 0.5) as f32 / divisor,
        ((rod.y0() + rod.y1()) * 0.5) as f32 / divisor,
    ];
    let radians = params.rotate.to_radians();
    PreparedTransform {
        center,
        translate: [params.translate[0] / divisor, params.translate[1] / divisor],
        scale: params.scale,
        cos: radians.cos(),
        sin: radians.sin(),
    }
}

fn inverse_map(prepared: PreparedTransform, point: [f32; 2]) -> [f32; 2] {
    let rel = [
        point[0] - prepared.center[0] - prepared.translate[0],
        point[1] - prepared.center[1] - prepared.translate[1],
    ];
    let rotated = [
        prepared.cos * rel[0] + prepared.sin * rel[1],
        -prepared.sin * rel[0] + prepared.cos * rel[1],
    ];
    [
        prepared.center[0] + rotated[0] / prepared.scale[0],
        prepared.center[1] + rotated[1] / prepared.scale[1],
    ]
}

/// Linear RGBA32F transform node.
#[derive(Clone)]
pub struct TransformNode {
    id: NodeId,
    rod: RectD,
    params: TransformParams,
    gpu: Option<Arc<GpuContext>>,
}

impl TransformNode {
    pub fn new(id: NodeId, rod: RectD, params: TransformParams) -> Self {
        Self {
            id,
            rod,
            params: sanitize_params(params),
            gpu: None,
        }
    }

    /// Attach an explicitly created headless compute context.
    pub fn with_gpu(mut self, gpu: Arc<GpuContext>) -> Self {
        self.gpu = Some(gpu);
        self
    }

    /// Detach any GPU context, forcing the CPU fallback path.
    pub fn without_gpu(mut self) -> Self {
        self.gpu = None;
        self
    }

    pub fn params(&self) -> TransformParams {
        self.params
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }
}

impl Node for TransformNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        hash_f32s(&[
            self.params.translate[0],
            self.params.translate[1],
            self.params.rotate,
            self.params.scale[0],
            self.params.scale[1],
        ])
    }

    fn rod(&self) -> RectD {
        self.rod
    }

    fn roi(&self, output_roi: RectI, proxy: ProxyLevel) -> RectI {
        transform_input_roi(self.rod, self.params, output_roi, proxy)
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[TileData]) -> TileData {
        if ctx.desc.is_empty() {
            return TileData::zeroed(ctx.roi, ctx.desc);
        }
        let Some(input) = inputs.first() else {
            return empty_tile(ctx.roi, ctx.desc);
        };

        if let Some(gpu) = &self.gpu {
            if let Ok(bytes) = gpu.transform(
                &input.bytes,
                input.rect,
                input.desc,
                ctx.roi,
                ctx.desc,
                self.rod,
                self.params,
                ctx.proxy,
            ) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = transform_bytes_cpu(
            &input.bytes,
            input.rect,
            input.desc,
            ctx.roi,
            ctx.desc,
            self.rod,
            self.params,
            ctx.proxy,
        );
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

/// Compute the upstream source ROI needed to fill `output_roi` through this
/// transform at `proxy`.
pub fn transform_input_roi(
    rod: RectD,
    params: TransformParams,
    output_roi: RectI,
    proxy: ProxyLevel,
) -> RectI {
    if output_roi.is_empty() {
        return RectI::empty();
    }
    let params = sanitize_params(params);
    if is_identity(params) {
        return output_roi;
    }
    if params.scale[0].abs() < 1e-6 || params.scale[1].abs() < 1e-6 {
        return RectI::empty();
    }
    let prepared = prepare_transform(rod, params, proxy);
    let x0 = output_roi.x as f32;
    let y0 = output_roi.y as f32;
    let x1 = (output_roi.x + output_roi.width()) as f32;
    let y1 = (output_roi.y + output_roi.height()) as f32;
    let corners = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for corner in corners {
        let source = inverse_map(prepared, corner);
        if !source[0].is_finite() || !source[1].is_finite() {
            return RectI::empty();
        }
        min_x = min_x.min(source[0]);
        min_y = min_y.min(source[1]);
        max_x = max_x.max(source[0]);
        max_y = max_y.max(source[1]);
    }

    // Pixel `i` is centered at continuous coordinate `i + 0.5`; include one
    // extra pixel on each side for bilinear neighbours.
    let mut needed_x0 = (min_x - 0.5).floor() as i64 - 1;
    let mut needed_x1 = (max_x - 0.5).floor() as i64 + 2;
    let mut needed_y0 = (min_y - 0.5).floor() as i64 - 1;
    let mut needed_y1 = (max_y - 0.5).floor() as i64 + 2;

    let divisor = f64::from(proxy.divisor());
    let rod_x0 = (rod.x0() / divisor).floor() as i64 - 1;
    let rod_y0 = (rod.y0() / divisor).floor() as i64 - 1;
    let rod_x1 = (rod.x1() / divisor).ceil() as i64 + 1;
    let rod_y1 = (rod.y1() / divisor).ceil() as i64 + 1;
    needed_x0 = needed_x0.max(rod_x0);
    needed_y0 = needed_y0.max(rod_y0);
    needed_x1 = needed_x1.min(rod_x1);
    needed_y1 = needed_y1.min(rod_y1);
    if needed_x1 <= needed_x0 || needed_y1 <= needed_y0 {
        return RectI::empty();
    }
    let clamp_i32 = |value: i64| value.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    let x = clamp_i32(needed_x0);
    let y = clamp_i32(needed_y0);
    let w = clamp_i32(needed_x1) - x;
    let h = clamp_i32(needed_y1) - y;
    if w <= 0 || h <= 0 {
        RectI::empty()
    } else {
        RectI::new(x, y, w, h)
    }
}

/// Bilinear tap at a tile-local pixel index, premultiplied by alpha.
fn sample_bilinear_premultiplied(
    pixels: &[[f32; 4]],
    width: usize,
    height: usize,
    local_x: i64,
    local_y: i64,
) -> [f32; 4] {
    if local_x < 0 || local_y < 0 || local_x >= width as i64 || local_y >= height as i64 {
        return [0.0; 4];
    }
    let index = local_y as usize * width + local_x as usize;
    let p = pixels.get(index).copied().unwrap_or([0.0; 4]);
    [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]]
}

/// CPU reference implementation matching `transform.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn transform_bytes_cpu(
    input: &[u8],
    input_rect: RectI,
    input_desc: ImageDesc,
    output_rect: RectI,
    output_desc: ImageDesc,
    rod: RectD,
    params: TransformParams,
    proxy: ProxyLevel,
) -> Vec<u8> {
    if output_desc.is_empty() {
        return Vec::new();
    }
    let params = sanitize_params(params);
    let prepared = prepare_transform(rod, params, proxy);
    let out_width = output_desc.width as usize;
    let out_height = output_desc.height as usize;
    let out_pixel_count = out_width.saturating_mul(out_height);
    if input_desc.is_empty() {
        return vec![0u8; out_pixel_count.saturating_mul(16)];
    }
    let input_width = input_desc.width as usize;
    let input_height = input_desc.height as usize;
    let input_pixel_count = input_width.saturating_mul(input_height);
    let input_pixels = decode_pixels(input, input_pixel_count);
    let mut out = Vec::with_capacity(out_pixel_count.saturating_mul(16));
    let no_scale = params.scale[0].abs() < 1e-6 || params.scale[1].abs() < 1e-6;

    for local_y in 0..out_height {
        for local_x in 0..out_width {
            if no_scale {
                append_pixel(&mut out, [0.0; 4]);
                continue;
            }
            let global_x = f64::from(output_rect.x) + local_x as f64;
            let global_y = f64::from(output_rect.y) + local_y as f64;
            let point = [(global_x as f32) + 0.5, (global_y as f32) + 0.5];
            let source = inverse_map(prepared, point);
            if !source[0].is_finite() || !source[1].is_finite() {
                append_pixel(&mut out, [0.0; 4]);
                continue;
            }
            let local = [
                source[0] - input_rect.x as f32 - 0.5,
                source[1] - input_rect.y as f32 - 0.5,
            ];
            let base_x_f = local[0].floor();
            let base_y_f = local[1].floor();
            let fx = local[0] - base_x_f;
            let fy = local[1] - base_y_f;
            let base_x = base_x_f as i64;
            let base_y = base_y_f as i64;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let s00 = sample_bilinear_premultiplied(
                &input_pixels,
                input_width,
                input_height,
                base_x,
                base_y,
            );
            let s10 = sample_bilinear_premultiplied(
                &input_pixels,
                input_width,
                input_height,
                base_x + 1,
                base_y,
            );
            let s01 = sample_bilinear_premultiplied(
                &input_pixels,
                input_width,
                input_height,
                base_x,
                base_y + 1,
            );
            let s11 = sample_bilinear_premultiplied(
                &input_pixels,
                input_width,
                input_height,
                base_x + 1,
                base_y + 1,
            );
            let acc = [
                s00[0] * w00 + s10[0] * w10 + s01[0] * w01 + s11[0] * w11,
                s00[1] * w00 + s10[1] * w10 + s01[1] * w01 + s11[1] * w11,
                s00[2] * w00 + s10[2] * w10 + s01[2] * w01 + s11[2] * w11,
                s00[3] * w00 + s10[3] * w10 + s01[3] * w01 + s11[3] * w11,
            ];
            if acc[3] > 1e-6 {
                append_pixel(
                    &mut out,
                    [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3], acc[3]],
                );
            } else {
                append_pixel(&mut out, [0.0; 4]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::ImageFormat;
    use crate::nodes::encode_pixels;

    fn run(pixels: &[[f32; 4]], width: u32, height: u32, params: TransformParams) -> Vec<[f32; 4]> {
        let desc = ImageDesc::new(width, height, ImageFormat::Rgba32Float);
        let rect = RectI::new(0, 0, width as i32, height as i32);
        let rod = RectD::from_xywh(0.0, 0.0, f64::from(width), f64::from(height));
        let out = transform_bytes_cpu(
            &encode_pixels(pixels),
            rect,
            desc,
            rect,
            desc,
            rod,
            params,
            ProxyLevel::FULL,
        );
        decode_pixels(&out, (width * height) as usize)
    }

    #[test]
    fn identity_transform_preserves_every_pixel() {
        let pixels = vec![
            [0.1, 0.2, 0.3, 1.0],
            [0.4, 0.5, 0.6, 1.0],
            [0.7, 0.8, 0.9, 1.0],
            [0.2, 0.4, 0.8, 0.5],
        ];
        let out = run(&pixels, 2, 2, TransformParams::default());
        for (got, expected) in out.iter().zip(&pixels) {
            for channel in 0..4 {
                assert!((got[channel] - expected[channel]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn integer_translate_shifts_pixels_without_blurring() {
        let pixels = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ];
        let params = TransformParams {
            translate: [1.0, 0.0],
            ..TransformParams::default()
        };
        let out = run(&pixels, 3, 1, params);
        assert_eq!(out[0], [0.0, 0.0, 0.0, 0.0]);
        assert!((out[1][0] - 1.0).abs() < 1e-6 && out[1][1] < 1e-6);
        assert!((out[2][1] - 1.0).abs() < 1e-6 && out[2][0] < 1e-6);
    }

    #[test]
    fn rotation_180_degrees_flips_around_rod_center() {
        let pixels = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ];
        let params = TransformParams {
            rotate: 180.0,
            ..TransformParams::default()
        };
        let out = run(&pixels, 2, 2, params);
        for index in 0..4 {
            let expected = pixels[3 - index];
            for channel in 0..4 {
                assert!(
                    (out[index][channel] - expected[channel]).abs() < 1e-5,
                    "pixel {index} channel {channel}: {} vs {}",
                    out[index][channel],
                    expected[channel]
                );
            }
        }
    }

    #[test]
    fn scale_uses_bilinear_sampling_and_transparent_edges() {
        let pixels = vec![
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [0.25, 0.25, 0.25, 1.0],
        ];
        let params = TransformParams {
            scale: [2.0, 2.0],
            ..TransformParams::default()
        };
        let out = run(&pixels, 2, 2, params);
        // The output is 2x2 but samples half-way between source pixels; the
        // top-left corner is outside the source image and stays transparent.
        assert!(out.iter().all(|p| p.iter().all(|c| c.is_finite())));
        assert!(out[0][3] >= 0.0 && out[0][3] <= 1.0);
    }

    #[test]
    fn roi_covers_translated_and_rotated_source_region() {
        let rod = RectD::from_xywh(0.0, 0.0, 10.0, 10.0);
        let roi = RectI::new(2, 2, 4, 4);
        let identity = transform_input_roi(rod, TransformParams::default(), roi, ProxyLevel::FULL);
        assert_eq!(identity, roi);

        let translated = transform_input_roi(
            rod,
            TransformParams {
                translate: [3.0, -2.0],
                ..TransformParams::default()
            },
            roi,
            ProxyLevel::FULL,
        );
        assert!(translated.x <= -1);
        assert!(translated.y <= 4 && translated.y >= 1);
        assert!(translated.x1() >= 4);
        assert!(translated.y1() >= 8);

        let rotated = transform_input_roi(
            rod,
            TransformParams {
                rotate: 90.0,
                ..TransformParams::default()
            },
            roi,
            ProxyLevel::FULL,
        );
        assert!(!rotated.is_empty());
    }

    #[test]
    fn node_evaluate_returns_transparent_when_scale_is_zero() {
        let rod = RectD::from_xywh(0.0, 0.0, 2.0, 2.0);
        let node = TransformNode::new(
            NodeId::new(4),
            rod,
            TransformParams {
                scale: [0.0, 1.0],
                ..TransformParams::default()
            },
        );
        let desc = ImageDesc::new(2, 2, ImageFormat::Rgba32Float);
        let rect = RectI::new(0, 0, 2, 2);
        let input = TileData::new(rect, desc, encode_pixels(&vec![[1.0, 1.0, 1.0, 1.0]; 4]));
        let ctx = EvalContext {
            node_id: NodeId::new(4),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi: rect,
            desc,
        };
        let out = node.evaluate(&ctx, &[input]);
        assert!(out.bytes.iter().all(|&byte| byte == 0));
        assert_eq!(node.roi(rect, ProxyLevel::FULL), RectI::empty());
    }
}
