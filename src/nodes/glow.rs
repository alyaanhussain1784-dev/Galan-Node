//! Three-pass linear RGBA32F `Glow` node backed by `glow.wgsl`.
//!
//! Extracts Rec.709 highlights above `threshold`, blurs them with a separable
//! Gaussian kernel (`radius`, derived `sigma = radius / 2` scaled by the
//! active proxy level), and adds `blurred * intensity * mix` back onto the
//! source image while preserving alpha.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::blur::{blur_axis, compute_blur_mid_rect, gaussian_weights};
use super::gpu::GpuContext;
use super::merge::sanitize_mix;
use super::{append_pixel, decode_pixels, empty_tile, hash_f32s, rec709_luma, sample_pixels};

/// Parameters for [`GlowNode`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlowParams {
    /// Minimum Rec.709 luminance before highlights contribute to the glow.
    pub threshold: f32,
    /// Full-resolution blur kernel radius in pixels (`sigma = radius / 2`).
    pub radius: f32,
    /// Strength multiplier applied to the blurred highlight buffer.
    pub intensity: f32,
    /// Additive blend factor in `[0.0, 1.0]` (`0.0` = pass-through).
    pub mix: f32,
}

impl Default for GlowParams {
    fn default() -> Self {
        Self {
            threshold: 0.8,
            radius: 12.0,
            intensity: 1.0,
            mix: 1.0,
        }
    }
}

impl GlowParams {
    /// Neutral glow (`mix = 0.0`) passing the source through unchanged.
    pub fn identity() -> Self {
        Self {
            mix: 0.0,
            ..Self::default()
        }
    }

    pub(crate) fn sanitized(self) -> Self {
        Self {
            threshold: if self.threshold.is_finite() {
                self.threshold.max(0.0)
            } else {
                0.8
            },
            radius: if self.radius.is_finite() {
                self.radius.max(0.0)
            } else {
                0.0
            },
            intensity: if self.intensity.is_finite() {
                self.intensity.max(0.0)
            } else {
                1.0
            },
            mix: sanitize_mix(self.mix),
        }
    }

    pub fn is_identity(self) -> bool {
        let p = self.sanitized();
        p.mix <= 0.0 || p.intensity <= 0.0
    }
}

/// Linear RGBA32F thresholded highlight glow node.
#[derive(Clone)]
pub struct GlowNode {
    id: NodeId,
    rod: RectD,
    params: GlowParams,
    gpu: Option<Arc<GpuContext>>,
}

impl GlowNode {
    pub fn new(id: NodeId, rod: RectD, params: GlowParams) -> Self {
        Self {
            id,
            rod,
            params: params.sanitized(),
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

    pub fn params(&self) -> GlowParams {
        self.params
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }

    /// Proxy-scaled integer kernel radius (pixels) and sigma.
    pub(crate) fn effective_kernel(&self, proxy: ProxyLevel) -> (i32, f32) {
        effective_glow_kernel(self.params.radius, proxy)
    }
}

pub(crate) fn effective_glow_kernel(radius: f32, proxy: ProxyLevel) -> (i32, f32) {
    let clean_radius = if radius.is_finite() {
        radius.max(0.0)
    } else {
        0.0
    };
    let divisor = f64::from(proxy.divisor());
    let kernel_radius = if clean_radius <= 0.0 {
        0
    } else {
        (f64::from(clean_radius) / divisor)
            .ceil()
            .clamp(0.0, i32::MAX as f64) as i32
    };
    let sigma = (f64::from(clean_radius * 0.5) / divisor) as f32;
    (kernel_radius, sigma)
}

impl Node for GlowNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        hash_f32s(&[
            self.params.threshold,
            self.params.radius,
            self.params.intensity,
            self.params.mix,
        ])
    }

    fn rod(&self) -> RectD {
        self.rod
    }

    fn roi(&self, output_roi: RectI, proxy: ProxyLevel) -> RectI {
        if self.params.is_identity() {
            return output_roi;
        }
        let (radius, _) = self.effective_kernel(proxy);
        output_roi.expand(radius)
    }

    fn is_identity(&self) -> bool {
        self.params.is_identity()
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[TileData]) -> TileData {
        if ctx.desc.is_empty() {
            return TileData::zeroed(ctx.roi, ctx.desc);
        }
        let Some(input) = inputs.first() else {
            return empty_tile(ctx.roi, ctx.desc);
        };

        let (radius, sigma) = self.effective_kernel(ctx.proxy);
        if let Some(gpu) = &self.gpu {
            if let Ok(bytes) = gpu.glow(
                &input.bytes,
                input.rect,
                input.desc,
                ctx.roi,
                ctx.desc,
                radius,
                sigma,
                self.params,
            ) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = glow_bytes_cpu(
            &input.bytes,
            input.rect,
            input.desc,
            ctx.roi,
            ctx.desc,
            radius,
            sigma,
            self.params,
        );
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

/// CPU reference implementation matching the three-pass `glow.wgsl` pipeline.
#[allow(clippy::too_many_arguments)]
pub fn glow_bytes_cpu(
    input: &[u8],
    input_rect: RectI,
    input_desc: ImageDesc,
    output_rect: RectI,
    output_desc: ImageDesc,
    radius: i32,
    sigma: f32,
    params: GlowParams,
) -> Vec<u8> {
    if output_desc.is_empty() {
        return Vec::new();
    }
    let params = params.sanitized();
    let radius = radius.max(0);
    let out_width = output_desc.width as usize;
    let out_height = output_desc.height as usize;

    let Some((mid_rect, mid_height_u32)) =
        compute_blur_mid_rect(input_rect, output_rect, output_desc, radius)
    else {
        return vec![0u8; output_desc.byte_size()];
    };
    let mid_height = mid_height_u32 as usize;

    let input_width = input_desc.width as usize;
    let input_height = input_desc.height as usize;
    let input_pixels = decode_pixels(input, input_width.saturating_mul(input_height));

    // Pass 1: thresholded highlight extraction on the source tile.
    let mut extracted = Vec::with_capacity(input_pixels.len());
    for &src in &input_pixels {
        let brightness = rec709_luma([src[0], src[1], src[2]]);
        let excess = (brightness - params.threshold).max(0.0);
        let factor = if brightness > 1e-6 {
            excess / brightness
        } else {
            0.0
        };
        extracted.push([
            src[0] * factor,
            src[1] * factor,
            src[2] * factor,
            src[3] * factor,
        ]);
    }

    // Pass 2 & 3: separable Gaussian blur + additive mix.
    let weights = gaussian_weights(radius, sigma);
    let horizontal = blur_axis(
        &extracted,
        input_width,
        input_height,
        input_rect,
        mid_rect,
        out_width,
        mid_height,
        radius,
        &weights,
        true,
    );
    let blurred = blur_axis(
        &horizontal,
        out_width,
        mid_height,
        mid_rect,
        output_rect,
        out_width,
        out_height,
        radius,
        &weights,
        false,
    );

    let amount = params.intensity * params.mix;
    let mut out = Vec::with_capacity(out_width.saturating_mul(out_height).saturating_mul(16));
    for local_y in 0..out_height {
        let global_y = output_rect.y as i64 + local_y as i64;
        for local_x in 0..out_width {
            let global_x = output_rect.x as i64 + local_x as i64;
            let orig = if global_x >= i32::MIN as i64
                && global_x <= i32::MAX as i64
                && global_y >= i32::MIN as i64
                && global_y <= i32::MAX as i64
            {
                sample_pixels(
                    &input_pixels,
                    input_width,
                    input_height,
                    input_rect,
                    global_x as i32,
                    global_y as i32,
                )
                .unwrap_or([0.0; 4])
            } else {
                [0.0; 4]
            };
            let glow_pixel = blurred[local_y * out_width + local_x];
            append_pixel(
                &mut out,
                [
                    orig[0] + glow_pixel[0] * amount,
                    orig[1] + glow_pixel[1] * amount,
                    orig[2] + glow_pixel[2] * amount,
                    orig[3],
                ],
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cache::TileCache;
    use crate::core::image::ImageFormat;
    use crate::graph::{Dag, Evaluator};
    use crate::nodes::encode_pixels;
    use crate::nodes::read::ReadNode;

    #[test]
    fn identity_mix_zero_or_below_threshold_preserves_image() {
        let rod = RectD::from_xywh(0.0, 0.0, 5.0, 5.0);
        let identity_node = GlowNode::new(NodeId::new(2), rod, GlowParams::identity());
        assert!(identity_node.is_identity());
        let roi = RectI::new(1, 1, 3, 3);
        assert_eq!(identity_node.roi(roi, ProxyLevel::FULL), roi);

        let desc = ImageDesc::new(5, 5, ImageFormat::Rgba32Float);
        let rect = RectI::new(0, 0, 5, 5);
        let mut pixels = vec![[0.2, 0.3, 0.4, 1.0]; 25];
        pixels[12] = [2.5, 2.0, 1.5, 0.9];
        let input = encode_pixels(&pixels);

        // Mix = 0 preserves every pixel directly in CPU helper as well.
        let out_zero_mix = decode_pixels(
            &glow_bytes_cpu(
                &input,
                rect,
                desc,
                rect,
                desc,
                3,
                1.5,
                GlowParams::identity(),
            ),
            25,
        );
        for (got, want) in out_zero_mix.iter().zip(&pixels) {
            for c in 0..4 {
                assert!((got[c] - want[c]).abs() < 1e-6);
            }
        }

        // High threshold extracts nothing and preserves every pixel.
        let high_thresh = GlowParams {
            threshold: 10.0,
            radius: 3.0,
            intensity: 2.0,
            mix: 1.0,
        };
        let out_high_thresh = decode_pixels(
            &glow_bytes_cpu(&input, rect, desc, rect, desc, 3, 1.5, high_thresh),
            25,
        );
        for (got, want) in out_high_thresh.iter().zip(&pixels) {
            for c in 0..4 {
                assert!((got[c] - want[c]).abs() < 1e-6);
            }
        }

        // Evaluator skips evaluate() when identity.
        let mut dag = Dag::new();
        let read = ReadNode::from_linear_bytes(NodeId::new(1), 5, 5, input).unwrap();
        dag.add_node(Box::new(read)).unwrap();
        dag.add_node(Box::new(identity_node)).unwrap();
        dag.connect(NodeId::new(1), NodeId::new(2), 0).unwrap();
        let cache = TileCache::new(1024 * 1024);
        let mut evaluator = Evaluator::new(&cache);
        let tile = evaluator
            .evaluate(&mut dag, NodeId::new(2), 0, ProxyLevel::FULL, rect)
            .unwrap();
        assert_eq!(evaluator.stats().identity_passthroughs, 1);
        assert_eq!(decode_pixels(&tile.bytes, 25), pixels);
    }

    #[test]
    fn highlight_impulse_blooms_additively_into_neighbors() {
        let desc = ImageDesc::new(5, 5, ImageFormat::Rgba32Float);
        let rect = RectI::new(0, 0, 5, 5);
        let mut pixels = vec![[0.1, 0.1, 0.1, 1.0]; 25];
        pixels[12] = [2.0, 2.0, 2.0, 0.8];
        let params = GlowParams {
            threshold: 0.5,
            radius: 2.0,
            intensity: 1.0,
            mix: 1.0,
        };
        let out = decode_pixels(
            &glow_bytes_cpu(
                &encode_pixels(&pixels),
                rect,
                desc,
                rect,
                desc,
                2,
                1.0,
                params,
            ),
            25,
        );
        // Neighboring pixel (2,1) receives positive additive bloom while keeping its alpha.
        assert!(out[7][0] > 0.1);
        assert!((out[7][3] - 1.0).abs() < 1e-6);
        // Center pixel keeps its alpha (0.8) and gets brighter.
        assert!(out[12][0] > 2.0);
        assert!((out[12][3] - 0.8).abs() < 1e-6);
    }
}
