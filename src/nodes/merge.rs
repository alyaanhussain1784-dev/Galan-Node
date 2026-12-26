//! Linear RGBA32F `Merge` node backed by `merge.wgsl`.
//!
//! Input 0 is the background/back plate, input 1 is the foreground/front
//! plate and input 2 is an optional mask (luma x alpha). Supported blend modes
//! are `Over`, `Plus`, `Multiply` and `Screen`, mixed with the background by
//! the `mix` amount (`0.0` = background only, `1.0` = full blend). The node
//! uses an attached headless [`GpuContext`] compute pipeline when available
//! and otherwise performs the identical arithmetic on the CPU.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::gpu::GpuContext;
use super::{append_pixel, empty_tile, hash_bytes, pixel_at};

/// Supported blend operations for [`MergeNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BlendMode {
    /// Foreground composited over background (`fg over bg`).
    #[default]
    Over,
    /// Additive composite (`fg + bg`).
    Plus,
    /// Multiplicative composite (`fg * bg`).
    Multiply,
    /// Screen composite (`fg + bg - fg * bg`).
    Screen,
}

impl BlendMode {
    /// All blend modes in menu order.
    pub const ALL: [Self; 4] = [Self::Over, Self::Plus, Self::Multiply, Self::Screen];

    pub const fn label(self) -> &'static str {
        match self {
            BlendMode::Over => "Over",
            BlendMode::Plus => "Plus",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
        }
    }

    pub(crate) const fn as_u32(self) -> u32 {
        match self {
            BlendMode::Over => 0,
            BlendMode::Plus => 1,
            BlendMode::Multiply => 2,
            BlendMode::Screen => 3,
        }
    }
}

/// Blend mode and mix amount for [`MergeNode`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MergeParams {
    pub mode: BlendMode,
    /// Blend amount in `[0.0, 1.0]`: `0` keeps background, `1` is full blend.
    pub mix: f32,
}

impl Default for MergeParams {
    fn default() -> Self {
        Self {
            mode: BlendMode::Over,
            mix: 1.0,
        }
    }
}

impl MergeParams {
    pub fn identity() -> Self {
        Self::default()
    }
}

pub(crate) fn sanitize_mix(mix: f32) -> f32 {
    if mix.is_finite() {
        mix.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Linear RGBA32F merge/composite node.
#[derive(Clone)]
pub struct MergeNode {
    id: NodeId,
    rod: RectD,
    params: MergeParams,
    gpu: Option<Arc<GpuContext>>,
}

impl MergeNode {
    pub fn new(id: NodeId, rod: RectD, params: MergeParams) -> Self {
        Self {
            id,
            rod,
            params,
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

    pub fn params(&self) -> MergeParams {
        self.params
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }
}

impl Node for MergeNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        let mode = u64::from(self.params.mode.as_u32());
        let mix = u64::from(sanitize_mix(self.params.mix).to_bits());
        hash_bytes(&[], &[mode, mix])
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
        let Some(background) = inputs.first() else {
            return empty_tile(ctx.roi, ctx.desc);
        };
        let foreground = inputs.get(1);
        let mask = inputs.get(2);

        if foreground.is_none() {
            return TileData::new(ctx.roi, ctx.desc, background.bytes.clone());
        }

        if let Some(gpu) = &self.gpu {
            if let Ok(bytes) = gpu.merge(
                &background.bytes,
                &foreground.expect("checked above").bytes,
                mask.map(|tile| tile.bytes.as_slice()),
                ctx.desc,
                self.params,
            ) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = merge_bytes_cpu(
            &background.bytes,
            &foreground.expect("checked above").bytes,
            mask.map(|tile| tile.bytes.as_slice()),
            ctx.desc,
            self.params,
        );
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

/// Blend one straight-alpha pixel; mirrors the `merge.wgsl` arithmetic.
fn blend_pixel(
    background: [f32; 4],
    foreground: [f32; 4],
    mask: f32,
    mode: BlendMode,
    mix: f32,
) -> [f32; 4] {
    let mask = mask.clamp(0.0, 1.0);
    let bg_a = background[3].clamp(0.0, 1.0);
    let fg_a = foreground[3].clamp(0.0, 1.0) * mask;

    let bg_p = [
        background[0] * bg_a,
        background[1] * bg_a,
        background[2] * bg_a,
    ];
    let fg_p = [
        foreground[0] * fg_a,
        foreground[1] * fg_a,
        foreground[2] * fg_a,
    ];

    let (out_a_unclamped, out_p) = match mode {
        BlendMode::Over => (
            fg_a + bg_a * (1.0 - fg_a),
            [
                fg_p[0] + bg_p[0] * (1.0 - fg_a),
                fg_p[1] + bg_p[1] * (1.0 - fg_a),
                fg_p[2] + bg_p[2] * (1.0 - fg_a),
            ],
        ),
        BlendMode::Plus => (
            fg_a + bg_a,
            [fg_p[0] + bg_p[0], fg_p[1] + bg_p[1], fg_p[2] + bg_p[2]],
        ),
        BlendMode::Multiply => (
            fg_a + bg_a - fg_a * bg_a,
            [
                fg_p[0] * (1.0 - bg_a)
                    + bg_p[0] * (1.0 - fg_a)
                    + foreground[0] * (fg_a * bg_a) * background[0],
                fg_p[1] * (1.0 - bg_a)
                    + bg_p[1] * (1.0 - fg_a)
                    + foreground[1] * (fg_a * bg_a) * background[1],
                fg_p[2] * (1.0 - bg_a)
                    + bg_p[2] * (1.0 - fg_a)
                    + foreground[2] * (fg_a * bg_a) * background[2],
            ],
        ),
        BlendMode::Screen => {
            let screen = [
                foreground[0] + background[0] - foreground[0] * background[0],
                foreground[1] + background[1] - foreground[1] * background[1],
                foreground[2] + background[2] - foreground[2] * background[2],
            ];
            (
                fg_a + bg_a - fg_a * bg_a,
                [
                    fg_p[0] * (1.0 - bg_a) + bg_p[0] * (1.0 - fg_a) + screen[0] * (fg_a * bg_a),
                    fg_p[1] * (1.0 - bg_a) + bg_p[1] * (1.0 - fg_a) + screen[1] * (fg_a * bg_a),
                    fg_p[2] * (1.0 - bg_a) + bg_p[2] * (1.0 - fg_a) + screen[2] * (fg_a * bg_a),
                ],
            )
        }
    };

    let out_a = out_a_unclamped.clamp(0.0, 1.0);
    let blended = if out_a > 1e-6 {
        [out_p[0] / out_a, out_p[1] / out_a, out_p[2] / out_a]
    } else {
        [0.0, 0.0, 0.0]
    };
    let amount = sanitize_mix(mix);
    [
        background[0] + (blended[0] - background[0]) * amount,
        background[1] + (blended[1] - background[1]) * amount,
        background[2] + (blended[2] - background[2]) * amount,
        background[3] + (out_a - background[3]) * amount,
    ]
}

/// CPU reference implementation matching `merge.wgsl`.
///
/// `mask` is an optional RGBA32F tile; its mask value is
/// `clamp(luma(rgb) * alpha, 0, 1)`. A missing mask acts as white (`1.0`).
pub fn merge_bytes_cpu(
    background: &[u8],
    foreground: &[u8],
    mask: Option<&[u8]>,
    desc: ImageDesc,
    params: MergeParams,
) -> Vec<u8> {
    if desc.is_empty() {
        return Vec::new();
    }
    let pixel_count = (desc.width as usize).saturating_mul(desc.height as usize);
    let byte_len = pixel_count.saturating_mul(16);
    if foreground.len() < byte_len || background.len() < byte_len {
        let mut out = vec![0u8; byte_len];
        let available = background.len().min(byte_len);
        out[..available].copy_from_slice(&background[..available]);
        return out;
    }
    let mut out = Vec::with_capacity(byte_len);
    for index in 0..pixel_count {
        let bg = pixel_at(background, index);
        let fg = pixel_at(foreground, index);
        let mask_value = match mask {
            Some(bytes) if index.saturating_add(1).saturating_mul(16) <= bytes.len() => {
                let m = pixel_at(bytes, index);
                let luma = 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2];
                (luma * m[3]).clamp(0.0, 1.0)
            }
            Some(_) => 1.0,
            None => 1.0,
        };
        let result = blend_pixel(bg, fg, mask_value, params.mode, params.mix);
        append_pixel(&mut out, result);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::ImageFormat;
    use crate::nodes::{decode_pixels, encode_pixels};

    fn blend(mode: BlendMode, mix: f32) -> Vec<[f32; 4]> {
        let desc = ImageDesc::new(1, 1, ImageFormat::Rgba32Float);
        let bg = encode_pixels(&[[0.2, 0.4, 0.6, 1.0]]);
        let fg = encode_pixels(&[[0.5, 0.25, 0.1, 1.0]]);
        let out = merge_bytes_cpu(&bg, &fg, None, desc, MergeParams { mode, mix });
        decode_pixels(&out, 1)
    }

    #[test]
    fn over_plus_multiply_screen_match_expected_opaque_results() {
        let over = blend(BlendMode::Over, 1.0)[0];
        assert!((over[0] - 0.5).abs() < 1e-6);
        assert!((over[1] - 0.25).abs() < 1e-6);
        assert!((over[2] - 0.1).abs() < 1e-6);
        assert!((over[3] - 1.0).abs() < 1e-6);

        let plus = blend(BlendMode::Plus, 1.0)[0];
        assert!((plus[0] - 0.7).abs() < 1e-6);
        assert!((plus[1] - 0.65).abs() < 1e-6);
        assert!((plus[2] - 0.7).abs() < 1e-6);

        let multiply = blend(BlendMode::Multiply, 1.0)[0];
        assert!((multiply[0] - 0.1).abs() < 1e-6);
        assert!((multiply[1] - 0.1).abs() < 1e-6);
        assert!((multiply[2] - 0.06).abs() < 1e-6);

        let screen = blend(BlendMode::Screen, 1.0)[0];
        // 0.2 + 0.5 - 0.1 = 0.6
        assert!((screen[0] - 0.6).abs() < 1e-6);
        // 0.4 + 0.25 - 0.1 = 0.55
        assert!((screen[1] - 0.55).abs() < 1e-6);
        // 0.6 + 0.1 - 0.06 = 0.64
        assert!((screen[2] - 0.64).abs() < 1e-6);
    }

    #[test]
    fn mix_slider_interpolates_between_background_and_blend() {
        let zero = blend(BlendMode::Over, 0.0)[0];
        assert!((zero[0] - 0.2).abs() < 1e-6);
        assert!((zero[1] - 0.4).abs() < 1e-6);
        assert!((zero[2] - 0.6).abs() < 1e-6);

        let half = blend(BlendMode::Over, 0.5)[0];
        assert!((half[0] - 0.35).abs() < 1e-6);
        assert!((half[1] - 0.325).abs() < 1e-6);
        assert!((half[2] - 0.35).abs() < 1e-6);
    }

    #[test]
    fn optional_mask_scales_foreground_contribution() {
        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let bg = encode_pixels(&[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]);
        let fg = encode_pixels(&[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]);
        let mask = encode_pixels(&[[0.5, 0.5, 0.5, 1.0], [1.0, 1.0, 1.0, 0.25]]);
        let params = MergeParams {
            mode: BlendMode::Over,
            mix: 1.0,
        };
        let out = merge_bytes_cpu(&bg, &fg, Some(&mask), desc, params);
        let pixels = decode_pixels(&out, 2);
        assert!((pixels[0][0] - 0.5).abs() < 1e-6);
        // The background is opaque, so Over keeps full output alpha while
        // the mask scales the foreground's color contribution.
        assert!((pixels[0][3] - 1.0).abs() < 1e-6);
        // 0.2126+0.7152+0.0722 = 1.0 luma x 0.25 alpha.
        assert!((pixels[1][0] - 0.25).abs() < 1e-6);
        assert!((pixels[1][3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn node_evaluate_handles_two_inputs_and_optional_mask_without_gpu() {
        let rod = RectD::from_xywh(0.0, 0.0, 2.0, 1.0);
        let node = MergeNode::new(
            NodeId::new(5),
            rod,
            MergeParams {
                mode: BlendMode::Screen,
                mix: 0.75,
            },
        );
        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let rect = RectI::new(0, 0, 2, 1);
        let bg = TileData::new(
            rect,
            desc,
            encode_pixels(&[[0.25, 0.25, 0.25, 1.0], [0.5, 0.5, 0.5, 1.0]]),
        );
        let fg = TileData::new(
            rect,
            desc,
            encode_pixels(&[[0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0]]),
        );
        let ctx = EvalContext {
            node_id: NodeId::new(5),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi: rect,
            desc,
        };
        let out = node.evaluate(&ctx, &[bg, fg]);
        let pixels = decode_pixels(&out.bytes, 2);
        // Screen(0.25,0.5)=0.625; mix 0.75 -> 0.25 + 0.375*0.75 = 0.53125.
        assert!((pixels[0][0] - 0.53125).abs() < 1e-6);
        // Screen(0.5,0.5)=0.75; mix 0.75 -> 0.5 + 0.25*0.75 = 0.6875.
        assert!((pixels[1][0] - 0.6875).abs() < 1e-6);
    }
}
