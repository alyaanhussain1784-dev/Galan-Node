//! Linear RGBA32F `ColorCorrect` node backed by `color_correct.wgsl`.
//!
//! Input 0 is the source image and input 1 is an optional mask (`luma * alpha`).
//! Parameters control white-balance (`temperature` and `tint`), `exposure` in
//! stops, `contrast` around a `0.18` linear mid-gray pivot and Rec.709
//! `saturation`. Alpha is preserved unchanged.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::gpu::GpuContext;
use super::{append_pixel, empty_tile, hash_f32s, mask_weight_at, pixel_at, rec709_luma};

const MID_GRAY_PIVOT: f32 = 0.18;

/// Parameters for [`ColorCorrectNode`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorCorrectParams {
    /// Rec.709 saturation (`0.0` = grayscale, `1.0` = unchanged).
    pub saturation: f32,
    /// Contrast around `0.18` linear mid-gray (`1.0` = unchanged).
    pub contrast: f32,
    /// Exposure adjustment in stops (`2^exposure` linear gain, `0.0` = unchanged).
    pub exposure: f32,
    /// Warm/cool white-balance shift (`-1.0` cool .. `+1.0` warm, `0.0` = unchanged).
    pub temperature: f32,
    /// Green/magenta tint shift (`-1.0` green .. `+1.0` magenta, `0.0` = unchanged).
    pub tint: f32,
}

impl Default for ColorCorrectParams {
    fn default() -> Self {
        Self {
            saturation: 1.0,
            contrast: 1.0,
            exposure: 0.0,
            temperature: 0.0,
            tint: 0.0,
        }
    }
}

impl ColorCorrectParams {
    /// Neutral color correction: all controls at identity.
    pub fn identity() -> Self {
        Self::default()
    }

    pub(crate) fn sanitized(self) -> Self {
        Self {
            saturation: if self.saturation.is_finite() {
                self.saturation.max(0.0)
            } else {
                1.0
            },
            contrast: if self.contrast.is_finite() {
                self.contrast.max(0.0)
            } else {
                1.0
            },
            exposure: if self.exposure.is_finite() {
                self.exposure.clamp(-20.0, 20.0)
            } else {
                0.0
            },
            temperature: if self.temperature.is_finite() {
                self.temperature.clamp(-2.0, 2.0)
            } else {
                0.0
            },
            tint: if self.tint.is_finite() {
                self.tint.clamp(-2.0, 2.0)
            } else {
                0.0
            },
        }
    }

    pub fn is_identity(self) -> bool {
        let p = self.sanitized();
        (p.saturation - 1.0).abs() < 1e-6
            && (p.contrast - 1.0).abs() < 1e-6
            && p.exposure.abs() < 1e-6
            && p.temperature.abs() < 1e-6
            && p.tint.abs() < 1e-6
    }
}

/// Linear RGBA32F color correction node with optional mask input.
#[derive(Clone)]
pub struct ColorCorrectNode {
    id: NodeId,
    rod: RectD,
    params: ColorCorrectParams,
    gpu: Option<Arc<GpuContext>>,
}

impl ColorCorrectNode {
    pub fn new(id: NodeId, rod: RectD, params: ColorCorrectParams) -> Self {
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

    pub fn params(&self) -> ColorCorrectParams {
        self.params
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }
}

impl Node for ColorCorrectNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        hash_f32s(&[
            self.params.saturation,
            self.params.contrast,
            self.params.exposure,
            self.params.temperature,
            self.params.tint,
        ])
    }

    fn rod(&self) -> RectD {
        self.rod
    }

    fn roi(&self, output_roi: RectI, _proxy: ProxyLevel) -> RectI {
        output_roi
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
        let mask = inputs.get(1);

        if let Some(gpu) = &self.gpu {
            if let Ok(bytes) = gpu.color_correct(
                &input.bytes,
                mask.map(|tile| tile.bytes.as_slice()),
                ctx.desc,
                self.params,
            ) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = color_correct_bytes_cpu(
            &input.bytes,
            mask.map(|tile| tile.bytes.as_slice()),
            ctx.desc,
            self.params,
        );
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

/// CPU reference implementation matching `color_correct.wgsl`.
pub fn color_correct_bytes_cpu(
    input: &[u8],
    mask: Option<&[u8]>,
    desc: ImageDesc,
    params: ColorCorrectParams,
) -> Vec<u8> {
    if desc.is_empty() {
        return Vec::new();
    }
    let params = params.sanitized();
    let pixel_count = (desc.width as usize).saturating_mul(desc.height as usize);
    let mut out = Vec::with_capacity(pixel_count.saturating_mul(16));

    let wb_r = (params.temperature * 0.5 + params.tint * 0.25).exp2();
    let wb_g = (-params.tint * 0.5).exp2();
    let wb_b = (-params.temperature * 0.5 + params.tint * 0.25).exp2();
    let exp_gain = params.exposure.exp2();
    let gains = [wb_r * exp_gain, wb_g * exp_gain, wb_b * exp_gain];

    for index in 0..pixel_count {
        let src = pixel_at(input, index);
        let mut rgb = [
            ((src[0] * gains[0] - MID_GRAY_PIVOT) * params.contrast + MID_GRAY_PIVOT).max(0.0),
            ((src[1] * gains[1] - MID_GRAY_PIVOT) * params.contrast + MID_GRAY_PIVOT).max(0.0),
            ((src[2] * gains[2] - MID_GRAY_PIVOT) * params.contrast + MID_GRAY_PIVOT).max(0.0),
        ];

        let gray = rec709_luma(rgb);
        for channel in &mut rgb {
            *channel = (gray + (*channel - gray) * params.saturation).max(0.0);
        }

        let mask_value = mask_weight_at(mask, index);
        let out_pixel = [
            src[0] + (rgb[0] - src[0]) * mask_value,
            src[1] + (rgb[1] - src[1]) * mask_value,
            src[2] + (rgb[2] - src[2]) * mask_value,
            src[3],
        ];
        append_pixel(&mut out, out_pixel);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cache::TileCache;
    use crate::core::image::ImageFormat;
    use crate::graph::{Dag, Evaluator};
    use crate::nodes::read::ReadNode;
    use crate::nodes::{decode_pixels, encode_pixels};

    #[test]
    fn identity_params_preserve_pixels_and_bypass_evaluation() {
        let rod = RectD::from_xywh(0.0, 0.0, 2.0, 2.0);
        let node = ColorCorrectNode::new(NodeId::new(2), rod, ColorCorrectParams::identity());
        assert!(node.is_identity());

        let pixels = [
            [0.2, 0.5, 0.8, 1.0],
            [0.0, 0.18, 1.4, 0.75],
            [0.9, 0.3, 0.1, 0.5],
            [0.4, 0.4, 0.4, 1.0],
        ];
        let desc = ImageDesc::new(2, 2, ImageFormat::Rgba32Float);
        let out = color_correct_bytes_cpu(
            &encode_pixels(&pixels),
            None,
            desc,
            ColorCorrectParams::identity(),
        );
        for (got, want) in decode_pixels(&out, 4).iter().zip(&pixels) {
            for c in 0..4 {
                assert!((got[c] - want[c]).abs() < 1e-6);
            }
        }

        let mut dag = Dag::new();
        let read = ReadNode::from_linear_bytes(NodeId::new(1), 2, 2, encode_pixels(&pixels))
            .expect("valid read");
        dag.add_node(Box::new(read)).unwrap();
        dag.add_node(Box::new(node)).unwrap();
        dag.connect(NodeId::new(1), NodeId::new(2), 0).unwrap();

        let cache = TileCache::new(1024 * 1024);
        let mut evaluator = Evaluator::new(&cache);
        let tile = evaluator
            .evaluate(
                &mut dag,
                NodeId::new(2),
                0,
                ProxyLevel::FULL,
                RectI::new(0, 0, 2, 2),
            )
            .unwrap();
        assert_eq!(evaluator.stats().identity_passthroughs, 1);
        assert_eq!(decode_pixels(&tile.bytes, 4), pixels);
    }

    #[test]
    fn exposure_saturation_contrast_and_mask_match_expected_math() {
        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let input = encode_pixels(&[[0.5, 0.25, 0.1, 0.8], [0.18, 0.18, 0.18, 1.0]]);
        let mask = encode_pixels(&[[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.5]]);

        // +1 stop exposure doubles values; zero saturation collapses to luma.
        let params = ColorCorrectParams {
            saturation: 0.0,
            contrast: 1.0,
            exposure: 1.0,
            temperature: 0.0,
            tint: 0.0,
        };
        let out = decode_pixels(&color_correct_bytes_cpu(&input, None, desc, params), 2);
        let expected_luma = rec709_luma([1.0, 0.5, 0.2]);
        for c in 0..3 {
            assert!((out[0][c] - expected_luma).abs() < 1e-6);
            assert!((out[1][c] - 0.36).abs() < 1e-6);
        }
        assert!((out[0][3] - 0.8).abs() < 1e-6);

        // Mask = 0 keeps pixel 0 untouched; mask = 0.5 blends pixel 1 halfway.
        let masked = decode_pixels(
            &color_correct_bytes_cpu(&input, Some(&mask), desc, params),
            2,
        );
        assert!((masked[0][0] - 0.5).abs() < 1e-6);
        assert!((masked[0][1] - 0.25).abs() < 1e-6);
        assert!((masked[1][0] - (0.18 + (0.36 - 0.18) * 0.5)).abs() < 1e-6);

        // Contrast around 0.18 keeps 0.18 fixed.
        let contrast_only = ColorCorrectParams {
            contrast: 2.5,
            ..ColorCorrectParams::default()
        };
        let contrasted = decode_pixels(
            &color_correct_bytes_cpu(&input, None, desc, contrast_only),
            2,
        );
        for c in 0..3 {
            assert!((contrasted[1][c] - 0.18).abs() < 1e-6);
        }
    }
}
