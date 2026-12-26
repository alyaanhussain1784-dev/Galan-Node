//! Linear RGBA32F `Grade` filter node backed by `grade.wgsl`.
//!
//! The node uses a supplied headless [`GpuContext`] compute pipeline when
//! available and otherwise performs the identical arithmetic on the CPU.

use std::sync::Arc;

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::gpu::GpuContext;
use super::{append_pixel, empty_tile, hash_f32s, pixel_at};

const MIN_GAMMA: f32 = 1e-6;

/// Per-channel lift, gamma, gain and multiply grade parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradeParams {
    pub lift: [f32; 4],
    pub gamma: [f32; 4],
    pub gain: [f32; 4],
    pub multiply: [f32; 4],
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            lift: [0.0; 4],
            gamma: [1.0; 4],
            gain: [1.0; 4],
            multiply: [1.0; 4],
        }
    }
}

impl GradeParams {
    /// Neutral grade: `lift=0, gamma=1, gain=1, multiply=1`.
    pub fn identity() -> Self {
        Self::default()
    }
}

/// Linear RGBA32F grade node.
#[derive(Clone)]
pub struct GradeNode {
    id: NodeId,
    rod: RectD,
    params: GradeParams,
    gpu: Option<Arc<GpuContext>>,
}

impl GradeNode {
    pub fn new(id: NodeId, rod: RectD, params: GradeParams) -> Self {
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

    pub fn params(&self) -> GradeParams {
        self.params
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }
}

impl Node for GradeNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        let mut values = [0.0f32; 16];
        values[0..4].copy_from_slice(&self.params.lift);
        values[4..8].copy_from_slice(&self.params.gamma);
        values[8..12].copy_from_slice(&self.params.gain);
        values[12..16].copy_from_slice(&self.params.multiply);
        hash_f32s(&values)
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
            return empty_tile(ctx.roi, ctx.desc);
        };

        if let Some(gpu) = &self.gpu {
            if let Ok(bytes) = gpu.grade(&input.bytes, ctx.desc, self.params) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = grade_bytes_cpu(&input.bytes, ctx.desc, self.params);
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

/// CPU reference implementation matching `grade.wgsl`.
///
/// `out = pow(max(src * multiply * gain + lift, 0), 1 / max(gamma, 1e-6))`.
pub fn grade_bytes_cpu(input: &[u8], desc: ImageDesc, params: GradeParams) -> Vec<u8> {
    if desc.is_empty() {
        return Vec::new();
    }
    let pixel_count = (desc.width as usize).saturating_mul(desc.height as usize);
    let mut out = Vec::with_capacity(pixel_count.saturating_mul(16));

    let mut inverse_gamma = [0.0f32; 4];
    for channel in 0..4 {
        let gamma = params.gamma[channel].max(MIN_GAMMA);
        inverse_gamma[channel] = 1.0 / gamma;
    }

    for index in 0..pixel_count {
        let src = pixel_at(input, index);
        let mut dst = [0.0f32; 4];
        for channel in 0..4 {
            let scaled = (src[channel] * params.multiply[channel] * params.gain[channel]
                + params.lift[channel])
                .max(0.0);
            dst[channel] = scaled.powf(inverse_gamma[channel]);
        }
        append_pixel(&mut out, dst);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::{ImageFormat, TileData};
    use crate::nodes::{decode_pixels, encode_pixels};

    #[test]
    fn default_params_match_identity_and_known_formula() {
        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let input_pixels = [[0.25, 0.5, 0.75, 1.0], [0.0, 0.1, 0.9, 1.0]];
        let input = encode_pixels(&input_pixels);

        let neutral = grade_bytes_cpu(&input, desc, GradeParams::default());
        for (got, expected) in decode_pixels(&neutral, 2).iter().zip(input_pixels) {
            for channel in 0..4 {
                assert!((got[channel] - expected[channel]).abs() < 1e-6);
            }
        }

        let params = GradeParams {
            lift: [0.1, 0.0, 0.0, 0.0],
            gamma: [2.0, 1.0, 2.0, 1.0],
            gain: [2.0, 0.5, 1.0, 1.0],
            multiply: [1.0, 2.0, 1.0, 1.0],
        };
        let graded = grade_bytes_cpu(&input, desc, params);
        let pixels = decode_pixels(&graded, 2);
        // Channel 0: (0.25*1*2 + 0.1)^(1/2) = sqrt(0.6).
        assert!((pixels[0][0] - 0.6f32.sqrt()).abs() < 1e-6);
        // Channel 1: 0.5*2*0.5 = 0.5 with gamma 1.
        assert!((pixels[0][1] - 0.5).abs() < 1e-6);
        // Clamp at zero before gamma: (0*1 + 0) = 0 for channel 2.
        assert!((pixels[1][2] - 0.9f32.sqrt()).abs() < 1e-6);
        assert!((pixels[0][3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn evaluate_uses_cpu_fallback_without_gpu() {
        let rod = RectD::from_xywh(0.0, 0.0, 2.0, 1.0);
        let node = GradeNode::new(NodeId::new(2), rod, GradeParams::default());
        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let input = TileData::new(
            RectI::new(0, 0, 2, 1),
            desc,
            encode_pixels(&[[0.5, 0.25, 0.0, 1.0], [1.0, 0.0, 0.5, 1.0]]),
        );
        let ctx = EvalContext {
            node_id: NodeId::new(2),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi: RectI::new(0, 0, 2, 1),
            desc,
        };
        let out = node.evaluate(&ctx, &[input]);
        assert_eq!(out.desc, desc);
        assert_eq!(out.rect, RectI::new(0, 0, 2, 1));
        let pixels = decode_pixels(&out.bytes, 2);
        assert!((pixels[0][0] - 0.5).abs() < 1e-6);
        assert!((pixels[1][2] - 0.5).abs() < 1e-6);
    }
}
