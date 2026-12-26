//! Linear RGBA32F `Clamp` node backed by `clamp.wgsl`.
//!
//! Clamps each RGBA channel independently between `min` and `max` and blends
//! the result with the source pixel via `mix`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::gpu::GpuContext;
use super::merge::sanitize_mix;
use super::{append_pixel, empty_tile, hash_f32s, pixel_at};

/// Per-channel min/max clamp parameters with mix slider.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClampParams {
    pub min: [f32; 4],
    pub max: [f32; 4],
    /// Blend amount in `[0.0, 1.0]` (`0.0` = pass-through, `1.0` = full clamp).
    pub mix: f32,
}

impl Default for ClampParams {
    fn default() -> Self {
        Self {
            min: [0.0; 4],
            max: [1.0; 4],
            mix: 1.0,
        }
    }
}

impl ClampParams {
    /// Neutral clamp (`mix = 0.0`) passing the source through unchanged.
    pub fn identity() -> Self {
        Self {
            mix: 0.0,
            ..Self::default()
        }
    }

    pub(crate) fn sanitized(self) -> Self {
        let mut min = [0.0f32; 4];
        let mut max = [1.0f32; 4];
        for c in 0..4 {
            min[c] = if self.min[c].is_finite() {
                self.min[c]
            } else {
                0.0
            };
            let raw_max = if self.max[c].is_finite() {
                self.max[c]
            } else {
                1.0
            };
            max[c] = raw_max.max(min[c]);
        }
        Self {
            min,
            max,
            mix: sanitize_mix(self.mix),
        }
    }

    pub fn is_identity(self) -> bool {
        self.sanitized().mix <= 0.0
    }
}

/// Linear RGBA32F per-channel clamp node.
#[derive(Clone)]
pub struct ClampNode {
    id: NodeId,
    rod: RectD,
    params: ClampParams,
    gpu: Option<Arc<GpuContext>>,
}

impl ClampNode {
    pub fn new(id: NodeId, rod: RectD, params: ClampParams) -> Self {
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

    pub fn params(&self) -> ClampParams {
        self.params
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }
}

impl Node for ClampNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        let mut values = [0.0f32; 9];
        values[0..4].copy_from_slice(&self.params.min);
        values[4..8].copy_from_slice(&self.params.max);
        values[8] = self.params.mix;
        hash_f32s(&values)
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

        if let Some(gpu) = &self.gpu {
            if let Ok(bytes) = gpu.clamp(&input.bytes, ctx.desc, self.params) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = clamp_bytes_cpu(&input.bytes, ctx.desc, self.params);
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

/// CPU reference implementation matching `clamp.wgsl`.
pub fn clamp_bytes_cpu(input: &[u8], desc: ImageDesc, params: ClampParams) -> Vec<u8> {
    if desc.is_empty() {
        return Vec::new();
    }
    let params = params.sanitized();
    let pixel_count = (desc.width as usize).saturating_mul(desc.height as usize);
    let mut out = Vec::with_capacity(pixel_count.saturating_mul(16));

    for index in 0..pixel_count {
        let src = pixel_at(input, index);
        let mut dst = [0.0f32; 4];
        for c in 0..4 {
            let clamped = src[c].clamp(params.min[c], params.max[c]);
            dst[c] = src[c] + (clamped - src[c]) * params.mix;
        }
        append_pixel(&mut out, dst);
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
    fn clamps_per_channel_and_blends_with_mix() {
        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let input = encode_pixels(&[[-0.5, 0.5, 2.0, 1.5], [0.25, 0.55, 0.5, 0.5]]);
        let params = ClampParams {
            min: [0.0, 0.2, 0.1, 0.0],
            max: [0.8, 0.6, 1.0, 1.0],
            mix: 0.5,
        };
        let out = decode_pixels(&clamp_bytes_cpu(&input, desc, params), 2);
        // -0.5 clamped to 0.0, 50% mix -> -0.25
        assert!((out[0][0] - (-0.25)).abs() < 1e-6);
        // 0.5 inside [0.2, 0.6] -> 0.5
        assert!((out[0][1] - 0.5).abs() < 1e-6);
        // 2.0 clamped to 1.0, 50% mix -> 1.5
        assert!((out[0][2] - 1.5).abs() < 1e-6);
        // 1.5 clamped to 1.0, 50% mix -> 1.25
        assert!((out[0][3] - 1.25).abs() < 1e-6);

        // Pixel 1 is already inside [min, max], so full clamp preserves it.
        let full = decode_pixels(
            &clamp_bytes_cpu(&input, desc, ClampParams { mix: 1.0, ..params }),
            2,
        );
        assert_eq!(full[0], [0.0, 0.5, 1.0, 1.0]);
        assert_eq!(full[1], [0.25, 0.55, 0.5, 0.5]);
    }

    #[test]
    fn identity_mix_zero_and_inverted_bounds_are_safe() {
        let rod = RectD::from_xywh(0.0, 0.0, 2.0, 1.0);
        let identity = ClampNode::new(NodeId::new(2), rod, ClampParams::identity());
        assert!(identity.is_identity());

        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let pixels = [[-1.0, 2.5, 0.3, 1.2], [0.1, 0.2, 0.3, 0.4]];
        let input = encode_pixels(&pixels);
        assert_eq!(
            decode_pixels(&clamp_bytes_cpu(&input, desc, ClampParams::identity()), 2),
            pixels
        );

        // Inverted min > max clamps safely without panicking.
        let swapped = ClampParams {
            min: [0.6; 4],
            max: [0.2; 4],
            mix: 1.0,
        };
        let clamped = decode_pixels(&clamp_bytes_cpu(&input, desc, swapped), 2);
        assert_eq!(clamped[0], [0.6; 4]);

        let mut dag = Dag::new();
        let read = ReadNode::from_linear_bytes(NodeId::new(1), 2, 1, input).unwrap();
        dag.add_node(Box::new(read)).unwrap();
        dag.add_node(Box::new(identity)).unwrap();
        dag.connect(NodeId::new(1), NodeId::new(2), 0).unwrap();
        let cache = TileCache::new(1024 * 1024);
        let mut evaluator = Evaluator::new(&cache);
        let tile = evaluator
            .evaluate(
                &mut dag,
                NodeId::new(2),
                0,
                ProxyLevel::FULL,
                RectI::new(0, 0, 2, 1),
            )
            .unwrap();
        assert_eq!(evaluator.stats().identity_passthroughs, 1);
        assert_eq!(decode_pixels(&tile.bytes, 2), pixels);
    }
}
