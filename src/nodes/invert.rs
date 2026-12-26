//! Linear RGBA32F `Invert` node backed by `invert.wgsl`.
//!
//! Supports inverting `RGB` (preserving alpha), `RGBA`, or `Alpha` (preserving
//! RGB) via `1.0 - value`, blended with the original pixel by `mix`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::gpu::GpuContext;
use super::merge::sanitize_mix;
use super::{append_pixel, empty_tile, hash_bytes, pixel_at};

/// Channel subsets supported by [`InvertNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum InvertChannels {
    #[default]
    Rgb,
    Rgba,
    Alpha,
}

impl InvertChannels {
    pub const ALL: [Self; 3] = [Self::Rgb, Self::Rgba, Self::Alpha];

    pub const fn label(self) -> &'static str {
        match self {
            InvertChannels::Rgb => "RGB",
            InvertChannels::Rgba => "RGBA",
            InvertChannels::Alpha => "Alpha",
        }
    }

    pub(crate) const fn as_u32(self) -> u32 {
        match self {
            InvertChannels::Rgb => 0,
            InvertChannels::Rgba => 1,
            InvertChannels::Alpha => 2,
        }
    }
}

/// Parameters for [`InvertNode`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InvertParams {
    pub channels: InvertChannels,
    /// Blend amount in `[0.0, 1.0]` (`0.0` = pass-through, `1.0` = full invert).
    pub mix: f32,
}

impl Default for InvertParams {
    fn default() -> Self {
        Self {
            channels: InvertChannels::Rgb,
            mix: 1.0,
        }
    }
}

impl InvertParams {
    /// Neutral invert (`mix = 0.0`) passing the source through unchanged.
    pub fn identity() -> Self {
        Self {
            mix: 0.0,
            ..Self::default()
        }
    }

    pub(crate) fn sanitized(self) -> Self {
        Self {
            channels: self.channels,
            mix: sanitize_mix(self.mix),
        }
    }

    pub fn is_identity(self) -> bool {
        self.sanitized().mix <= 0.0
    }
}

/// Linear RGBA32F channel invert node.
#[derive(Clone)]
pub struct InvertNode {
    id: NodeId,
    rod: RectD,
    params: InvertParams,
    gpu: Option<Arc<GpuContext>>,
}

impl InvertNode {
    pub fn new(id: NodeId, rod: RectD, params: InvertParams) -> Self {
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

    pub fn params(&self) -> InvertParams {
        self.params
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }
}

impl Node for InvertNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        let channels = u64::from(self.params.channels.as_u32());
        let mix = u64::from(self.params.mix.to_bits());
        hash_bytes(&[], &[channels, mix])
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
            if let Ok(bytes) = gpu.invert(&input.bytes, ctx.desc, self.params) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = invert_bytes_cpu(&input.bytes, ctx.desc, self.params);
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

/// CPU reference implementation matching `invert.wgsl`.
pub fn invert_bytes_cpu(input: &[u8], desc: ImageDesc, params: InvertParams) -> Vec<u8> {
    if desc.is_empty() {
        return Vec::new();
    }
    let params = params.sanitized();
    let pixel_count = (desc.width as usize).saturating_mul(desc.height as usize);
    let mut out = Vec::with_capacity(pixel_count.saturating_mul(16));

    for index in 0..pixel_count {
        let src = pixel_at(input, index);
        let inv = [1.0 - src[0], 1.0 - src[1], 1.0 - src[2], 1.0 - src[3]];
        let target = match params.channels {
            InvertChannels::Rgb => [inv[0], inv[1], inv[2], src[3]],
            InvertChannels::Rgba => inv,
            InvertChannels::Alpha => [src[0], src[1], src[2], inv[3]],
        };
        let result = [
            src[0] + (target[0] - src[0]) * params.mix,
            src[1] + (target[1] - src[1]) * params.mix,
            src[2] + (target[2] - src[2]) * params.mix,
            src[3] + (target[3] - src[3]) * params.mix,
        ];
        append_pixel(&mut out, result);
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
    fn channels_and_mix_match_expected_values() {
        let desc = ImageDesc::new(1, 1, ImageFormat::Rgba32Float);
        let src = [[0.2, 0.4, 0.8, 0.25]];
        let input = encode_pixels(&src);

        let rgb = decode_pixels(
            &invert_bytes_cpu(
                &input,
                desc,
                InvertParams {
                    channels: InvertChannels::Rgb,
                    mix: 1.0,
                },
            ),
            1,
        )[0];
        assert!((rgb[0] - 0.8).abs() < 1e-6);
        assert!((rgb[1] - 0.6).abs() < 1e-6);
        assert!((rgb[2] - 0.2).abs() < 1e-6);
        assert!((rgb[3] - 0.25).abs() < 1e-6);

        let rgba = decode_pixels(
            &invert_bytes_cpu(
                &input,
                desc,
                InvertParams {
                    channels: InvertChannels::Rgba,
                    mix: 1.0,
                },
            ),
            1,
        )[0];
        assert!((rgba[0] - 0.8).abs() < 1e-6);
        assert!((rgba[3] - 0.75).abs() < 1e-6);

        let alpha = decode_pixels(
            &invert_bytes_cpu(
                &input,
                desc,
                InvertParams {
                    channels: InvertChannels::Alpha,
                    mix: 0.5,
                },
            ),
            1,
        )[0];
        assert!((alpha[0] - 0.2).abs() < 1e-6);
        assert!((alpha[3] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn identity_mix_zero_and_double_invert_restore_input() {
        let rod = RectD::from_xywh(0.0, 0.0, 2.0, 1.0);
        let identity = InvertNode::new(NodeId::new(2), rod, InvertParams::identity());
        assert!(identity.is_identity());

        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let pixels = [[0.15, 0.55, 0.85, 0.4], [1.2, -0.1, 0.0, 1.0]];
        let input = encode_pixels(&pixels);

        let zero_mix = decode_pixels(&invert_bytes_cpu(&input, desc, InvertParams::identity()), 2);
        assert_eq!(zero_mix, pixels);

        let once = invert_bytes_cpu(
            &input,
            desc,
            InvertParams {
                channels: InvertChannels::Rgba,
                mix: 1.0,
            },
        );
        let twice = decode_pixels(
            &invert_bytes_cpu(
                &once,
                desc,
                InvertParams {
                    channels: InvertChannels::Rgba,
                    mix: 1.0,
                },
            ),
            2,
        );
        for (got, want) in twice.iter().zip(&pixels) {
            for c in 0..4 {
                assert!((got[c] - want[c]).abs() < 1e-6);
            }
        }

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
