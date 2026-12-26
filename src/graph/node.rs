//! Minimal node contract for the pure graph layer.
//!
//! Nothing here depends on `wgpu` or windowing. Nodes describe geometry and
//! parameters, and the default [`Node::evaluate`] stub returns a zeroed
//! RGBA32F tile so graph/cache tests can run without a GPU device.

use std::fmt;

use crate::core::image::{ImageDesc, ImageFormat, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};

/// Stable identifier for a node inside a [`super::dag::Dag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(u64);

impl NodeId {
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl From<u64> for NodeId {
    fn from(raw: u64) -> Self {
        Self::new(raw)
    }
}

impl From<NodeId> for u64 {
    fn from(id: NodeId) -> Self {
        id.raw()
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "node#{}", self.0)
    }
}

/// Request passed to [`Node::evaluate`].
///
/// `roi` is the output region in pixels at the requested `proxy` level. The
/// `desc` is the matching tightly packed RGBA32F tile description. All ROIs
/// flowing through the evaluator follow the same proxy-level pixel convention;
/// [`Node::rod`] stays in full-resolution scene coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvalContext {
    pub node_id: NodeId,
    pub frame: u32,
    pub proxy: ProxyLevel,
    pub roi: RectI,
    pub desc: ImageDesc,
}

/// Minimal pure-data node interface.
///
/// Implementations provide identity, parameter hash, region-of-definition,
/// input ROI math and (optionally) an identity fast path. Real rendering nodes
/// override [`Node::evaluate`] to record or dispatch GPU work; the default
/// implementation is an allocation-only CPU stub.
pub trait Node {
    /// Stable node identity, matching the key stored in the DAG.
    fn id(&self) -> NodeId;

    /// Hash of this node's own parameters, excluding upstream topology.
    fn param_hash(&self) -> u64;

    /// Canonical region of definition in full-resolution scene coordinates.
    fn rod(&self) -> RectD;

    /// Input ROI needed to produce `output_roi` at `proxy`.
    ///
    /// Both rectangles use pixels at the requested proxy level. A pass-through
    /// node should return `output_roi` unchanged.
    fn roi(&self, output_roi: RectI, proxy: ProxyLevel) -> RectI;

    /// Whether this node forwards its first input unchanged.
    ///
    /// When true, the evaluator skips [`Node::evaluate`] and returns the
    /// evaluated upstream tile instead.
    fn is_identity(&self) -> bool {
        false
    }

    /// CPU-side evaluation stub, decoupled from `wgpu` and windowing.
    ///
    /// The tile covers `ctx.roi` and has the dimensions in `ctx.desc`.
    fn evaluate(&self, ctx: &EvalContext, _inputs: &[TileData]) -> TileData {
        TileData::zeroed(ctx.roi, ctx.desc)
    }
}

/// Default tightly packed RGBA32F descriptor for a proxy-level `roi`.
pub(crate) fn tile_desc(roi: RectI) -> ImageDesc {
    ImageDesc::new(
        roi.width().max(0) as u32,
        roi.height().max(0) as u32,
        ImageFormat::Rgba32Float,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rect::RectD;

    struct MinimalNode {
        id: NodeId,
    }

    impl Node for MinimalNode {
        fn id(&self) -> NodeId {
            self.id
        }

        fn param_hash(&self) -> u64 {
            0x1234
        }

        fn rod(&self) -> RectD {
            RectD::from_xywh(0.0, 0.0, 8.0, 4.0)
        }

        fn roi(&self, output_roi: RectI, _proxy: ProxyLevel) -> RectI {
            output_roi.expand(1)
        }
    }

    #[test]
    fn default_evaluate_stub_returns_zeroed_tile_without_gpu() {
        let id = NodeId::new(7);
        let node = MinimalNode { id };
        assert_eq!(node.id().raw(), 7);
        assert!(!node.is_identity());
        assert_eq!(format!("{id}"), "node#7");

        let roi = RectI::new(2, 3, 5, 4);
        let desc = tile_desc(roi);
        let ctx = EvalContext {
            node_id: id,
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi,
            desc,
        };
        let tile = node.evaluate(&ctx, &[]);
        assert_eq!(tile.rect, roi);
        assert_eq!(tile.desc, ImageDesc::new(5, 4, ImageFormat::Rgba32Float));
        assert_eq!(tile.byte_size(), 5 * 4 * 16);
        assert!(tile.bytes.iter().all(|&b| b == 0));
        assert_eq!(node.roi(roi, ProxyLevel::FULL), RectI::new(1, 2, 7, 6));
    }
}
