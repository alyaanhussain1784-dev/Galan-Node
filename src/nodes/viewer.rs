//! `Viewer` node: linear pass-through in the graph plus the only place where
//! linear RGBA32F pixels are converted to sRGB RGBA8 display output.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{Dag, EvalContext, EvalError, Evaluator, Node, NodeId};

use super::{hash_f32s, linear_to_srgb, pixel_at};

/// Tightly packed RGBA8 sRGB image ready for display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisplayImage {
    pub width: u32,
    pub height: u32,
    /// Row-major RGBA8 pixels (sRGB-encoded RGB, linear alpha).
    pub pixels: Vec<u8>,
}

impl DisplayImage {
    pub fn byte_size(&self) -> usize {
        self.pixels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// Viewer node and handle for pulling proxy-scaled display output.
///
/// The proxy level is shared across clones so mutating the caller's handle
/// also updates the copy stored in the graph.
#[derive(Clone)]
pub struct Viewer {
    id: NodeId,
    viewport: RectI,
    proxy: Arc<AtomicU32>,
}

impl Viewer {
    /// Create a viewer for `viewport` in full-resolution scene pixels.
    pub fn new(id: NodeId, viewport: RectI) -> Self {
        Self {
            id,
            viewport,
            proxy: Arc::new(AtomicU32::new(ProxyLevel::FULL.as_u32())),
        }
    }

    pub fn viewport(&self) -> RectI {
        self.viewport
    }

    /// Current active proxy level.
    pub fn proxy_level(&self) -> ProxyLevel {
        ProxyLevel::new(self.proxy.load(Ordering::Relaxed))
    }

    /// Switch the active proxy level; shared with graph-stored clones.
    pub fn set_proxy_level(&self, level: ProxyLevel) {
        self.proxy.store(level.as_u32(), Ordering::Relaxed);
    }

    /// Viewport rect in proxy-level pixels for the active proxy.
    pub fn proxy_viewport(&self) -> RectI {
        self.viewport.scale_by_proxy(self.proxy_level().as_u32())
    }

    /// Pull the graph at the proxy-scaled viewport and convert to sRGB RGBA8.
    pub fn render_display(
        &self,
        dag: &mut Dag,
        evaluator: &mut Evaluator<'_>,
        frame: u32,
    ) -> Result<DisplayImage, EvalError> {
        let proxy = self.proxy_level();
        let roi = self.viewport.scale_by_proxy(proxy.as_u32());
        let tile = evaluator.evaluate(dag, self.id, frame, proxy, roi)?;
        Ok(tile_to_display(&tile))
    }

    /// Alias for [`Viewer::render_display`].
    pub fn pull_display(
        &self,
        dag: &mut Dag,
        evaluator: &mut Evaluator<'_>,
        frame: u32,
    ) -> Result<DisplayImage, EvalError> {
        self.render_display(dag, evaluator, frame)
    }
}

impl Node for Viewer {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        let proxy = self.proxy.load(Ordering::Relaxed);
        let viewport = self.viewport;
        hash_f32s(&[
            proxy as f32,
            viewport.x as f32,
            viewport.y as f32,
            viewport.w as f32,
            viewport.h as f32,
        ])
    }

    fn rod(&self) -> RectD {
        self.viewport.to_d()
    }

    fn roi(&self, output_roi: RectI, _proxy: ProxyLevel) -> RectI {
        output_roi
    }

    fn is_identity(&self) -> bool {
        true
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[TileData]) -> TileData {
        // The evaluator normally skips `evaluate` for identity nodes; keep a
        // direct-call pass-through for completeness.
        match inputs.first() {
            Some(tile) => tile.clone(),
            None => TileData::zeroed(ctx.roi, ctx.desc),
        }
    }
}

/// Convert a linear RGBA32F tile to sRGB-encoded RGBA8 display pixels.
pub fn tile_to_display(tile: &TileData) -> DisplayImage {
    let width = tile.desc.width;
    let height = tile.desc.height;
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut pixels = Vec::with_capacity(pixel_count.saturating_mul(4));
    for index in 0..pixel_count {
        let pixel = pixel_at(&tile.bytes, index);
        for &channel in &pixel[0..3] {
            pixels.push(linear_to_display_u8(channel));
        }
        pixels.push((pixel[3].clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    DisplayImage {
        width,
        height,
        pixels,
    }
}

fn linear_to_display_u8(value: f32) -> u8 {
    (linear_to_srgb(value).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Description of a display buffer (RGBA8 is handled by `DisplayImage`).
pub fn viewer_desc(width: u32, height: u32) -> ImageDesc {
    ImageDesc::new(width, height, crate::core::image::ImageFormat::Rgba32Float)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cache::TileCache;
    use crate::core::image::ImageFormat;
    use crate::nodes::{encode_pixels, ReadNode};

    #[test]
    fn tile_to_display_encodes_linear_to_srgb_rgba8() {
        let desc = ImageDesc::new(2, 1, ImageFormat::Rgba32Float);
        let tile = TileData::new(
            RectI::new(0, 0, 2, 1),
            desc,
            encode_pixels(&[[0.5, 0.0, 1.0, 1.0], [2.0, -1.0, 0.0031308, 0.5]]),
        );
        let display = tile_to_display(&tile);
        assert_eq!(display.width, 2);
        assert_eq!(display.height, 1);
        assert_eq!(display.byte_size(), 8);
        assert_eq!(&display.pixels[0..4], &[188, 0, 255, 255]);
        // HDR clamps to white; negatives to black; linear threshold maps to
        // sRGB 0.04045, i.e. 10/255.
        assert_eq!(display.pixels[4], 255);
        assert_eq!(display.pixels[5], 0);
        assert_eq!(display.pixels[6], 10);
        assert_eq!(display.pixels[7], 128);
    }

    #[test]
    fn render_display_pulls_proxy_scaled_viewport_and_passes_through_linear_tile() {
        let pixels = vec![[0.25, 0.5, 0.75, 1.0]; 8 * 6];
        let read = ReadNode::from_linear_bytes(NodeId::new(1), 8, 6, encode_pixels(&pixels))
            .expect("read");
        let mut dag = Dag::new();
        dag.add_node(Box::new(read)).expect("unique read id");
        let viewer = Viewer::new(NodeId::new(2), RectI::new(0, 0, 8, 6));
        dag.add_node(Box::new(viewer.clone()))
            .expect("unique viewer id");
        dag.connect(NodeId::new(1), NodeId::new(2), 0)
            .expect("connect");

        let cache = TileCache::new(1024 * 1024);
        let mut evaluator = Evaluator::new(&cache);
        let display = viewer
            .render_display(&mut dag, &mut evaluator, 0)
            .expect("render");
        assert_eq!((display.width, display.height), (8, 6));
        assert_eq!(display.pixels.len(), 8 * 6 * 4);

        viewer.set_proxy_level(ProxyLevel::new(1));
        dag.notify_param_changed(NodeId::new(2)).expect("notify");
        let proxied = viewer
            .pull_display(&mut dag, &mut evaluator, 0)
            .expect("proxied render");
        assert_eq!((proxied.width, proxied.height), (4, 3));
        assert_eq!(proxied.pixels.len(), 4 * 3 * 4);
        assert_eq!(proxied.pixels[0..4], display.pixels[0..4]);
    }

    #[test]
    fn identity_node_hashes_proxy_and_viewport() {
        let viewer = Viewer::new(NodeId::new(3), RectI::new(0, 0, 4, 4));
        assert!(viewer.is_identity());
        assert_eq!(
            viewer.roi(RectI::new(1, 1, 2, 2), ProxyLevel::FULL),
            RectI::new(1, 1, 2, 2)
        );
        let before = viewer.param_hash();
        viewer.set_proxy_level(ProxyLevel::new(2));
        assert_eq!(viewer.proxy_level(), ProxyLevel::new(2));
        assert_ne!(viewer.param_hash(), before);
        assert_eq!(viewer.proxy_viewport(), RectI::new(0, 0, 1, 1));
    }

    #[test]
    fn viewer_desc_helper_is_rgba32f() {
        let d = viewer_desc(3, 2);
        assert_eq!(d.width, 3);
        assert_eq!(d.height, 2);
        assert_eq!(d.format, ImageFormat::Rgba32Float);
    }
}
