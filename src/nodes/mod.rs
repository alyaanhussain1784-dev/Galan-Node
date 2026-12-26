//! GPU-backed nodes for the
//! `Read -> Grade -> Blur -> Transform -> Merge -> Write -> Viewer` chain.
//!
//! Internal pixels are always linear RGBA32F (`TileData`); the Viewer is the
//! only place where linear-to-sRGB display conversion happens. The `core` and
//! `graph` crates stay pure; nodes that need `wgpu` create a headless compute
//! device lazily and fall back to equivalent CPU math when no GPU is attached.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use crate::core::image::{ImageDesc, TileData};
use crate::core::rect::RectI;
use crate::graph::{Dag, GraphError, Node, NodeId};

pub mod blur;
pub mod clamp;
pub mod color_correct;
pub mod glow;
pub mod gpu;
pub mod grade;
pub mod invert;
pub mod merge;
pub mod read;
pub mod transform;
pub mod viewer;
pub mod write;

pub use blur::{BlurNode, BlurParamsError};
pub use clamp::{clamp_bytes_cpu, ClampNode, ClampParams};
pub use color_correct::{color_correct_bytes_cpu, ColorCorrectNode, ColorCorrectParams};
pub use glow::{glow_bytes_cpu, GlowNode, GlowParams};
pub use gpu::{GpuContext, GpuError};
pub use grade::{GradeNode, GradeParams};
pub use invert::{invert_bytes_cpu, InvertChannels, InvertNode, InvertParams};
pub use merge::{merge_bytes_cpu, BlendMode, MergeNode, MergeParams};
pub use read::{ReadError, ReadNode};
pub use transform::{transform_bytes_cpu, transform_input_roi, TransformNode, TransformParams};
pub use viewer::{DisplayImage, Viewer};
pub use write::{write_linear_bytes, write_tile_to_file, WriteError, WriteFormat, WriteNode};

/// Convert one sRGB-encoded channel in `[0, 1]` to linear light.
pub fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.0 {
        return 0.0;
    }
    if value >= 1.0 {
        return 1.0;
    }
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert one linear-light channel in `[0, 1]` to sRGB display encoding.
pub fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.0 {
        return 0.0;
    }
    if value >= 1.0 {
        return 1.0;
    }
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

pub(crate) fn hash_f32s(values: &[f32]) -> u64 {
    let mut hasher = DefaultHasher::new();
    for &value in values {
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

pub(crate) fn hash_bytes(bytes: &[u8], extra: &[u64]) -> u64 {
    let mut hasher = DefaultHasher::new();
    for &value in extra {
        value.hash(&mut hasher);
    }
    bytes.hash(&mut hasher);
    hasher.finish()
}

pub(crate) fn append_pixel(out: &mut Vec<u8>, pixel: [f32; 4]) {
    for channel in pixel {
        out.extend_from_slice(&channel.to_le_bytes());
    }
}

pub(crate) fn pixel_at(bytes: &[u8], index: usize) -> [f32; 4] {
    let base = index.saturating_mul(16);
    let mut pixel = [0.0f32; 4];
    if base + 16 <= bytes.len() {
        for (channel, slot) in pixel.iter_mut().enumerate() {
            let start = base + channel * 4;
            let mut raw = [0u8; 4];
            raw.copy_from_slice(&bytes[start..start + 4]);
            *slot = f32::from_le_bytes(raw);
        }
    }
    pixel
}

pub(crate) fn decode_pixels(bytes: &[u8], pixel_count: usize) -> Vec<[f32; 4]> {
    (0..pixel_count)
        .map(|index| pixel_at(bytes, index))
        .collect()
}

pub(crate) fn encode_pixels(pixels: &[[f32; 4]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pixels.len() * 16);
    for &pixel in pixels {
        append_pixel(&mut bytes, pixel);
    }
    bytes
}

/// Rec.709 linear luminance of an RGB triplet.
pub(crate) fn rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Sample an optional RGBA32F mask pixel as `clamp(luma(rgb) * alpha, 0, 1)`.
/// A missing mask (or out-of-range index) defaults to `1.0`.
pub(crate) fn mask_weight_at(mask: Option<&[u8]>, index: usize) -> f32 {
    match mask {
        Some(bytes) if index.saturating_add(1).saturating_mul(16) <= bytes.len() => {
            let m = pixel_at(bytes, index);
            let luma = rec709_luma([m[0], m[1], m[2]]);
            (luma * m[3]).clamp(0.0, 1.0)
        }
        Some(_) => 1.0,
        None => 1.0,
    }
}

/// Fetch a pixel by full-resolution global coordinate from a tile buffer.
pub(crate) fn sample_pixels(
    pixels: &[[f32; 4]],
    width: usize,
    height: usize,
    rect: RectI,
    gx: i32,
    gy: i32,
) -> Option<[f32; 4]> {
    if rect.is_empty() {
        return None;
    }
    let local_x = gx as i64 - rect.x as i64;
    let local_y = gy as i64 - rect.y as i64;
    if local_x < 0 || local_y < 0 {
        return None;
    }
    let local_x = local_x as usize;
    let local_y = local_y as usize;
    if local_x >= width || local_y >= height {
        return None;
    }
    let index = local_y.checked_mul(width)?.checked_add(local_x)?;
    pixels.get(index).copied()
}

/// Stable ids returned after wiring one of the three-node MVP chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainIds {
    pub read: NodeId,
    pub effect: NodeId,
    pub viewer: NodeId,
}

fn wire_three(
    dag: &mut Dag,
    read: Box<dyn Node>,
    effect: Box<dyn Node>,
    viewer: Box<dyn Node>,
) -> Result<ChainIds, GraphError> {
    let read_id = read.id();
    let effect_id = effect.id();
    let viewer_id = viewer.id();

    let mut seen = HashSet::new();
    for id in [read_id, effect_id, viewer_id] {
        if dag.contains_node(id) || !seen.insert(id) {
            return Err(GraphError::DuplicateNode(id));
        }
    }

    dag.add_node(read)?;
    dag.add_node(effect)?;
    dag.add_node(viewer)?;
    dag.connect(read_id, effect_id, 0)?;
    dag.connect(effect_id, viewer_id, 0)?;

    Ok(ChainIds {
        read: read_id,
        effect: effect_id,
        viewer: viewer_id,
    })
}

/// Wire `ReadNode -> GradeNode -> Viewer` into `dag`.
///
/// The viewer is cloned into the graph; the caller keeps its handle to change
/// the active proxy or to pull display output.
pub fn wire_grade_chain(
    dag: &mut Dag,
    read: ReadNode,
    grade: GradeNode,
    viewer: &Viewer,
) -> Result<ChainIds, GraphError> {
    wire_three(
        dag,
        Box::new(read),
        Box::new(grade),
        Box::new(viewer.clone()),
    )
}

/// Wire `ReadNode -> BlurNode -> Viewer` into `dag`.
///
/// The viewer is cloned into the graph; the caller keeps its handle to change
/// the active proxy or to pull display output.
pub fn wire_blur_chain(
    dag: &mut Dag,
    read: ReadNode,
    blur: BlurNode,
    viewer: &Viewer,
) -> Result<ChainIds, GraphError> {
    wire_three(
        dag,
        Box::new(read),
        Box::new(blur),
        Box::new(viewer.clone()),
    )
}

/// Build a zeroed tile matching `ctx.roi`/`ctx.desc` (helper for node stubs).
pub(crate) fn empty_tile(roi: RectI, desc: ImageDesc) -> TileData {
    TileData::zeroed(roi, desc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cache::TileCache;
    use crate::core::image::ProxyLevel;
    use crate::core::rect::RectD;
    use crate::graph::Evaluator;

    #[test]
    fn srgb_conversion_round_trips_and_matches_known_points() {
        assert!((linear_to_srgb(0.0) - 0.0).abs() < 1e-6);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-6);
        assert!((linear_to_srgb(0.5) - 0.7353569).abs() < 1e-5);
        assert!((srgb_to_linear(0.7353569) - 0.5).abs() < 1e-5);

        for step in 0..=255 {
            let encoded = step as f32 / 255.0;
            let round_trip = linear_to_srgb(srgb_to_linear(encoded));
            assert!((round_trip - encoded).abs() < 1e-4);
        }
    }

    #[test]
    fn grade_chain_pulls_viewer_display_at_full_and_proxy_levels() {
        let pixels = vec![[0.5, 0.5, 0.5, 1.0]; 4 * 4];
        let read = ReadNode::from_linear_bytes(NodeId::new(1), 4, 4, encode_pixels(&pixels))
            .expect("valid synthetic image");
        let rod = RectD::from_xywh(0.0, 0.0, 4.0, 4.0);
        let grade = GradeNode::new(NodeId::new(2), rod, GradeParams::default());
        let viewer = Viewer::new(NodeId::new(3), RectI::new(0, 0, 4, 4));

        let mut dag = Dag::new();
        let ids = wire_grade_chain(&mut dag, read, grade, &viewer).expect("acyclic chain");
        assert_eq!(ids.viewer, NodeId::new(3));

        let cache = TileCache::new(1024 * 1024);
        let mut evaluator = Evaluator::new(&cache);
        let display = viewer
            .render_display(&mut dag, &mut evaluator, 0)
            .expect("viewer pull");
        assert_eq!((display.width, display.height), (4, 4));
        // Linear 0.5 -> sRGB 0.7353569 -> 188/255.
        assert!(display
            .pixels
            .chunks_exact(4)
            .all(|p| p == [188, 188, 188, 255]));

        // Switch active proxy: viewport scales 4x4 -> 2x2 and reader samples
        // the full-resolution image down to proxy pixels.
        viewer.set_proxy_level(ProxyLevel::new(1));
        dag.notify_param_changed(ids.viewer).expect("viewer exists");
        let display_proxy = viewer
            .render_display(&mut dag, &mut evaluator, 0)
            .expect("proxied viewer pull");
        assert_eq!((display_proxy.width, display_proxy.height), (2, 2));
        assert!(display_proxy
            .pixels
            .chunks_exact(4)
            .all(|p| p == [188, 188, 188, 255]));
    }

    #[test]
    fn wire_rejects_duplicate_node_ids_without_partial_insert() {
        let read = ReadNode::from_linear_bytes(
            NodeId::new(1),
            1,
            1,
            encode_pixels(&[[1.0, 1.0, 1.0, 1.0]]),
        )
        .unwrap();
        let grade = GradeNode::new(
            NodeId::new(1),
            RectD::from_xywh(0.0, 0.0, 1.0, 1.0),
            GradeParams::default(),
        );
        let viewer = Viewer::new(NodeId::new(3), RectI::new(0, 0, 1, 1));
        let mut dag = Dag::new();
        assert_eq!(
            wire_grade_chain(&mut dag, read, grade, &viewer),
            Err(GraphError::DuplicateNode(NodeId::new(1)))
        );
        assert_eq!(dag.node_count(), 0);
    }

    #[test]
    fn full_chain_pulls_transform_merge_and_writes_output_to_disk() {
        let dir = std::env::temp_dir().join(format!(
            "galan-node-pipeline-test-{}-{}",
            std::process::id(),
            0x7E57u32
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("out.exr");

        let pixels = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ];
        let rod = RectD::from_xywh(0.0, 0.0, 2.0, 2.0);
        let read = ReadNode::from_linear_bytes(NodeId::new(1), 2, 2, encode_pixels(&pixels))
            .expect("valid synthetic image");
        let grade = GradeNode::new(NodeId::new(2), rod, GradeParams::default());
        let blur = BlurNode::new(NodeId::new(3), rod, 0.0).expect("zero radius blur");
        let transform = TransformNode::new(
            NodeId::new(4),
            rod,
            TransformParams {
                translate: [1.0, 0.0],
                ..TransformParams::default()
            },
        );
        let merge = MergeNode::new(
            NodeId::new(5),
            rod,
            MergeParams {
                mode: BlendMode::Over,
                mix: 1.0,
            },
        );
        let write = WriteNode::new(
            NodeId::new(6),
            rod,
            file.to_string_lossy().into_owned(),
            WriteFormat::Exr,
        );
        let viewer = Viewer::new(NodeId::new(7), RectI::new(0, 0, 2, 2));

        let mut dag = Dag::new();
        dag.add_node(Box::new(read)).expect("add read");
        dag.add_node(Box::new(grade)).expect("add grade");
        dag.add_node(Box::new(blur)).expect("add blur");
        dag.add_node(Box::new(transform)).expect("add transform");
        dag.add_node(Box::new(merge)).expect("add merge");
        dag.add_node(Box::new(write)).expect("add write");
        dag.add_node(Box::new(viewer.clone())).expect("add viewer");
        dag.connect(NodeId::new(1), NodeId::new(2), 0)
            .expect("read -> grade");
        dag.connect(NodeId::new(2), NodeId::new(3), 0)
            .expect("grade -> blur");
        dag.connect(NodeId::new(3), NodeId::new(4), 0)
            .expect("blur -> transform");
        dag.connect(NodeId::new(1), NodeId::new(5), 0)
            .expect("read -> merge bg");
        dag.connect(NodeId::new(4), NodeId::new(5), 1)
            .expect("transform -> merge fg");
        dag.connect(NodeId::new(5), NodeId::new(6), 0)
            .expect("merge -> write");
        dag.connect(NodeId::new(6), NodeId::new(7), 0)
            .expect("write -> viewer");

        let cache = TileCache::new(1024 * 1024);
        let mut evaluator = Evaluator::new(&cache);
        let display = viewer
            .render_display(&mut dag, &mut evaluator, 0)
            .expect("full pipeline evaluation");
        assert_eq!((display.width, display.height), (2, 2));
        assert_eq!(&display.pixels[0..4], &[255, 0, 0, 255]);
        assert_eq!(&display.pixels[4..8], &[255, 0, 0, 255]);
        assert_eq!(&display.pixels[8..12], &[0, 0, 255, 255]);
        assert_eq!(&display.pixels[12..16], &[0, 0, 255, 255]);

        assert!(file.exists(), "Write node should export the evaluated tile");
        let loaded = ReadNode::from_file(NodeId::new(99), &file).expect("read written EXR");
        let loaded_pixels = decode_pixels(loaded.linear_bytes(), 4);
        let expected = [
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ];
        for (got, want) in loaded_pixels.iter().zip(&expected) {
            for channel in 0..4 {
                assert!(
                    (got[channel] - want[channel]).abs() < 1e-5,
                    "expected {want:?}, got {got:?}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
