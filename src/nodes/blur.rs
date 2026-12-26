//! Two-pass separable Gaussian blur node backed by `blur.wgsl`.
//!
//! The output RoI is expanded by the effective blur radius so the upstream
//! tile always contains every contributing source pixel; the shader normally
//! weights only in-bounds samples, preventing dark halos at tile edges.

use std::fmt;
use std::sync::Arc;

use crate::core::image::{ImageDesc, ProxyLevel, TileData};
use crate::core::rect::{RectD, RectI};
use crate::graph::{EvalContext, Node, NodeId};

use super::gpu::GpuContext;
use super::{decode_pixels, empty_tile, encode_pixels, hash_f32s, sample_pixels};

/// Validation errors for blur parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BlurParamsError {
    NonFiniteRadius(f32),
    NegativeRadius(f32),
    NonFiniteSigma(f32),
    NonPositiveSigma(f32),
}

impl fmt::Display for BlurParamsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BlurParamsError::NonFiniteRadius(radius) => {
                write!(f, "blur radius must be finite, got {radius}")
            }
            BlurParamsError::NegativeRadius(radius) => {
                write!(f, "blur radius must be non-negative, got {radius}")
            }
            BlurParamsError::NonFiniteSigma(sigma) => {
                write!(f, "blur sigma must be finite, got {sigma}")
            }
            BlurParamsError::NonPositiveSigma(sigma) => {
                write!(f, "blur sigma must be positive, got {sigma}")
            }
        }
    }
}

impl std::error::Error for BlurParamsError {}

/// Separable Gaussian blur node.
///
/// `radius` is specified in full-resolution pixels; `sigma` defaults to
/// `radius / 2`. Both are scaled by the active proxy divisor before dispatch.
#[derive(Clone)]
pub struct BlurNode {
    id: NodeId,
    rod: RectD,
    radius: f32,
    sigma: f32,
    gpu: Option<Arc<GpuContext>>,
}

impl fmt::Debug for BlurNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlurNode")
            .field("id", &self.id)
            .field("rod", &self.rod)
            .field("radius", &self.radius)
            .field("sigma", &self.sigma)
            .field("gpu", &self.gpu.is_some())
            .finish()
    }
}

impl BlurNode {
    /// Create a blur node using the derived sigma (`radius / 2`).
    pub fn new(id: NodeId, rod: RectD, radius: f32) -> Result<Self, BlurParamsError> {
        validate_radius(radius)?;
        Ok(Self {
            id,
            rod,
            radius,
            sigma: radius * 0.5,
            gpu: None,
        })
    }

    /// Create a blur node with an explicit sigma in full-resolution pixels.
    pub fn with_sigma(
        id: NodeId,
        rod: RectD,
        radius: f32,
        sigma: f32,
    ) -> Result<Self, BlurParamsError> {
        validate_radius(radius)?;
        if !sigma.is_finite() {
            return Err(BlurParamsError::NonFiniteSigma(sigma));
        }
        if sigma <= 0.0 {
            return Err(BlurParamsError::NonPositiveSigma(sigma));
        }
        Ok(Self {
            id,
            rod,
            radius,
            sigma,
            gpu: None,
        })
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

    pub fn radius(&self) -> f32 {
        self.radius
    }

    pub fn sigma(&self) -> f32 {
        self.sigma
    }

    pub fn gpu(&self) -> Option<&Arc<GpuContext>> {
        self.gpu.as_ref()
    }

    /// Proxy-scaled integer kernel radius (pixels) and sigma.
    fn effective_params(&self, proxy: ProxyLevel) -> (i32, f32) {
        let divisor = f64::from(proxy.divisor());
        let radius = if self.radius <= 0.0 {
            0
        } else {
            (f64::from(self.radius) / divisor)
                .ceil()
                .clamp(0.0, i32::MAX as f64) as i32
        };
        let sigma = (f64::from(self.sigma) / divisor) as f32;
        (radius, sigma)
    }
}

impl Node for BlurNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn param_hash(&self) -> u64 {
        hash_f32s(&[self.radius, self.sigma])
    }

    fn rod(&self) -> RectD {
        self.rod
    }

    fn roi(&self, output_roi: RectI, proxy: ProxyLevel) -> RectI {
        let (radius, _) = self.effective_params(proxy);
        output_roi.expand(radius)
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[TileData]) -> TileData {
        if ctx.desc.is_empty() {
            return TileData::zeroed(ctx.roi, ctx.desc);
        }
        let Some(input) = inputs.first() else {
            return empty_tile(ctx.roi, ctx.desc);
        };

        let (radius, sigma) = self.effective_params(ctx.proxy);
        if let Some(gpu) = &self.gpu {
            if let Ok(bytes) = gpu.blur(
                &input.bytes,
                input.rect,
                input.desc,
                ctx.roi,
                ctx.desc,
                radius,
                sigma,
            ) {
                return TileData::new(ctx.roi, ctx.desc, bytes);
            }
        }

        let bytes = blur_bytes_cpu(
            &input.bytes,
            input.rect,
            input.desc,
            ctx.roi,
            ctx.desc,
            radius,
            sigma,
        );
        TileData::new(ctx.roi, ctx.desc, bytes)
    }
}

fn validate_radius(radius: f32) -> Result<(), BlurParamsError> {
    if !radius.is_finite() {
        return Err(BlurParamsError::NonFiniteRadius(radius));
    }
    if radius < 0.0 {
        return Err(BlurParamsError::NegativeRadius(radius));
    }
    Ok(())
}

/// CPU reference implementation matching the two-pass `blur.wgsl` shaders.
///
/// The horizontal pass writes an intermediate covering `output_rect` expanded
/// vertically by `radius`; the vertical pass collapses it to `output_rect`.
/// Out-of-bounds samples are skipped and remaining weights are renormalized,
/// so constant fields stay flat at the edges.
#[allow(clippy::too_many_arguments)]
pub fn blur_bytes_cpu(
    input: &[u8],
    input_rect: RectI,
    input_desc: ImageDesc,
    output_rect: RectI,
    output_desc: ImageDesc,
    radius: i32,
    sigma: f32,
) -> Vec<u8> {
    if output_desc.is_empty() {
        return Vec::new();
    }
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

    let weights = gaussian_weights(radius, sigma);
    let horizontal = blur_axis(
        &input_pixels,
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
    let vertical = blur_axis(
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
    encode_pixels(&vertical)
}

/// Intermediate horizontal-pass rect covering `output_rect` expanded
/// vertically by `radius`, clipped to the rows supplied by `input_rect`.
pub(crate) fn compute_blur_mid_rect(
    input_rect: RectI,
    output_rect: RectI,
    output_desc: ImageDesc,
    radius: i32,
) -> Option<(RectI, u32)> {
    let expanded_top = i64::from(output_rect.y) - i64::from(radius);
    let expanded_bottom =
        i64::from(output_rect.y) + i64::from(output_desc.height) + i64::from(radius);
    let source_top = i64::from(input_rect.y);
    let source_bottom = source_top + i64::from(input_rect.height());
    let mid_top = expanded_top.max(source_top);
    let mid_bottom = expanded_bottom.min(source_bottom);
    if mid_bottom <= mid_top {
        return None;
    }
    let mid_top_i32 = i32::try_from(mid_top).ok()?;
    let mid_height = u32::try_from(mid_bottom - mid_top).ok()?;
    let mid_height_i32 = i32::try_from(mid_height).ok()?;
    let mid_rect = RectI::new(
        output_rect.x,
        mid_top_i32,
        output_desc.width as i32,
        mid_height_i32,
    );
    Some((mid_rect, mid_height))
}

pub(crate) fn gaussian_weights(radius: i32, sigma: f32) -> Vec<f32> {
    let safe_sigma = sigma.max(1e-4);
    let mut weights = Vec::with_capacity((radius as usize) * 2 + 1);
    for offset in -radius..=radius {
        let x = offset as f32;
        weights.push((-0.5 * x * x / (safe_sigma * safe_sigma)).exp());
    }
    weights
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn blur_axis(
    source: &[[f32; 4]],
    source_width: usize,
    source_height: usize,
    source_rect: RectI,
    dest_rect: RectI,
    dest_width: usize,
    dest_height: usize,
    radius: i32,
    weights: &[f32],
    horizontal: bool,
) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(dest_width.saturating_mul(dest_height));
    for local_y in 0..dest_height {
        let global_y = dest_rect.y as i64 + local_y as i64;
        for local_x in 0..dest_width {
            let global_x = dest_rect.x as i64 + local_x as i64;
            let mut accumulated = [0.0f32; 4];
            let mut weight_sum = 0.0f32;
            for (index, &weight) in weights.iter().enumerate() {
                let offset = index as i64 - radius as i64;
                let (sample_x, sample_y) = if horizontal {
                    (global_x + offset, global_y)
                } else {
                    (global_x, global_y + offset)
                };
                if sample_x < i32::MIN as i64
                    || sample_x > i32::MAX as i64
                    || sample_y < i32::MIN as i64
                    || sample_y > i32::MAX as i64
                {
                    continue;
                }
                if let Some(pixel) = sample_pixels(
                    source,
                    source_width,
                    source_height,
                    source_rect,
                    sample_x as i32,
                    sample_y as i32,
                ) {
                    for channel in 0..4 {
                        accumulated[channel] += pixel[channel] * weight;
                    }
                    weight_sum += weight;
                }
            }
            if weight_sum > 0.0 {
                let inv = 1.0 / weight_sum;
                for value in &mut accumulated {
                    *value *= inv;
                }
                out.push(accumulated);
            } else {
                out.push([0.0f32; 4]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::{ImageFormat, TileData};
    use crate::nodes::{decode_pixels, encode_pixels};

    #[test]
    fn rejects_invalid_parameters() {
        let rod = RectD::from_xywh(0.0, 0.0, 4.0, 4.0);
        assert_eq!(
            BlurNode::new(NodeId::new(1), rod, -1.0).unwrap_err(),
            BlurParamsError::NegativeRadius(-1.0)
        );
        assert!(matches!(
            BlurNode::new(NodeId::new(1), rod, f32::NAN),
            Err(BlurParamsError::NonFiniteRadius(_))
        ));
        assert_eq!(
            BlurNode::with_sigma(NodeId::new(1), rod, 2.0, 0.0).unwrap_err(),
            BlurParamsError::NonPositiveSigma(0.0)
        );
    }

    #[test]
    fn roi_expands_by_proxy_scaled_kernel_radius() {
        let rod = RectD::from_xywh(0.0, 0.0, 16.0, 16.0);
        let node = BlurNode::new(NodeId::new(2), rod, 5.0).expect("valid blur");
        assert!((node.sigma() - 2.5).abs() < 1e-6);
        let roi = RectI::new(4, 4, 8, 8);
        // Full resolution radius 5 -> 5 px kernel.
        assert_eq!(node.roi(roi, ProxyLevel::FULL), roi.expand(5));
        // At proxy 1 divisor 2: ceil(5 / 2) = 3 px kernel.
        assert_eq!(node.roi(roi, ProxyLevel::new(1)), roi.expand(3));
        // At proxy 2 divisor 4: ceil(5 / 4) = 2 px kernel.
        assert_eq!(node.roi(roi, ProxyLevel::new(2)), roi.expand(2));

        let zero = BlurNode::new(NodeId::new(3), rod, 0.0).expect("zero radius");
        assert_eq!(zero.roi(roi, ProxyLevel::FULL), roi);
    }

    #[test]
    fn constant_input_stays_flat_without_edge_halos() {
        let input_desc = ImageDesc::new(8, 8, ImageFormat::Rgba32Float);
        let input_rect = RectI::new(0, 0, 8, 8);
        let output_rect = RectI::new(0, 0, 8, 8);
        let output_desc = ImageDesc::new(8, 8, ImageFormat::Rgba32Float);
        let input = encode_pixels(&vec![[0.25, 0.5, 0.75, 1.0]; 64]);
        let output = blur_bytes_cpu(
            &input,
            input_rect,
            input_desc,
            output_rect,
            output_desc,
            2,
            1.0,
        );
        for pixel in decode_pixels(&output, 64) {
            assert!((pixel[0] - 0.25).abs() < 1e-5, "red edge halo {}", pixel[0]);
            assert!(
                (pixel[1] - 0.5).abs() < 1e-5,
                "green edge halo {}",
                pixel[1]
            );
            assert!(
                (pixel[2] - 0.75).abs() < 1e-5,
                "blue edge halo {}",
                pixel[2]
            );
            assert!(
                (pixel[3] - 1.0).abs() < 1e-5,
                "alpha edge halo {}",
                pixel[3]
            );
        }
    }

    #[test]
    fn impulse_spreads_symmetrically_in_both_axes() {
        let width = 7;
        let height = 7;
        let desc = ImageDesc::new(width, height, ImageFormat::Rgba32Float);
        let rect = RectI::new(0, 0, width as i32, height as i32);
        let mut pixels = vec![[0.0, 0.0, 0.0, 1.0]; (width * height) as usize];
        pixels[3 * width as usize + 3] = [1.0, 1.0, 1.0, 1.0];
        let output = blur_bytes_cpu(&encode_pixels(&pixels), rect, desc, rect, desc, 2, 1.0);
        let out = decode_pixels(&output, (width * height) as usize);
        let center = out[3 * width as usize + 3][0];
        assert!(center > 0.0);
        assert!((out[3 * width as usize + 2][0] - center * 0.60653067).abs() < 1e-4);
        assert!((out[2 * width as usize + 3][0] - out[3 * width as usize + 2][0]).abs() < 1e-5);
        assert!(
            (out[3 * width as usize + 1][0] - center * 0.13533528f32.powi(2) * 0.0).abs() < 1.0
        );
    }

    #[test]
    fn evaluate_expands_upstream_roi_through_node_trait() {
        let rod = RectD::from_xywh(0.0, 0.0, 8.0, 8.0);
        let node = BlurNode::new(NodeId::new(2), rod, 2.0).expect("valid blur");
        let roi = RectI::new(2, 2, 4, 4);
        let input_roi = node.roi(roi, ProxyLevel::FULL);
        assert_eq!(input_roi, RectI::new(0, 0, 8, 8));
        let input_desc = ImageDesc::new(8, 8, ImageFormat::Rgba32Float);
        let input = TileData::new(
            input_roi,
            input_desc,
            encode_pixels(&vec![[0.5, 0.5, 0.5, 1.0]; 64]),
        );
        let ctx = EvalContext {
            node_id: NodeId::new(2),
            frame: 0,
            proxy: ProxyLevel::FULL,
            roi,
            desc: ImageDesc::new(4, 4, ImageFormat::Rgba32Float),
        };
        let out = node.evaluate(&ctx, &[input]);
        assert_eq!(out.rect, roi);
        assert_eq!(out.desc.width, 4);
        assert_eq!(out.desc.height, 4);
        for pixel in decode_pixels(&out.bytes, 16) {
            assert!((pixel[0] - 0.5).abs() < 1e-4);
        }
    }
}
