//! Viewport panel: displays the Viewer output texture with pan/zoom and a
//! linear-to-sRGB display toggle.

use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use galan_node::core::TileData;
use galan_node::nodes::linear_to_srgb;

/// Linear RGBA32F output pulled from the Viewer node, kept so the display
/// transform can be toggled without re-evaluating the graph.
#[derive(Debug, Clone)]
pub struct ViewImage {
    pub width: u32,
    pub height: u32,
    /// Tightly packed linear RGBA32F pixels (16 bytes per pixel).
    pub linear_pixels: Vec<u8>,
    /// Incremented for every new render so cached textures refresh.
    pub generation: u64,
}

impl ViewImage {
    pub fn from_tile(tile: &TileData, generation: u64) -> Self {
        Self {
            width: tile.desc.width,
            height: tile.desc.height,
            linear_pixels: tile.bytes.clone(),
            generation,
        }
    }

    /// Build an egui display image, optionally applying linear-to-sRGB.
    pub fn to_color_image(&self, encode_srgb: bool) -> ColorImage {
        let pixel_count = (self.width as usize).saturating_mul(self.height as usize);
        let mut rgba = Vec::with_capacity(pixel_count.saturating_mul(4));
        for index in 0..pixel_count {
            let base = index.saturating_mul(16);
            if base + 16 <= self.linear_pixels.len() {
                for channel in 0..3 {
                    let value = read_f32(&self.linear_pixels, base + channel * 4);
                    let display = if encode_srgb {
                        linear_to_srgb(value)
                    } else {
                        value.clamp(0.0, 1.0)
                    };
                    rgba.push((display.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                let alpha = read_f32(&self.linear_pixels, base + 12);
                rgba.push((alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 255]);
            }
        }
        ColorImage::from_rgba_unmultiplied([self.width as usize, self.height as usize], &rgba)
    }
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&bytes[offset..offset + 4]);
    f32::from_le_bytes(raw)
}

/// Pan/zoom and texture cache for the viewport.
#[derive(Default)]
pub struct ViewportState {
    texture: Option<TextureHandle>,
    texture_key: Option<(u64, bool)>,
    fitted_generation: Option<u64>,
    zoom: f32,
    pan: Vec2,
}

/// Show the viewport toolbar and canvas. `linear_to_srgb` is the persisted
/// display toggle shared with the project file.
pub fn show(
    ui: &mut egui::Ui,
    state: &mut ViewportState,
    image: Option<&ViewImage>,
    linear_to_srgb: &mut bool,
) {
    ui.horizontal(|ui| {
        ui.heading("Viewport");
        ui.separator();
        ui.checkbox(linear_to_srgb, "Linear -> sRGB");
        if ui.button("Fit view").clicked() {
            state.fitted_generation = None;
        }
        if let Some(image) = image {
            ui.label(format!(
                "{}x{} | Zoom {:.0}%",
                image.width,
                image.height,
                state.zoom * 100.0
            ));
        }
    });
    ui.label(
        RichText::new("Drag to pan | Scroll to zoom around the pointer")
            .small()
            .color(ui.visuals().weak_text_color()),
    );
    ui.add_space(4.0);

    let available = ui.available_size();
    let desired = Vec2::new(available.x.max(1.0), available.y.max(1.0));
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(8), Color32::from_rgb(16, 17, 20));
    painter.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.0, Color32::from_rgb(52, 56, 66)),
        StrokeKind::Inside,
    );

    let Some(image) = image.filter(|image| image.width > 0 && image.height > 0) else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "No Viewer output",
            FontId::proportional(16.0),
            Color32::from_gray(140),
        );
        return;
    };

    if state.fitted_generation != Some(image.generation) {
        let usable = Vec2::new(
            (rect.width() - 24.0).max(1.0),
            (rect.height() - 24.0).max(1.0),
        );
        let fit = (usable.x / image.width as f32).min(usable.y / image.height as f32);
        state.zoom = fit.clamp(0.01, 64.0);
        state.pan = Vec2::ZERO;
        state.fitted_generation = Some(image.generation);
    }

    if response.dragged() {
        state.pan += response.drag_delta();
    }

    if response.hovered() {
        let scroll = ui.input(|input| input.smooth_scroll_delta.y);
        if scroll.abs() > 0.0 {
            let old_zoom = state.zoom.max(0.01);
            let new_zoom = (old_zoom * (scroll * 0.0025).exp()).clamp(0.01, 64.0);
            if let Some(pointer) = ui.input(|input| input.pointer.hover_pos()) {
                let center = rect.center();
                let ratio = new_zoom / old_zoom;
                state.pan = pointer - center - (pointer - center - state.pan) * ratio;
            }
            state.zoom = new_zoom;
        }
    }

    let texture_key = (image.generation, *linear_to_srgb);
    if state.texture_key != Some(texture_key) || state.texture.is_none() {
        let color_image = image.to_color_image(*linear_to_srgb);
        let name = format!(
            "viewer-output-{}-{}",
            image.generation,
            if *linear_to_srgb { "srgb" } else { "linear" }
        );
        state.texture = Some(
            ui.ctx()
                .load_texture(name, color_image, TextureOptions::LINEAR),
        );
        state.texture_key = Some(texture_key);
    }

    if let Some(texture) = &state.texture {
        let size = Vec2::new(
            image.width as f32 * state.zoom,
            image.height as f32 * state.zoom,
        );
        let draw_rect = Rect::from_center_size(rect.center() + state.pan, size);

        // Dark backing behind the image so transparent pixels remain visible.
        painter.rect_filled(
            draw_rect.expand(1.0),
            CornerRadius::same(2),
            Color32::from_rgb(38, 40, 46),
        );
        painter.image(
            texture.id(),
            draw_rect,
            Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        painter.rect_stroke(
            draw_rect,
            CornerRadius::same(1),
            Stroke::new(1.0, Color32::from_gray(110)),
            StrokeKind::Outside,
        );
    }
}
