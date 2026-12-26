//! Properties panel for editing the selected graph node's parameters.

use std::ops::RangeInclusive;

use eframe::egui::{self, DragValue, Grid, RichText};
use galan_node::nodes::{BlendMode, InvertChannels, WriteFormat};

use super::node_graph::GraphNode;
use super::project::{
    ClampSettings, ColorCorrectSettings, GlowSettings, GradeSettings, InvertSettings, Project,
    TransformSettings,
};

/// Signals back to the app when the project parameters need a new evaluation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PropertyChanges {
    /// Grade, blur, merge, transform, write, proxy level or any other
    /// re-render parameter changed.
    pub render_changed: bool,
    /// The Read node's file path was committed or its Reload button clicked.
    pub reload_read: bool,
}

/// Show the editor for `selected` and return which changes require a re-render.
pub fn show(
    ui: &mut egui::Ui,
    selected: Option<GraphNode>,
    project: &mut Project,
) -> PropertyChanges {
    let mut changes = PropertyChanges::default();
    let Some(selected) = selected else {
        ui.heading("No node selected");
        ui.label(
            RichText::new("Select a node in the Node Graph to edit its parameters.")
                .small()
                .color(ui.visuals().weak_text_color()),
        );
        return changes;
    };

    ui.heading(selected.label());
    ui.label(
        RichText::new(selected.description())
            .small()
            .color(ui.visuals().weak_text_color()),
    );
    ui.separator();

    match selected {
        GraphNode::Read => show_read(ui, project, &mut changes),
        GraphNode::Grade => show_grade(ui, project, &mut changes),
        GraphNode::ColorCorrect => show_color_correct(ui, project, &mut changes),
        GraphNode::Blur => show_blur(ui, project, &mut changes),
        GraphNode::Glow => show_glow(ui, project, &mut changes),
        GraphNode::Invert => show_invert(ui, project, &mut changes),
        GraphNode::Clamp => show_clamp(ui, project, &mut changes),
        GraphNode::Merge => show_merge(ui, project, &mut changes),
        GraphNode::Transform => show_transform(ui, project, &mut changes),
        GraphNode::Write => show_write(ui, project, &mut changes),
        GraphNode::Viewer => show_viewer(ui, project, &mut changes),
    }

    changes
}

fn show_read(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    ui.label("File path");
    let response = ui.add(
        egui::TextEdit::singleline(&mut project.file_path)
            .desired_width(f32::INFINITY)
            .hint_text("path/to/image.png, .jpg, .tif or .exr"),
    );
    if response.lost_focus() || ui.button("Reload image").clicked() {
        changes.reload_read = true;
    }
    ui.add_space(6.0);
    ui.label(
        RichText::new(
            "Supports PNG, JPEG, TIFF and OpenEXR. Press Enter or click Reload image to load the path. Leave empty to use the built-in test pattern.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
}

fn show_grade(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    ui.label("Linear grade parameters (RGBA)");
    let mut changed = false;
    Grid::new("grade_parameters_grid")
        .num_columns(5)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("");
            for channel in ["R", "G", "B", "A"] {
                ui.label(RichText::new(channel).strong());
            }
            ui.end_row();

            changed |= grade_row(ui, "Lift", &mut project.grade.lift, 0.005, -2.0..=2.0);
            changed |= grade_row(ui, "Gamma", &mut project.grade.gamma, 0.01, 0.01..=8.0);
            changed |= grade_row(ui, "Gain", &mut project.grade.gain, 0.01, 0.0..=8.0);
            changed |= grade_row(ui, "Multiply", &mut project.grade.multiply, 0.01, 0.0..=8.0);
        });

    if changed {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    if ui.button("Reset grade").clicked() {
        project.grade = GradeSettings::default();
        changes.render_changed = true;
    }
    ui.label(
        RichText::new("Formula: pow(max(src * multiply * gain + lift, 0), 1 / max(gamma, 1e-6))")
            .small()
            .color(ui.visuals().weak_text_color()),
    );
}

fn grade_row(
    ui: &mut egui::Ui,
    label: &str,
    values: &mut [f32; 4],
    speed: f64,
    range: RangeInclusive<f32>,
) -> bool {
    let mut changed = false;
    ui.label(label);
    for value in values.iter_mut() {
        let response = ui.add(
            DragValue::new(value)
                .speed(speed)
                .range(range.clone())
                .max_decimals(3),
        );
        changed |= response.changed();
    }
    ui.end_row();
    changed
}

fn show_blur(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    ui.label("Blur radius (full-resolution pixels)");
    let response = ui.add(egui::Slider::new(&mut project.blur_radius, 0.0..=64.0).suffix(" px"));
    if response.changed() {
        if !project.blur_radius.is_finite() {
            project.blur_radius = 0.0;
        }
        project.blur_radius = project.blur_radius.clamp(0.0, 64.0);
        changes.render_changed = true;
    }
    ui.label(format!(
        "Derived sigma: {:.2} px (scaled by the active proxy level)",
        project.blur_radius * 0.5
    ));
}

fn sanitize_f32(value: &mut f32, default: f32, min: f32, max: f32) {
    if !value.is_finite() {
        *value = default;
    }
    *value = value.clamp(min, max);
}

fn show_color_correct(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let mut changed = false;

    ui.label("Exposure (stops)");
    changed |= ui
        .add(egui::Slider::new(
            &mut project.color_correct.exposure,
            -6.0..=6.0,
        ))
        .changed();
    sanitize_f32(&mut project.color_correct.exposure, 0.0, -20.0, 20.0);

    ui.label("Contrast (0.18 pivot)");
    changed |= ui
        .add(egui::Slider::new(
            &mut project.color_correct.contrast,
            0.0..=4.0,
        ))
        .changed();
    sanitize_f32(&mut project.color_correct.contrast, 1.0, 0.0, 10.0);

    ui.label("Saturation");
    changed |= ui
        .add(egui::Slider::new(
            &mut project.color_correct.saturation,
            0.0..=4.0,
        ))
        .changed();
    sanitize_f32(&mut project.color_correct.saturation, 1.0, 0.0, 10.0);

    ui.label("Temperature (cool / warm)");
    changed |= ui
        .add(egui::Slider::new(
            &mut project.color_correct.temperature,
            -1.0..=1.0,
        ))
        .changed();
    sanitize_f32(&mut project.color_correct.temperature, 0.0, -2.0, 2.0);

    ui.label("Tint (green / magenta)");
    changed |= ui
        .add(egui::Slider::new(
            &mut project.color_correct.tint,
            -1.0..=1.0,
        ))
        .changed();
    sanitize_f32(&mut project.color_correct.tint, 0.0, -2.0, 2.0);

    if changed {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    if ui.button("Reset color correct").clicked() {
        project.color_correct = ColorCorrectSettings::default();
        changes.render_changed = true;
    }
    ui.label(
        RichText::new(
            "Slot 0 is the image, slot 1 is an optional mask (luma * alpha). Alpha is preserved.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
}

fn show_glow(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let mut changed = false;

    ui.label("Highlight threshold");
    changed |= ui
        .add(egui::Slider::new(&mut project.glow.threshold, 0.0..=4.0))
        .changed();
    sanitize_f32(&mut project.glow.threshold, 0.8, 0.0, 100.0);

    ui.label("Blur radius (full-resolution pixels)");
    changed |= ui
        .add(egui::Slider::new(&mut project.glow.radius, 0.0..=64.0).suffix(" px"))
        .changed();
    sanitize_f32(&mut project.glow.radius, 12.0, 0.0, 64.0);

    ui.label("Intensity");
    changed |= ui
        .add(egui::Slider::new(&mut project.glow.intensity, 0.0..=5.0))
        .changed();
    sanitize_f32(&mut project.glow.intensity, 1.0, 0.0, 20.0);

    ui.label("Mix");
    changed |= ui
        .add(egui::Slider::new(&mut project.glow.mix, 0.0..=1.0))
        .changed();
    sanitize_f32(&mut project.glow.mix, 1.0, 0.0, 1.0);

    if changed {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    if ui.button("Reset glow").clicked() {
        project.glow = GlowSettings::default();
        changes.render_changed = true;
    }
    ui.label(
        RichText::new("Extracts Rec.709 highlights above threshold, blurs, and adds back.")
            .small()
            .color(ui.visuals().weak_text_color()),
    );
}

fn show_invert(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let mut changed = false;

    ui.label("Channels");
    egui::ComboBox::from_id_salt("invert_channels")
        .selected_text(project.invert.channels.label())
        .show_ui(ui, |ui| {
            for mode in InvertChannels::ALL {
                changed |= ui
                    .selectable_value(&mut project.invert.channels, mode, mode.label())
                    .changed();
            }
        });

    ui.add_space(6.0);
    ui.label("Mix");
    changed |= ui
        .add(egui::Slider::new(&mut project.invert.mix, 0.0..=1.0))
        .changed();
    sanitize_f32(&mut project.invert.mix, 1.0, 0.0, 1.0);

    if changed {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    if ui.button("Reset invert").clicked() {
        project.invert = InvertSettings::default();
        changes.render_changed = true;
    }
}

fn show_clamp(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let mut changed = false;

    ui.label("Per-channel clamp bounds (RGBA)");
    Grid::new("clamp_parameters_grid")
        .num_columns(5)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("");
            for channel in ["R", "G", "B", "A"] {
                ui.label(RichText::new(channel).strong());
            }
            ui.end_row();

            changed |= grade_row(ui, "Min", &mut project.clamp.min, 0.01, -10.0..=10.0);
            changed |= grade_row(ui, "Max", &mut project.clamp.max, 0.01, -10.0..=10.0);
        });

    for c in 0..4 {
        if !project.clamp.min[c].is_finite() {
            project.clamp.min[c] = 0.0;
            changed = true;
        }
        if !project.clamp.max[c].is_finite() {
            project.clamp.max[c] = 1.0;
            changed = true;
        }
    }

    ui.add_space(6.0);
    ui.label("Mix");
    changed |= ui
        .add(egui::Slider::new(&mut project.clamp.mix, 0.0..=1.0))
        .changed();
    sanitize_f32(&mut project.clamp.mix, 1.0, 0.0, 1.0);

    if changed {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    if ui.button("Reset clamp").clicked() {
        project.clamp = ClampSettings::default();
        changes.render_changed = true;
    }
}

fn show_merge(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let mut changed = false;

    ui.label("Blend mode");
    egui::ComboBox::from_id_salt("merge_mode")
        .selected_text(project.merge.mode.label())
        .show_ui(ui, |ui| {
            for mode in BlendMode::ALL {
                changed |= ui
                    .selectable_value(&mut project.merge.mode, mode, mode.label())
                    .changed();
            }
        });

    ui.add_space(6.0);
    ui.label("Mix");
    changed |= ui
        .add(egui::Slider::new(&mut project.merge.mix, 0.0..=1.0))
        .changed();
    if !project.merge.mix.is_finite() {
        project.merge.mix = 1.0;
    }
    project.merge.mix = project.merge.mix.clamp(0.0, 1.0);

    if changed {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    if ui.button("Reset merge").clicked() {
        project.merge.mode = BlendMode::Over;
        project.merge.mix = 1.0;
        changes.render_changed = true;
    }
    ui.label(
        RichText::new(
            "Slot 0 is the background, slot 1 the foreground; an optional slot 2 mask uses luma * alpha. Mix 0 keeps the background, 1 applies the full blend.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
}

fn show_transform(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let mut changed = false;
    ui.label("Translate / Rotate / Scale (full-resolution pixels)");
    Grid::new("transform_parameters_grid")
        .num_columns(3)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("");
            ui.label(RichText::new("X").strong());
            ui.label(RichText::new("Y").strong());
            ui.end_row();

            ui.label("Translate");
            changed |= ui
                .add(
                    DragValue::new(&mut project.transform.translate[0])
                        .speed(1.0)
                        .range(-10000.0..=10000.0)
                        .max_decimals(2),
                )
                .changed();
            changed |= ui
                .add(
                    DragValue::new(&mut project.transform.translate[1])
                        .speed(1.0)
                        .range(-10000.0..=10000.0)
                        .max_decimals(2),
                )
                .changed();
            ui.end_row();

            ui.label("Rotate (deg)");
            changed |= ui
                .add(
                    DragValue::new(&mut project.transform.rotate)
                        .speed(1.0)
                        .range(-3600.0..=3600.0)
                        .max_decimals(2),
                )
                .changed();
            ui.label("");
            ui.end_row();

            ui.label("Scale");
            changed |= ui
                .add(
                    DragValue::new(&mut project.transform.scale[0])
                        .speed(0.01)
                        .range(-100.0..=100.0)
                        .max_decimals(3),
                )
                .changed();
            changed |= ui
                .add(
                    DragValue::new(&mut project.transform.scale[1])
                        .speed(0.01)
                        .range(-100.0..=100.0)
                        .max_decimals(3),
                )
                .changed();
            ui.end_row();
        });

    if !project.transform.translate[0].is_finite() {
        project.transform.translate[0] = 0.0;
        changed = true;
    }
    if !project.transform.translate[1].is_finite() {
        project.transform.translate[1] = 0.0;
        changed = true;
    }
    if !project.transform.rotate.is_finite() {
        project.transform.rotate = 0.0;
        changed = true;
    }
    if !project.transform.scale[0].is_finite() {
        project.transform.scale[0] = 1.0;
        changed = true;
    }
    if !project.transform.scale[1].is_finite() {
        project.transform.scale[1] = 1.0;
        changed = true;
    }

    if changed {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    if ui.button("Reset transform").clicked() {
        project.transform = TransformSettings::default();
        changes.render_changed = true;
    }
    ui.label(
        RichText::new(
            "Transform is centered on the image Region of Definition and sampled with premultiplied bilinear interpolation; outside pixels are transparent.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
}

fn show_write(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let previous_format = project.write.format;
    ui.label("Output format");
    egui::ComboBox::from_id_salt("write_format")
        .selected_text(project.write.format.label())
        .show_ui(ui, |ui| {
            for format in WriteFormat::ALL {
                ui.selectable_value(&mut project.write.format, format, format.label());
            }
        });
    if project.write.format != previous_format {
        changes.render_changed = true;
    }

    ui.add_space(6.0);
    ui.label("Output path");
    let response = ui.add(
        egui::TextEdit::singleline(&mut project.write.path)
            .desired_width(f32::INFINITY)
            .hint_text("output/shot.png or output/shot.exr"),
    );
    let enter_pressed =
        response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
    let export_clicked = ui.button("Export now").clicked();
    if enter_pressed || export_clicked {
        changes.render_changed = true;
    }

    ui.add_space(8.0);
    ui.label(
        RichText::new(
            "Writes the current linear RGBA32F buffer from Merge when the graph evaluates. EXR stores linear 32-bit float RGBA; PNG stores 8-bit sRGB RGBA. Leave the path empty to disable export.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
}

fn show_viewer(ui: &mut egui::Ui, project: &mut Project, changes: &mut PropertyChanges) {
    let previous = project.proxy_level;
    egui::ComboBox::from_label("Proxy level")
        .selected_text(format!(
            "Level {} (1/{} scale)",
            project.proxy_level,
            1u32.checked_shl(project.proxy_level.min(31))
                .unwrap_or(u32::MAX)
        ))
        .show_ui(ui, |ui| {
            for level in 0..=4u32 {
                let divisor = 1u32 << level;
                ui.selectable_value(
                    &mut project.proxy_level,
                    level,
                    format!("Level {level} (1/{divisor} scale)"),
                );
            }
        });
    if project.proxy_level != previous {
        changes.render_changed = true;
    }

    ui.add_space(6.0);
    ui.label(
        RichText::new(
            "Proxy levels divide the Viewer viewport and Read sampling by 2^level for faster previews. Toggle linear-to-sRGB in the Viewport toolbar.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
}
