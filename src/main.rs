mod ui;

use std::path::PathBuf;

use eframe::egui::{self, Align2, Color32, RichText};
use galan_node::core::{ProxyLevel, RectD, RectI, TileCache};
use galan_node::graph::{Dag, Evaluator, GraphError, NodeId};
use galan_node::nodes::{
    BlurNode, GradeNode, MergeNode, ReadError, ReadNode, TransformNode, Viewer, WriteNode,
};

use ui::node_graph::{self, GraphNode};
use ui::project::{normalize_save_path, Project, ProjectFormat};
use ui::properties::{self, PropertyChanges};
use ui::viewport::{self, ViewImage, ViewportState};

const READ_ID: NodeId = NodeId::new(1);
const GRADE_ID: NodeId = NodeId::new(2);
const BLUR_ID: NodeId = NodeId::new(3);
const VIEWER_ID: NodeId = NodeId::new(4);
const MERGE_ID: NodeId = NodeId::new(5);
const TRANSFORM_ID: NodeId = NodeId::new(6);
const WRITE_ID: NodeId = NodeId::new(7);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkspaceTab {
    Workspace,
    Info,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DialogMode {
    Save(ProjectFormat),
    Open,
}

struct FileDialog {
    mode: DialogMode,
    path: String,
    error: Option<String>,
}

impl FileDialog {
    fn title(&self) -> &'static str {
        match self.mode {
            DialogMode::Save(ProjectFormat::Nodeproj) => "Save / Export as .nodeproj…",
            DialogMode::Save(ProjectFormat::Json) => "Export / Save as .json…",
            DialogMode::Open => "Open project (.nodeproj or .json)",
        }
    }

    fn description(&self) -> &'static str {
        match self.mode {
            DialogMode::Save(_) => {
                "Both extensions write the same UTF-8 JSON project schema. Enter a file path:"
            }
            DialogMode::Open => {
                "Enter the path of a .nodeproj or .json project file (same JSON schema):"
            }
        }
    }

    fn confirm_label(&self) -> &'static str {
        match self.mode {
            DialogMode::Save(_) => "Save",
            DialogMode::Open => "Open",
        }
    }
}

struct GalanApp {
    project: Project,
    project_path: Option<PathBuf>,
    selected: GraphNode,
    tab: WorkspaceTab,
    viewport: ViewportState,
    viewer: Viewer,
    dag: Dag,
    cache: TileCache,
    image: Option<ViewImage>,
    generation: u64,
    dialog: Option<FileDialog>,
    status: String,
}

impl GalanApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let mut app = Self {
            project: Project::default(),
            project_path: None,
            selected: GraphNode::Read,
            tab: WorkspaceTab::Workspace,
            viewport: ViewportState::default(),
            viewer: Viewer::new(VIEWER_ID, RectI::new(0, 0, 1, 1)),
            dag: Dag::new(),
            cache: TileCache::new(256 * 1024 * 1024),
            image: None,
            generation: 0,
            dialog: None,
            status: String::new(),
        };
        app.rebuild_pipeline();
        if app.status.is_empty() {
            app.status = "Ready".to_string();
        }
        app
    }

    /// Build `Read -> Grade -> Blur -> Transform -> Merge -> Write -> Viewer`
    /// (plus the Read background into Merge slot 0) from the current project
    /// and evaluate the Viewer output for the viewport.
    fn rebuild_pipeline(&mut self) {
        let (read, read_notice) = match self.create_read_node() {
            Ok(result) => result,
            Err(error) => {
                self.status = format!("Unable to create Read node: {error}");
                return;
            }
        };
        let width = read.width();
        let height = read.height();
        let rod = RectD::from_xywh(0.0, 0.0, f64::from(width), f64::from(height));

        let grade = GradeNode::new(GRADE_ID, rod, self.project.grade.to_params());

        let radius = if self.project.blur_radius.is_finite() {
            self.project.blur_radius.max(0.0)
        } else {
            0.0
        };
        let blur = match BlurNode::new(BLUR_ID, rod, radius) {
            Ok(node) => node,
            Err(error) => {
                self.status = format!("Invalid blur radius: {error}");
                return;
            }
        };

        let transform = TransformNode::new(TRANSFORM_ID, rod, self.project.transform.to_params());
        let merge = MergeNode::new(MERGE_ID, rod, self.project.merge.to_params());
        let write = WriteNode::new(
            WRITE_ID,
            rod,
            self.project.write.path.trim().to_string(),
            self.project.write.format,
        );

        let viewport_width = i32::try_from(width).unwrap_or(i32::MAX);
        let viewport_height = i32::try_from(height).unwrap_or(i32::MAX);
        let viewer = Viewer::new(VIEWER_ID, RectI::new(0, 0, viewport_width, viewport_height));
        viewer.set_proxy_level(ProxyLevel::new(self.project.proxy_level));

        let mut dag = Dag::new();
        let wiring = (|| -> Result<(), GraphError> {
            dag.add_node(Box::new(read))?;
            dag.add_node(Box::new(grade))?;
            dag.add_node(Box::new(blur))?;
            dag.add_node(Box::new(transform))?;
            dag.add_node(Box::new(merge))?;
            dag.add_node(Box::new(write))?;
            dag.add_node(Box::new(viewer.clone()))?;
            dag.connect(READ_ID, GRADE_ID, 0)?;
            dag.connect(GRADE_ID, BLUR_ID, 0)?;
            dag.connect(BLUR_ID, TRANSFORM_ID, 0)?;
            // Merge slot 0 = background (raw Read), slot 1 = foreground.
            dag.connect(READ_ID, MERGE_ID, 0)?;
            dag.connect(TRANSFORM_ID, MERGE_ID, 1)?;
            dag.connect(MERGE_ID, WRITE_ID, 0)?;
            dag.connect(WRITE_ID, VIEWER_ID, 0)?;
            Ok(())
        })();
        if let Err(error) = wiring {
            self.status = format!("Graph wiring failed: {error}");
            return;
        }

        self.dag = dag;
        self.viewer = viewer;
        if let Some(notice) = read_notice {
            self.status = notice;
        }
        self.render_pipeline();
    }

    fn create_read_node(&self) -> Result<(ReadNode, Option<String>), ReadError> {
        let path = self.project.file_path.trim();
        if path.is_empty() {
            let node = synthetic_pattern()?;
            return Ok((
                node,
                Some("No Read file selected - showing built-in test pattern.".to_string()),
            ));
        }
        match ReadNode::from_file(READ_ID, path) {
            Ok(node) => Ok((node, Some(format!("Loaded {path}")))),
            Err(error) => {
                let node = synthetic_pattern()?;
                Ok((
                    node,
                    Some(format!(
                        "Read failed for {path}: {error}. Showing built-in test pattern."
                    )),
                ))
            }
        }
    }

    fn render_pipeline(&mut self) {
        let proxy = self.viewer.proxy_level();
        let roi = self.viewer.proxy_viewport();
        let result = {
            let mut evaluator = Evaluator::new(&self.cache);
            evaluator.evaluate(&mut self.dag, VIEWER_ID, 0, proxy, roi)
        };
        match result {
            Ok(tile) => {
                self.generation = self.generation.wrapping_add(1);
                self.image = Some(ViewImage::from_tile(&tile, self.generation));
            }
            Err(error) => {
                self.status = format!("Viewer render failed: {error}");
            }
        }
    }

    fn open_save_dialog(&mut self, format: ProjectFormat) {
        let default_path = self
            .project_path
            .as_ref()
            .map(|path| {
                path.with_extension(format.extension())
                    .to_string_lossy()
                    .into_owned()
            })
            .unwrap_or_else(|| format!("galan-project.{}", format.extension()));
        self.dialog = Some(FileDialog {
            mode: DialogMode::Save(format),
            path: default_path,
            error: None,
        });
    }

    fn open_open_dialog(&mut self) {
        let default_path = self
            .project_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_else(|| "galan-project.nodeproj".to_string());
        self.dialog = Some(FileDialog {
            mode: DialogMode::Open,
            path: default_path,
            error: None,
        });
    }

    fn show_top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top_bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Save / Export as .nodeproj…").clicked() {
                        self.open_save_dialog(ProjectFormat::Nodeproj);
                        ui.close();
                    }
                    if ui.button("Export / Save as .json…").clicked() {
                        self.open_save_dialog(ProjectFormat::Json);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Open .nodeproj / .json…").clicked() {
                        self.open_open_dialog();
                        ui.close();
                    }
                });
                ui.separator();
                if ui
                    .selectable_label(self.tab == WorkspaceTab::Workspace, "Workspace")
                    .clicked()
                {
                    self.tab = WorkspaceTab::Workspace;
                }
                if ui
                    .selectable_label(self.tab == WorkspaceTab::Info, "Info")
                    .clicked()
                {
                    self.tab = WorkspaceTab::Info;
                }
                ui.separator();
                let project_label = self
                    .project_path
                    .as_ref()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| "Untitled project".to_string());
                ui.label(format!("Galan-Node - {project_label}"));
            });
        });
    }

    fn show_status_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("Selected node: {}", self.selected.label())).small(),
                    );
                });
            });
        });
    }

    fn show_workspace(&mut self, ui: &mut egui::Ui) {
        let mut pending_rebuild = false;

        egui::Panel::left("node_graph_panel")
            .resizable(true)
            .default_size(360.0)
            .min_size(280.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("Node Graph");
                ui.label(
                    RichText::new("Click a node to edit its parameters.")
                        .small()
                        .color(ui.visuals().weak_text_color()),
                );
                ui.add_space(6.0);
                node_graph::show(ui, &mut self.selected);
            });

        egui::Panel::right("properties_panel")
            .resizable(true)
            .default_size(320.0)
            .min_size(260.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let changes: PropertyChanges =
                        properties::show(ui, self.selected, &mut self.project);
                    if changes.render_changed || changes.reload_read {
                        pending_rebuild = true;
                    }
                });
            });

        egui::CentralPanel::default().show(ui, |ui| {
            viewport::show(
                ui,
                &mut self.viewport,
                self.image.as_ref(),
                &mut self.project.linear_to_srgb,
            );
        });

        if pending_rebuild {
            self.rebuild_pipeline();
        }
    }

    fn show_info_tab(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(72.0);
                ui.label(RichText::new("Alyaan Hussain").strong().size(32.0));
                ui.add_space(8.0);
                ui.label(
                    RichText::new("Galan-Node - lightweight GPU-accelerated node compositor")
                        .size(16.0),
                );
                ui.add_space(28.0);
                ui.label(
                    "Note: .nodeproj and .json project files are fundamentally the same JSON format and should be recognized as such.",
                );
                ui.add_space(6.0);
                ui.label(
                    "Both extensions save and open the identical UTF-8 JSON schema; .nodeproj is simply the native project extension.",
                );
                ui.add_space(18.0);
                ui.label(
                    RichText::new(
                        "Use File -> \"Save / Export as .nodeproj…\" or \"Export / Save as .json…\" to write the same schema, and File -> \"Open .nodeproj / .json…\" to open either extension.",
                    )
                    .small()
                    .color(ui.visuals().weak_text_color()),
                );
            });
        });
    }

    fn show_file_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dialog) = self.dialog.take() else {
            return;
        };
        let mut keep_open = true;
        let mut confirmed = false;

        egui::Window::new(dialog.title())
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(dialog.description());
                ui.add_space(6.0);
                let response = ui.add(
                    egui::TextEdit::singleline(&mut dialog.path)
                        .desired_width(460.0)
                        .hint_text("path/to/project.nodeproj or project.json"),
                );
                if response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter)) {
                    confirmed = true;
                }
                if let Some(error) = &dialog.error {
                    ui.add_space(4.0);
                    ui.colored_label(Color32::from_rgb(235, 110, 110), error);
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button(dialog.confirm_label()).clicked() {
                        confirmed = true;
                    }
                    if ui.button("Cancel").clicked() {
                        keep_open = false;
                    }
                });
            });

        if confirmed {
            match dialog.mode {
                DialogMode::Save(format) => {
                    let final_path = normalize_save_path(&dialog.path, format.extension());
                    dialog.path = final_path.clone();
                    match self.project.save_to_path(&final_path) {
                        Ok(()) => {
                            self.status =
                                format!("Saved {} project to {final_path}", format.label());
                            self.project_path = Some(PathBuf::from(final_path));
                            keep_open = false;
                        }
                        Err(error) => {
                            dialog.error = Some(format!("Save failed: {error}"));
                        }
                    }
                }
                DialogMode::Open => {
                    let requested = dialog.path.trim().to_string();
                    match Project::load_from_path(&requested) {
                        Ok(project) => {
                            self.project = project;
                            self.status = format!("Opened project from {requested}");
                            self.project_path = Some(PathBuf::from(requested));
                            keep_open = false;
                            self.rebuild_pipeline();
                        }
                        Err(error) => {
                            dialog.error = Some(format!("Open failed: {error}"));
                        }
                    }
                }
            }
        }

        if keep_open {
            self.dialog = Some(dialog);
        }
    }
}

impl eframe::App for GalanApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.show_top_bar(ui);
        self.show_status_bar(ui);
        match self.tab {
            WorkspaceTab::Workspace => self.show_workspace(ui),
            WorkspaceTab::Info => self.show_info_tab(ui),
        }
        self.show_file_dialog(&ctx);
    }
}

/// Built-in 320x180 linear test pattern used when no Read path is configured.
fn synthetic_pattern() -> Result<ReadNode, ReadError> {
    const WIDTH: u32 = 320;
    const HEIGHT: u32 = 180;
    let mut bytes = Vec::with_capacity((WIDTH as usize) * (HEIGHT as usize) * 16);
    for y in 0..HEIGHT {
        let v = y as f32 / (HEIGHT - 1) as f32;
        for x in 0..WIDTH {
            let u = x as f32 / (WIDTH - 1) as f32;
            let checker = if ((x / 40) + (y / 40)) % 2 == 0 {
                0.70
            } else {
                0.25
            };
            let red = 0.03 + 0.75 * u * u;
            let green = 0.03 + 0.70 * v;
            let blue = checker * (0.25 + 0.75 * (1.0 - u));
            for channel in [red, green, blue, 1.0] {
                bytes.extend_from_slice(&channel.to_le_bytes());
            }
        }
    }
    ReadNode::from_linear_bytes(READ_ID, WIDTH, HEIGHT, bytes)
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Galan-Node - Alyaan Hussain")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([960.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Galan-Node",
        options,
        Box::new(|cc| Ok(Box::new(GalanApp::new(cc)))),
    )
}
