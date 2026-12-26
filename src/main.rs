mod ui;

use std::path::PathBuf;

use eframe::egui::{self, Align2, Color32, RichText};
use galan_node::core::{ProxyLevel, RectD, RectI, TileCache};
use galan_node::graph::{Dag, Evaluator, Node, NodeId};
use galan_node::nodes::{
    BlurNode, ClampNode, ColorCorrectNode, GlowNode, GradeNode, InvertNode, MergeNode, ReadError,
    ReadNode, TransformNode, Viewer, WriteNode,
};

use ui::node_graph::{self, GraphNode};
use ui::project::{normalize_save_path, Project, ProjectFormat};
use ui::properties::{self, PropertyChanges};
use ui::viewport::{self, ViewImage, ViewportState};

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
    selected_node: Option<u64>,
    selected_edge: Option<usize>,
    graph_view: node_graph::GraphViewState,
    tab: WorkspaceTab,
    viewport: ViewportState,
    viewer: Viewer,
    active_viewer_id: Option<NodeId>,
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
        let project = Project::default();
        let selected_node = project.nodes.first().map(|node| node.id);
        let mut app = Self {
            project,
            project_path: None,
            selected_node,
            selected_edge: None,
            graph_view: node_graph::GraphViewState::default(),
            tab: WorkspaceTab::Workspace,
            viewport: ViewportState::default(),
            viewer: Viewer::new(NodeId::new(0), RectI::new(0, 0, 1, 1)),
            active_viewer_id: None,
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

    /// Build the DAG from the project's dynamic node/edge list and evaluate the
    /// first Viewer node's output for the viewport.
    fn rebuild_pipeline(&mut self) {
        let mut read_nodes: Vec<(u64, ReadNode)> = Vec::new();
        let mut read_notice: Option<String> = None;
        for node in &self.project.nodes {
            if node.kind == GraphNode::Read {
                match self.create_read_node(NodeId::new(node.id)) {
                    Ok((read, notice)) => {
                        if notice.is_some() {
                            read_notice = notice;
                        }
                        read_nodes.push((node.id, read));
                    }
                    Err(error) => {
                        self.status = format!("Unable to create Read node: {error}");
                        return;
                    }
                }
            }
        }

        let (width, height) = read_nodes
            .first()
            .map(|(_, read)| (read.width(), read.height()))
            .unwrap_or((320, 180));
        let rod = RectD::from_xywh(0.0, 0.0, f64::from(width), f64::from(height));
        let radius = if self.project.blur_radius.is_finite() {
            self.project.blur_radius.max(0.0)
        } else {
            0.0
        };
        let viewport_width = i32::try_from(width).unwrap_or(i32::MAX);
        let viewport_height = i32::try_from(height).unwrap_or(i32::MAX);

        let mut dag = Dag::new();
        let mut active_viewer: Option<(NodeId, Viewer)> = None;
        let mut graph_error: Option<String> = None;

        for instance in &self.project.nodes {
            let id = NodeId::new(instance.id);
            let node: Box<dyn Node> = match instance.kind {
                GraphNode::Read => {
                    let Some(position) = read_nodes
                        .iter()
                        .position(|(node_id, _)| *node_id == instance.id)
                    else {
                        continue;
                    };
                    let (_, read) = read_nodes.remove(position);
                    Box::new(read)
                }
                GraphNode::Grade => {
                    Box::new(GradeNode::new(id, rod, self.project.grade.to_params()))
                }
                GraphNode::ColorCorrect => Box::new(ColorCorrectNode::new(
                    id,
                    rod,
                    self.project.color_correct.to_params(),
                )),
                GraphNode::Blur => match BlurNode::new(id, rod, radius) {
                    Ok(node) => Box::new(node),
                    Err(error) => {
                        self.status = format!("Invalid blur radius: {error}");
                        return;
                    }
                },
                GraphNode::Glow => Box::new(GlowNode::new(id, rod, self.project.glow.to_params())),
                GraphNode::Invert => {
                    Box::new(InvertNode::new(id, rod, self.project.invert.to_params()))
                }
                GraphNode::Clamp => {
                    Box::new(ClampNode::new(id, rod, self.project.clamp.to_params()))
                }
                GraphNode::Transform => Box::new(TransformNode::new(
                    id,
                    rod,
                    self.project.transform.to_params(),
                )),
                GraphNode::Merge => {
                    Box::new(MergeNode::new(id, rod, self.project.merge.to_params()))
                }
                GraphNode::Write => Box::new(WriteNode::new(
                    id,
                    rod,
                    self.project.write.path.trim().to_string(),
                    self.project.write.format,
                )),
                GraphNode::Viewer => {
                    let viewer = Viewer::new(id, RectI::new(0, 0, viewport_width, viewport_height));
                    viewer.set_proxy_level(ProxyLevel::new(self.project.proxy_level));
                    if active_viewer.is_none() {
                        active_viewer = Some((id, viewer.clone()));
                    }
                    Box::new(viewer)
                }
            };
            if let Err(error) = dag.add_node(node) {
                graph_error.get_or_insert_with(|| format!("Graph build failed: {error}"));
            }
        }

        let mut edges = self.project.edges.clone();
        edges.sort_by_key(|edge| (edge.to, edge.slot));
        for edge in edges {
            if let Err(error) = dag.connect(NodeId::new(edge.from), NodeId::new(edge.to), edge.slot)
            {
                graph_error.get_or_insert_with(|| format!("Graph wiring failed: {error}"));
            }
        }

        self.dag = dag;
        match active_viewer {
            Some((id, viewer)) => {
                self.active_viewer_id = Some(id);
                self.viewer = viewer;
            }
            None => {
                self.active_viewer_id = None;
            }
        }
        if let Some(error) = graph_error {
            self.status = error;
        } else if let Some(notice) = read_notice {
            self.status = notice;
        }
        self.render_pipeline();
    }

    fn create_read_node(&self, id: NodeId) -> Result<(ReadNode, Option<String>), ReadError> {
        let path = self.project.file_path.trim();
        if path.is_empty() {
            let node = synthetic_pattern(id)?;
            return Ok((
                node,
                Some("No Read file selected - showing built-in test pattern.".to_string()),
            ));
        }
        match ReadNode::from_file(id, path) {
            Ok(node) => Ok((node, Some(format!("Loaded {path}")))),
            Err(error) => {
                let node = synthetic_pattern(id)?;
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
        let Some(viewer_id) = self.active_viewer_id else {
            self.image = None;
            self.status = "Graph has no Viewer node to display output.".to_string();
            return;
        };
        let proxy = self.viewer.proxy_level();
        let roi = self.viewer.proxy_viewport();
        let result = {
            let mut evaluator = Evaluator::new(&self.cache);
            evaluator.evaluate(&mut self.dag, viewer_id, 0, proxy, roi)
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

    fn add_node_from_toolbar(&mut self, kind: GraphNode, splice: bool) {
        if splice {
            let Some(edge_index) = self.selected_edge else {
                self.status = "Select a wire before splicing a node.".to_string();
                return;
            };
            let Some(edge) = self.project.edges.get(edge_index).copied() else {
                self.selected_edge = None;
                self.status = "Selected wire no longer exists.".to_string();
                return;
            };
            let position = node_graph::splice_position(&self.project.nodes, edge);
            match node_graph::splice_node(
                &mut self.project.nodes,
                &mut self.project.edges,
                kind,
                edge_index,
                position,
            ) {
                Ok(outcome) => {
                    self.selected_node = Some(outcome.node_id);
                    self.selected_edge = None;
                    self.status = format!("Spliced {} into selected connection", kind.label());
                    self.rebuild_pipeline();
                }
                Err(error) => {
                    self.status = format!("Cannot splice {}: {error}", kind.label());
                }
            }
        } else {
            let position = self.graph_view.spawn_position();
            let id = node_graph::add_node(&mut self.project.nodes, kind, position);
            self.selected_node = Some(id);
            self.selected_edge = None;
            self.status = format!("Added {} node", kind.label());
            self.rebuild_pipeline();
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
        let mut add_request: Option<(GraphNode, bool)> = None;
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
                ui.menu_button("+ Add Node", |ui| {
                    ui.label(
                        RichText::new("Click a node type to add it at the canvas cursor.")
                            .small()
                            .color(ui.visuals().weak_text_color()),
                    );
                    for kind in GraphNode::ALL {
                        if ui.button(kind.label()).clicked() {
                            add_request = Some((kind, false));
                            ui.close();
                        }
                    }
                    ui.separator();
                    let has_wire = self.selected_edge.is_some();
                    ui.add_enabled_ui(has_wire, |ui| {
                        ui.menu_button("Splice into selected wire", |ui| {
                            for kind in GraphNode::ALL {
                                let can_splice = kind.can_splice();
                                let clicked = ui
                                    .add_enabled(can_splice, egui::Button::new(kind.label()))
                                    .on_hover_text(if can_splice {
                                        "Insert between the selected wire's nodes"
                                    } else {
                                        "Needs both an input and an output"
                                    })
                                    .clicked();
                                if clicked && can_splice {
                                    add_request = Some((kind, true));
                                    ui.close();
                                }
                            }
                        });
                    });
                    if !has_wire {
                        ui.label(
                            RichText::new("Select a wire to enable splicing.")
                                .small()
                                .color(ui.visuals().weak_text_color()),
                        );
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
            if let Some((kind, splice)) = add_request {
                self.add_node_from_toolbar(kind, splice);
            }
        });
    }

    fn show_status_bar(&mut self, ui: &mut egui::Ui) {
        let selected_label = if let Some(id) = self.selected_node {
            self.project
                .nodes
                .iter()
                .find(|node| node.id == id)
                .map(|node| format!("{} (#{id})", node.kind.label()))
        } else {
            None
        }
        .or_else(|| {
            self.selected_edge.and_then(|index| {
                self.project
                    .edges
                    .get(index)
                    .map(|edge| format!("wire #{} -> #{}", edge.from, edge.to))
            })
        })
        .unwrap_or_else(|| "none".to_string());
        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(format!("Selected: {selected_label}")).small());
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
                    RichText::new(
                        "Right-click to add a node. Drag an output pin to an input pin to wire. Del deletes the selection.",
                    )
                    .small()
                    .color(ui.visuals().weak_text_color()),
                );
                ui.add_space(6.0);
                let graph_response = node_graph::show(
                    ui,
                    &mut self.graph_view,
                    &mut self.project.nodes,
                    &mut self.project.edges,
                    &mut self.selected_node,
                    &mut self.selected_edge,
                );
                if graph_response.topology_changed {
                    pending_rebuild = true;
                }
                if let Some(status) = graph_response.status {
                    self.status = status;
                }
            });

        let selected_kind = self.selected_node.and_then(|id| {
            self.project
                .nodes
                .iter()
                .find(|node| node.id == id)
                .map(|node| node.kind)
        });

        egui::Panel::right("properties_panel")
            .resizable(true)
            .default_size(320.0)
            .min_size(260.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let changes: PropertyChanges =
                        properties::show(ui, selected_kind, &mut self.project);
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
                            self.selected_node = self.project.nodes.first().map(|node| node.id);
                            self.selected_edge = None;
                            self.graph_view.reset_transient();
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
fn synthetic_pattern(id: NodeId) -> Result<ReadNode, ReadError> {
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
    ReadNode::from_linear_bytes(id, WIDTH, HEIGHT, bytes)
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
