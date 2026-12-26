//! Single UTF-8 JSON project schema shared by `.nodeproj` and `.json` files.
//!
//! The two extensions are only alternative filenames for the exact same JSON
//! document; saving and loading never branches on the extension.

use std::fmt;
use std::path::Path;

use galan_node::nodes::{
    BlendMode, ClampParams, ColorCorrectParams, GlowParams, GradeParams, InvertChannels,
    InvertParams, MergeParams, TransformParams, WriteFormat,
};
use serde::{Deserialize, Serialize};

use super::node_graph::{default_edges, default_nodes, Edge, NodeInstance};

/// Current project document version written into every saved file.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;
/// Human-readable project format marker written into every saved file.
pub const PROJECT_FORMAT: &str = "galan-node-project";
pub const NODEPROJ_EXTENSION: &str = "nodeproj";
pub const JSON_EXTENSION: &str = "json";
/// Both extensions are recognized as the same project format.
pub const SUPPORTED_EXTENSIONS: [&str; 2] = [NODEPROJ_EXTENSION, JSON_EXTENSION];

/// File-menu choices that select the default extension for a save action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectFormat {
    Nodeproj,
    Json,
}

impl ProjectFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            ProjectFormat::Nodeproj => NODEPROJ_EXTENSION,
            ProjectFormat::Json => JSON_EXTENSION,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            ProjectFormat::Nodeproj => "nodeproj",
            ProjectFormat::Json => "JSON",
        }
    }
}

/// Serializable grade parameters matching [`GradeParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GradeSettings {
    pub lift: [f32; 4],
    pub gamma: [f32; 4],
    pub gain: [f32; 4],
    pub multiply: [f32; 4],
}

impl Default for GradeSettings {
    fn default() -> Self {
        Self {
            lift: [0.0; 4],
            gamma: [1.0; 4],
            gain: [1.0; 4],
            multiply: [1.0; 4],
        }
    }
}

impl GradeSettings {
    pub fn to_params(self) -> GradeParams {
        GradeParams {
            lift: self.lift,
            gamma: self.gamma,
            gain: self.gain,
            multiply: self.multiply,
        }
    }
}

impl From<GradeParams> for GradeSettings {
    fn from(params: GradeParams) -> Self {
        Self {
            lift: params.lift,
            gamma: params.gamma,
            gain: params.gain,
            multiply: params.multiply,
        }
    }
}

/// Serializable merge parameters matching [`MergeParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MergeSettings {
    pub mode: BlendMode,
    pub mix: f32,
}

impl Default for MergeSettings {
    fn default() -> Self {
        Self {
            mode: BlendMode::Over,
            mix: 1.0,
        }
    }
}

impl MergeSettings {
    pub fn to_params(self) -> MergeParams {
        MergeParams {
            mode: self.mode,
            mix: if self.mix.is_finite() {
                self.mix.clamp(0.0, 1.0)
            } else {
                1.0
            },
        }
    }
}

impl From<MergeParams> for MergeSettings {
    fn from(params: MergeParams) -> Self {
        Self {
            mode: params.mode,
            mix: params.mix,
        }
    }
}

/// Serializable transform parameters matching [`TransformParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransformSettings {
    pub translate: [f32; 2],
    /// Rotation in degrees.
    pub rotate: f32,
    pub scale: [f32; 2],
}

impl Default for TransformSettings {
    fn default() -> Self {
        Self {
            translate: [0.0, 0.0],
            rotate: 0.0,
            scale: [1.0, 1.0],
        }
    }
}

impl TransformSettings {
    pub fn to_params(self) -> TransformParams {
        TransformParams {
            translate: self.translate,
            rotate: self.rotate,
            scale: self.scale,
        }
    }
}

impl From<TransformParams> for TransformSettings {
    fn from(params: TransformParams) -> Self {
        Self {
            translate: params.translate,
            rotate: params.rotate,
            scale: params.scale,
        }
    }
}

/// Serializable color-correction parameters matching [`ColorCorrectParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorCorrectSettings {
    pub saturation: f32,
    pub contrast: f32,
    pub exposure: f32,
    pub temperature: f32,
    pub tint: f32,
}

impl Default for ColorCorrectSettings {
    fn default() -> Self {
        Self::from(ColorCorrectParams::default())
    }
}

impl ColorCorrectSettings {
    pub fn to_params(self) -> ColorCorrectParams {
        ColorCorrectParams {
            saturation: self.saturation,
            contrast: self.contrast,
            exposure: self.exposure,
            temperature: self.temperature,
            tint: self.tint,
        }
    }
}

impl From<ColorCorrectParams> for ColorCorrectSettings {
    fn from(params: ColorCorrectParams) -> Self {
        Self {
            saturation: params.saturation,
            contrast: params.contrast,
            exposure: params.exposure,
            temperature: params.temperature,
            tint: params.tint,
        }
    }
}

/// Serializable glow parameters matching [`GlowParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlowSettings {
    pub threshold: f32,
    pub radius: f32,
    pub intensity: f32,
    pub mix: f32,
}

impl Default for GlowSettings {
    fn default() -> Self {
        Self::from(GlowParams::default())
    }
}

impl GlowSettings {
    pub fn to_params(self) -> GlowParams {
        GlowParams {
            threshold: self.threshold,
            radius: self.radius,
            intensity: self.intensity,
            mix: self.mix,
        }
    }
}

impl From<GlowParams> for GlowSettings {
    fn from(params: GlowParams) -> Self {
        Self {
            threshold: params.threshold,
            radius: params.radius,
            intensity: params.intensity,
            mix: params.mix,
        }
    }
}

/// Serializable invert parameters matching [`InvertParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InvertSettings {
    pub channels: InvertChannels,
    pub mix: f32,
}

impl Default for InvertSettings {
    fn default() -> Self {
        Self::from(InvertParams::default())
    }
}

impl InvertSettings {
    pub fn to_params(self) -> InvertParams {
        InvertParams {
            channels: self.channels,
            mix: self.mix,
        }
    }
}

impl From<InvertParams> for InvertSettings {
    fn from(params: InvertParams) -> Self {
        Self {
            channels: params.channels,
            mix: params.mix,
        }
    }
}

/// Serializable clamp parameters matching [`ClampParams`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClampSettings {
    pub min: [f32; 4],
    pub max: [f32; 4],
    pub mix: f32,
}

impl Default for ClampSettings {
    fn default() -> Self {
        Self::from(ClampParams::default())
    }
}

impl ClampSettings {
    pub fn to_params(self) -> ClampParams {
        ClampParams {
            min: self.min,
            max: self.max,
            mix: self.mix,
        }
    }
}

impl From<ClampParams> for ClampSettings {
    fn from(params: ClampParams) -> Self {
        Self {
            min: params.min,
            max: params.max,
            mix: params.mix,
        }
    }
}

/// Serializable write/export settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WriteSettings {
    pub path: String,
    pub format: WriteFormat,
}

impl Default for WriteSettings {
    fn default() -> Self {
        Self {
            path: String::new(),
            format: WriteFormat::Png,
        }
    }
}

fn default_project_format() -> String {
    PROJECT_FORMAT.to_string()
}

fn default_graph_nodes() -> Vec<NodeInstance> {
    default_nodes()
}

fn default_graph_edges() -> Vec<Edge> {
    default_edges()
}

/// Everything persisted in a Galan-Node project file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub schema_version: u32,
    /// Format marker: always [`PROJECT_FORMAT`].
    #[serde(default = "default_project_format")]
    pub format: String,
    /// Path passed to the Read node. Empty selects the built-in test pattern.
    pub file_path: String,
    pub grade: GradeSettings,
    /// Full-resolution blur radius in pixels (`sigma = radius / 2`).
    pub blur_radius: f32,
    /// Viewer proxy level: level `n` divides resolution by `2^n`.
    pub proxy_level: u32,
    /// Whether the viewport applies the linear-to-sRGB display transform.
    pub linear_to_srgb: bool,
    /// Merge blend mode, mix amount and optional mask input settings.
    #[serde(default)]
    pub merge: MergeSettings,
    /// 2D translate / rotate / scale settings.
    #[serde(default)]
    pub transform: TransformSettings,
    /// ColorCorrect saturation / contrast / exposure / WB settings.
    #[serde(default)]
    pub color_correct: ColorCorrectSettings,
    /// Glow threshold / radius / intensity / mix settings.
    #[serde(default)]
    pub glow: GlowSettings,
    /// Invert channel mode and mix settings.
    #[serde(default)]
    pub invert: InvertSettings,
    /// Clamp per-channel min/max and mix settings.
    #[serde(default)]
    pub clamp: ClampSettings,
    /// Output path and format for the Write node.
    #[serde(default)]
    pub write: WriteSettings,
    /// Dynamic graph node instances (kind, unique id and fractional canvas
    /// position). Older files without this field load the default 7-node graph.
    #[serde(default = "default_graph_nodes")]
    pub nodes: Vec<NodeInstance>,
    /// Dynamic directed wires between node ids and input slots. Older files
    /// without this field load the default 7-wire chain.
    #[serde(default = "default_graph_edges")]
    pub edges: Vec<Edge>,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            format: PROJECT_FORMAT.to_string(),
            file_path: String::new(),
            grade: GradeSettings::default(),
            blur_radius: 0.0,
            proxy_level: 0,
            linear_to_srgb: true,
            merge: MergeSettings::default(),
            transform: TransformSettings::default(),
            color_correct: ColorCorrectSettings::default(),
            glow: GlowSettings::default(),
            invert: InvertSettings::default(),
            clamp: ClampSettings::default(),
            write: WriteSettings::default(),
            nodes: default_graph_nodes(),
            edges: default_graph_edges(),
        }
    }
}

impl Project {
    /// Serialize the canonical UTF-8 JSON document (pretty-printed, trailing LF).
    pub fn to_json_pretty(&self) -> Result<String, ProjectError> {
        let mut json = serde_json::to_string_pretty(self)?;
        json.push('\n');
        Ok(json)
    }

    /// Parse a project from the shared JSON schema.
    pub fn from_json(text: &str) -> Result<Self, ProjectError> {
        let mut project: Self = serde_json::from_str(text)?;
        project.format = PROJECT_FORMAT.to_string();
        Ok(project)
    }

    /// Write this project as UTF-8 JSON regardless of the path extension.
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<(), ProjectError> {
        let mut normalized = self.clone();
        normalized.format = PROJECT_FORMAT.to_string();
        let json = normalized.to_json_pretty()?;
        std::fs::write(path, json.as_bytes())?;
        Ok(())
    }

    /// Read a project from either a `.nodeproj` or `.json` file.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, ProjectError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text)
    }
}

/// Errors from reading, writing or parsing project files.
#[derive(Debug)]
pub enum ProjectError {
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl fmt::Display for ProjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProjectError::Io(error) => write!(f, "project file I/O error: {error}"),
            ProjectError::Json(error) => write!(f, "invalid project JSON: {error}"),
        }
    }
}

impl std::error::Error for ProjectError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ProjectError::Io(error) => Some(error),
            ProjectError::Json(error) => Some(error),
        }
    }
}

impl From<std::io::Error> for ProjectError {
    fn from(error: std::io::Error) -> Self {
        ProjectError::Io(error)
    }
}

impl From<serde_json::Error> for ProjectError {
    fn from(error: serde_json::Error) -> Self {
        ProjectError::Json(error)
    }
}

/// Ensure a path chosen under "Save as .nodeproj" / "Save as .json" carries the
/// selected extension; both extensions still write the identical JSON schema.
pub fn normalize_save_path(path: &str, extension: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return format!("galan-node-project.{extension}");
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.ends_with(&format!(".{extension}")) {
        return trimmed.to_string();
    }
    for known in SUPPORTED_EXTENSIONS {
        let suffix = format!(".{known}");
        if lower.ends_with(&suffix) {
            let base = &trimmed[..trimmed.len() - suffix.len()];
            return format!("{base}.{extension}");
        }
    }
    format!("{trimmed}.{extension}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodeproj_and_json_save_and_load_the_same_utf8_json_schema() {
        let project = Project {
            file_path: "input.png".to_string(),
            grade: GradeSettings {
                lift: [0.1, 0.0, 0.0, 0.0],
                gamma: [1.0, 1.2, 1.0, 1.0],
                gain: [1.0, 1.0, 1.0, 1.0],
                multiply: [1.0, 1.0, 0.9, 1.0],
            },
            blur_radius: 3.5,
            proxy_level: 1,
            linear_to_srgb: false,
            merge: MergeSettings {
                mode: BlendMode::Screen,
                mix: 0.6,
            },
            transform: TransformSettings {
                translate: [4.0, -2.0],
                rotate: 30.0,
                scale: [1.5, 0.75],
            },
            write: WriteSettings {
                path: "output/shot.exr".to_string(),
                format: WriteFormat::Exr,
            },
            ..Project::default()
        };

        let base = std::env::temp_dir().join(format!(
            "galan-node-project-test-{}-{}",
            std::process::id(),
            0x50A1u32
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("create temp dir");
        let nodeproj = base.join("sample.nodeproj");
        let json = base.join("sample.json");

        project.save_to_path(&nodeproj).expect("save nodeproj");
        project.save_to_path(&json).expect("save json");

        let nodeproj_text = std::fs::read_to_string(&nodeproj).expect("read nodeproj");
        let json_text = std::fs::read_to_string(&json).expect("read json");
        assert_eq!(nodeproj_text, json_text);

        let parsed: serde_json::Value = serde_json::from_str(&nodeproj_text).expect("valid JSON");
        assert_eq!(parsed["schema_version"], PROJECT_SCHEMA_VERSION);
        assert_eq!(parsed["format"], PROJECT_FORMAT);
        assert_eq!(parsed["format"], "galan-node-project");
        assert_eq!(parsed["merge"]["mode"], "Screen");
        assert_eq!(parsed["write"]["format"], "Exr");
        assert_eq!(
            Project::load_from_path(&nodeproj).expect("load nodeproj"),
            project
        );
        assert_eq!(Project::load_from_path(&json).expect("load json"), project);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn normalize_save_path_applies_the_selected_extension() {
        assert_eq!(
            normalize_save_path("project", "nodeproj"),
            "project.nodeproj"
        );
        assert_eq!(
            normalize_save_path("project.json", "nodeproj"),
            "project.nodeproj"
        );
        assert_eq!(
            normalize_save_path("project.nodeproj", "json"),
            "project.json"
        );
        assert_eq!(normalize_save_path("project.json", "json"), "project.json");
        assert_eq!(normalize_save_path("  ", "json"), "galan-node-project.json");
    }

    #[test]
    fn legacy_project_json_without_new_fields_uses_defaults() {
        let legacy = r#"{
            "schema_version": 1,
            "file_path": "",
            "grade": {
                "lift": [0.0, 0.0, 0.0, 0.0],
                "gamma": [1.0, 1.0, 1.0, 1.0],
                "gain": [1.0, 1.0, 1.0, 1.0],
                "multiply": [1.0, 1.0, 1.0, 1.0]
            },
            "blur_radius": 0.0,
            "proxy_level": 0,
            "linear_to_srgb": true
        }"#;
        let project = Project::from_json(legacy).expect("parse legacy project");
        assert_eq!(project.format, PROJECT_FORMAT);
        assert_eq!(project.merge, MergeSettings::default());
        assert_eq!(project.transform, TransformSettings::default());
        assert_eq!(project.color_correct, ColorCorrectSettings::default());
        assert_eq!(project.glow, GlowSettings::default());
        assert_eq!(project.invert, InvertSettings::default());
        assert_eq!(project.clamp, ClampSettings::default());
        assert_eq!(project.write, WriteSettings::default());
        assert_eq!(project.nodes, default_nodes());
        assert_eq!(project.edges, default_edges());
        assert_eq!(project.nodes.len(), 7);
        assert_eq!(project.edges.len(), 7);
    }

    #[test]
    fn dynamic_graph_nodes_positions_and_edges_round_trip_both_extensions() {
        use super::super::node_graph::GraphNode;

        let nodes = vec![
            NodeInstance::new(10, GraphNode::Read, [0.12, 0.22]),
            NodeInstance::new(20, GraphNode::Grade, [0.44, 0.63]),
            NodeInstance::new(30, GraphNode::Merge, [0.71, 0.33]),
            NodeInstance::new(40, GraphNode::Viewer, [0.88, 0.81]),
            NodeInstance::new(50, GraphNode::ColorCorrect, [0.3, 0.4]),
            NodeInstance::new(60, GraphNode::Glow, [0.5, 0.5]),
            NodeInstance::new(70, GraphNode::Invert, [0.6, 0.6]),
            NodeInstance::new(80, GraphNode::Clamp, [0.7, 0.7]),
        ];
        let edges = vec![
            Edge {
                from: 10,
                to: 20,
                slot: 0,
            },
            Edge {
                from: 20,
                to: 30,
                slot: 1,
            },
            Edge {
                from: 10,
                to: 30,
                slot: 0,
            },
            Edge {
                from: 30,
                to: 40,
                slot: 0,
            },
        ];
        let project = Project {
            file_path: "dynamic.exr".to_string(),
            color_correct: ColorCorrectSettings {
                saturation: 1.25,
                contrast: 1.15,
                exposure: 0.5,
                temperature: -0.2,
                tint: 0.1,
            },
            glow: GlowSettings {
                threshold: 0.6,
                radius: 8.0,
                intensity: 1.4,
                mix: 0.75,
            },
            invert: InvertSettings {
                channels: InvertChannels::Rgba,
                mix: 0.8,
            },
            clamp: ClampSettings {
                min: [0.05, 0.0, 0.0, 0.0],
                max: [0.95, 1.0, 1.0, 1.0],
                mix: 0.9,
            },
            nodes,
            edges,
            ..Project::default()
        };

        let base = std::env::temp_dir().join(format!(
            "galan-node-dynamic-graph-test-{}-{}",
            std::process::id(),
            0xD1A0u32
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("create temp dir");
        let nodeproj = base.join("dynamic.nodeproj");
        let json = base.join("dynamic.json");

        project.save_to_path(&nodeproj).expect("save nodeproj");
        project.save_to_path(&json).expect("save json");
        assert_eq!(
            std::fs::read_to_string(&nodeproj).unwrap(),
            std::fs::read_to_string(&json).unwrap()
        );

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&nodeproj).unwrap()).unwrap();
        assert_eq!(parsed["nodes"].as_array().unwrap().len(), 8);
        assert_eq!(parsed["nodes"][0]["id"], 10);
        assert_eq!(parsed["nodes"][0]["kind"], "Read");
        assert_eq!(parsed["nodes"][1]["position"][0], 0.44);
        assert_eq!(parsed["nodes"][1]["position"][1], 0.63);
        assert_eq!(parsed["edges"].as_array().unwrap().len(), 4);
        assert_eq!(parsed["edges"][1]["from"], 20);
        assert_eq!(parsed["edges"][1]["to"], 30);
        assert_eq!(parsed["edges"][1]["slot"], 1);

        let loaded_nodeproj = Project::load_from_path(&nodeproj).expect("load nodeproj");
        let loaded_json = Project::load_from_path(&json).expect("load json");
        assert_eq!(loaded_nodeproj, project);
        assert_eq!(loaded_json, project);
        assert_eq!(loaded_nodeproj.nodes[2].kind, GraphNode::Merge);
        assert_eq!(loaded_nodeproj.nodes[2].position, [0.71, 0.33]);
        assert_eq!(loaded_nodeproj.edges[1].slot, 1);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn node_entries_without_position_default_to_canvas_center() {
        let json = r#"{
            "schema_version": 1,
            "file_path": "",
            "grade": {
                "lift": [0.0, 0.0, 0.0, 0.0],
                "gamma": [1.0, 1.0, 1.0, 1.0],
                "gain": [1.0, 1.0, 1.0, 1.0],
                "multiply": [1.0, 1.0, 1.0, 1.0]
            },
            "blur_radius": 0.0,
            "proxy_level": 0,
            "linear_to_srgb": true,
            "nodes": [{"id": 7, "kind": "Blur"}],
            "edges": [{"from": 7, "to": 8}]
        }"#;
        let project = Project::from_json(json).expect("parse sparse graph");
        assert_eq!(project.nodes.len(), 1);
        assert_eq!(project.nodes[0].id, 7);
        assert_eq!(project.nodes[0].position, [0.5, 0.5]);
        assert_eq!(
            project.edges,
            vec![Edge {
                from: 7,
                to: 8,
                slot: 0,
            }]
        );
    }
}
