//! Interactive dynamic node-graph editor with Blender-style Bezier
//! connections, pin-drag wiring, wire selection/disconnect, node splicing and
//! node deletion.

use std::collections::HashSet;
use std::fmt;

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use serde::{Deserialize, Serialize};

/// The kinds of nodes that can be placed in the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GraphNode {
    Read,
    Grade,
    ColorCorrect,
    Blur,
    Glow,
    Invert,
    Clamp,
    Merge,
    Transform,
    Write,
    Viewer,
}

impl GraphNode {
    pub const ALL: [Self; 11] = [
        Self::Read,
        Self::Grade,
        Self::ColorCorrect,
        Self::Blur,
        Self::Glow,
        Self::Invert,
        Self::Clamp,
        Self::Merge,
        Self::Transform,
        Self::Write,
        Self::Viewer,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            GraphNode::Read => "Read",
            GraphNode::Grade => "Grade",
            GraphNode::ColorCorrect => "ColorCorrect",
            GraphNode::Blur => "Blur",
            GraphNode::Glow => "Glow",
            GraphNode::Invert => "Invert",
            GraphNode::Clamp => "Clamp",
            GraphNode::Merge => "Merge",
            GraphNode::Transform => "Transform",
            GraphNode::Write => "Write",
            GraphNode::Viewer => "Viewer",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            GraphNode::Read => "Image source",
            GraphNode::Grade => "Lift / Gamma / Gain / Mult",
            GraphNode::ColorCorrect => "Sat / Contrast / Exp / WB",
            GraphNode::Blur => "Gaussian blur",
            GraphNode::Glow => "Highlight extract + bloom",
            GraphNode::Invert => "RGBA / RGB / Alpha invert",
            GraphNode::Clamp => "Per-channel Min / Max",
            GraphNode::Merge => "Over / Plus / Multiply / Screen",
            GraphNode::Transform => "Translate / Rotate / Scale",
            GraphNode::Write => "PNG / EXR export",
            GraphNode::Viewer => "Display output",
        }
    }

    pub const fn accent(self) -> Color32 {
        match self {
            GraphNode::Read => Color32::from_rgb(52, 110, 190),
            GraphNode::Grade => Color32::from_rgb(190, 120, 44),
            GraphNode::ColorCorrect => Color32::from_rgb(184, 98, 62),
            GraphNode::Blur => Color32::from_rgb(42, 146, 132),
            GraphNode::Glow => Color32::from_rgb(204, 154, 52),
            GraphNode::Invert => Color32::from_rgb(138, 92, 158),
            GraphNode::Clamp => Color32::from_rgb(92, 136, 98),
            GraphNode::Merge => Color32::from_rgb(166, 66, 102),
            GraphNode::Transform => Color32::from_rgb(86, 122, 172),
            GraphNode::Write => Color32::from_rgb(150, 128, 48),
            GraphNode::Viewer => Color32::from_rgb(118, 82, 180),
        }
    }

    /// Number of input pins supported by this node kind.
    pub const fn input_count(self) -> usize {
        match self {
            GraphNode::Read => 0,
            GraphNode::ColorCorrect => 2,
            GraphNode::Merge => 3,
            _ => 1,
        }
    }

    pub const fn has_input(self) -> bool {
        self.input_count() > 0
    }

    /// Viewer is a terminal display node and does not expose an output pin.
    pub const fn has_output(self) -> bool {
        !matches!(self, GraphNode::Viewer)
    }

    /// Splicing needs both an input to accept the upstream wire and an output
    /// to feed the downstream wire.
    pub const fn can_splice(self) -> bool {
        self.has_input() && self.has_output()
    }

    /// Stable id used by the default seven-node project graph.
    pub const fn default_id(self) -> u64 {
        match self {
            GraphNode::Read => 1,
            GraphNode::Grade => 2,
            GraphNode::Blur => 3,
            GraphNode::Viewer => 4,
            GraphNode::Merge => 5,
            GraphNode::Transform => 6,
            GraphNode::Write => 7,
            GraphNode::ColorCorrect => 8,
            GraphNode::Glow => 9,
            GraphNode::Invert => 10,
            GraphNode::Clamp => 11,
        }
    }
}

/// Default seven-node graph order matching [`NODE_POSITIONS`].
const DEFAULT_NODES: [GraphNode; 7] = [
    GraphNode::Read,
    GraphNode::Grade,
    GraphNode::Blur,
    GraphNode::Merge,
    GraphNode::Transform,
    GraphNode::Write,
    GraphNode::Viewer,
];

/// Directed connections drawn between the default node kinds, upstream to
/// downstream. Kept for compatibility with the original static layout.
pub const CONNECTIONS: [(GraphNode, GraphNode); 7] = [
    (GraphNode::Read, GraphNode::Grade),
    (GraphNode::Grade, GraphNode::Blur),
    (GraphNode::Blur, GraphNode::Transform),
    (GraphNode::Transform, GraphNode::Merge),
    (GraphNode::Read, GraphNode::Merge),
    (GraphNode::Merge, GraphNode::Write),
    (GraphNode::Write, GraphNode::Viewer),
];

/// Fractional layout positions matching [`DEFAULT_NODES`].
const NODE_POSITIONS: [(f32, f32); 7] = [
    (0.17, 0.20),
    (0.50, 0.20),
    (0.83, 0.20),
    (0.50, 0.50),
    (0.83, 0.50),
    (0.17, 0.50),
    (0.17, 0.80),
];

fn default_node_position() -> [f32; 2] {
    [0.5, 0.5]
}

/// A persistent node instance in the dynamic graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeInstance {
    pub id: u64,
    pub kind: GraphNode,
    /// Center position as fractions of the canvas width and height.
    #[serde(default = "default_node_position")]
    pub position: [f32; 2],
}

impl NodeInstance {
    pub fn new(id: u64, kind: GraphNode, position: [f32; 2]) -> Self {
        Self {
            id,
            kind,
            position: sanitize_position(position),
        }
    }
}

/// A directed wire from the single output of `from` into input `slot` of `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Edge {
    pub from: u64,
    pub to: u64,
    #[serde(default)]
    pub slot: usize,
}

/// The default seven-node graph layout used for new projects and older
/// project files that predate dynamic graph persistence.
pub fn default_nodes() -> Vec<NodeInstance> {
    DEFAULT_NODES
        .iter()
        .zip(NODE_POSITIONS)
        .map(|(kind, (x, y))| NodeInstance {
            id: kind.default_id(),
            kind: *kind,
            position: [x, y],
        })
        .collect()
}

/// Default edges reproducing `Read -> Grade -> Blur -> Transform -> Merge ->
/// Write -> Viewer` with `Read` also fed into Merge slot 0.
pub fn default_edges() -> Vec<Edge> {
    CONNECTIONS
        .iter()
        .map(|(from, to)| Edge {
            from: from.default_id(),
            to: to.default_id(),
            slot: if matches!((from, to), (GraphNode::Transform, GraphNode::Merge)) {
                1
            } else {
                0
            },
        })
        .collect()
}

/// Normalize a fractional canvas position, rejecting non-finite values and
/// keeping node centers inside the visible canvas.
pub fn sanitize_position(position: [f32; 2]) -> [f32; 2] {
    let x = if position[0].is_finite() {
        position[0]
    } else {
        0.5
    };
    let y = if position[1].is_finite() {
        position[1]
    } else {
        0.5
    };
    [x.clamp(0.04, 0.96), y.clamp(0.06, 0.94)]
}

/// Next unused node id for the supplied node list.
pub fn next_node_id(nodes: &[NodeInstance]) -> u64 {
    nodes
        .iter()
        .map(|node| node.id)
        .max()
        .unwrap_or(0)
        .saturating_add(1)
}

/// Append a new node instance and return its allocated id.
pub fn add_node(nodes: &mut Vec<NodeInstance>, kind: GraphNode, position: [f32; 2]) -> u64 {
    let id = next_node_id(nodes);
    nodes.push(NodeInstance::new(id, kind, position));
    id
}

/// Errors from UI-level wiring operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    UnknownNode(u64),
    UnknownEdge(usize),
    NoOutput {
        node: u64,
    },
    InputOutOfRange {
        node: u64,
        slot: usize,
        input_count: usize,
    },
    /// Input slots must stay contiguous; connect earlier slots first.
    SlotOutOfRange {
        node: u64,
        slot: usize,
        connected_inputs: usize,
    },
    Cycle {
        from: u64,
        to: u64,
    },
    CannotSplice {
        kind: GraphNode,
    },
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WireError::UnknownNode(id) => write!(f, "unknown node #{id}"),
            WireError::UnknownEdge(index) => write!(f, "unknown connection #{index}"),
            WireError::NoOutput { node } => write!(f, "node #{node} has no output pin"),
            WireError::InputOutOfRange {
                node,
                slot,
                input_count,
            } => write!(
                f,
                "input slot {slot} out of range for node #{node} (supports {input_count} inputs)"
            ),
            WireError::SlotOutOfRange {
                node,
                slot,
                connected_inputs,
            } => write!(
                f,
                "connect input {connected_inputs} of node #{node} before input slot {slot}"
            ),
            WireError::Cycle { from, to } => {
                write!(f, "connecting #{from} -> #{to} would create a cycle")
            }
            WireError::CannotSplice { kind } => write!(
                f,
                "{} nodes need both an input and an output to be spliced into a wire",
                kind.label()
            ),
        }
    }
}

impl std::error::Error for WireError {}

/// True when adding `from -> to` would close a directed cycle.
pub fn would_create_cycle(edges: &[Edge], from: u64, to: u64) -> bool {
    if from == to {
        return true;
    }
    let mut stack = vec![to];
    let mut visited = HashSet::new();
    while let Some(current) = stack.pop() {
        if current == from {
            return true;
        }
        if !visited.insert(current) {
            continue;
        }
        for edge in edges {
            if edge.from == current && !visited.contains(&edge.to) {
                stack.push(edge.to);
            }
        }
    }
    false
}

/// Validate a prospective wire without mutating the graph.
pub fn validate_connection(
    nodes: &[NodeInstance],
    edges: &[Edge],
    from: u64,
    to: u64,
    slot: usize,
) -> Result<(), WireError> {
    let from_node = nodes
        .iter()
        .find(|node| node.id == from)
        .ok_or(WireError::UnknownNode(from))?;
    let to_node = nodes
        .iter()
        .find(|node| node.id == to)
        .ok_or(WireError::UnknownNode(to))?;

    if !from_node.kind.has_output() {
        return Err(WireError::NoOutput { node: from });
    }
    let input_count = to_node.kind.input_count();
    if slot >= input_count {
        return Err(WireError::InputOutOfRange {
            node: to,
            slot,
            input_count,
        });
    }
    if from == to || would_create_cycle(edges, from, to) {
        return Err(WireError::Cycle { from, to });
    }

    let slot_occupied = edges.iter().any(|edge| edge.to == to && edge.slot == slot);
    if slot_occupied {
        return Ok(());
    }
    let connected_inputs = edges.iter().filter(|edge| edge.to == to).count();
    if slot > connected_inputs {
        return Err(WireError::SlotOutOfRange {
            node: to,
            slot,
            connected_inputs,
        });
    }
    Ok(())
}

/// Connect or replace an input wire, respecting input ranges and DAG cycles.
/// Returns `Ok(true)` when the edge list changed.
pub fn connect_edges(
    nodes: &[NodeInstance],
    edges: &mut Vec<Edge>,
    from: u64,
    to: u64,
    slot: usize,
) -> Result<bool, WireError> {
    validate_connection(nodes, edges, from, to, slot)?;
    if let Some(existing) = edges
        .iter_mut()
        .find(|edge| edge.to == to && edge.slot == slot)
    {
        if existing.from == from {
            return Ok(false);
        }
        existing.from = from;
        return Ok(true);
    }
    edges.push(Edge { from, to, slot });
    Ok(true)
}

/// Remove the wire at `index`.
pub fn disconnect_edge(edges: &mut Vec<Edge>, index: usize) -> Option<Edge> {
    if index < edges.len() {
        Some(edges.remove(index))
    } else {
        None
    }
}

/// Result of deleting a node, including any passive bridge edges created.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeleteOutcome {
    pub removed_edges: Vec<Edge>,
    pub bridged_edges: Vec<Edge>,
}

/// Delete `id`, reconnecting its input 0 source to each downstream consumer at
/// the same slot whenever the bridge is valid and acyclic.
pub fn delete_node(
    nodes: &mut Vec<NodeInstance>,
    edges: &mut Vec<Edge>,
    id: u64,
) -> Option<DeleteOutcome> {
    if !nodes.iter().any(|node| node.id == id) {
        return None;
    }

    let upstream_input0 = edges
        .iter()
        .find(|edge| edge.to == id && edge.slot == 0)
        .map(|edge| edge.from);
    let downstream: Vec<Edge> = edges
        .iter()
        .filter(|edge| edge.from == id && edge.to != id)
        .copied()
        .collect();

    let mut removed_edges = Vec::new();
    edges.retain(|edge| {
        let incident = edge.from == id || edge.to == id;
        if incident {
            removed_edges.push(*edge);
        }
        !incident
    });
    nodes.retain(|node| node.id != id);

    let mut bridged_edges = Vec::new();
    if let Some(upstream) = upstream_input0 {
        if nodes.iter().any(|node| node.id == upstream) {
            for edge in downstream {
                if let Ok(true) = connect_edges(nodes, edges, upstream, edge.to, edge.slot) {
                    bridged_edges.push(Edge {
                        from: upstream,
                        to: edge.to,
                        slot: edge.slot,
                    });
                }
            }
        }
    }

    Some(DeleteOutcome {
        removed_edges,
        bridged_edges,
    })
}

/// Midpoint position between the endpoints of `edge`, used when splicing.
pub fn splice_position(nodes: &[NodeInstance], edge: Edge) -> [f32; 2] {
    let from = nodes
        .iter()
        .find(|node| node.id == edge.from)
        .map(|node| sanitize_position(node.position))
        .unwrap_or([0.5, 0.5]);
    let to = nodes
        .iter()
        .find(|node| node.id == edge.to)
        .map(|node| sanitize_position(node.position))
        .unwrap_or([0.5, 0.5]);
    sanitize_position([(from[0] + to[0]) * 0.5, (from[1] + to[1]) * 0.5])
}

/// Details of a completed splice operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpliceOutcome {
    pub node_id: u64,
    pub original_edge: Edge,
    pub input_edge: Edge,
    pub output_edge: Edge,
}

/// Insert a new `kind` node at `position` on the wire at `edge_index`,
/// preserving the downstream input slot.
pub fn splice_node(
    nodes: &mut Vec<NodeInstance>,
    edges: &mut Vec<Edge>,
    kind: GraphNode,
    edge_index: usize,
    position: [f32; 2],
) -> Result<SpliceOutcome, WireError> {
    let original = *edges
        .get(edge_index)
        .ok_or(WireError::UnknownEdge(edge_index))?;
    let from_node = nodes
        .iter()
        .find(|node| node.id == original.from)
        .ok_or(WireError::UnknownNode(original.from))?;
    let to_node = nodes
        .iter()
        .find(|node| node.id == original.to)
        .ok_or(WireError::UnknownNode(original.to))?;

    if !from_node.kind.has_output() {
        return Err(WireError::NoOutput {
            node: original.from,
        });
    }
    let input_count = to_node.kind.input_count();
    if original.slot >= input_count {
        return Err(WireError::InputOutOfRange {
            node: original.to,
            slot: original.slot,
            input_count,
        });
    }
    if !kind.can_splice() {
        return Err(WireError::CannotSplice { kind });
    }

    let new_id = next_node_id(nodes);
    let position = sanitize_position(position);
    nodes.push(NodeInstance::new(new_id, kind, position));
    edges.remove(edge_index);

    if let Err(error) = connect_edges(nodes, edges, original.from, new_id, 0) {
        nodes.pop();
        edges.insert(edge_index, original);
        return Err(error);
    }
    if let Err(error) = connect_edges(nodes, edges, new_id, original.to, original.slot) {
        edges.retain(|edge| !(edge.from == original.from && edge.to == new_id));
        nodes.pop();
        edges.insert(edge_index, original);
        return Err(error);
    }

    Ok(SpliceOutcome {
        node_id: new_id,
        original_edge: original,
        input_edge: Edge {
            from: original.from,
            to: new_id,
            slot: 0,
        },
        output_edge: Edge {
            from: new_id,
            to: original.to,
            slot: original.slot,
        },
    })
}

// ---------------------------------------------------------------------------
// Cubic Bezier math and hit-testing
// ---------------------------------------------------------------------------

pub const MIN_BEZIER_TANGENT: f32 = 40.0;
pub const MAX_BEZIER_TANGENT: f32 = 180.0;

/// Horizontal tangent length in pixels: proportional to the endpoint span and
/// clamped to `[40.0, 180.0]` so short and backwards drags stay well-shaped.
pub fn bezier_tangent_offset(start: Pos2, end: Pos2) -> f32 {
    let span = start.distance(end);
    (span * 0.5).clamp(MIN_BEZIER_TANGENT, MAX_BEZIER_TANGENT)
}

/// Cubic Bezier control points with horizontal tangents at both endpoints.
pub fn bezier_control_points(start: Pos2, end: Pos2) -> [Pos2; 4] {
    let offset = bezier_tangent_offset(start, end);
    [
        start,
        Pos2::new(start.x + offset, start.y),
        Pos2::new(end.x - offset, end.y),
        end,
    ]
}

/// Point on a cubic Bezier at parameter `t`.
pub fn cubic_bezier_point(points: &[Pos2; 4], t: f32) -> Pos2 {
    let u = 1.0 - t;
    let b0 = u * u * u;
    let b1 = 3.0 * u * u * t;
    let b2 = 3.0 * u * t * t;
    let b3 = t * t * t;
    Pos2::new(
        b0 * points[0].x + b1 * points[1].x + b2 * points[2].x + b3 * points[3].x,
        b0 * points[0].y + b1 * points[1].y + b2 * points[2].y + b3 * points[3].y,
    )
}

/// Derivative vector (tangent) of a cubic Bezier at parameter `t`.
pub fn cubic_bezier_tangent(points: &[Pos2; 4], t: f32) -> Vec2 {
    let u = 1.0 - t;
    let p0 = points[0].to_vec2();
    let p1 = points[1].to_vec2();
    let p2 = points[2].to_vec2();
    let p3 = points[3].to_vec2();
    (p1 - p0) * (3.0 * u * u) + (p2 - p1) * (6.0 * u * t) + (p3 - p2) * (3.0 * t * t)
}

fn sample_bezier(points: &[Pos2; 4], segments: usize) -> Vec<Pos2> {
    let segments = segments.max(1);
    (0..=segments)
        .map(|index| cubic_bezier_point(points, index as f32 / segments as f32))
        .collect()
}

fn point_to_segment_distance(point: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let length_sq = ab.length_sq();
    if length_sq <= f32::EPSILON {
        return point.distance(a);
    }
    let t = ((point - a).dot(ab) / length_sq).clamp(0.0, 1.0);
    point.distance(a + ab * t)
}

/// Approximate minimum distance from `point` to a sampled cubic Bezier.
pub fn point_to_bezier_distance(point: Pos2, points: &[Pos2; 4]) -> f32 {
    let samples = sample_bezier(points, 32);
    samples
        .windows(2)
        .map(|pair| point_to_segment_distance(point, pair[0], pair[1]))
        .fold(f32::INFINITY, f32::min)
}

/// Approximate point-to-wire hit test using sampled Bezier segments.
pub fn wire_hit_test(start: Pos2, end: Pos2, point: Pos2, tolerance: f32) -> bool {
    let points = bezier_control_points(start, end);
    point_to_bezier_distance(point, &points) <= tolerance
}

// ---------------------------------------------------------------------------
// UI state and rendering
// ---------------------------------------------------------------------------

const PIN_RADIUS: f32 = 4.5;
const PIN_HIT_RADIUS: f32 = 10.0;
const WIRE_HIT_TOLERANCE: f32 = 8.0;
const DISCONNECT_BADGE_RADIUS: f32 = 9.0;
const NODE_CORNER_RADIUS: u8 = 8;

#[derive(Debug, Clone, Copy, PartialEq)]
enum DragState {
    None,
    Node {
        node_id: u64,
        grab_offset: Vec2,
    },
    Link {
        from_node: u64,
        pointer: Pos2,
        hover: Option<(u64, usize)>,
    },
}

/// Transient interaction state kept by the app across frames.
#[derive(Debug, Clone, Default)]
pub struct GraphViewState {
    drag: DragState,
    last_canvas_pos: Option<[f32; 2]>,
    context_pos: Option<[f32; 2]>,
}

impl Default for DragState {
    fn default() -> Self {
        Self::None
    }
}

impl GraphViewState {
    /// Position for toolbar-spawned nodes: the last canvas cursor position or
    /// the canvas center if the pointer has not been over the canvas yet.
    pub fn spawn_position(&self) -> [f32; 2] {
        sanitize_position(self.last_canvas_pos.unwrap_or([0.5, 0.5]))
    }

    /// Clear interaction state after loading a different project.
    pub fn reset_transient(&mut self) {
        self.drag = DragState::None;
        self.last_canvas_pos = None;
        self.context_pos = None;
    }
}

/// Result flags returned by [`show`].
#[derive(Debug, Clone, Default)]
pub struct GraphUiResponse {
    /// Nodes/edges changed and the app pipeline should be rebuilt.
    pub topology_changed: bool,
    /// Optional status/error message for the status bar.
    pub status: Option<String>,
}

/// Draw and edit the dynamic node graph. Returns whether topology changed.
pub fn show(
    ui: &mut egui::Ui,
    view: &mut GraphViewState,
    nodes: &mut Vec<NodeInstance>,
    edges: &mut Vec<Edge>,
    selected_node: &mut Option<u64>,
    selected_edge: &mut Option<usize>,
) -> GraphUiResponse {
    let mut result = GraphUiResponse::default();
    let available = ui.available_size();
    let size = Vec2::new(available.x.max(240.0), available.y.max(300.0));
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(10), Color32::from_rgb(22, 24, 29));
    painter.rect_stroke(
        rect,
        CornerRadius::same(10),
        Stroke::new(1.0, Color32::from_rgb(54, 58, 68)),
        StrokeKind::Inside,
    );

    if selected_edge.is_some_and(|index| index >= edges.len()) {
        *selected_edge = None;
    }
    if selected_node.is_some_and(|id| !nodes.iter().any(|node| node.id == id)) {
        *selected_node = None;
    }

    let node_size = Vec2::new((rect.width() * 0.27).clamp(72.0, 118.0), 62.0);
    let mut node_rects: Vec<Rect> = nodes
        .iter()
        .map(|node| node_rect_from_fraction(rect, node_size, node.position))
        .collect();
    let mut wire_endpoints: Vec<Option<(Pos2, Pos2)>> = edges
        .iter()
        .map(|edge| edge_endpoints(*edge, nodes, &node_rects))
        .collect();

    let raw_pointer = ui.input(|input| {
        input
            .pointer
            .interact_pos()
            .or_else(|| input.pointer.hover_pos())
    });
    if let Some(pointer) = raw_pointer.filter(|pointer| rect.contains(*pointer)) {
        view.last_canvas_pos = Some(canvas_fraction(rect, pointer));
    }
    let canvas_pointer = raw_pointer.filter(|pointer| rect.contains(*pointer));
    let primary_pressed = response.hovered() && ui.input(|input| input.pointer.primary_pressed());
    let primary_down = ui.input(|input| input.pointer.primary_down());
    let primary_released = ui.input(|input| input.pointer.primary_released());

    // Keyboard: Delete/Backspace removes selected wire or node.
    let delete_pressed = response.has_focus()
        && ui.input(|input| {
            input.key_pressed(egui::Key::Delete) || input.key_pressed(egui::Key::Backspace)
        });
    if delete_pressed {
        if let Some(index) = *selected_edge {
            if let Some(edge) = disconnect_edge(edges, index) {
                result.topology_changed = true;
                result.status = Some(format!("Disconnected wire {} -> {}", edge.from, edge.to));
            }
            *selected_edge = None;
            view.drag = DragState::None;
        } else if let Some(id) = *selected_node {
            if let Some(outcome) = delete_node(nodes, edges, id) {
                result.topology_changed = true;
                result.status = Some(if outcome.bridged_edges.is_empty() {
                    format!("Deleted node #{id}")
                } else {
                    format!(
                        "Deleted node #{id} and bridged {} connection(s)",
                        outcome.bridged_edges.len()
                    )
                });
            }
            *selected_node = None;
            *selected_edge = None;
            view.drag = DragState::None;
        }
    }

    // Start a drag or click selection.
    if primary_pressed && view.drag == DragState::None {
        if let Some(pointer) = canvas_pointer {
            response.request_focus();
            let mut consumed = false;

            // The selected wire's X badge disconnects it immediately.
            if let Some(index) = *selected_edge {
                if let Some(Some((start, end))) = wire_endpoints.get(index) {
                    let midpoint = cubic_bezier_point(&bezier_control_points(*start, *end), 0.5);
                    if midpoint.distance(pointer) <= DISCONNECT_BADGE_RADIUS + 2.0 {
                        if let Some(edge) = disconnect_edge(edges, index) {
                            result.topology_changed = true;
                            result.status =
                                Some(format!("Disconnected wire {} -> {}", edge.from, edge.to));
                        }
                        *selected_edge = None;
                        consumed = true;
                    }
                }
            }

            if !consumed {
                if let Some(from_id) = hit_output_pin(pointer, nodes, &node_rects) {
                    *selected_node = Some(from_id);
                    *selected_edge = None;
                    view.drag = DragState::Link {
                        from_node: from_id,
                        pointer,
                        hover: None,
                    };
                    consumed = true;
                }
            }
            if !consumed {
                if let Some(node_id) = hit_input_pin_node(pointer, nodes, &node_rects) {
                    *selected_node = Some(node_id);
                    *selected_edge = None;
                    consumed = true;
                }
            }
            if !consumed {
                if let Some((node_id, node_rect)) = hit_node(pointer, nodes, &node_rects) {
                    *selected_node = Some(node_id);
                    *selected_edge = None;
                    view.drag = DragState::Node {
                        node_id,
                        grab_offset: pointer - node_rect.center(),
                    };
                    consumed = true;
                }
            }
            if !consumed {
                if let Some(index) = hit_wire(pointer, &wire_endpoints) {
                    *selected_edge = Some(index);
                    *selected_node = None;
                } else {
                    *selected_edge = None;
                    *selected_node = None;
                }
            }
        }
    }

    // Continue an active drag / finish on release.
    match view.drag {
        DragState::None => {}
        DragState::Node {
            node_id,
            grab_offset,
        } => {
            if primary_down {
                if let Some(pointer) = raw_pointer {
                    let center = pointer - grab_offset;
                    let position = sanitize_position([
                        (center.x - rect.left()) / rect.width().max(1.0),
                        (center.y - rect.top()) / rect.height().max(1.0),
                    ]);
                    if let Some(node) = nodes.iter_mut().find(|node| node.id == node_id) {
                        node.position = position;
                    }
                }
            } else if primary_released || !primary_down {
                view.drag = DragState::None;
            }
        }
        DragState::Link {
            from_node,
            pointer: _,
            hover: _,
        } => {
            let pointer = raw_pointer.unwrap_or_else(|| rect.center());
            let hover = hit_input_pin(pointer, nodes, &node_rects).map(|(id, slot, _)| (id, slot));
            if primary_released || !primary_down {
                if let Some((to_id, slot)) = hover {
                    match connect_edges(nodes, edges, from_node, to_id, slot) {
                        Ok(true) => {
                            result.topology_changed = true;
                            result.status =
                                Some(format!("Connected #{from_node} -> #{to_id} slot {slot}"));
                        }
                        Ok(false) => {}
                        Err(error) => {
                            result.status = Some(format!("Cannot connect: {error}"));
                        }
                    }
                }
                view.drag = DragState::None;
            } else {
                view.drag = DragState::Link {
                    from_node,
                    pointer,
                    hover,
                };
            }
        }
    }

    // Right-click selects whatever is under the pointer and opens the menu.
    if response.secondary_clicked() {
        if let Some(pointer) = canvas_pointer.or_else(|| response.interact_pointer_pos()) {
            view.context_pos = Some(canvas_fraction(rect, pointer));
            if let Some(index) = hit_wire(pointer, &wire_endpoints) {
                *selected_edge = Some(index);
                *selected_node = None;
            } else if let Some((node_id, _)) = hit_node(pointer, nodes, &node_rects) {
                *selected_node = Some(node_id);
                *selected_edge = None;
            }
        }
    }

    // Refresh geometry after any drag/edit mutation so painting and hit tests
    // reflect the current node positions and wire list in this same frame.
    node_rects = nodes
        .iter()
        .map(|node| node_rect_from_fraction(rect, node_size, node.position))
        .collect();
    wire_endpoints = edges
        .iter()
        .map(|edge| edge_endpoints(*edge, nodes, &node_rects))
        .collect();

    // Paint wires (selected/hovered highlight, dark backing, colored stroke,
    // tangent-aligned direction arrow).
    let hovered_wire = if matches!(view.drag, DragState::None) {
        canvas_pointer.and_then(|pointer| hit_wire(pointer, &wire_endpoints))
    } else {
        None
    };
    for (index, _edge) in edges.iter().enumerate() {
        let Some(Some((start, end))) = wire_endpoints.get(index) else {
            continue;
        };
        let is_selected = *selected_edge == Some(index);
        let is_hovered = hovered_wire == Some(index);
        let color = if is_selected {
            Color32::from_rgb(255, 196, 92)
        } else if is_hovered {
            Color32::from_rgb(220, 235, 255)
        } else {
            Color32::from_rgb(126, 176, 232)
        };
        draw_bezier_wire(
            &painter,
            *start,
            *end,
            color,
            if is_selected || is_hovered { 3.2 } else { 2.4 },
            is_selected || is_hovered,
            0.76,
            Some(edge_color_backing()),
        );
    }

    // Selected wire disconnect badge at the curve midpoint.
    if let Some(index) = *selected_edge {
        if let Some(Some((start, end))) = wire_endpoints.get(index) {
            let midpoint = cubic_bezier_point(&bezier_control_points(*start, *end), 0.5);
            painter.circle_filled(
                midpoint,
                DISCONNECT_BADGE_RADIUS,
                Color32::from_rgb(34, 24, 20),
            );
            painter.circle_stroke(
                midpoint,
                DISCONNECT_BADGE_RADIUS,
                Stroke::new(1.5, Color32::from_rgb(255, 196, 92)),
            );
            let d = 3.6;
            let stroke = Stroke::new(2.0, Color32::from_rgb(255, 226, 170));
            painter.line_segment(
                [midpoint + Vec2::new(-d, -d), midpoint + Vec2::new(d, d)],
                stroke,
            );
            painter.line_segment(
                [midpoint + Vec2::new(-d, d), midpoint + Vec2::new(d, -d)],
                stroke,
            );
        }
    }

    // Paint nodes and pins.
    let hovered_node = if matches!(view.drag, DragState::None) {
        canvas_pointer.and_then(|pointer| hit_node(pointer, nodes, &node_rects).map(|(id, _)| id))
    } else {
        None
    };
    for (index, node) in nodes.iter().enumerate() {
        let node_rect = node_rects[index];
        let is_selected = *selected_node == Some(node.id);
        let hovered = hovered_node == Some(node.id)
            || matches!(view.drag, DragState::Node { node_id, .. } if node_id == node.id);

        let fill = if is_selected {
            node.kind.accent()
        } else if hovered {
            node.kind.accent().gamma_multiply(0.78)
        } else {
            node.kind.accent().gamma_multiply(0.58)
        };
        painter.rect_filled(node_rect, CornerRadius::same(NODE_CORNER_RADIUS), fill);

        let stroke = if is_selected {
            Stroke::new(2.5, Color32::WHITE)
        } else if hovered {
            Stroke::new(1.5, Color32::from_gray(190))
        } else {
            Stroke::new(1.0, Color32::from_gray(82))
        };
        painter.rect_stroke(
            node_rect,
            CornerRadius::same(NODE_CORNER_RADIUS),
            stroke,
            StrokeKind::Inside,
        );

        painter.text(
            Pos2::new(node_rect.center().x, node_rect.center().y - 17.0),
            Align2::CENTER_CENTER,
            node.kind.label(),
            FontId::proportional(15.0),
            Color32::WHITE,
        );

        // Short, wrapped description keeps the Grade subtitle and the Merge
        // mode list readable inside narrow node boxes.
        let wrap_width = (node_rect.width() - 8.0).max(24.0);
        let description = painter.layout(
            node.kind.description().to_string(),
            FontId::proportional(9.5),
            Color32::from_rgb(228, 232, 240),
            wrap_width,
        );
        let description_pos = Pos2::new(
            node_rect.center().x - description.size().x * 0.5,
            node_rect.center().y - 3.0,
        );
        painter.galley(
            description_pos,
            description,
            Color32::from_rgb(228, 232, 240),
        );

        // Input pins.
        let input_count = node.kind.input_count();
        for slot in 0..input_count {
            let pin_pos = input_pin_position(node_rect, input_count, slot);
            let connected = edges
                .iter()
                .any(|edge| edge.to == node.id && edge.slot == slot);
            let hovering_target = matches!(view.drag, DragState::Link { hover: Some((id, hover_slot)), .. } if id == node.id && hover_slot == slot);
            let fill = if hovering_target {
                match view.drag {
                    DragState::Link { from_node, .. } => {
                        if validate_connection(nodes, edges, from_node, node.id, slot).is_ok() {
                            Color32::from_rgb(118, 230, 144)
                        } else {
                            Color32::from_rgb(238, 96, 96)
                        }
                    }
                    _ => Color32::WHITE,
                }
            } else if connected {
                Color32::from_rgb(205, 216, 232)
            } else {
                Color32::from_rgb(48, 53, 64)
            };
            let radius = if hovering_target { 6.0 } else { PIN_RADIUS };
            painter.circle_filled(pin_pos, radius, fill);
            painter.circle_stroke(
                pin_pos,
                radius,
                Stroke::new(1.5, Color32::from_rgb(14, 16, 20)),
            );
        }

        // Output pin.
        if node.kind.has_output() {
            let pin_pos = output_pin_position(node_rect);
            let active =
                matches!(view.drag, DragState::Link { from_node, .. } if from_node == node.id);
            let fill = if active {
                Color32::from_rgb(255, 214, 128)
            } else {
                node.kind.accent().gamma_multiply(1.25)
            };
            painter.circle_filled(pin_pos, PIN_RADIUS + 0.5, fill);
            painter.circle_stroke(
                pin_pos,
                PIN_RADIUS + 0.5,
                Stroke::new(1.5, Color32::from_rgb(14, 16, 20)),
            );
        }
    }

    // Live Bezier preview while dragging a new link.
    if let DragState::Link {
        from_node,
        pointer,
        hover,
    } = view.drag
    {
        if let Some(start) = nodes
            .iter()
            .position(|node| node.id == from_node)
            .map(|index| output_pin_position(node_rects[index]))
        {
            let (end, valid) = match hover {
                Some((to_id, slot)) => {
                    let target_pos = nodes
                        .iter()
                        .position(|node| node.id == to_id)
                        .map(|index| {
                            input_pin_position(
                                node_rects[index],
                                nodes[index].kind.input_count(),
                                slot,
                            )
                        })
                        .unwrap_or(pointer);
                    (
                        target_pos,
                        validate_connection(nodes, edges, from_node, to_id, slot).is_ok(),
                    )
                }
                None => (pointer, true),
            };
            let color = if valid {
                Color32::from_rgb(255, 224, 150)
            } else {
                Color32::from_rgb(238, 96, 96)
            };
            draw_bezier_wire(
                &painter,
                start,
                end,
                color,
                2.8,
                true,
                0.72,
                Some(edge_color_backing()),
            );
            painter.circle_filled(pointer, 4.0, color);
            painter.circle_stroke(
                pointer,
                4.0,
                Stroke::new(1.0, Color32::from_rgb(14, 16, 20)),
            );
        }
    }

    painter.text(
        Pos2::new(rect.left() + 12.0, rect.bottom() - 16.0),
        Align2::LEFT_CENTER,
        "Right-click: add node | Drag output pin -> input pin: connect | Del: delete selection",
        FontId::proportional(10.0),
        Color32::from_gray(140),
    );

    // Canvas context menu: add at cursor, splice selected wire, disconnect,
    // or delete the selected node.
    let context_pos = view.context_pos.unwrap_or([0.5, 0.5]);
    response.context_menu(|ui| {
        ui.label(egui::RichText::new("Add Node at cursor").strong());
        for kind in GraphNode::ALL {
            if ui.button(kind.label()).clicked() {
                let id = add_node(nodes, kind, context_pos);
                *selected_node = Some(id);
                *selected_edge = None;
                result.topology_changed = true;
                result.status = Some(format!("Added {} node", kind.label()));
                ui.close();
            }
        }

        if let Some(index) = *selected_edge {
            if let Some(edge) = edges.get(index).copied() {
                ui.separator();
                ui.label(format!(
                    "Selected wire: #{} -> #{} (slot {})",
                    edge.from, edge.to, edge.slot
                ));
                ui.menu_button("Splice into selected wire", |ui| {
                    for kind in GraphNode::ALL {
                        let can_splice = kind.can_splice();
                        let clicked = ui
                            .add_enabled(can_splice, egui::Button::new(kind.label()))
                            .on_hover_text(if can_splice {
                                "Insert this node on the selected connection"
                            } else {
                                "Needs both an input and an output"
                            })
                            .clicked();
                        if clicked && can_splice {
                            let position = splice_position(nodes, edge);
                            match splice_node(nodes, edges, kind, index, position) {
                                Ok(outcome) => {
                                    *selected_node = Some(outcome.node_id);
                                    *selected_edge = None;
                                    result.topology_changed = true;
                                    result.status = Some(format!(
                                        "Spliced {} into selected connection",
                                        kind.label()
                                    ));
                                    ui.close();
                                }
                                Err(error) => {
                                    result.status =
                                        Some(format!("Cannot splice {}: {error}", kind.label()));
                                    ui.close();
                                }
                            }
                        }
                    }
                });
                if ui.button("Disconnect selected wire").clicked() {
                    if let Some(removed) = disconnect_edge(edges, index) {
                        result.topology_changed = true;
                        result.status = Some(format!(
                            "Disconnected wire {} -> {}",
                            removed.from, removed.to
                        ));
                    }
                    *selected_edge = None;
                    ui.close();
                }
            }
        }

        if let Some(id) = *selected_node {
            if let Some(node) = nodes.iter().find(|node| node.id == id) {
                ui.separator();
                if ui
                    .button(format!("Delete {} node (#{id})", node.kind.label()))
                    .clicked()
                {
                    if let Some(outcome) = delete_node(nodes, edges, id) {
                        result.topology_changed = true;
                        result.status = Some(if outcome.bridged_edges.is_empty() {
                            format!("Deleted node #{id}")
                        } else {
                            format!(
                                "Deleted node #{id} and bridged {} connection(s)",
                                outcome.bridged_edges.len()
                            )
                        });
                    }
                    *selected_node = None;
                    *selected_edge = None;
                    ui.close();
                }
            }
        }
    });

    result
}

fn node_rect_from_fraction(canvas: Rect, node_size: Vec2, position: [f32; 2]) -> Rect {
    let position = sanitize_position(position);
    let center = Pos2::new(
        canvas.left() + canvas.width() * position[0],
        canvas.top() + canvas.height() * position[1],
    );
    Rect::from_center_size(center, node_size)
}

fn canvas_fraction(canvas: Rect, position: Pos2) -> [f32; 2] {
    sanitize_position([
        (position.x - canvas.left()) / canvas.width().max(1.0),
        (position.y - canvas.top()) / canvas.height().max(1.0),
    ])
}

fn input_pin_position(node_rect: Rect, input_count: usize, slot: usize) -> Pos2 {
    if input_count <= 1 {
        return Pos2::new(node_rect.left(), node_rect.center().y);
    }
    let slot = slot.min(input_count - 1);
    let t = (slot as f32 + 1.0) / (input_count as f32 + 1.0);
    Pos2::new(node_rect.left(), node_rect.top() + node_rect.height() * t)
}

fn output_pin_position(node_rect: Rect) -> Pos2 {
    Pos2::new(node_rect.right(), node_rect.center().y)
}

fn edge_endpoints(edge: Edge, nodes: &[NodeInstance], node_rects: &[Rect]) -> Option<(Pos2, Pos2)> {
    let from_index = nodes.iter().position(|node| node.id == edge.from)?;
    let to_index = nodes.iter().position(|node| node.id == edge.to)?;
    let from_kind = nodes[from_index].kind;
    let to_kind = nodes[to_index].kind;
    if !from_kind.has_output() || to_kind.input_count() == 0 {
        return None;
    }
    if edge.slot >= to_kind.input_count() {
        return None;
    }
    let start = output_pin_position(node_rects[from_index]);
    let end = input_pin_position(node_rects[to_index], to_kind.input_count(), edge.slot);
    Some((start, end))
}

fn hit_output_pin(pointer: Pos2, nodes: &[NodeInstance], node_rects: &[Rect]) -> Option<u64> {
    let mut best: Option<(f32, u64)> = None;
    for (node, node_rect) in nodes.iter().zip(node_rects).rev() {
        if !node.kind.has_output() {
            continue;
        }
        let pin_pos = output_pin_position(*node_rect);
        let distance = pin_pos.distance(pointer);
        if distance <= PIN_HIT_RADIUS
            && best.map_or(true, |(best_distance, _)| distance < best_distance)
        {
            best = Some((distance, node.id));
        }
    }
    best.map(|(_, id)| id)
}

fn hit_input_pin(
    pointer: Pos2,
    nodes: &[NodeInstance],
    node_rects: &[Rect],
) -> Option<(u64, usize, Pos2)> {
    let mut best: Option<(f32, u64, usize, Pos2)> = None;
    for (node, node_rect) in nodes.iter().zip(node_rects).rev() {
        let count = node.kind.input_count();
        if count == 0 {
            continue;
        }
        for slot in 0..count {
            let pin_pos = input_pin_position(*node_rect, count, slot);
            let distance = pin_pos.distance(pointer);
            if distance <= PIN_HIT_RADIUS
                && best.map_or(true, |(best_distance, _, _, _)| distance < best_distance)
            {
                best = Some((distance, node.id, slot, pin_pos));
            }
        }
    }
    best.map(|(_, id, slot, pos)| (id, slot, pos))
}

fn hit_input_pin_node(pointer: Pos2, nodes: &[NodeInstance], node_rects: &[Rect]) -> Option<u64> {
    hit_input_pin(pointer, nodes, node_rects).map(|(id, _, _)| id)
}

fn hit_node(pointer: Pos2, nodes: &[NodeInstance], node_rects: &[Rect]) -> Option<(u64, Rect)> {
    nodes
        .iter()
        .zip(node_rects)
        .rev()
        .find(|(_, node_rect)| node_rect.contains(pointer))
        .map(|(node, node_rect)| (node.id, *node_rect))
}

fn hit_wire(pointer: Pos2, wire_endpoints: &[Option<(Pos2, Pos2)>]) -> Option<usize> {
    let mut best: Option<(f32, usize)> = None;
    for (index, endpoints) in wire_endpoints.iter().enumerate() {
        let Some((start, end)) = endpoints else {
            continue;
        };
        if !wire_hit_test(*start, *end, pointer, WIRE_HIT_TOLERANCE) {
            continue;
        }
        let distance = point_to_bezier_distance(pointer, &bezier_control_points(*start, *end));
        if best.map_or(true, |(best_distance, _)| distance < best_distance) {
            best = Some((distance, index));
        }
    }
    best.map(|(_, index)| index)
}

fn edge_color_backing() -> Color32 {
    Color32::from_rgb(8, 10, 14)
}

fn draw_bezier_wire(
    painter: &egui::Painter,
    start: Pos2,
    end: Pos2,
    color: Color32,
    width: f32,
    highlighted: bool,
    arrow_t: f32,
    backing: Option<Color32>,
) {
    let points = bezier_control_points(start, end);
    let samples = sample_bezier(&points, 32);
    let backing_color = backing.unwrap_or(Color32::from_rgb(8, 10, 14));
    let backing_width = if highlighted { 7.5 } else { 5.5 };

    if highlighted {
        let glow = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 70);
        painter.line(samples.clone(), Stroke::new(backing_width + 5.0, glow));
    }
    painter.line(samples.clone(), Stroke::new(backing_width, backing_color));
    painter.line(samples, Stroke::new(width, color));

    let anchor = cubic_bezier_point(&points, arrow_t);
    let tangent = cubic_bezier_tangent(&points, arrow_t);
    let length = tangent.length();
    if length > 1e-4 {
        let direction = tangent / length;
        let normal = Vec2::new(-direction.y, direction.x);
        let tip = anchor + direction * 5.5;
        let base = anchor - direction * 4.5;
        let arrow = vec![tip, base + normal * 4.2, base - normal * 4.2];
        painter.add(Shape::convex_polygon(
            arrow,
            color,
            Stroke::new(1.0, backing_color),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(x: f32, y: f32) -> Pos2 {
        Pos2::new(x, y)
    }

    #[test]
    fn default_graph_has_seven_nodes_and_expected_chain() {
        let nodes = default_nodes();
        let edges = default_edges();
        assert_eq!(nodes.len(), 7);
        assert_eq!(edges.len(), 7);
        let mut ids: Vec<u64> = nodes.iter().map(|node| node.id).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            nodes.iter().find(|node| node.id == 5).map(|node| node.kind),
            Some(GraphNode::Merge)
        );
        for edge in &edges {
            assert!(
                validate_connection(&nodes, &edges, edge.from, edge.to, edge.slot).is_ok(),
                "default edge {edge:?} should be valid"
            );
        }
        assert!(edges.iter().any(|edge| *edge
            == Edge {
                from: 6,
                to: 5,
                slot: 1,
            }));
        assert!(edges.iter().any(|edge| *edge
            == Edge {
                from: 1,
                to: 5,
                slot: 0,
            }));
    }

    #[test]
    fn add_node_allocates_unique_id_and_clamps_position() {
        let mut nodes = default_nodes();
        let id = add_node(&mut nodes, GraphNode::Grade, [0.25, 0.4]);
        assert_eq!(id, 8);
        let added = nodes.iter().find(|node| node.id == id).expect("new node");
        assert_eq!(added.kind, GraphNode::Grade);
        assert_eq!(added.position, [0.25, 0.4]);

        let id2 = add_node(&mut nodes, GraphNode::Blur, [99.0, -5.0]);
        assert_eq!(id2, 9);
        let clamped = nodes.iter().find(|node| node.id == id2).unwrap();
        assert_eq!(clamped.position, [0.96, 0.06]);
        assert_eq!(add_node(&mut nodes, GraphNode::Read, [0.5, 0.5]), 10);
    }

    #[test]
    fn connect_edges_rejects_cycles_self_loops_and_bad_slots() {
        let nodes = default_nodes();
        let mut edges = Vec::new();
        assert_eq!(connect_edges(&nodes, &mut edges, 1, 2, 0), Ok(true));
        assert_eq!(connect_edges(&nodes, &mut edges, 2, 3, 0), Ok(true));
        // Reconnecting the same slot/source is a no-op.
        assert_eq!(connect_edges(&nodes, &mut edges, 1, 2, 0), Ok(false));
        let before = edges.clone();
        assert_eq!(
            connect_edges(&nodes, &mut edges, 3, 1, 0),
            Err(WireError::InputOutOfRange {
                node: 1,
                slot: 0,
                input_count: 0,
            })
        );
        assert_eq!(
            connect_edges(&nodes, &mut edges, 3, 2, 0),
            Err(WireError::Cycle { from: 3, to: 2 })
        );
        assert_eq!(
            connect_edges(&nodes, &mut edges, 2, 2, 0),
            Err(WireError::Cycle { from: 2, to: 2 })
        );
        assert_eq!(
            connect_edges(&nodes, &mut edges, 4, 2, 0),
            Err(WireError::NoOutput { node: 4 })
        );
        // Merge (id 5) slot 1 cannot be filled before slot 0.
        assert!(matches!(
            connect_edges(&nodes, &mut edges, 1, 5, 1),
            Err(WireError::SlotOutOfRange {
                node: 5,
                slot: 1,
                ..
            })
        ));
        assert_eq!(connect_edges(&nodes, &mut edges, 1, 5, 0), Ok(true));
        assert_eq!(connect_edges(&nodes, &mut edges, 3, 5, 1), Ok(true));
        assert_eq!(connect_edges(&nodes, &mut edges, 2, 5, 2), Ok(true));
        assert!(matches!(
            connect_edges(&nodes, &mut edges, 1, 5, 3),
            Err(WireError::InputOutOfRange {
                node: 5,
                slot: 3,
                ..
            })
        ));
        // Replacing an occupied slot swaps the source.
        assert_eq!(connect_edges(&nodes, &mut edges, 2, 5, 0), Ok(true));
        assert_eq!(
            edges.iter().find(|edge| edge.to == 5 && edge.slot == 0),
            Some(&Edge {
                from: 2,
                to: 5,
                slot: 0,
            })
        );
        // Rejected connections after the first two did not corrupt the graph.
        assert!(before.contains(&Edge {
            from: 1,
            to: 2,
            slot: 0
        }));
        assert_eq!(edges.iter().filter(|edge| edge.to == 5).count(), 3);
    }

    #[test]
    fn delete_node_bridges_input_zero_when_safe() {
        let mut nodes = default_nodes();
        let mut edges = vec![
            Edge {
                from: 1,
                to: 2,
                slot: 0,
            },
            Edge {
                from: 2,
                to: 3,
                slot: 0,
            },
            Edge {
                from: 3,
                to: 6,
                slot: 0,
            },
            Edge {
                from: 6,
                to: 5,
                slot: 1,
            },
            Edge {
                from: 1,
                to: 5,
                slot: 0,
            },
        ];
        let outcome = delete_node(&mut nodes, &mut edges, 6).expect("node 6 exists");
        assert!(!nodes.iter().any(|node| node.id == 6));
        assert_eq!(outcome.bridged_edges.len(), 1);
        assert_eq!(
            outcome.bridged_edges[0],
            Edge {
                from: 3,
                to: 5,
                slot: 1
            }
        );
        assert!(edges.contains(&Edge {
            from: 3,
            to: 5,
            slot: 1
        }));
        assert!(!edges.iter().any(|edge| edge.from == 6 || edge.to == 6));

        // Deleting a source (no input 0) simply removes its outgoing wires.
        let outcome = delete_node(&mut nodes, &mut edges, 1).expect("node 1 exists");
        assert!(outcome.bridged_edges.is_empty());
        assert!(outcome.removed_edges.iter().any(|edge| edge.from == 1));
        assert!(!nodes.iter().any(|node| node.id == 1));

        // Node 2 lost its incoming wire with node 1, so deleting it now has
        // nothing to bridge and simply removes its outgoing edge.
        let outcome = delete_node(&mut nodes, &mut edges, 2).expect("node 2 exists");
        assert!(outcome.bridged_edges.is_empty());
        assert!(!edges.iter().any(|edge| edge.from == 2 || edge.to == 2));
    }

    #[test]
    fn delete_node_middle_of_chain_bridges_read_to_blur() {
        let mut nodes = default_nodes();
        let mut edges = vec![
            Edge {
                from: 1,
                to: 2,
                slot: 0,
            },
            Edge {
                from: 2,
                to: 3,
                slot: 0,
            },
        ];
        let outcome = delete_node(&mut nodes, &mut edges, 2).unwrap();
        assert_eq!(
            outcome.bridged_edges,
            vec![Edge {
                from: 1,
                to: 3,
                slot: 0
            }]
        );
        assert_eq!(
            edges,
            vec![Edge {
                from: 1,
                to: 3,
                slot: 0
            }]
        );
        assert_eq!(delete_node(&mut nodes, &mut edges, 999), None);
    }

    #[test]
    fn splice_node_inserts_on_wire_and_preserves_slot() {
        let mut nodes = default_nodes();
        let mut edges = default_edges();
        let index = edges
            .iter()
            .position(|edge| {
                *edge
                    == Edge {
                        from: 6,
                        to: 5,
                        slot: 1,
                    }
            })
            .unwrap();
        let position = splice_position(&nodes, edges[index]);
        let outcome =
            splice_node(&mut nodes, &mut edges, GraphNode::Grade, index, position).unwrap();
        assert_eq!(
            outcome.original_edge,
            Edge {
                from: 6,
                to: 5,
                slot: 1
            }
        );
        assert_eq!(
            outcome.input_edge,
            Edge {
                from: 6,
                to: outcome.node_id,
                slot: 0
            }
        );
        assert_eq!(
            outcome.output_edge,
            Edge {
                from: outcome.node_id,
                to: 5,
                slot: 1
            }
        );
        assert_eq!(
            nodes
                .iter()
                .find(|node| node.id == outcome.node_id)
                .unwrap()
                .kind,
            GraphNode::Grade
        );
        assert!(edges.contains(&outcome.input_edge));
        assert!(edges.contains(&outcome.output_edge));
        assert!(!edges.contains(&outcome.original_edge));

        // Spawning Read/Viewer onto a wire is rejected without mutating.
        let before_nodes = nodes.clone();
        let before_edges = edges.clone();
        assert_eq!(
            splice_node(&mut nodes, &mut edges, GraphNode::Viewer, 0, [0.5, 0.5]),
            Err(WireError::CannotSplice {
                kind: GraphNode::Viewer
            })
        );
        assert_eq!(nodes, before_nodes);
        assert_eq!(edges, before_edges);
    }

    #[test]
    fn bezier_controls_clamp_span_and_keep_horizontal_tangents() {
        let short = bezier_control_points(pos(0.0, 0.0), pos(10.0, 0.0));
        assert_eq!(bezier_tangent_offset(pos(0.0, 0.0), pos(10.0, 0.0)), 40.0);
        assert_eq!(short[1], pos(40.0, 0.0));
        assert_eq!(short[2], pos(-30.0, 0.0));

        let long = bezier_control_points(pos(0.0, 0.0), pos(1000.0, 0.0));
        assert_eq!(
            bezier_tangent_offset(pos(0.0, 0.0), pos(1000.0, 0.0)),
            180.0
        );
        assert_eq!(long[1], pos(180.0, 0.0));
        assert_eq!(long[2], pos(820.0, 0.0));

        let backwards = bezier_control_points(pos(200.0, 20.0), pos(100.0, 80.0));
        let expected_backwards = (100.0f32.hypot(60.0) * 0.5).clamp(40.0, 180.0);
        assert!(
            (bezier_tangent_offset(pos(200.0, 20.0), pos(100.0, 80.0)) - expected_backwards).abs()
                < 1e-4
        );
        assert_eq!(backwards[1].y, 20.0);
        assert_eq!(backwards[2].y, 80.0);
        assert!(backwards[1].x > backwards[0].x);
        assert!(backwards[2].x < backwards[3].x);

        // Degenerate zero-length drag is still finite and well-formed.
        let degenerate = bezier_control_points(pos(5.0, 5.0), pos(5.0, 5.0));
        assert_eq!(bezier_tangent_offset(pos(5.0, 5.0), pos(5.0, 5.0)), 40.0);
        assert!(degenerate
            .iter()
            .all(|point| point.x.is_finite() && point.y.is_finite()));
    }

    #[test]
    fn cubic_bezier_points_tangents_and_hit_testing_are_consistent() {
        let start = pos(0.0, 0.0);
        let end = pos(200.0, 80.0);
        let points = bezier_control_points(start, end);
        assert_eq!(cubic_bezier_point(&points, 0.0), start);
        assert_eq!(cubic_bezier_point(&points, 1.0), end);
        let start_tangent = cubic_bezier_tangent(&points, 0.0);
        let end_tangent = cubic_bezier_tangent(&points, 1.0);
        assert!(start_tangent.x > 0.0 && start_tangent.y.abs() < 1e-4);
        assert!(end_tangent.x > 0.0 && end_tangent.y.abs() < 1e-4);

        let midpoint = cubic_bezier_point(&points, 0.5);
        assert!(point_to_bezier_distance(midpoint, &points) < 1e-3);
        assert!(wire_hit_test(start, end, midpoint, 1.0));
        assert!(!wire_hit_test(start, end, pos(100.0, 140.0), 8.0));

        // Backwards wires still hit-test along the S-curve samples.
        let backwards_start = pos(200.0, 0.0);
        let backwards_end = pos(20.0, 100.0);
        let backwards_points = bezier_control_points(backwards_start, backwards_end);
        let middle = cubic_bezier_point(&backwards_points, 0.5);
        assert!(wire_hit_test(backwards_start, backwards_end, middle, 0.5));
        let far_away = pos(110.0, 250.0);
        assert!(!wire_hit_test(
            backwards_start,
            backwards_end,
            far_away,
            8.0
        ));
    }

    #[test]
    fn view_state_spawn_position_defaults_to_center() {
        let view = GraphViewState::default();
        assert_eq!(view.spawn_position(), [0.5, 0.5]);
    }
}
