//! Interactive node-graph panel showing the
//! `Read -> Grade -> Blur -> Merge -> Transform -> Write -> Viewer` chain with
//! selectable nodes.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2,
};

/// The nodes displayed in the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphNode {
    Read,
    Grade,
    Blur,
    Merge,
    Transform,
    Write,
    Viewer,
}

impl GraphNode {
    pub const ALL: [Self; 7] = [
        Self::Read,
        Self::Grade,
        Self::Blur,
        Self::Merge,
        Self::Transform,
        Self::Write,
        Self::Viewer,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            GraphNode::Read => "Read",
            GraphNode::Grade => "Grade",
            GraphNode::Blur => "Blur",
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
            GraphNode::Blur => "Gaussian blur",
            GraphNode::Merge => "Over / Plus / Multiply / Screen",
            GraphNode::Transform => "Translate / Rotate / Scale",
            GraphNode::Write => "PNG / EXR export",
            GraphNode::Viewer => "Display output",
        }
    }

    const fn accent(self) -> Color32 {
        match self {
            GraphNode::Read => Color32::from_rgb(52, 110, 190),
            GraphNode::Grade => Color32::from_rgb(190, 120, 44),
            GraphNode::Blur => Color32::from_rgb(42, 146, 132),
            GraphNode::Merge => Color32::from_rgb(166, 66, 102),
            GraphNode::Transform => Color32::from_rgb(86, 122, 172),
            GraphNode::Write => Color32::from_rgb(150, 128, 48),
            GraphNode::Viewer => Color32::from_rgb(118, 82, 180),
        }
    }
}

/// Directed connections drawn between the nodes, upstream to downstream.
pub const CONNECTIONS: [(GraphNode, GraphNode); 7] = [
    (GraphNode::Read, GraphNode::Grade),
    (GraphNode::Grade, GraphNode::Blur),
    (GraphNode::Blur, GraphNode::Transform),
    (GraphNode::Transform, GraphNode::Merge),
    (GraphNode::Read, GraphNode::Merge),
    (GraphNode::Merge, GraphNode::Write),
    (GraphNode::Write, GraphNode::Viewer),
];

/// Fractional layout positions matching [`GraphNode::ALL`].
///
/// Three rows snake downstream:
/// `Read -> Grade -> Blur` then `Transform -> Merge -> Write` (right to left)
/// and finally `Viewer`; the fan-in `Read -> Merge` edge routes through the
/// gap between the first two rows.
const NODE_POSITIONS: [(f32, f32); 7] = [
    (0.17, 0.20),
    (0.50, 0.20),
    (0.83, 0.20),
    (0.50, 0.50),
    (0.83, 0.50),
    (0.17, 0.50),
    (0.17, 0.80),
];

/// Draw the node graph and let the user click a node to select it.
pub fn show(ui: &mut egui::Ui, selected: &mut GraphNode) {
    let available = ui.available_size();
    let size = Vec2::new(available.x.max(240.0), available.y.max(300.0));
    let (rect, _response) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(10), Color32::from_rgb(22, 24, 29));
    painter.rect_stroke(
        rect,
        CornerRadius::same(10),
        Stroke::new(1.0, Color32::from_rgb(54, 58, 68)),
        StrokeKind::Inside,
    );

    let node_size = Vec2::new((rect.width() * 0.27).clamp(72.0, 118.0), 62.0);
    let rects: [Rect; 7] = std::array::from_fn(|index| {
        let (x_fraction, y_fraction) = NODE_POSITIONS[index];
        Rect::from_center_size(node_center(rect, x_fraction, y_fraction), node_size)
    });

    // Connections are painted first so node boxes sit above the arrow ends.
    for (from, to) in CONNECTIONS {
        let from_index = node_index(from);
        let to_index = node_index(to);
        draw_connection(&painter, rects[from_index], rects[to_index]);
    }

    for (index, node) in GraphNode::ALL.iter().enumerate() {
        let node_rect = rects[index];
        let response = ui.interact(
            node_rect,
            ui.scope_id().with(("galan_node_graph", index)),
            Sense::click(),
        );
        let is_selected = *selected == *node;
        let hovered = response.hovered();

        let fill = if is_selected {
            node.accent()
        } else if hovered {
            node.accent().gamma_multiply(0.78)
        } else {
            node.accent().gamma_multiply(0.58)
        };
        painter.rect_filled(node_rect, CornerRadius::same(8), fill);

        let stroke = if is_selected {
            Stroke::new(2.5, Color32::WHITE)
        } else if hovered {
            Stroke::new(1.5, Color32::from_gray(190))
        } else {
            Stroke::new(1.0, Color32::from_gray(82))
        };
        painter.rect_stroke(node_rect, CornerRadius::same(8), stroke, StrokeKind::Inside);

        painter.text(
            Pos2::new(node_rect.center().x, node_rect.center().y - 17.0),
            Align2::CENTER_CENTER,
            node.label(),
            FontId::proportional(15.0),
            Color32::WHITE,
        );

        // Short, wrapped description keeps the Grade subtitle and the Merge
        // mode list readable inside narrow node boxes.
        let wrap_width = (node_rect.width() - 8.0).max(24.0);
        let description = painter.layout(
            node.description().to_string(),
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

        if response.clicked() {
            *selected = *node;
        }
    }

    painter.text(
        Pos2::new(rect.left() + 12.0, rect.bottom() - 16.0),
        Align2::LEFT_CENTER,
        "Read -> Grade -> Blur -> Transform -> Merge -> Write -> Viewer",
        FontId::proportional(11.0),
        Color32::from_gray(140),
    );
}

fn node_index(node: GraphNode) -> usize {
    GraphNode::ALL
        .iter()
        .position(|candidate| *candidate == node)
        .unwrap_or(0)
}

fn node_center(rect: Rect, x_fraction: f32, y_fraction: f32) -> Pos2 {
    Pos2::new(
        rect.left() + rect.width() * x_fraction,
        rect.top() + rect.height() * y_fraction,
    )
}

fn draw_connection(painter: &egui::Painter, from: Rect, to: Rect) {
    let from_center = from.center();
    let to_center = to.center();
    let delta = to_center - from_center;
    let color = Color32::from_rgb(158, 168, 184);
    let stroke = Stroke::new(2.0, color);

    // Diagonal fan-in (Read -> Merge) routes orthogonally through the gap
    // between the two node rows so it never cuts across other node boxes.
    let diagonal = delta.x.abs() > from.width() * 0.75 && delta.y.abs() > from.height() * 0.75;
    if diagonal {
        let (start, end, down) = if delta.y >= 0.0 {
            (
                Pos2::new(from_center.x, from.bottom()),
                Pos2::new(to_center.x, to.top()),
                true,
            )
        } else {
            (
                Pos2::new(from_center.x, from.top()),
                Pos2::new(to_center.x, to.bottom()),
                false,
            )
        };
        let mid_y = (start.y + end.y) * 0.5;
        let corner_a = Pos2::new(start.x, mid_y);
        let corner_b = Pos2::new(end.x, mid_y);
        painter.line_segment([start, corner_a], stroke);
        painter.line_segment([corner_a, corner_b], stroke);
        painter.line_segment(
            [
                corner_b,
                end - Vec2::new(0.0, if down { 9.0 } else { -9.0 }),
            ],
            stroke,
        );
        let tip_back = if down { -9.0 } else { 9.0 };
        let base_y = end.y + tip_back;
        let arrow = vec![
            end,
            Pos2::new(end.x - 4.5, base_y),
            Pos2::new(end.x + 4.5, base_y),
        ];
        painter.add(Shape::convex_polygon(arrow, color, Stroke::NONE));
        painter.circle_filled(start, 3.0, color);
        return;
    }

    let (start, end) = if delta.x.abs() >= delta.y.abs() {
        if delta.x >= 0.0 {
            (
                Pos2::new(from.right(), from_center.y),
                Pos2::new(to.left(), to_center.y),
            )
        } else {
            (
                Pos2::new(from.left(), from_center.y),
                Pos2::new(to.right(), to_center.y),
            )
        }
    } else if delta.y >= 0.0 {
        (
            Pos2::new(from_center.x, from.bottom()),
            Pos2::new(to_center.x, to.top()),
        )
    } else {
        (
            Pos2::new(from_center.x, from.top()),
            Pos2::new(to_center.x, to.bottom()),
        )
    };

    let direction = end - start;
    let length = direction.length();
    if length <= 1.0 {
        painter.line_segment([start, end], stroke);
        return;
    }
    let unit = direction / length;
    let base = end - unit * 9.0;
    painter.line_segment([start, base], stroke);

    // Exactly one arrowhead at the downstream (`end`) side.
    let perpendicular = Vec2::new(-unit.y, unit.x);
    let arrow = vec![end, base + perpendicular * 4.5, base - perpendicular * 4.5];
    painter.add(Shape::convex_polygon(arrow, color, Stroke::NONE));

    painter.circle_filled(start, 3.0, color);
}
