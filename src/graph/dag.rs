//! Directed acyclic graph of nodes: input wiring, cycle rejection and
//! dirty/effective-hash propagation.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};

use super::node::{Node, NodeId};

/// Errors produced while wiring or querying the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    UnknownNode(NodeId),
    DuplicateNode(NodeId),
    /// Connecting `from` into `to` would close a cycle.
    Cycle {
        from: NodeId,
        to: NodeId,
    },
    /// Input slots must be contiguous starting at zero; wiring may append the
    /// next slot or replace an existing one.
    SlotOutOfRange {
        node: NodeId,
        slot: usize,
        input_count: usize,
    },
    MissingEdge {
        to: NodeId,
        slot: usize,
    },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::UnknownNode(id) => write!(f, "unknown node {id}"),
            GraphError::DuplicateNode(id) => write!(f, "node {id} is already in the graph"),
            GraphError::Cycle { from, to } => {
                write!(f, "connecting {from} -> {to} would create a cycle")
            }
            GraphError::SlotOutOfRange {
                node,
                slot,
                input_count,
            } => write!(
                f,
                "input slot {slot} out of range for {node} (has {input_count} inputs)"
            ),
            GraphError::MissingEdge { to, slot } => {
                write!(f, "no input edge at slot {slot} of {to}")
            }
        }
    }
}

impl std::error::Error for GraphError {}

/// A directed connection carrying data from `from` into `slot` of `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputEdge {
    pub from: NodeId,
    pub to: NodeId,
    pub slot: usize,
}

/// Directed acyclic node graph with lazily refreshed effective hashes.
///
/// Each node keeps its own parameter hash plus the ordered list of input
/// sources. The effective hash of a node mixes its own `param_hash()` with
/// every input slot, source id and source effective hash, so any parameter or
/// wiring change invalidates the node and all downstream consumers.
pub struct Dag {
    nodes: HashMap<NodeId, Box<dyn Node>>,
    /// Input sources per consumer node, indexed by input slot.
    inputs: HashMap<NodeId, Vec<NodeId>>,
    hashes: HashMap<NodeId, u64>,
    dirty: HashSet<NodeId>,
}

impl Default for Dag {
    fn default() -> Self {
        Self::new()
    }
}

impl Dag {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            inputs: HashMap::new(),
            hashes: HashMap::new(),
            dirty: HashSet::new(),
        }
    }

    /// Insert a node using its own [`Node::id`]. Rejects duplicate ids.
    pub fn add_node(&mut self, node: Box<dyn Node>) -> Result<NodeId, GraphError> {
        let id = node.id();
        if self.nodes.contains_key(&id) {
            return Err(GraphError::DuplicateNode(id));
        }
        let hash = hash_with_sources(node.param_hash(), &[], &self.hashes);
        self.nodes.insert(id, node);
        self.inputs.insert(id, Vec::new());
        self.hashes.insert(id, hash);
        Ok(id)
    }

    pub fn node(&self, id: NodeId) -> Option<&dyn Node> {
        self.nodes.get(&id).map(Box::as_ref)
    }

    pub fn contains_node(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Input sources of `id`, indexed by input slot.
    pub fn inputs_of(&self, id: NodeId) -> Option<&[NodeId]> {
        self.inputs.get(&id).map(Vec::as_slice)
    }

    /// Snapshot of all edges in slot order.
    pub fn edges(&self) -> Vec<InputEdge> {
        let mut edges = Vec::new();
        for (&to, sources) in &self.inputs {
            for (slot, &from) in sources.iter().enumerate() {
                edges.push(InputEdge { from, to, slot });
            }
        }
        edges
    }

    /// Wire `from` into input `slot` of `to`.
    ///
    /// `slot == current_input_count` appends a new input; a lower slot replaces
    /// that existing connection. Self-loops and any edge that would close a
    /// directed cycle are rejected before mutating the graph. A successful
    /// wiring change marks `to` and all its downstream consumers dirty.
    pub fn connect(&mut self, from: NodeId, to: NodeId, slot: usize) -> Result<(), GraphError> {
        self.require_node(from)?;
        self.require_node(to)?;

        if from == to || self.has_upstream_path(from, to) {
            return Err(GraphError::Cycle { from, to });
        }

        let current_len = self.inputs.get(&to).map_or(0, Vec::len);
        if slot > current_len {
            return Err(GraphError::SlotOutOfRange {
                node: to,
                slot,
                input_count: current_len,
            });
        }

        let sources = self.inputs.get_mut(&to).expect("node has input list");
        if slot == current_len {
            sources.push(from);
        } else {
            if sources[slot] == from {
                return Ok(());
            }
            sources[slot] = from;
        }

        self.propagate_dirty(to);
        Ok(())
    }

    /// Remove the connection `from -> to` at `slot`, shifting later slots down.
    ///
    /// Marks `to` and all downstream consumers dirty.
    pub fn disconnect(
        &mut self,
        from: NodeId,
        to: NodeId,
        slot: usize,
    ) -> Result<InputEdge, GraphError> {
        self.require_node(from)?;
        self.require_node(to)?;

        let sources = self.inputs.get(&to).ok_or(GraphError::UnknownNode(to))?;
        match sources.get(slot) {
            Some(&actual) if actual == from => {}
            _ => return Err(GraphError::MissingEdge { to, slot }),
        }

        self.inputs
            .get_mut(&to)
            .expect("node has input list")
            .remove(slot);
        self.propagate_dirty(to);
        Ok(InputEdge { from, to, slot })
    }

    /// Mark `id` and every downstream consumer dirty, e.g. after one of its
    /// parameters changed.
    pub fn notify_param_changed(&mut self, id: NodeId) -> Result<(), GraphError> {
        self.require_node(id)?;
        self.propagate_dirty(id);
        Ok(())
    }

    /// Alias for [`Dag::notify_param_changed`].
    pub fn mark_dirty(&mut self, id: NodeId) -> Result<(), GraphError> {
        self.notify_param_changed(id)
    }

    pub fn is_dirty(&self, id: NodeId) -> bool {
        self.dirty.contains(&id)
    }

    pub fn dirty_count(&self) -> usize {
        self.dirty.len()
    }

    /// Effective hash of `id`, refreshing any dirty nodes in topological order.
    ///
    /// The result changes when the node's own `param_hash()` changes, when its
    /// inputs change, or when any upstream effective hash changes.
    pub fn node_hash(&mut self, id: NodeId) -> Result<u64, GraphError> {
        self.require_node(id)?;
        self.refresh_dirty();
        self.hashes
            .get(&id)
            .copied()
            .ok_or(GraphError::UnknownNode(id))
    }

    fn require_node(&self, id: NodeId) -> Result<(), GraphError> {
        if self.nodes.contains_key(&id) {
            Ok(())
        } else {
            Err(GraphError::UnknownNode(id))
        }
    }

    /// True when following input edges upstream from `start` reaches `target`.
    fn has_upstream_path(&self, start: NodeId, target: NodeId) -> bool {
        let mut stack = vec![start];
        let mut visited = HashSet::new();
        while let Some(id) = stack.pop() {
            if id == target {
                return true;
            }
            if !visited.insert(id) {
                continue;
            }
            if let Some(sources) = self.inputs.get(&id) {
                for &source in sources {
                    if !visited.contains(&source) {
                        stack.push(source);
                    }
                }
            }
        }
        false
    }

    /// Mark `start` and all transitive downstream consumers dirty.
    fn propagate_dirty(&mut self, start: NodeId) {
        let mut stack = vec![start];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !self.nodes.contains_key(&id) || !seen.insert(id) {
                continue;
            }
            self.dirty.insert(id);
            for (&consumer, sources) in &self.inputs {
                if !seen.contains(&consumer) && sources.contains(&id) {
                    stack.push(consumer);
                }
            }
        }
    }

    fn refresh_dirty(&mut self) {
        if self.dirty.is_empty() {
            return;
        }
        for id in self.topo_order() {
            if !self.dirty.contains(&id) {
                continue;
            }
            let (own_hash, sources) = match (self.nodes.get(&id), self.inputs.get(&id)) {
                (Some(node), Some(sources)) => (node.param_hash(), sources.clone()),
                _ => continue,
            };
            let hash = hash_with_sources(own_hash, &sources, &self.hashes);
            self.hashes.insert(id, hash);
        }
        self.dirty.clear();
    }

    /// Kahn topological order (upstream before downstream). The graph stays
    /// acyclic because [`Dag::connect`] rejects cycle-closing edges.
    fn topo_order(&self) -> Vec<NodeId> {
        let mut indegree: HashMap<NodeId, usize> = self
            .nodes
            .keys()
            .map(|&id| (id, self.inputs.get(&id).map_or(0, Vec::len)))
            .collect();
        let mut ready: VecDeque<NodeId> = indegree
            .iter()
            .filter(|(_, &degree)| degree == 0)
            .map(|(&id, _)| id)
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());

        while let Some(id) = ready.pop_front() {
            order.push(id);
            for (&consumer, sources) in &self.inputs {
                let count = sources.iter().filter(|&&source| source == id).count();
                if count == 0 {
                    continue;
                }
                if let Some(degree) = indegree.get_mut(&consumer) {
                    *degree = degree.saturating_sub(count);
                    if *degree == 0 {
                        ready.push_back(consumer);
                    }
                }
            }
        }
        order
    }
}

fn hash_with_sources(own_hash: u64, sources: &[NodeId], hashes: &HashMap<NodeId, u64>) -> u64 {
    let mut hasher = DefaultHasher::new();
    own_hash.hash(&mut hasher);
    sources.len().hash(&mut hasher);
    for (slot, source) in sources.iter().enumerate() {
        slot.hash(&mut hasher);
        source.hash(&mut hasher);
        hashes.get(source).copied().unwrap_or(0).hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;
    use crate::core::image::ProxyLevel;
    use crate::core::rect::{RectD, RectI};

    struct MockNode {
        id: NodeId,
        params: Rc<Cell<u64>>,
        rod: RectD,
    }

    impl MockNode {
        fn boxed(raw_id: u64, params: Rc<Cell<u64>>, margin: f64) -> (NodeId, Box<dyn Node>) {
            let id = NodeId::new(raw_id);
            (
                id,
                Box::new(Self {
                    id,
                    params,
                    rod: RectD::from_xywh(0.0, 0.0, margin + 100.0, 100.0),
                }),
            )
        }
    }

    impl Node for MockNode {
        fn id(&self) -> NodeId {
            self.id
        }

        fn param_hash(&self) -> u64 {
            self.params.get()
        }

        fn rod(&self) -> RectD {
            self.rod
        }

        fn roi(&self, output_roi: RectI, _proxy: ProxyLevel) -> RectI {
            output_roi
        }
    }

    fn add(dag: &mut Dag, raw_id: u64, params: Rc<Cell<u64>>) -> NodeId {
        let (id, node) = MockNode::boxed(raw_id, params, 0.0);
        dag.add_node(node).expect("unique node id");
        id
    }

    #[test]
    fn connect_rejects_self_loops_and_cycle_closing_edges() {
        let mut dag = Dag::new();
        let a = add(&mut dag, 1, Rc::new(Cell::new(1)));
        let b = add(&mut dag, 2, Rc::new(Cell::new(2)));
        let c = add(&mut dag, 3, Rc::new(Cell::new(3)));

        dag.connect(a, b, 0).unwrap();
        dag.connect(b, c, 0).unwrap();

        assert_eq!(
            dag.connect(c, a, 0),
            Err(GraphError::Cycle { from: c, to: a })
        );
        assert_eq!(
            dag.connect(a, a, 0),
            Err(GraphError::Cycle { from: a, to: a })
        );
        assert_eq!(
            dag.connect(b, a, 0),
            Err(GraphError::Cycle { from: b, to: a })
        );

        // Rejected edges leave the wiring untouched.
        assert_eq!(dag.edges().len(), 2);
        assert_eq!(dag.inputs_of(a), Some(&[][..]));
        assert_eq!(dag.inputs_of(b), Some(&[a][..]));
        assert_eq!(dag.inputs_of(c), Some(&[b][..]));

        // A non-cycle fan-in edge is still allowed.
        dag.connect(a, c, 1).unwrap();
        assert_eq!(dag.inputs_of(c), Some(&[b, a][..]));
        assert!(matches!(
            dag.connect(a, c, 3),
            Err(GraphError::SlotOutOfRange { .. })
        ));
    }

    #[test]
    fn downstream_hash_invalidation_on_param_and_edge_changes() {
        let mut dag = Dag::new();
        let pa = Rc::new(Cell::new(10));
        let pb = Rc::new(Cell::new(20));
        let pc = Rc::new(Cell::new(30));
        let pd = Rc::new(Cell::new(40));

        let a = add(&mut dag, 1, Rc::clone(&pa));
        let b = add(&mut dag, 2, Rc::clone(&pb));
        let c = add(&mut dag, 3, Rc::clone(&pc));
        let d = add(&mut dag, 4, Rc::clone(&pd));
        dag.connect(a, b, 0).unwrap();
        dag.connect(b, c, 0).unwrap();

        let (ha0, hb0, hc0, hd0) = (
            dag.node_hash(a).unwrap(),
            dag.node_hash(b).unwrap(),
            dag.node_hash(c).unwrap(),
            dag.node_hash(d).unwrap(),
        );
        assert_eq!(dag.dirty_count(), 0);

        // Upstream parameter change marks itself and all downstream nodes dirty.
        pa.set(11);
        dag.notify_param_changed(a).unwrap();
        assert!(dag.is_dirty(a));
        assert!(dag.is_dirty(b));
        assert!(dag.is_dirty(c));
        assert!(!dag.is_dirty(d));

        let (ha1, hb1, hc1, hd1) = (
            dag.node_hash(a).unwrap(),
            dag.node_hash(b).unwrap(),
            dag.node_hash(c).unwrap(),
            dag.node_hash(d).unwrap(),
        );
        assert_ne!(ha1, ha0);
        assert_ne!(hb1, hb0);
        assert_ne!(hc1, hc0);
        assert_eq!(hd1, hd0);
        assert_eq!(dag.dirty_count(), 0);

        // Replacing an input edge invalidates the consumer and its descendants.
        dag.connect(d, b, 0).unwrap();
        assert!(dag.is_dirty(b));
        assert!(dag.is_dirty(c));
        assert!(!dag.is_dirty(a));
        assert!(!dag.is_dirty(d));
        let (ha2, hb2, hc2, hd2) = (
            dag.node_hash(a).unwrap(),
            dag.node_hash(b).unwrap(),
            dag.node_hash(c).unwrap(),
            dag.node_hash(d).unwrap(),
        );
        assert_eq!(ha2, ha1);
        assert_ne!(hb2, hb1);
        assert_ne!(hc2, hc1);
        assert_eq!(hd2, hd1);

        // Removing an edge is also an invalidating wiring change.
        dag.disconnect(d, b, 0).unwrap();
        assert!(dag.is_dirty(b));
        assert!(dag.is_dirty(c));
        let hb3 = dag.node_hash(b).unwrap();
        let hc3 = dag.node_hash(c).unwrap();
        assert_ne!(hb3, hb2);
        assert_ne!(hc3, hc2);
    }
}
