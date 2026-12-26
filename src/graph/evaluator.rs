//! Pull-based recursive graph evaluator backed by [`TileCache`].
//!
//! Evaluation starts at a requested output node and tile region. Each node's
//! effective hash (own parameters plus upstream wiring) forms a [`CacheKey`]
//! together with frame, proxy level and ROI. Cache hits short-circuit the
//! subtree; misses recurse into upstream inputs, skip work for identity nodes,
//! evaluate the node once, and store the tile in the cache.

use std::fmt;

use super::dag::Dag;
use super::node::{tile_desc, EvalContext, NodeId};
use crate::core::cache::{CacheKey, TileCache};
use crate::core::image::{ProxyLevel, TileData};
use crate::core::rect::RectI;

/// Errors returned by [`Evaluator::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    UnknownNode(NodeId),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::UnknownNode(id) => write!(f, "cannot evaluate unknown node {id}"),
        }
    }
}

impl std::error::Error for EvalError {}

/// Counters describing evaluator work; useful for cache-hit assertions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvalStats {
    /// Total `evaluate` calls, including recursive input pulls.
    pub pulls: usize,
    /// Pulls answered from the tile cache without recursion.
    pub cache_hits: usize,
    /// Pulls that missed the cache.
    pub cache_misses: usize,
    /// Non-identity nodes whose `evaluate` method ran.
    pub node_evaluations: usize,
    /// Identity nodes served by pass-through instead of `evaluate`.
    pub identity_passthroughs: usize,
}

/// Recursive, cache-aware pull evaluator.
pub struct Evaluator<'a> {
    cache: &'a TileCache,
    stats: EvalStats,
}

impl<'a> Evaluator<'a> {
    pub fn new(cache: &'a TileCache) -> Self {
        Self {
            cache,
            stats: EvalStats::default(),
        }
    }

    pub fn cache(&self) -> &'a TileCache {
        self.cache
    }

    pub fn stats(&self) -> EvalStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = EvalStats::default();
    }

    /// Pull the tile for `node_id` at `output_roi`, `proxy` and `frame`.
    ///
    /// `output_roi` is in pixels at the requested proxy level. The call
    /// refreshes dirty node hashes, checks the cache, then recurses into
    /// upstream inputs at `node.roi(output_roi, proxy)`. Identity nodes skip
    /// `Node::evaluate` and return their first input tile. The result is
    /// stored in the cache before being returned.
    pub fn evaluate(
        &mut self,
        dag: &mut Dag,
        node_id: NodeId,
        frame: u32,
        proxy: ProxyLevel,
        output_roi: RectI,
    ) -> Result<TileData, EvalError> {
        self.stats.pulls += 1;

        // Refreshes upstream/downstream hashes marked dirty by parameter or
        // wiring changes; the effective hash participates in the cache key.
        let effective_hash = dag
            .node_hash(node_id)
            .map_err(|_| EvalError::UnknownNode(node_id))?;
        let key = CacheKey::new(node_id.raw(), effective_hash, frame, proxy, output_roi);

        if let Some(cached) = self.cache.get(&key) {
            self.stats.cache_hits += 1;
            return Ok(cached);
        }
        self.stats.cache_misses += 1;

        // Snapshot what we need before recursing so the node borrow ends.
        let (is_identity, input_roi, input_ids) = {
            let node = dag.node(node_id).ok_or(EvalError::UnknownNode(node_id))?;
            let input_roi = node.roi(output_roi, proxy);
            let input_ids = dag
                .inputs_of(node_id)
                .ok_or(EvalError::UnknownNode(node_id))?
                .to_vec();
            (node.is_identity(), input_roi, input_ids)
        };

        let mut inputs = Vec::with_capacity(input_ids.len());
        for input_id in input_ids {
            inputs.push(self.evaluate(dag, input_id, frame, proxy, input_roi)?);
        }

        let result = if is_identity {
            self.stats.identity_passthroughs += 1;
            match inputs.into_iter().next() {
                Some(tile) => tile,
                None => TileData::zeroed(output_roi, tile_desc(output_roi)),
            }
        } else {
            self.stats.node_evaluations += 1;
            let node = dag.node(node_id).ok_or(EvalError::UnknownNode(node_id))?;
            let ctx = EvalContext {
                node_id,
                frame,
                proxy,
                roi: output_roi,
                desc: tile_desc(output_roi),
            };
            node.evaluate(&ctx, &inputs)
        };

        // A tile larger than the cache budget is still returned; it simply
        // will not be served from cache on the next pull.
        self.cache.insert(key, result.clone());
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;
    use crate::core::rect::{RectD, RectI};
    use crate::graph::node::Node;

    struct ProbeNode {
        id: NodeId,
        params: Rc<Cell<u64>>,
        evaluate_calls: Rc<Cell<usize>>,
        rod: RectD,
        margin: i32,
        identity: bool,
        tag: u8,
    }

    impl ProbeNode {
        fn new(
            raw_id: u64,
            param: u64,
            margin: i32,
            identity: bool,
            tag: u8,
        ) -> (Self, Rc<Cell<u64>>, Rc<Cell<usize>>) {
            let params = Rc::new(Cell::new(param));
            let calls = Rc::new(Cell::new(0));
            let node = Self {
                id: NodeId::new(raw_id),
                params: Rc::clone(&params),
                evaluate_calls: Rc::clone(&calls),
                rod: RectD::from_xywh(0.0, 0.0, 64.0, 64.0),
                margin,
                identity,
                tag,
            };
            (node, params, calls)
        }
    }

    impl Node for ProbeNode {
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
            if self.margin == 0 {
                output_roi
            } else {
                output_roi.expand(self.margin)
            }
        }

        fn is_identity(&self) -> bool {
            self.identity
        }

        fn evaluate(&self, ctx: &EvalContext, inputs: &[TileData]) -> TileData {
            self.evaluate_calls.set(self.evaluate_calls.get() + 1);
            let mut tile = TileData::zeroed(ctx.roi, ctx.desc);
            let mut byte = self.tag.wrapping_add(self.params.get() as u8);
            if let Some(input) = inputs.first() {
                if let Some(&first) = input.bytes.first() {
                    byte = byte.wrapping_add(first);
                }
            }
            tile.bytes.fill(byte);
            tile
        }
    }

    fn add_probe(
        dag: &mut Dag,
        raw_id: u64,
        param: u64,
        margin: i32,
        identity: bool,
        tag: u8,
    ) -> (NodeId, Rc<Cell<u64>>, Rc<Cell<usize>>) {
        let (node, params, calls) = ProbeNode::new(raw_id, param, margin, identity, tag);
        let id = node.id;
        dag.add_node(Box::new(node)).expect("unique node id");
        (id, params, calls)
    }

    #[test]
    fn identity_node_passes_through_input_and_skips_evaluation() {
        let cache = TileCache::new(1024 * 1024);
        let mut dag = Dag::new();
        let (source, _source_params, source_calls) = add_probe(&mut dag, 1, 5, 0, false, 0x40);
        let (identity, _id_params, identity_calls) = add_probe(&mut dag, 2, 9, 0, true, 0x7F);
        dag.connect(source, identity, 0).unwrap();

        let roi = RectI::new(0, 0, 4, 3);
        let mut evaluator = Evaluator::new(&cache);
        let tile = evaluator
            .evaluate(&mut dag, identity, 7, ProxyLevel::FULL, roi)
            .unwrap();

        // Identity returned the source's evaluated tile unchanged.
        assert_eq!(tile.rect, roi);
        assert_eq!(tile.desc.width, 4);
        assert_eq!(tile.desc.height, 3);
        let expected = 0x40u8.wrapping_add(5);
        assert!(tile.bytes.iter().all(|&b| b == expected));
        assert_eq!(source_calls.get(), 1);
        assert_eq!(identity_calls.get(), 0);
        assert_eq!(evaluator.stats().identity_passthroughs, 1);
        assert_eq!(evaluator.stats().node_evaluations, 1);
        assert_eq!(evaluator.stats().cache_misses, 2);

        // Both the source tile and identity result are cached.
        assert_eq!(cache.len(), 2);
        assert!(cache.contains(&CacheKey::new(
            identity.raw(),
            dag.node_hash(identity).unwrap(),
            7,
            ProxyLevel::FULL,
            roi
        )));
    }

    #[test]
    fn repeated_pulls_hit_cache_without_reevaluating() {
        let cache = TileCache::new(1024 * 1024);
        let mut dag = Dag::new();
        let (source, _params, calls) = add_probe(&mut dag, 1, 3, 0, false, 0x10);
        let roi = RectI::new(1, 2, 4, 4);
        let mut evaluator = Evaluator::new(&cache);

        let first = evaluator
            .evaluate(&mut dag, source, 0, ProxyLevel::FULL, roi)
            .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(evaluator.stats().pulls, 1);
        assert_eq!(evaluator.stats().cache_misses, 1);
        assert_eq!(evaluator.stats().cache_hits, 0);

        let second = evaluator
            .evaluate(&mut dag, source, 0, ProxyLevel::FULL, roi)
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(calls.get(), 1);
        assert_eq!(evaluator.stats().pulls, 2);
        assert_eq!(evaluator.stats().cache_misses, 1);
        assert_eq!(evaluator.stats().cache_hits, 1);

        // Frame, proxy level and ROI are separate cache-key dimensions.
        evaluator
            .evaluate(&mut dag, source, 1, ProxyLevel::FULL, roi)
            .unwrap();
        evaluator
            .evaluate(&mut dag, source, 0, ProxyLevel::new(1), roi)
            .unwrap();
        evaluator
            .evaluate(
                &mut dag,
                source,
                0,
                ProxyLevel::FULL,
                RectI::new(1, 2, 3, 4),
            )
            .unwrap();
        assert_eq!(calls.get(), 4);
        assert_eq!(evaluator.stats().cache_hits, 1);
    }

    #[test]
    fn filter_roi_expansion_reaches_upstream_input_pull() {
        let cache = TileCache::new(1024 * 1024);
        let mut dag = Dag::new();
        let (source, _source_params, _source_calls) = add_probe(&mut dag, 1, 1, 0, false, 0x20);
        let (blur, _blur_params, blur_calls) = add_probe(&mut dag, 2, 2, 2, false, 0x01);
        dag.connect(source, blur, 0).unwrap();

        let roi = RectI::new(4, 4, 8, 8);
        let mut evaluator = Evaluator::new(&cache);
        let tile = evaluator
            .evaluate(&mut dag, blur, 0, ProxyLevel::FULL, roi)
            .unwrap();

        assert_eq!(tile.rect, roi);
        assert_eq!(blur_calls.get(), 1);

        // Source was pulled at the expanded blur input ROI.
        let expanded = roi.expand(2);
        let upstream_key = CacheKey::new(
            source.raw(),
            dag.node_hash(source).unwrap(),
            0,
            ProxyLevel::FULL,
            expanded,
        );
        let upstream = cache.get(&upstream_key).expect("expanded upstream tile");
        assert_eq!(upstream.rect, expanded);
        assert_eq!(upstream.desc.width, 12);
        assert_eq!(upstream.desc.height, 12);
    }

    #[test]
    fn upstream_param_change_invalidates_downstream_cached_results() {
        let cache = TileCache::new(1024 * 1024);
        let mut dag = Dag::new();
        let (source, source_params, source_calls) = add_probe(&mut dag, 1, 10, 0, false, 0x01);
        let (mid, _mid_params, mid_calls) = add_probe(&mut dag, 2, 20, 0, false, 0x02);
        let (root, _root_params, root_calls) = add_probe(&mut dag, 3, 30, 0, false, 0x03);
        dag.connect(source, mid, 0).unwrap();
        dag.connect(mid, root, 0).unwrap();

        let roi = RectI::new(0, 0, 2, 2);
        let mut evaluator = Evaluator::new(&cache);

        let first = evaluator
            .evaluate(&mut dag, root, 0, ProxyLevel::FULL, roi)
            .unwrap();
        assert_eq!(
            (source_calls.get(), mid_calls.get(), root_calls.get()),
            (1, 1, 1)
        );

        // Repeated pull is served from the root cache entry only.
        let cached = evaluator
            .evaluate(&mut dag, root, 0, ProxyLevel::FULL, roi)
            .unwrap();
        assert_eq!(cached, first);
        assert_eq!(
            (source_calls.get(), mid_calls.get(), root_calls.get()),
            (1, 1, 1)
        );
        assert_eq!(evaluator.stats().cache_hits, 1);

        // Upstream parameter mutation invalidates source, mid and root.
        source_params.set(11);
        dag.notify_param_changed(source).unwrap();
        let second = evaluator
            .evaluate(&mut dag, root, 0, ProxyLevel::FULL, roi)
            .unwrap();
        assert_eq!(
            (source_calls.get(), mid_calls.get(), root_calls.get()),
            (2, 2, 2)
        );
        assert_ne!(second.bytes, first.bytes);
    }

    #[test]
    fn unknown_node_is_reported() {
        let cache = TileCache::new(64);
        let mut dag = Dag::new();
        let mut evaluator = Evaluator::new(&cache);
        assert_eq!(
            evaluator.evaluate(
                &mut dag,
                NodeId::new(99),
                0,
                ProxyLevel::FULL,
                RectI::new(0, 0, 1, 1)
            ),
            Err(EvalError::UnknownNode(NodeId::new(99)))
        );
    }
}
