//! Thread-safe LRU tile cache with a strict configurable byte budget.

use std::sync::{Mutex, MutexGuard};

use lru::LruCache;

use crate::core::image::{ProxyLevel, TileData};
use crate::core::rect::RectI;

/// Identifies a cached tile produced by a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub node_id: u64,
    pub param_hash: u64,
    pub frame: u32,
    pub proxy_level: ProxyLevel,
    pub roi: RectI,
}

impl CacheKey {
    pub const fn new(
        node_id: u64,
        param_hash: u64,
        frame: u32,
        proxy_level: ProxyLevel,
        roi: RectI,
    ) -> Self {
        Self {
            node_id,
            param_hash,
            frame,
            proxy_level,
            roi,
        }
    }
}

struct CacheInner {
    lru: LruCache<CacheKey, TileData>,
    current_bytes: usize,
}

/// LRU cache whose total stored tile payload never exceeds `max_bytes`.
///
/// The `lru` crate bounds entry count; byte-budget eviction is enforced here
/// (oldest entries are popped until the byte total fits). All operations take
/// `&self` behind a `Mutex`, so a single cache can be shared across worker
/// threads.
pub struct TileCache {
    inner: Mutex<CacheInner>,
    max_bytes: usize,
}

impl TileCache {
    pub fn new(max_bytes: usize) -> Self {
        // Entry-count capacity is effectively unbounded; the byte budget is
        // the real limit and drives eviction. `unbounded` avoids reserving a
        // hash-table capacity for `usize::MAX` (which panics in hashbrown).
        Self {
            inner: Mutex::new(CacheInner {
                lru: LruCache::unbounded(),
                current_bytes: 0,
            }),
            max_bytes,
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    fn lock(&self) -> MutexGuard<'_, CacheInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn len(&self) -> usize {
        self.lock().lru.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lock().lru.is_empty()
    }

    pub fn current_bytes(&self) -> usize {
        self.lock().current_bytes
    }

    /// Look up a tile, marking it as most recently used.
    pub fn get(&self, key: &CacheKey) -> Option<TileData> {
        self.lock().lru.get(key).cloned()
    }

    /// Check presence without changing LRU recency.
    pub fn contains(&self, key: &CacheKey) -> bool {
        self.lock().lru.peek(key).is_some()
    }

    /// Insert or replace a tile, then evict least-recently-used entries until
    /// the cache is within its byte budget. Returns `false` without storing if
    /// the tile alone exceeds `max_bytes`.
    pub fn insert(&self, key: CacheKey, tile: TileData) -> bool {
        let tile_bytes = tile.byte_size();
        if tile_bytes > self.max_bytes {
            return false;
        }

        let mut inner = self.lock();
        if let Some(old) = inner.lru.put(key, tile) {
            inner.current_bytes = inner.current_bytes.saturating_sub(old.byte_size());
        }
        inner.current_bytes += tile_bytes;

        while inner.current_bytes > self.max_bytes {
            let Some((_, evicted)) = inner.lru.pop_lru() else {
                break;
            };
            inner.current_bytes = inner.current_bytes.saturating_sub(evicted.byte_size());
        }
        true
    }

    /// Remove one entry and return it if present.
    pub fn invalidate(&self, key: &CacheKey) -> Option<TileData> {
        let mut inner = self.lock();
        let removed = inner.lru.pop(key);
        if let Some(old) = &removed {
            inner.current_bytes = inner.current_bytes.saturating_sub(old.byte_size());
        }
        removed
    }

    /// Remove every cached entry belonging to `node_id`. Returns the count.
    pub fn invalidate_node(&self, node_id: u64) -> usize {
        let mut inner = self.lock();
        let keys: Vec<CacheKey> = inner
            .lru
            .iter()
            .filter(|(key, _)| key.node_id == node_id)
            .map(|(key, _)| *key)
            .collect();
        let mut removed = 0;
        for key in keys {
            if let Some(old) = inner.lru.pop(&key) {
                inner.current_bytes = inner.current_bytes.saturating_sub(old.byte_size());
                removed += 1;
            }
        }
        removed
    }

    pub fn clear(&self) {
        let mut inner = self.lock();
        inner.lru.clear();
        inner.current_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::image::{ImageDesc, ImageFormat};
    use std::sync::Arc;

    fn tile(bytes: usize) -> TileData {
        let desc = ImageDesc::new(1, 1, ImageFormat::Rgba32Float);
        TileData::new(RectI::new(0, 0, 1, 1), desc, vec![7u8; bytes])
    }

    fn key(node_id: u64, frame: u32) -> CacheKey {
        CacheKey::new(
            node_id,
            0xDEAD_BEEF,
            frame,
            ProxyLevel::FULL,
            RectI::new(0, 0, 1, 1),
        )
    }

    #[test]
    fn insert_get_and_replace_keeps_byte_count_exact() {
        let cache = TileCache::new(64);
        assert!(cache.is_empty());

        assert!(cache.insert(key(1, 0), tile(16)));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.current_bytes(), 16);
        assert_eq!(cache.get(&key(1, 0)).map(|t| t.byte_size()), Some(16));

        // Replacing an existing key swaps its byte cost rather than adding.
        assert!(cache.insert(key(1, 0), tile(24)));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.current_bytes(), 24);
        assert!(cache.contains(&key(1, 0)));
    }

    #[test]
    fn evicts_least_recently_used_when_over_budget() {
        let cache = TileCache::new(32);
        let (a, b, c) = (key(1, 0), key(1, 1), key(1, 2));

        assert!(cache.insert(a, tile(16)));
        assert!(cache.insert(b, tile(16)));
        assert_eq!(cache.current_bytes(), 32);

        // Touch `a` so `b` becomes the least recently used entry.
        assert!(cache.get(&a).is_some());

        assert!(cache.insert(c, tile(16)));
        assert_eq!(cache.current_bytes(), 32);
        assert_eq!(cache.len(), 2);
        assert!(cache.contains(&a));
        assert!(!cache.contains(&b));
        assert!(cache.contains(&c));
    }

    #[test]
    fn evicts_multiple_entries_for_large_insert() {
        let cache = TileCache::new(48);
        assert!(cache.insert(key(1, 0), tile(16)));
        assert!(cache.insert(key(1, 1), tile(16)));
        assert!(cache.insert(key(1, 2), tile(16)));
        assert_eq!(cache.current_bytes(), 48);

        assert!(cache.insert(key(1, 3), tile(40)));
        assert_eq!(cache.current_bytes(), 40);
        assert_eq!(cache.len(), 1);
        assert!(cache.contains(&key(1, 3)));
    }

    #[test]
    fn rejects_tile_larger_than_budget() {
        let cache = TileCache::new(32);
        assert!(!cache.insert(key(1, 0), tile(33)));
        assert!(cache.is_empty());
        assert_eq!(cache.current_bytes(), 0);
    }

    #[test]
    fn invalidate_removes_entry_and_frees_bytes() {
        let cache = TileCache::new(64);
        let (a, b) = (key(1, 0), key(1, 1));
        assert!(cache.insert(a, tile(16)));
        assert!(cache.insert(b, tile(20)));
        assert_eq!(cache.current_bytes(), 36);

        let removed = cache.invalidate(&a);
        assert_eq!(removed.map(|t| t.byte_size()), Some(16));
        assert!(!cache.contains(&a));
        assert!(cache.contains(&b));
        assert_eq!(cache.current_bytes(), 20);

        assert!(cache.invalidate(&a).is_none());
        assert_eq!(cache.current_bytes(), 20);
    }

    #[test]
    fn invalidate_node_removes_only_that_nodes_tiles() {
        let cache = TileCache::new(128);
        assert!(cache.insert(key(1, 0), tile(16)));
        assert!(cache.insert(key(1, 1), tile(16)));
        assert!(cache.insert(key(2, 0), tile(32)));
        assert_eq!(cache.current_bytes(), 64);

        assert_eq!(cache.invalidate_node(1), 2);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.current_bytes(), 32);
        assert!(cache.contains(&key(2, 0)));
        assert!(!cache.contains(&key(1, 0)));
        assert!(!cache.contains(&key(1, 1)));
    }

    #[test]
    fn concurrent_inserts_stay_within_budget() {
        let cache = Arc::new(TileCache::new(64));
        let mut handles = Vec::new();
        for thread in 0..8u64 {
            let cache = Arc::clone(&cache);
            handles.push(std::thread::spawn(move || {
                for frame in 0..32u32 {
                    assert!(cache.insert(key(thread, frame), tile(16)));
                    assert!(cache.current_bytes() <= cache.max_bytes());
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread panicked");
        }
        assert!(cache.current_bytes() <= cache.max_bytes());
        assert!(cache.len() >= 1);
    }
}
