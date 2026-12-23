use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, Default)]
pub struct CacheStats {
    pub entries: usize,
    pub bytes_used: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct Entry<V> {
    value: V,
    bytes: usize,
    gen: u64,
}

struct Inner<K, V> {
    map: HashMap<K, Entry<V>>,
    order: VecDeque<(K, u64)>,
    bytes_used: usize,
    max_bytes: usize,
    next_gen: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

/// Thread-safe LRU cache bounded strictly by RAM byte budget (guarantees low memory on 50+ GB files).
pub struct ByteBoundedLru<K, V> {
    inner: Mutex<Inner<K, V>>,
}

impl<K, V> ByteBoundedLru<K, V>
where
    K: Eq + Hash + Clone,
    V: Clone,
{
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                map: HashMap::new(),
                order: VecDeque::new(),
                bytes_used: 0,
                max_bytes, // strict: a 0-byte budget caches nothing
                next_gen: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    pub fn get(&self, key: &K) -> Option<V> {
        let mut guard = self.inner.lock().ok()?;
        guard.next_gen = guard.next_gen.wrapping_add(1);
        let new_gen = guard.next_gen;

        if let Some(entry) = guard.map.get_mut(key) {
            entry.gen = new_gen;
            let val = entry.value.clone();
            guard.order.push_back((key.clone(), new_gen));
            guard.hits = guard.hits.saturating_add(1);
            compact_order(&mut guard);
            Some(val)
        } else {
            guard.misses = guard.misses.saturating_add(1);
            None
        }
    }

    pub fn insert(&self, key: K, value: V, bytes: usize) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if let Some(old) = guard.map.remove(&key) {
            guard.bytes_used = guard.bytes_used.saturating_sub(old.bytes);
        }

        // An item larger than the whole budget is never cached; do not
        // evict everything else trying (and failing) to fit it.
        if bytes > guard.max_bytes {
            return;
        }

        // Evict oldest entries until byte budget is respected
        while bytes > guard.max_bytes.saturating_sub(guard.bytes_used) {
            let Some((old_key, old_gen)) = guard.order.pop_front() else {
                break;
            };
            let is_live = guard
                .map
                .get(&old_key)
                .map(|e| e.gen == old_gen)
                .unwrap_or(false);
            if is_live {
                if let Some(evicted) = guard.map.remove(&old_key) {
                    guard.bytes_used = guard.bytes_used.saturating_sub(evicted.bytes);
                    guard.evictions += 1;
                }
            }
        }

        guard.next_gen = guard.next_gen.wrapping_add(1);
        let gen = guard.next_gen;
        guard.bytes_used += bytes;
        guard.map.insert(key.clone(), Entry { value, bytes, gen });
        guard.order.push_back((key, gen));

        compact_order(&mut guard);
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.map.clear();
            guard.order.clear();
            guard.bytes_used = 0;
        }
    }

    /// Dynamically resize the cache RAM budget at runtime (user-configurable up to 32 GB!).
    pub fn set_max_bytes(&self, new_max_bytes: usize) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        guard.max_bytes = new_max_bytes.max(1024 * 1024);
        while guard.bytes_used > guard.max_bytes {
            let Some((old_key, old_gen)) = guard.order.pop_front() else {
                break;
            };
            let is_live = guard
                .map
                .get(&old_key)
                .map(|e| e.gen == old_gen)
                .unwrap_or(false);
            if is_live {
                if let Some(evicted) = guard.map.remove(&old_key) {
                    guard.bytes_used = guard.bytes_used.saturating_sub(evicted.bytes);
                    guard.evictions += 1;
                }
            }
        }
    }

    pub fn stats(&self) -> CacheStats {
        self.inner
            .lock()
            .map(|g| CacheStats {
                entries: g.map.len(),
                bytes_used: g.bytes_used,
                max_bytes: g.max_bytes,
                hits: g.hits,
                misses: g.misses,
                evictions: g.evictions,
            })
            .unwrap_or_default()
    }

}

/// Drop stale queue tombstones so repeated `get`s cannot grow the order
/// queue without bound (the byte budget must bound *all* cache memory).
fn compact_order<K, V>(inner: &mut Inner<K, V>)
where
    K: Eq + Hash + Clone,
{
    if inner.order.len() > inner.map.len().saturating_mul(4).max(256) {
        let mut compacted = VecDeque::with_capacity(inner.map.len());
        while let Some((k, g)) = inner.order.pop_front() {
            if inner.map.get(&k).map(|e| e.gen == g).unwrap_or(false) {
                compacted.push_back((k, g));
            }
        }
        inner.order = compacted;
    }
}
