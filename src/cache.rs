//! Slot-scoped and leader-turn-scoped LRU ExpandedPubkey cache for validator SigVerify.

use crate::mldsa44::{verify_expanded, ExpandedPubkey, PK_LEN, SIG_LEN};
use lru::LruCache;
use std::num::NonZeroUsize;

/// Stored cache entry: raw 1,312-byte public key (for exact collision-free equality
/// check on lookup) + 20,544-byte precomputed ExpandedPubkey.
/// Total struct size: 21,856 bytes (21.34 KiB).
pub struct CacheEntry {
    pub raw_pk: [u8; PK_LEN],
    pub expanded: ExpandedPubkey,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl CacheStats {
    pub fn total(&self) -> u64 {
        self.hits + self.misses
    }

    pub fn hit_rate_pct(&self) -> f64 {
        let t = self.total();
        if t == 0 {
            0.0
        } else {
            (self.hits as f64) * 100.0 / (t as f64)
        }
    }
}

pub struct ExpandedPubkeyCache {
    capacity: usize,
    lru: LruCache<[u8; 32], Box<CacheEntry>>,
    pub stats: CacheStats,
}

impl ExpandedPubkeyCache {
    pub fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).expect("non-zero capacity");
        Self {
            capacity,
            lru: LruCache::new(cap),
            stats: CacheStats::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn clear(&mut self) {
        self.lru.clear();
    }

    pub fn reset_stats(&mut self) {
        self.stats = CacheStats::default();
    }

    /// Compute 32-byte Blake3 cache key from raw 1,312-byte pubkey.
    #[inline]
    pub fn key_hash(pk: &[u8; PK_LEN]) -> [u8; 32] {
        *blake3::hash(pk).as_bytes()
    }

    /// Lookup or expand pubkey, then run full FIPS 204 ML-DSA-44 verification.
    /// Returns (is_valid, was_cache_hit).
    #[inline]
    pub fn verify(
        &mut self,
        pk: &[u8; PK_LEN],
        msg: &[u8],
        ctx: &[u8],
        sig: &[u8; SIG_LEN],
    ) -> (bool, bool) {
        let h = Self::key_hash(pk);
        if let Some(entry) = self.lru.get(&h) {
            if entry.raw_pk == *pk {
                self.stats.hits += 1;
                let ok = verify_expanded(&entry.expanded, msg, ctx, sig);
                return (ok, true);
            }
        }

        self.stats.misses += 1;
        let expanded = ExpandedPubkey::from_bytes(pk);
        let ok = verify_expanded(&expanded, msg, ctx, sig);
        let entry = Box::new(CacheEntry {
            raw_pk: *pk,
            expanded,
        });
        if self.lru.len() >= self.capacity && !self.lru.contains(&h) {
            self.stats.evictions += 1;
        }
        self.lru.put(h, entry);
        (ok, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fips204::ml_dsa_44;
    use fips204::traits::{KeyGen, SerDes, Signer};

    #[test]
    fn cache_entry_size_and_hit_miss_behavior() {
        assert_eq!(std::mem::size_of::<CacheEntry>(), 21_856);

        let (pk1, sk1) = ml_dsa_44::KG::keygen_from_seed(&[1u8; 32]);
        let (pk2, sk2) = ml_dsa_44::KG::keygen_from_seed(&[2u8; 32]);
        let pk1_b = pk1.into_bytes();
        let pk2_b = pk2.into_bytes();
        let sig1 = sk1.try_sign(b"tx1", b"").unwrap();
        let sig1b = sk1.try_sign(b"tx1b", b"").unwrap();
        let sig2 = sk2.try_sign(b"tx2", b"").unwrap();

        let mut cache = ExpandedPubkeyCache::new(1);
        assert_eq!(cache.verify(&pk1_b, b"tx1", b"", &sig1), (true, false));
        assert_eq!(cache.verify(&pk1_b, b"tx1b", b"", &sig1b), (true, true));
        // Wrong message still rejected on cache hit
        assert_eq!(cache.verify(&pk1_b, b"wrong", b"", &sig1b), (false, true));
        // Evicts pk1 when capacity == 1
        assert_eq!(cache.verify(&pk2_b, b"tx2", b"", &sig2), (true, false));
        assert_eq!(cache.stats.hits, 2);
        assert_eq!(cache.stats.misses, 2);
        assert_eq!(cache.stats.evictions, 1);
    }
}
