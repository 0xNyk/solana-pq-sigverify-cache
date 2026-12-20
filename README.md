# solana-pq-sigverify-cache

FIPS 204 ML-DSA-44 validator SigVerify `ExpandA` / expanded-pubkey cache benchmark replayed on real Solana mainnet slots (200ms slot model).

![ML-DSA-44 SigVerify ExpandA Cache Benchmark](docs/sigverify-expanda-cache-benchmark.png)

## Why This Matters

Stateless per-packet ML-DSA-44 (FIPS 204, `k=4, l=4`, 1,312 B public key, 2,420 B signature) verification spends **62.2%** of its CPU time re-expanding public key material (`ExpandA(rho)`, `H(pk) -> tr`, `NTT(t1 * 2^d)`, and `pkDecode`) on every incoming transaction.

On real Solana mainnet traffic (28 contiguous slots `483852704..=483852731`, 8,596 non-vote transactions, 9,040 signer slots, 2,266 unique signers), repeat signers account for:

- **50.76%** of signatures within a single 200ms slot
- **63.36%** across a 4-slot (800ms) leader turn
- **74.93%** across a 28-slot (5.6s) continuous window

Caching pre-expanded ML-DSA-44 public keys (**20,544 B** math payload; **21,856 B / 21.34 KiB** collision-free cache entry including the raw 1,312 B public key) requires **zero protocol or consensus changes** and cuts single-signature verify time from **73.69 us** to **26.52 us** (**2.78x faster**, **-64.0%**).

## Measured Results

Benchmarked on an 8-core Intel Xeon processor (`rustc 1.85.1`, `--release`, L2 2 MiB/core / 16 MiB total, L3 320 MiB shared) and bit-for-bit verified against `fips204 0.4.6`:

### 1. Microbenchmark Breakdown (of 73.69 us Uncached Verify)

| Component | Bytes Cached | Time (us) | % of Uncached Verify |
|---|---:|---:|---:|
| `ExpandA(rho)` (16x SHAKE-128 NTT polynomials) | 16,384 B | 36.90 | 50.1% |
| `NTT(t1 * 2^d)` (4 NTT polynomials) | 4,096 B | 4.60 | 6.2% |
| `H(pk) -> tr` (SHAKE-256 over 1,312 B) | 64 B | 3.92 | 5.3% |
| `pkDecode` (unpack 1,312 B) | - | 0.43 | 0.6% |
| **Total precomputable per pubkey** | **20,544 B** | **45.85** | **62.2%** |
| Remaining per-sig verify (cached path) | - | 26.52 | 36.0% |
| Cache key hash (`Blake3` over 1,312 B) | +1,312 B raw pk | 1.23 | 1.7% |

- **Single-thread verify:** `73.69 us/sig` uncached (13,571 sigs/s) vs `26.52 us/sig` cached (37,702 sigs/s, **2.78x**).
- **8-core parallel verify:** `103,055 sigs/s` uncached vs `282,060 sigs/s` cached (**2.74x**).
- **Reference crate baseline (`fips204 0.4.6`):** `97.04 us/sig` (10,305 sigs/s).

### 2. Real Mainnet 28-Slot Replay (9,040 Real ML-DSA-44 Signatures, 200ms Slots)

Uncached 1-thread baseline: **665.88 ms** total (**23.78 ms/slot**, 11.89% of a 200ms slot).

| Scope | Capacity K | Hit Rate | RAM (MiB) | Cache Hierarchy Fit | 1T Mean ms/slot | 1T Speedup |
|---|---:|---:|---:|---|---:|---:|
| Per-slot (200ms) | 256 | 50.76% | 5.34 | Total L2 (16 MiB) | 16.87 | 1.41x (-29.1%) |
| 4-slot leader turn (800ms) | 512 | 63.34% | 10.67 | Total L2 (16 MiB) | 15.22 | 1.56x (-36.0%) |
| 4-slot leader turn (800ms) | 1024 | 63.36% | 21.34 | Shared L3 (320 MiB) | 14.99 | 1.59x (-37.0%) |
| Continuous (28 slots, 5.6s) | 4096 | 74.93% | 85.38 | Shared L3 (320 MiB) | 13.21 | 1.80x (-44.4%) |

Full sweep across `K in {64, 256, 512, 1024, 2048, 4096}` is stored in [`results.json`](results.json).

### 3. Projected 50,000 TPS SigVerify CPU Budget (200ms Slot, 4-Slot K=1024 Cache)

Using the observed `1.0516 sigs/tx` ratio and measured 4-slot `K=1024` hit rate (**63.36%**, 21.34 MiB RAM):

- On **8 SigVerify cores at 50,000 TPS** (10,516.5 sigs / 200ms slot):
  - Uncached: **96.87 ms/slot** (**48.4%** of a 200ms slot)
  - Cached (`K=1024`): **59.20 ms/slot** (**29.6%** of a 200ms slot)
  - Reclaimed budget: **37.67 ms/slot**

## Correctness Verification

`cargo test --release` runs 4 differential and structural test suites verifying bit-for-bit identical accept/reject decisions against `fips204::ml_dsa_44::PublicKey::verify` across 40 randomized keypairs, empty and non-empty contexts, tampered messages, bit-flipped signatures across `c_tilde`, `z`, and `h`, tampered public keys, and oversized contexts (>255 B), plus exact `size_of` assertions for `ExpandedPubkey` (20,544 B) and `CacheEntry` (21,856 B).

## Reproducing Locally

```bash
# 1. Run differential correctness and struct-size tests
cargo test --release

# 2. Run the full microbenchmark + 28-slot mainnet replay
# Requires mainnet_slots.json from https://github.com/0xNyk/solana-pq-pubkey-dedup
cargo run --release -- /path/to/mainnet_slots.json results.json

# 3. Regenerate the 1200x675 benchmark chart into docs/
uv run --with matplotlib --with numpy python3 make_chart.py
```

## Related Work

- [`0xNyk/solana-pq-pubkey-dedup`](https://github.com/0xNyk/solana-pq-pubkey-dedup): Slot-scoped PQ pubkey deduplication & mainnet slot trace
- [`0xNyk/solana-pq-formal-proofs`](https://github.com/0xNyk/solana-pq-formal-proofs): Machine-checked Lean 4 proofs for Solana PQ economics and dedup invariants
- [SIMD-0781](https://github.com/solana-foundation/solana-improvement-documents/pull/781) and [Discussion #785](https://github.com/solana-foundation/solana-improvement-documents/discussions/785): Witness-separated shredder & convex witness pricing
- [pq.vardek.xyz](https://pq.vardek.xyz/): Solana Post-Quantum Readiness Tracker

## License

Dual-licensed under [MIT OR Apache-2.0](LICENSE).
