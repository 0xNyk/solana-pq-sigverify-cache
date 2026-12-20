//! Real compiled Rust benchmark for Validator ML-DSA-44 SigVerify ExpandA /
//! Expanded-Pubkey Cache replayed on the 28-slot Solana mainnet signer trace.

use fips204::ml_dsa_44;
use fips204::traits::{KeyGen, SerDes, Signer, Verifier};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use solana_pq_sigverify_cache::cache::{CacheEntry, ExpandedPubkeyCache};
use solana_pq_sigverify_cache::mldsa44::{
    compute_t1_2d_hat, compute_tr, expand_a, pk_decode, verify_expanded, verify_uncached,
    ExpandedPubkey, PK_LEN, SIG_LEN,
};
use std::collections::HashMap;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

const DEFAULT_TRACE_PATH: &str = "../solana-pq-pubkey-dedup/mainnet_slots.json";
const DEFAULT_RESULTS_PATH: &str = "results.json";
const SLOT_MS: f64 = 200.0;
const CAPACITIES: [usize; 6] = [64, 256, 512, 1024, 2048, 4096];

#[derive(Deserialize)]
struct TraceFile {
    fetched_at_utc: String,
    slot_range: [u64; 2],
    slot_count: usize,
    contiguous: bool,
    slots: Vec<TraceSlot>,
}

#[derive(Deserialize)]
struct TraceSlot {
    slot: u64,
    tx_count: usize,
    txs: Vec<TraceTx>,
}

#[derive(Deserialize)]
struct TraceTx {
    signers: Vec<String>,
}

#[derive(Serialize)]
struct ComponentTiming {
    name: String,
    us_per_op: f64,
    pct_of_uncached_verify: f64,
}

#[derive(Serialize)]
struct MicroBenchResult {
    fips204_ref_baseline_us: f64,
    fips204_ref_baseline_sigs_per_sec: f64,
    uncached_verify_us: f64,
    uncached_verify_sigs_per_sec: f64,
    cached_verify_us: f64,
    cached_verify_sigs_per_sec: f64,
    cached_speedup_pct: f64,
    cached_speedup_x: f64,
    mt_threads: usize,
    mt_uncached_sigs_per_sec: f64,
    mt_uncached_effective_us: f64,
    mt_cached_sigs_per_sec: f64,
    mt_cached_effective_us: f64,
    mt_speedup_pct: f64,
    mt_speedup_x: f64,
    expanded_pubkey_bytes: usize,
    cache_entry_bytes: usize,
    components: Vec<ComponentTiming>,
    precomputable_total_us: f64,
    precomputable_pct_of_verify: f64,
}

#[derive(Serialize)]
struct ReplayRow {
    scope: String,
    capacity: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    hit_rate_pct: f64,
    payload_ram_kib: f64,
    total_entry_ram_kib: f64,
    total_entry_ram_mib: f64,
    fits_per_core_l2_2mib: bool,
    fits_total_l2_16mib: bool,
    fits_l3_320mib: bool,
    measured_total_ms: f64,
    measured_mean_slot_ms: f64,
    baseline_mean_slot_ms: f64,
    speedup_pct: f64,
    speedup_x: f64,
    pct_of_200ms_slot_1t: f64,
    mt_sharded_total_ms: f64,
    mt_sharded_mean_slot_ms: f64,
    mt_sharded_pct_of_200ms_slot: f64,
    mt_sharded_speedup_pct: f64,
}

#[derive(Serialize)]
struct TpsProjectionRow {
    tps: usize,
    sigs_per_slot_200ms: f64,
    threads: usize,
    uncached_slot_ms: f64,
    uncached_pct_of_200ms_slot: f64,
    cached_4slot_k1024_slot_ms: f64,
    cached_4slot_k1024_pct_of_200ms_slot: f64,
    cached_4slot_k2048_slot_ms: f64,
    cached_4slot_k2048_pct_of_200ms_slot: f64,
    saved_ms_per_slot_k1024: f64,
}

#[derive(Serialize)]
struct BenchmarkOutput {
    dataset_fetched_at_utc: String,
    slot_range: [u64; 2],
    slot_count: usize,
    slot_ms: f64,
    total_txs: usize,
    total_signer_slots: usize,
    unique_signers: usize,
    mean_sigs_per_tx: f64,
    mean_sigs_per_slot: f64,
    observed_tps: f64,
    microbench: MicroBenchResult,
    baseline_replay_1t_total_ms: f64,
    baseline_replay_1t_mean_slot_ms: f64,
    baseline_replay_mt_total_ms: f64,
    baseline_replay_mt_mean_slot_ms: f64,
    replays: Vec<ReplayRow>,
    tps_projections: Vec<TpsProjectionRow>,
}

struct SignedTxEvent {
    signer_idx: usize,
    msg: [u8; 320],
    sig: [u8; SIG_LEN],
}

fn bench_median_us<F: FnMut()>(rounds: usize, iters: usize, mut f: F) -> f64 {
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push((t0.elapsed().as_secs_f64() * 1e6) / (iters as f64));
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[rounds / 2]
}

fn main() {
    let trace_path = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("TRACE_PATH").ok())
        .unwrap_or_else(|| DEFAULT_TRACE_PATH.to_string());
    let results_path = std::env::args()
        .nth(2)
        .or_else(|| std::env::var("RESULTS_PATH").ok())
        .unwrap_or_else(|| DEFAULT_RESULTS_PATH.to_string());
    let raw = fs::read_to_string(&trace_path).unwrap_or_else(|e| {
        panic!(
            "failed to read mainnet trace at '{}': {} (pass path as argv[1] or TRACE_PATH)",
            trace_path, e
        )
    });
    let trace: TraceFile = serde_json::from_str(&raw).expect("parse mainnet_slots.json");
    assert!(trace.contiguous, "mainnet trace must be contiguous");
    for w in trace.slots.windows(2) {
        assert_eq!(w[1].slot, w[0].slot + 1, "non-contiguous slot in trace");
    }
    let num_threads = rayon::current_num_threads();

    // Index all unique mainnet signers deterministically.
    let mut signer_to_idx: HashMap<String, usize> = HashMap::new();
    let mut slot_signer_indices: Vec<Vec<usize>> = Vec::with_capacity(trace.slots.len());
    let mut total_txs = 0usize;
    let mut total_signer_slots = 0usize;

    for s in &trace.slots {
        total_txs += s.tx_count;
        let mut idxs = Vec::new();
        for tx in &s.txs {
            for signer in &tx.signers {
                let next_id = signer_to_idx.len();
                let id = *signer_to_idx.entry(signer.clone()).or_insert(next_id);
                idxs.push(id);
                total_signer_slots += 1;
            }
        }
        slot_signer_indices.push(idxs);
    }

    let unique_signers = signer_to_idx.len();
    let mean_sigs_per_tx = (total_signer_slots as f64) / (total_txs as f64);
    let mean_sigs_per_slot = (total_signer_slots as f64) / (trace.slot_count as f64);
    let observed_tps = (total_txs as f64) / ((trace.slot_count as f64) * (SLOT_MS / 1000.0));

    println!(
        "Loaded {} contiguous mainnet slots ({}..={}): {} txs, {} signer slots, {} unique signers ({} threads)",
        trace.slot_count,
        trace.slot_range[0],
        trace.slot_range[1],
        total_txs,
        total_signer_slots,
        unique_signers,
        num_threads
    );

    // Generate real ML-DSA-44 keypairs for all unique mainnet signers in parallel.
    let t_gen = Instant::now();
    let keypairs: Vec<([u8; PK_LEN], ml_dsa_44::PrivateKey)> = (0..unique_signers)
        .into_par_iter()
        .map(|i| {
            let mut seed = [0u8; 32];
            seed[0..8].copy_from_slice(&(i as u64).to_le_bytes());
            seed[8..16].copy_from_slice(&0x5051_5349_4756_4552u64.to_le_bytes());
            let (pk, sk) = ml_dsa_44::KG::keygen_from_seed(&seed);
            (pk.into_bytes(), sk)
        })
        .collect();
    let pubkeys: Vec<[u8; PK_LEN]> = keypairs.iter().map(|(pk, _)| *pk).collect();

    // Sign a real 320-byte transaction message for every single one of the 9,040 signer slots.
    let slot_events: Vec<Vec<SignedTxEvent>> = slot_signer_indices
        .par_iter()
        .enumerate()
        .map(|(slot_i, idxs)| {
            idxs.iter()
                .enumerate()
                .map(|(ev_i, &signer_idx)| {
                    let mut msg = [0u8; 320];
                    msg[0..8].copy_from_slice(&(slot_i as u64).to_le_bytes());
                    msg[8..16].copy_from_slice(&(ev_i as u64).to_le_bytes());
                    msg[16..24].copy_from_slice(&(signer_idx as u64).to_le_bytes());
                    let sig = keypairs[signer_idx]
                        .1
                        .try_sign(&msg, b"")
                        .expect("ML-DSA-44 sign");
                    SignedTxEvent {
                        signer_idx,
                        msg,
                        sig,
                    }
                })
                .collect()
        })
        .collect();
    drop(keypairs);
    println!(
        "Generated {} real ML-DSA-44 keypairs + {} real signatures in {:.2} s",
        unique_signers,
        total_signer_slots,
        t_gen.elapsed().as_secs_f64()
    );

    // =========================================================================
    // 1. Microbenchmarks & Component Breakdown
    // =========================================================================
    let bench_pk = &pubkeys[0];
    let bench_ev = &slot_events[0][0];
    let bench_epk = ExpandedPubkey::from_bytes(bench_pk);

    // Warmup
    for _ in 0..200 {
        assert!(verify_uncached(bench_pk, &bench_ev.msg, b"", &bench_ev.sig));
        assert!(verify_expanded(
            &bench_epk,
            &bench_ev.msg,
            b"",
            &bench_ev.sig
        ));
    }

    let rounds: usize = 5;
    let iters: usize = 2_000;

    let fips204_ref_us = bench_median_us(rounds, iters, || {
        let rpk = ml_dsa_44::PublicKey::try_from_bytes(black_box(*bench_pk)).unwrap();
        let ok = rpk.verify(black_box(&bench_ev.msg), black_box(&bench_ev.sig), b"");
        black_box(ok);
    });

    let uncached_us = bench_median_us(rounds, iters, || {
        let ok = verify_uncached(
            black_box(bench_pk),
            black_box(&bench_ev.msg),
            b"",
            black_box(&bench_ev.sig),
        );
        black_box(ok);
    });

    let cached_us = bench_median_us(rounds, iters, || {
        let ok = verify_expanded(
            black_box(&bench_epk),
            black_box(&bench_ev.msg),
            b"",
            black_box(&bench_ev.sig),
        );
        black_box(ok);
    });

    let (bench_rho, bench_t1) = pk_decode(bench_pk);
    let pk_decode_us = bench_median_us(rounds, iters, || {
        black_box(pk_decode(black_box(bench_pk)));
    });
    let expand_a_us = bench_median_us(rounds, iters, || {
        black_box(expand_a(black_box(&bench_rho)));
    });
    let tr_us = bench_median_us(rounds, iters, || {
        black_box(compute_tr(black_box(bench_pk)));
    });
    let t1_ntt_us = bench_median_us(rounds, iters, || {
        black_box(compute_t1_2d_hat(black_box(&bench_t1)));
    });
    let cache_hash_us = bench_median_us(rounds, iters, || {
        black_box(ExpandedPubkeyCache::key_hash(black_box(bench_pk)));
    });

    let precomp_total_us = pk_decode_us + expand_a_us + tr_us + t1_ntt_us;
    let precomp_pct = (precomp_total_us / uncached_us) * 100.0;

    // 1e. Multi-threaded (all cores) microbenchmark
    let mt_iters: usize = 16_000;
    let t0 = Instant::now();
    let ok_unc: usize = (0..mt_iters)
        .into_par_iter()
        .map(|_| {
            verify_uncached(
                black_box(bench_pk),
                black_box(&bench_ev.msg),
                b"",
                black_box(&bench_ev.sig),
            ) as usize
        })
        .sum();
    assert_eq!(ok_unc, mt_iters);
    let mt_unc_secs = t0.elapsed().as_secs_f64();
    let mt_unc_sps = (mt_iters as f64) / mt_unc_secs;

    let t0 = Instant::now();
    let ok_cac: usize = (0..mt_iters)
        .into_par_iter()
        .map(|_| {
            verify_expanded(
                black_box(&bench_epk),
                black_box(&bench_ev.msg),
                b"",
                black_box(&bench_ev.sig),
            ) as usize
        })
        .sum();
    assert_eq!(ok_cac, mt_iters);
    let mt_cac_secs = t0.elapsed().as_secs_f64();
    let mt_cac_sps = (mt_iters as f64) / mt_cac_secs;

    let microbench = MicroBenchResult {
        fips204_ref_baseline_us: fips204_ref_us,
        fips204_ref_baseline_sigs_per_sec: 1e6 / fips204_ref_us,
        uncached_verify_us: uncached_us,
        uncached_verify_sigs_per_sec: 1e6 / uncached_us,
        cached_verify_us: cached_us,
        cached_verify_sigs_per_sec: 1e6 / cached_us,
        cached_speedup_pct: ((uncached_us - cached_us) / uncached_us) * 100.0,
        cached_speedup_x: uncached_us / cached_us,
        mt_threads: num_threads,
        mt_uncached_sigs_per_sec: mt_unc_sps,
        mt_uncached_effective_us: 1e6 / mt_unc_sps,
        mt_cached_sigs_per_sec: mt_cac_sps,
        mt_cached_effective_us: 1e6 / mt_cac_sps,
        mt_speedup_pct: ((mt_cac_sps - mt_unc_sps) / mt_unc_sps) * 100.0,
        mt_speedup_x: mt_cac_sps / mt_unc_sps,
        expanded_pubkey_bytes: std::mem::size_of::<ExpandedPubkey>(),
        cache_entry_bytes: std::mem::size_of::<CacheEntry>(),
        components: vec![
            ComponentTiming {
                name: "ExpandA(rho) [16x SHAKE-128 NTT]".into(),
                us_per_op: expand_a_us,
                pct_of_uncached_verify: (expand_a_us / uncached_us) * 100.0,
            },
            ComponentTiming {
                name: "H(pk) -> tr [SHAKE-256 1,312 B]".into(),
                us_per_op: tr_us,
                pct_of_uncached_verify: (tr_us / uncached_us) * 100.0,
            },
            ComponentTiming {
                name: "NTT(t1 * 2^d) [4 NTT polys]".into(),
                us_per_op: t1_ntt_us,
                pct_of_uncached_verify: (t1_ntt_us / uncached_us) * 100.0,
            },
            ComponentTiming {
                name: "pkDecode [1,312 B unpack]".into(),
                us_per_op: pk_decode_us,
                pct_of_uncached_verify: (pk_decode_us / uncached_us) * 100.0,
            },
            ComponentTiming {
                name: "Remaining per-sig verify (cached path)".into(),
                us_per_op: cached_us,
                pct_of_uncached_verify: (cached_us / uncached_us) * 100.0,
            },
            ComponentTiming {
                name: "Cache key hash [Blake3 1,312 B]".into(),
                us_per_op: cache_hash_us,
                pct_of_uncached_verify: (cache_hash_us / uncached_us) * 100.0,
            },
        ],
        precomputable_total_us: precomp_total_us,
        precomputable_pct_of_verify: precomp_pct,
    };

    println!("
=== MICROBENCHMARK (1 thread & {} threads) ===", num_threads);
    println!(
        "fips204 0.4.6 baseline : {:.2} us/sig ({:.0} sigs/s)",
        microbench.fips204_ref_baseline_us, microbench.fips204_ref_baseline_sigs_per_sec
    );
    println!(
        "Uncached ML-DSA-44     : {:.2} us/sig ({:.0} sigs/s)",
        microbench.uncached_verify_us, microbench.uncached_verify_sigs_per_sec
    );
    println!(
        "Cached ExpandedPubkey  : {:.2} us/sig ({:.0} sigs/s)  [{:.2}x faster, -{:.1}% time]",
        microbench.cached_verify_us,
        microbench.cached_verify_sigs_per_sec,
        microbench.cached_speedup_x,
        microbench.cached_speedup_pct
    );
    println!(
        "MT ({} cores) uncached : {:.0} sigs/s ({:.2} us eff) | cached: {:.0} sigs/s ({:.2} us eff) [{:.2}x]",
        num_threads,
        microbench.mt_uncached_sigs_per_sec,
        microbench.mt_uncached_effective_us,
        microbench.mt_cached_sigs_per_sec,
        microbench.mt_cached_effective_us,
        microbench.mt_speedup_x
    );
    println!("
=== COMPONENT BREAKDOWN ===");
    for c in &microbench.components {
        println!(
            "  {:42} : {:6.2} us ({:5.1}%)",
            c.name, c.us_per_op, c.pct_of_uncached_verify
        );
    }
    println!(
        "  Total precomputable (pkDecode+ExpandA+tr+NTT(t1)) : {:6.2} us ({:5.1}% of uncached verify)",
        precomp_total_us, precomp_pct
    );

    // =========================================================================
    // 2. Mainnet 28-Slot Baseline Replay (1T and 8T)
    // =========================================================================
    let t0 = Instant::now();
    let mut base_ok = 0usize;
    for slot in &slot_events {
        for ev in slot {
            if verify_uncached(&pubkeys[ev.signer_idx], &ev.msg, b"", &ev.sig) {
                base_ok += 1;
            }
        }
    }
    assert_eq!(base_ok, total_signer_slots);
    let baseline_1t_total_ms = t0.elapsed().as_secs_f64() * 1e3;
    let baseline_1t_mean_slot_ms = baseline_1t_total_ms / (trace.slot_count as f64);

    let t0 = Instant::now();
    let base_mt_ok: usize = slot_events
        .iter()
        .map(|slot| {
            slot.par_iter()
                .map(|ev| verify_uncached(&pubkeys[ev.signer_idx], &ev.msg, b"", &ev.sig) as usize)
                .sum::<usize>()
        })
        .sum();
    assert_eq!(base_mt_ok, total_signer_slots);
    let baseline_mt_total_ms = t0.elapsed().as_secs_f64() * 1e3;
    let baseline_mt_mean_slot_ms = baseline_mt_total_ms / (trace.slot_count as f64);

    println!(
        "
=== BASELINE MAINNET REPLAY (28 slots, {} real sigs) ===",
        total_signer_slots
    );
    println!(
        "1 thread  : {:.2} ms total ({:.2} ms/slot, {:.2}% of 200ms slot)",
        baseline_1t_total_ms,
        baseline_1t_mean_slot_ms,
        (baseline_1t_mean_slot_ms / SLOT_MS) * 100.0
    );
    println!(
        "{} threads : {:.2} ms total ({:.2} ms/slot, {:.2}% of 200ms slot)",
        num_threads,
        baseline_mt_total_ms,
        baseline_mt_mean_slot_ms,
        (baseline_mt_mean_slot_ms / SLOT_MS) * 100.0
    );

    // =========================================================================
    // 3. Mainnet Replay Across Capacities K=64..4096 and Scopes
    // =========================================================================
    let scopes: [(&str, Option<usize>); 3] = [
        ("per_slot_200ms", Some(1)),
        ("leader_turn_4slot_800ms", Some(4)),
        ("continuous_28slot_5600ms", None),
    ];

    let mut replays = Vec::new();
    println!(
        "
=== MAINNET CACHE REPLAY (K = 64..4096) ===
{:26} {:>6} {:>7} {:>9} {:>9} {:>9} {:>8} {:>9}",
        "Scope", "K", "Hit%", "RAM(MiB)", "1T ms/sl", "Speedup", "1T %200m", "8T ms/sl"
    );

    for &(scope_name, clear_every) in &scopes {
        for &cap in &CAPACITIES {
            // Single-threaded exact wall-clock replay (median of 3 runs)
            let mut run_times_1t = Vec::with_capacity(3);
            let mut final_stats = solana_pq_sigverify_cache::cache::CacheStats::default();
            for _run in 0..3 {
                let mut cache = ExpandedPubkeyCache::new(cap);
                let t0 = Instant::now();
                let mut valid_count = 0usize;
                for (slot_i, slot) in slot_events.iter().enumerate() {
                    if let Some(period) = clear_every {
                        if slot_i % period == 0 {
                            cache.clear();
                        }
                    }
                    for ev in slot {
                        let (ok, _) = cache.verify(&pubkeys[ev.signer_idx], &ev.msg, b"", &ev.sig);
                        if ok {
                            valid_count += 1;
                        }
                    }
                }
                assert_eq!(valid_count, total_signer_slots);
                run_times_1t.push(t0.elapsed().as_secs_f64() * 1e3);
                final_stats = cache.stats;
            }
            run_times_1t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let total_ms = run_times_1t[1];
            let mean_slot_ms = total_ms / (trace.slot_count as f64);

            // Multi-threaded (8-core) sharded replay: partition each slot's events by
            // blake3(pk)[0] % num_threads so each worker owns a lock-free shard of cap/threads.
            let shard_cap = (cap / num_threads).max(1);
            let mut shard_caches: Vec<ExpandedPubkeyCache> = (0..num_threads)
                .map(|_| ExpandedPubkeyCache::new(shard_cap))
                .collect();

            // Pre-bucket each slot by shard index (simulating validator sigverify packet router)
            let slot_buckets: Vec<Vec<Vec<&SignedTxEvent>>> = slot_events
                .iter()
                .map(|slot| {
                    let mut b: Vec<Vec<&SignedTxEvent>> = (0..num_threads).map(|_| Vec::new()).collect();
                    for ev in slot {
                        let shard = (ExpandedPubkeyCache::key_hash(&pubkeys[ev.signer_idx])[0] as usize)
                            % num_threads;
                        b[shard].push(ev);
                    }
                    b
                })
                .collect();

            let mut run_times_mt = Vec::with_capacity(3);
            for _run in 0..3 {
                for sc in &mut shard_caches {
                    sc.clear();
                }
                let t_mt = Instant::now();
                let mut mt_valid = 0usize;
                for (slot_i, buckets) in slot_buckets.iter().enumerate() {
                    let do_clear = clear_every.map_or(false, |p| slot_i % p == 0);
                    let slot_ok: usize = shard_caches
                        .par_iter_mut()
                        .zip(buckets.par_iter())
                        .map(|(sc, evs)| {
                            if do_clear {
                                sc.clear();
                            }
                            let mut ok_c = 0usize;
                            for ev in evs {
                                let (ok, _) = sc.verify(&pubkeys[ev.signer_idx], &ev.msg, b"", &ev.sig);
                                if ok {
                                    ok_c += 1;
                                }
                            }
                            ok_c
                        })
                        .sum();
                    mt_valid += slot_ok;
                }
                assert_eq!(mt_valid, total_signer_slots);
                run_times_mt.push(t_mt.elapsed().as_secs_f64() * 1e3);
            }
            run_times_mt.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mt_total_ms = run_times_mt[1];
            let mt_mean_slot_ms = mt_total_ms / (trace.slot_count as f64);

            let payload_ram_kib = (cap * std::mem::size_of::<ExpandedPubkey>()) as f64 / 1024.0;
            let total_entry_ram_kib = (cap * std::mem::size_of::<CacheEntry>()) as f64 / 1024.0;
            let total_entry_ram_mib = total_entry_ram_kib / 1024.0;

            let speedup_pct = ((baseline_1t_mean_slot_ms - mean_slot_ms) / baseline_1t_mean_slot_ms) * 100.0;
            let speedup_x = baseline_1t_mean_slot_ms / mean_slot_ms;
            let mt_speedup_pct = ((baseline_mt_mean_slot_ms - mt_mean_slot_ms) / baseline_mt_mean_slot_ms) * 100.0;

            println!(
                "{:26} {:>6} {:>6.2}% {:>8.2} {:>9.2} {:>7.2}x {:>7.2}% {:>9.2}",
                scope_name,
                cap,
                final_stats.hit_rate_pct(),
                total_entry_ram_mib,
                mean_slot_ms,
                speedup_x,
                (mean_slot_ms / SLOT_MS) * 100.0,
                mt_mean_slot_ms
            );

            replays.push(ReplayRow {
                scope: scope_name.into(),
                capacity: cap,
                hits: final_stats.hits,
                misses: final_stats.misses,
                evictions: final_stats.evictions,
                hit_rate_pct: final_stats.hit_rate_pct(),
                payload_ram_kib,
                total_entry_ram_kib,
                total_entry_ram_mib,
                fits_per_core_l2_2mib: total_entry_ram_mib <= 2.0,
                fits_total_l2_16mib: total_entry_ram_mib <= 16.0,
                fits_l3_320mib: total_entry_ram_mib <= 320.0,
                measured_total_ms: total_ms,
                measured_mean_slot_ms: mean_slot_ms,
                baseline_mean_slot_ms: baseline_1t_mean_slot_ms,
                speedup_pct,
                speedup_x,
                pct_of_200ms_slot_1t: (mean_slot_ms / SLOT_MS) * 100.0,
                mt_sharded_total_ms: mt_total_ms,
                mt_sharded_mean_slot_ms: mt_mean_slot_ms,
                mt_sharded_pct_of_200ms_slot: (mt_mean_slot_ms / SLOT_MS) * 100.0,
                mt_sharded_speedup_pct: mt_speedup_pct,
            });
        }
    }

    // =========================================================================
    // 4. Validator 200ms Slot CPU Budget Projections (1,535 / 5k / 10k / 50k TPS)
    // =========================================================================
    let k1024_hit = replays
        .iter()
        .find(|r| r.scope == "leader_turn_4slot_800ms" && r.capacity == 1024)
        .unwrap()
        .hit_rate_pct
        / 100.0;
    let k2048_hit = replays
        .iter()
        .find(|r| r.scope == "leader_turn_4slot_800ms" && r.capacity == 2048)
        .unwrap()
        .hit_rate_pct
        / 100.0;

    // Effective per-sig cost (including Blake3 lookup overhead on cached hits)
    let eff_us_k1024 =
        k1024_hit * (cached_us + cache_hash_us) + (1.0 - k1024_hit) * (uncached_us + cache_hash_us);
    let eff_us_k2048 =
        k2048_hit * (cached_us + cache_hash_us) + (1.0 - k2048_hit) * (uncached_us + cache_hash_us);

    let tps_levels: [usize; 4] = [1_535, 5_000, 10_000, 50_000];
    let thread_counts: [usize; 4] = [1, 8, 16, 32];
    let mut tps_projections = Vec::new();

    println!("
=== 200ms SLOT BUDGET PROJECTIONS (4-slot leader-turn cache) ===");
    for &tps in &tps_levels {
        let sigs_per_slot = (tps as f64) * (SLOT_MS / 1000.0) * mean_sigs_per_tx;
        for &threads in &thread_counts {
            let unc_ms = (sigs_per_slot * uncached_us) / (threads as f64) / 1000.0;
            let c1024_ms = (sigs_per_slot * eff_us_k1024) / (threads as f64) / 1000.0;
            let c2048_ms = (sigs_per_slot * eff_us_k2048) / (threads as f64) / 1000.0;
            tps_projections.push(TpsProjectionRow {
                tps,
                sigs_per_slot_200ms: sigs_per_slot,
                threads,
                uncached_slot_ms: unc_ms,
                uncached_pct_of_200ms_slot: (unc_ms / SLOT_MS) * 100.0,
                cached_4slot_k1024_slot_ms: c1024_ms,
                cached_4slot_k1024_pct_of_200ms_slot: (c1024_ms / SLOT_MS) * 100.0,
                cached_4slot_k2048_slot_ms: c2048_ms,
                cached_4slot_k2048_pct_of_200ms_slot: (c2048_ms / SLOT_MS) * 100.0,
                saved_ms_per_slot_k1024: unc_ms - c1024_ms,
            });
        }
    }

    for p in &tps_projections {
        if p.threads == 1 || p.threads == 8 || p.threads == 32 {
            println!(
                "  {:>6} TPS | {:>2}T | uncached {:6.2} ms ({:5.1}%) -> K=1024 {:6.2} ms ({:5.1}%) [saves {:5.2} ms]",
                p.tps,
                p.threads,
                p.uncached_slot_ms,
                p.uncached_pct_of_200ms_slot,
                p.cached_4slot_k1024_slot_ms,
                p.cached_4slot_k1024_pct_of_200ms_slot,
                p.saved_ms_per_slot_k1024
            );
        }
    }

    let output = BenchmarkOutput {
        dataset_fetched_at_utc: trace.fetched_at_utc,
        slot_range: trace.slot_range,
        slot_count: trace.slot_count,
        slot_ms: SLOT_MS,
        total_txs,
        total_signer_slots,
        unique_signers,
        mean_sigs_per_tx,
        mean_sigs_per_slot,
        observed_tps,
        microbench,
        baseline_replay_1t_total_ms: baseline_1t_total_ms,
        baseline_replay_1t_mean_slot_ms: baseline_1t_mean_slot_ms,
        baseline_replay_mt_total_ms: baseline_mt_total_ms,
        baseline_replay_mt_mean_slot_ms: baseline_mt_mean_slot_ms,
        replays,
        tps_projections,
    };

    let json = serde_json::to_string_pretty(&output).expect("serialize results");
    fs::write(&results_path, json).expect("write results.json");
    println!("
Saved full results to {}", results_path);
}
