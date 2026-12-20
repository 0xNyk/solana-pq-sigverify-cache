#!/usr/bin/env python3
"""
Dark-mode editorial 1200x675 PNG chart for Validator ML-DSA-44 SigVerify
ExpandA / Expanded-Pubkey Cache benchmark on 28 Solana mainnet slots.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results.json"
OUT_PNG = ROOT / "docs" / "sigverify-expanda-cache-benchmark.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

with RESULTS_PATH.open() as f:
    data = json.load(f)

BG = "#0b0f17"
PANEL = "#121826"
BORDER = "#253248"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"
GRID = "#1e293b"

C_ORANGE = "#f97316"
C_AMBER = "#f59e0b"
C_PURPLE = "#a78bfa"
C_GREEN = "#10b981"
C_BLUE = "#38bdf8"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
})

# Exact 1200x675 output
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.0, 6.75), dpi=100, gridspec_kw={"width_ratios": [1.0, 1.25]}
)
fig.subplots_adjust(left=0.075, right=0.96, top=0.79, bottom=0.165, wspace=0.27)

# Header
fig.text(
    0.04, 0.935,
    "Solana Validator ML-DSA-44 SigVerify: ExpandA / Expanded-Pubkey Cache",
    fontsize=15.5, fontweight="bold", color=TEXT
)
fig.text(
    0.04, 0.885,
    "Compiled Rust FIPS 204 benchmark replayed on 28 contiguous mainnet slots (9,040 real sigs, 2,266 signers, 200ms slots) | Intel Xeon 8-core",
    fontsize=9.3, color=MUTED
)

# =====================================================================
# Panel 1: ML-DSA-44 Verify Breakdown (Uncached vs Cached)
# =====================================================================
mb = data["microbench"]
comps = {c["name"]: c for c in mb["components"]}
exp_a = comps["ExpandA(rho) [16x SHAKE-128 NTT]"]["us_per_op"]
t1_ntt = comps["NTT(t1 * 2^d) [4 NTT polys]"]["us_per_op"]
tr_us = comps["H(pk) -> tr [SHAKE-256 1,312 B]"]["us_per_op"]
pk_dec = comps["pkDecode [1,312 B unpack]"]["us_per_op"]
rem_us = mb["cached_verify_us"]
hash_us = comps["Cache key hash [Blake3 1,312 B]"]["us_per_op"]
unc_us = mb["uncached_verify_us"]

y_pos = np.array([1.34, 0.68])
bar_h = 0.34

other_unc = max(0.0, unc_us - (exp_a + t1_ntt + tr_us + pk_dec + rem_us))
ax1.barh(y_pos[0], exp_a, height=bar_h, color=C_ORANGE,
         label=f"ExpandA(rho)  {exp_a:.1f} us (50.1%)")
left = exp_a
ax1.barh(y_pos[0], t1_ntt + tr_us + pk_dec, left=left, height=bar_h, color=C_AMBER,
         label=f"tr + NTT(t1*2^d) + pkDec  {t1_ntt+tr_us+pk_dec:.1f} us (12.1%)")
left += t1_ntt + tr_us + pk_dec
ax1.barh(y_pos[0], rem_us + other_unc, left=left, height=bar_h, color=C_BLUE,
         label=f"Remaining per-sig verify  {rem_us:.1f} us (36.0%)")

ax1.barh(y_pos[1], hash_us, height=bar_h, color=C_PURPLE,
         label=f"Blake3(pk) lookup  {hash_us:.2f} us (1.7%)")
ax1.barh(y_pos[1], rem_us, left=hash_us, height=bar_h, color=C_BLUE)

# End-of-bar value labels
ax1.text(unc_us + 1.8, y_pos[0], f"{unc_us:.1f} us/sig\n(13.6k/s)",
         va="center", ha="left", fontsize=9.2, fontweight="bold", color=TEXT)
ax1.text(hash_us + rem_us + 1.8, y_pos[1], f"{hash_us + rem_us:.1f} us/sig\n({unc_us / (hash_us + rem_us):.2f}x incl. lookup)",
         va="center", ha="left", fontsize=9.2, fontweight="bold", color=C_GREEN)

# Precomputable bracket callout above uncached bar
precomp = exp_a + t1_ntt + tr_us + pk_dec
ax1.annotate(
    "", xy=(0, y_pos[0] + 0.25), xytext=(precomp, y_pos[0] + 0.25),
    arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.3)
)
ax1.text(precomp / 2.0, y_pos[0] + 0.30, f"62.2% precomputable ({precomp:.1f} us)",
         ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_ORANGE)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(["Uncached\nVerify", "Cached\nHit"], fontsize=9.5, fontweight="bold", color=TEXT)
ax1.set_xlim(0, 105)
ax1.set_ylim(-0.42, 1.92)
ax1.set_xlabel("Wall-clock time per ML-DSA-44 signature (us, 1 thread)", fontsize=9.2, labelpad=6)
ax1.set_title("1. ML-DSA-44 Verify Cost Breakdown", fontsize=11.5, fontweight="bold", pad=10, loc="left")
ax1.grid(axis="x", linestyle="--", alpha=0.55)
ax1.set_axisbelow(True)
ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.11), frameon=True,
           facecolor=BG, edgecolor=BORDER, fontsize=7.6, labelcolor=TEXT)

# 8-core summary pill at bottom of Panel 1
ax1.text(
    0.03, 0.03,
    f"8-core: {mb['mt_uncached_sigs_per_sec']/1e3:.1f}k -> {mb['mt_cached_sigs_per_sec']/1e3:.1f}k sigs/s ({mb['mt_speedup_x']:.2f}x) | 21.34 KiB/entry",
    transform=ax1.transAxes, fontsize=7.7, color=MUTED,
    bbox=dict(boxstyle="round,pad=0.30", facecolor=BG, edgecolor=BORDER, lw=0.8)
)

# =====================================================================
# Panel 2: Mainnet Replay Hit Rate & Speedup vs Cache Capacity K
# =====================================================================
caps = [64, 256, 512, 1024, 2048, 4096]
x_idx = np.arange(len(caps))

def get_series(scope):
    rows = [r for r in data["replays"] if r["scope"] == scope]
    rows.sort(key=lambda r: r["capacity"])
    return rows

r_slot = get_series("per_slot_200ms")
r_turn = get_series("leader_turn_4slot_800ms")
r_cont = get_series("continuous_28slot_5600ms")

ax2.plot(x_idx, [r["hit_rate_pct"] for r in r_cont], marker="o", lw=2.2, color=C_GREEN,
         label="Continuous 28-slot (5.6s) hit %")
ax2.plot(x_idx, [r["hit_rate_pct"] for r in r_turn], marker="s", lw=2.4, color=C_ORANGE,
         label="4-slot leader turn (800ms) hit %")
ax2.plot(x_idx, [r["hit_rate_pct"] for r in r_slot], marker="^", lw=2.0, color=C_BLUE,
         label="Per-slot (200ms) hit %")

p_turn_1024 = r_turn[3]
ax2.annotate(
    f"{p_turn_1024['hit_rate_pct']:.1f}% hit | {p_turn_1024['speedup_x']:.2f}x\n({p_turn_1024['measured_mean_slot_ms']:.1f} ms/slot)",
    xy=(3, p_turn_1024["hit_rate_pct"]),
    xytext=(3.2, 54.0),
    fontsize=8.1, fontweight="bold", color=C_ORANGE, ha="center",
    arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
    bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=C_ORANGE, lw=0.8)
)

p_cont_4096 = r_cont[5]
ax2.annotate(
    f"{p_cont_4096['hit_rate_pct']:.1f}% hit | {p_cont_4096['speedup_x']:.2f}x",
    xy=(5, p_cont_4096["hit_rate_pct"]),
    xytext=(4.15, 79.8),
    fontsize=8.1, fontweight="bold", color=C_GREEN, ha="center",
    arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
    bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=C_GREEN, lw=0.8)
)

p_slot_256 = r_slot[1]
ax2.annotate(
    f"{p_slot_256['hit_rate_pct']:.1f}% ({p_slot_256['speedup_x']:.2f}x)",
    xy=(1, p_slot_256["hit_rate_pct"]),
    xytext=(1.35, 42.5),
    fontsize=8.0, fontweight="bold", color=C_BLUE, ha="center",
    arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
)

# L2 cache boundary vertical guide
ax2.axvline(2.5, color=C_PURPLE, linestyle=":", lw=1.2, alpha=0.85)
ax2.text(2.42, 85.0, "Fits 16 MiB L2 <-", ha="right", va="top", fontsize=7.8, color=C_PURPLE)
ax2.text(2.58, 85.0, "-> Fits 320 MiB L3", ha="left", va="top", fontsize=7.8, color=MUTED)

ram_labels = [f"K={c}\n({r['total_entry_ram_mib']:.1f} MiB)" for c, r in zip(caps, r_turn)]
ax2.set_xticks(x_idx)
ax2.set_xticklabels(ram_labels, fontsize=8.1)
ax2.set_ylim(36, 87.5)
ax2.set_ylabel("Mainnet Signer Cache Hit Rate (%)", fontsize=9.2)
ax2.set_xlabel("Cache Capacity K (and total RAM at 21.34 KiB/entry)", fontsize=9.2, labelpad=6)
ax2.set_title("2. Mainnet 28-Slot Replay: Hit Rate & Speedup vs RAM", fontsize=11.5, fontweight="bold", pad=10, loc="left")
ax2.grid(True, linestyle="--", alpha=0.55)
ax2.set_axisbelow(True)
ax2.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=7.9, labelcolor=TEXT)

# Footer
fig.text(
    0.04, 0.025,
    "Source: Real Solana mainnet slots 483852704..483852731 (non-vote, 200ms slots) | FIPS 204 ML-DSA-44 bit-for-bit verified against fips204 0.4.6 | Baseline 1T: 23.8 ms/slot",
    fontsize=8.0, color=MUTED
)

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PNG, dpi=100, facecolor=BG)
print("Wrote", OUT_PNG)
