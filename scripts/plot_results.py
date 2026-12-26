#!/usr/bin/env python3
"""Generate the three benchmark figures from the CSV files in results/."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

LABELS = {
    "identity_minmax": "Identity (min-max)",
    "identity_mse_clip": "Identity + MSE-opt. clipping",
    "rht_minmax": "Randomized Hadamard",
    "adaptive_minmax": "Adaptive Hadamard + 2nd moment",
}
COLORS = {
    "identity_minmax": "#8c8c8c",
    "identity_mse_clip": "#c4a35a",
    "rht_minmax": "#4c78a8",
    "adaptive_minmax": "#d1495b",
}
MARKERS = {"identity_minmax": "o", "identity_mse_clip": "s", "rht_minmax": "^", "adaptive_minmax": "D"}


def read(name):
    with (RES / name).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def series(rows, method, key):
    pts = sorted([(r["bits"], r[key]) for r in rows if r["method"] == method])
    return [p[0] for p in pts], [p[1] for p in pts]


def fig1(main):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, key, title in zip(axes, ("k_sqnr_db", "v_sqnr_db", "attn_rel_l2"),
                              ("Key reconstruction SQNR (dB) ↑", "Value reconstruction SQNR (dB) ↑",
                               "Attention-output relative L2 error ↓")):
        for m in LABELS:
            x, y = series(main, m, key)
            ax.plot(x, y, marker=MARKERS[m], color=COLORS[m], label=LABELS[m], linewidth=2)
        ax.set_xticks([2, 3, 4])
        ax.set_xlabel("Bits per element (K and V)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Held-out reconstruction and attention fidelity on Qwen3-0.6B (per-token uniform affine quantization)")
    fig.tight_layout()
    fig.savefig(RES / "fig1_reconstruction_attention_fidelity.png", dpi=200)
    plt.close(fig)


def fig2(main):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for m in LABELS:
        x, y = series(main, m, "kl_nats")
        axes[0].plot(x, y, marker=MARKERS[m], color=COLORS[m], label=LABELS[m], linewidth=2)
        x, y = series(main, m, "ppl")
        axes[1].plot(x, y, marker=MARKERS[m], color=COLORS[m], label=LABELS[m], linewidth=2)
    axes[0].set_yscale("log")
    axes[0].set_title("Next-token KL(p_fp32 || p_quant) (nats) ↓")
    axes[1].set_yscale("log")
    ref = main[0]["ref_ppl"]
    axes[1].axhline(ref, color="black", linestyle="--", linewidth=1, label=f"float32 cache PPL = {ref:.2f}")
    axes[1].set_title("Held-out perplexity ↓")
    for ax in axes:
        ax.set_xticks([2, 3, 4])
        ax.set_xlabel("Bits per element (K and V)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("End-to-end next-token fidelity with quantized prefill KV cache")
    fig.tight_layout()
    fig.savefig(RES / "fig2_end_to_end_kl_ppl.png", dpi=200)
    plt.close(fig)


def fig3(dom, size):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    combos = [
        ("technical_heldout", "technical", "Eval technical / calib technical", "#d1495b", "-"),
        ("technical_heldout", "narrative", "Eval technical / calib narrative", "#d1495b", "--"),
        ("narrative_ood", "narrative", "Eval narrative / calib narrative", "#4c78a8", "-"),
        ("narrative_ood", "technical", "Eval narrative / calib technical", "#4c78a8", "--"),
    ]
    for ev, cal, lab, col, ls in combos:
        pts = sorted([(r["bits"], r["kl_nats"]) for r in dom if r["eval_set"] == ev and r["calibration"] == cal
                      and r["method"] == "adaptive_minmax"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=col, linestyle=ls, label=lab, linewidth=2)
    for ev, col in (("technical_heldout", "#d1495b"), ("narrative_ood", "#4c78a8")):
        pts = sorted([(r["bits"], r["kl_nats"]) for r in dom if r["eval_set"] == ev and r["method"] == "rht_minmax"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="^", color=col, linestyle=":", alpha=0.6,
                label=f"RHT ({'technical' if ev.startswith('tech') else 'narrative'} eval)")
    ax.set_yscale("log")
    ax.set_xticks([2, 3, 4])
    ax.set_xlabel("Bits per element (K and V)")
    ax.set_title("Cross-domain calibration: next-token KL (nats) ↓")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)

    ax = axes[1]
    for b, col in ((2, "#d1495b"), (3, "#4c78a8")):
        pts = sorted([(r["calibration_tokens"], r["kl_nats"]) for r in size if r["bits"] == b])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="D", color=col, linewidth=2, label=f"Adaptive, {int(b)}-bit")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Calibration tokens (technical split)")
    ax.set_title("Calibration-sample size vs held-out KL ↓")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig3_cross_domain_and_calibration_size.png", dpi=200)
    plt.close(fig)


def main():
    main_rows = read("main_heldout.csv")
    fig1(main_rows)
    fig2(main_rows)
    fig3(read("cross_domain_calibration.csv"), read("calibration_size.csv"))
    print("Saved figures to", RES)


if __name__ == "__main__":
    main()
