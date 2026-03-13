#!/usr/bin/env python3
"""fp128 operator-order automaton — data-driven figures.

Produces:
  fp128_operator_heatmap.{png,svg}  — 3-panel heatmap (mean / p50 / p95 bits lost)
  fp128_operator_nodes.{png,svg}    — standalone node bar chart (mean + p95)

Note: The automaton diagram (directed graph with 4 nodes and 16 weighted edges)
is designed externally with an AI-assisted visual tool.
The raw data for it is in fp128_operator_edges.csv.
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

OPS = ["add", "sub", "mul", "div"]


# ── I/O ──────────────────────────────────────────────────────────────────
def _read(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load(d: str):
    nodes = {r["op"]: r for r in _read(os.path.join(d, "fp128_operator_nodes.csv"))}
    edges = _read(os.path.join(d, "fp128_operator_edges.csv"))
    return nodes, edges


def _save(fig, output_dir: str, stem: str):
    for fmt, dpi in (("png", 180), ("svg", None)):
        p = os.path.join(output_dir, f"{stem}.{fmt}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        print(f"  -> {p}")
    plt.close(fig)


# ── heatmaps ─────────────────────────────────────────────────────────────
def draw_heatmaps(nodes: dict, edges: list[dict], output_dir: str):
    n = len(OPS)
    mean_m = np.zeros((n, n))
    p50_m  = np.zeros((n, n))
    p95_m  = np.zeros((n, n))

    for row in edges:
        i = OPS.index(row["from_op"])
        j = OPS.index(row["to_op"])
        mean_m[i, j] = float(row["mean_loss"])
        p50_m [i, j] = float(row["p50_loss"])
        p95_m [i, j] = float(row["p95_loss"])

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    panels = [
        (axes[0], mean_m, "Mean bits lost",   "YlOrRd"),
        (axes[1], p50_m,  "Median (p50)",     "YlOrRd"),
        (axes[2], p95_m,  "95th pct (p95)",   "YlOrRd"),
    ]
    for ax, mat, title, cmap in panels:
        im = ax.imshow(mat, cmap=cmap, aspect="equal", vmin=0)
        ax.set_xticks(range(n)); ax.set_xticklabels(OPS, fontsize=10)
        ax.set_yticks(range(n)); ax.set_yticklabels(OPS, fontsize=10)
        ax.set_xlabel("current op  →", fontsize=9)
        ax.set_ylabel("prev op  ↓", fontsize=9)
        ax.set_title(title, fontsize=11)
        for i in range(n):
            for j in range(n):
                v = mat[i, j]
                fc = "white" if v > mat.max() * 0.55 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color=fc, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "fp128 level-0 operator automaton — bits lost per chained step  (prev → curr)\n"
        "generator: mt19937 bit-cast uint32→float + renormalize()  ·  oracle: MPFR 384 bits",
        fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, output_dir, "fp128_operator_heatmap")


# ── standalone node bars ─────────────────────────────────────────────────
def draw_node_bars(nodes: dict, output_dir: str):
    means  = [float(nodes[o]["mean_loss"]) for o in OPS]
    p95s   = [float(nodes[o]["p95_loss"])  for o in OPS]
    n_ok   = [int(nodes[o]["n_ok"])        for o in OPS]
    n_bad  = [int(nodes[o]["n_bad"])       for o in OPS]
    colors = ["#3498db", "#e67e22", "#2ecc71", "#9b59b6"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, vals, title, ylabel in [
        (axes[0], means, "Mean bits lost (standalone)", "bits"),
        (axes[1], p95s,  "p95 bits lost (standalone)",  "bits"),
    ]:
        bars = ax.bar(OPS, vals, color=colors, edgecolor="#2c3e50", lw=0.8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(vals) * 1.30 if max(vals) > 0 else 1)

    # Annotate n_ok / n_bad below x-axis labels
    for ax in axes:
        for i, op in enumerate(OPS):
            ax.annotate(
                f"ok={n_ok[i]}\nbad={n_bad[i]}",
                xy=(i, 0), xytext=(0, -32),
                textcoords="offset points",
                ha="center", va="top", fontsize=7, color="#555")

    fig.suptitle(
        "fp128 standalone operation precision\n"
        "generator: mt19937 bit-cast uint32→float + renormalize()",
        fontsize=11, y=1.01)
    fig.tight_layout()
    _save(fig, output_dir, "fp128_operator_nodes")


# ── main ─────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir",  default="build/automata",
                    help="directory containing the CSV outputs of the C++ harness")
    ap.add_argument("--output-dir", default="tmp/automata",
                    help="directory where PNG/SVG figures will be written")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    nodes, edges = load(args.input_dir)
    print("fp128 operator automaton — figure renderer")
    print(f"  input : {args.input_dir}")
    print(f"  output: {args.output_dir}")
    print("  (automaton diagram rendered externally, not by this script)")
    draw_heatmaps(nodes, edges, args.output_dir)
    draw_node_bars(nodes, args.output_dir)
    print("[done]")


if __name__ == "__main__":
    main()
