#!/usr/bin/env python3
"""Draw the fp128 operator automaton as a clean directed graph.

Produces:
  fp128_operator_automaton.{png,svg}

4 nodes (add, sub, mul, div) arranged in a diamond.
16 weighted directed edges (including 4 self-loops).
Each directed edge is a distinct single-headed curved arc.
Bidirectional pairs (A->B and B->A) depart/arrive at DIFFERENT points
on the node boundary, ensuring they never look like double arrows.
Edge labels show "from->to: X.Xb" for clarity.
Edge color + width encode severity.
"""

from __future__ import annotations

import argparse
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.path import Path as MplPath
import numpy as np


# -- data ------------------------------------------------------------------
def load_edges(input_dir: str) -> list[dict]:
    path = os.path.join(input_dir, "fp128_operator_edges.csv")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_nodes(input_dir: str) -> dict:
    path = os.path.join(input_dir, "fp128_operator_nodes.csv")
    with open(path, newline="") as f:
        return {r["op"]: r for r in csv.DictReader(f)}


# -- layout ----------------------------------------------------------------
NODE_R = 0.48

def _positions():
    """Diamond: add=top, sub=right, mul=bottom, div=left."""
    s = 2.8
    return {
        "add": np.array([ 0.0,  s]),
        "sub": np.array([ s,  0.0]),
        "mul": np.array([ 0.0, -s]),
        "div": np.array([-s,  0.0]),
    }

_SELF_ANGLE = {"add": 90, "sub": 0, "mul": -90, "div": 180}

# -- colour helpers --------------------------------------------------------
def _sev_color(val, vmax):
    cmap = plt.colormaps["RdYlGn_r"]
    return cmap(Normalize(0, vmax, clip=True)(val))

def _edge_lw(val, vmax):
    return 1.0 + 2.8 * (val / vmax)

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

def _perp(v):
    """CCW perpendicular."""
    return np.array([-v[1], v[0]])


# -- angular offset table -------------------------------------------------
# For each ordered pair (A, B), we specify:
#   angular_offset  - degrees added to the base angle (centre-to-centre line)
#                     for the departure point on A and the arrival point on B.
#   bulge_sign      - +1 or -1 controls which side the arc curves toward.
#
# KEY: for pair (A->B) we shift departure CLOCKWISE and
# for (B->A) we shift COUNTER-CLOCKWISE, so the two arcs attach at
# totally different points on each node, eliminating "double arrow" look.

_EDGE_PARAMS = {}  # filled by _init_edge_params

def _init_edge_params():
    # ASYMMETRIC offsets break the symmetry so forward/reverse arcs
    # never share boundary points.  With equal magnitudes the departure
    # of A->B and the arrival of B->A land on the SAME point (the base
    # angles differ by pi, cancelling the offset).  Using 10 vs 22
    # degrees gives a 32-degree gap on every node.
    off_fwd = 10   # degrees – forward arc offset (smaller)
    off_rev = 22   # degrees – reverse arc offset (larger)

    sides = [("add","sub"), ("sub","mul"), ("mul","div"), ("div","add")]
    for a, b in sides:
        # a->b: shift CCW, curve left of travel direction
        _EDGE_PARAMS[(a, b)] = {"depart_off":  off_fwd, "arrive_off":  off_fwd, "bulge":  1}
        # b->a: shift CW by a DIFFERENT amount, curve left of B->A = right of A->B
        _EDGE_PARAMS[(b, a)] = {"depart_off": -off_rev, "arrive_off": -off_rev, "bulge":  1}

    diags = [("add","mul"), ("sub","div")]
    for a, b in diags:
        _EDGE_PARAMS[(a, b)] = {"depart_off":  off_fwd, "arrive_off":  off_fwd, "bulge":  1}
        _EDGE_PARAMS[(b, a)] = {"depart_off": -off_rev, "arrive_off": -off_rev, "bulge":  1}


def _pt_on_circle(center, radius, angle_rad):
    return center + radius * np.array([math.cos(angle_rad), math.sin(angle_rad)])


# -- self-loop -------------------------------------------------------------
def _draw_self_loop(ax, center, angle_deg, label, color, lw):
    loop_r = 0.30
    rad = math.radians(angle_deg)
    outward = np.array([math.cos(rad), math.sin(rad)])
    lc = center + outward * (NODE_R + loop_r - 0.04)

    circ = plt.Circle(lc, loop_r, fill=False, ec=color, lw=lw, zorder=3)
    ax.add_patch(circ)

    toward = _unit(center - lc)
    entry = lc + toward * loop_r
    tang = _perp(toward)
    ax.annotate("", xy=entry + tang * 0.02, xytext=entry - tang * 0.02,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=16), zorder=4)

    lbl_pos = lc + outward * (loop_r + 0.22)
    ax.text(*lbl_pos, label, ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="#222",
            bbox=dict(boxstyle="round,pad=0.15", fc="white",
                      ec=color, lw=0.9, alpha=0.95), zorder=7)


# -- directed arc via quadratic Bezier -------------------------------------
def _draw_arc(ax, p_from, p_to, params, label, color, lw):
    """
    Draw a single-headed curved arrow from p_from to p_to.
    Departure/arrival points are OFFSET on the node boundary by angular shift,
    so bidirectional arcs never share endpoints.
    """
    delta = p_to - p_from
    base_angle = math.atan2(delta[1], delta[0])

    depart_off = math.radians(params["depart_off"])
    arrive_off = math.radians(params["arrive_off"])
    bulge_sign = params["bulge"]

    # Departure point on p_from's boundary
    depart_angle = base_angle + depart_off
    start = _pt_on_circle(p_from, NODE_R, depart_angle)

    # Arrival point on p_to's boundary (base + 180 for inward, then offset)
    arrive_angle = base_angle + math.pi + arrive_off
    end = _pt_on_circle(p_to, NODE_R, arrive_angle)

    # Control point: midpoint + perpendicular bulge
    seg = end - start
    seg_hat = _unit(seg)
    seg_perp = _perp(seg_hat)
    seg_len = np.linalg.norm(seg)
    mid = (start + end) / 2.0

    bulge_mag = seg_len * 0.30 * bulge_sign
    ctrl = mid + seg_perp * bulge_mag

    # Draw quadratic Bezier
    verts = [start, ctrl, end]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
    path = MplPath(verts, codes)
    patch = mpatches.PathPatch(path, fill=False, ec=color, lw=lw, zorder=3,
                                capstyle="round")
    ax.add_patch(patch)

    # Arrowhead: triangle at end, tangent = end - ctrl
    tangent = _unit(end - ctrl)
    perp_t = _perp(tangent)
    head_len = 0.20
    head_width = 0.10
    tip = end
    base_center = tip - tangent * head_len
    tri = plt.Polygon([tip,
                        base_center + perp_t * head_width,
                        base_center - perp_t * head_width],
                       closed=True, fc=color, ec=color, lw=0.5, zorder=4)
    ax.add_patch(tri)

    # Label at Bezier midpoint (t=0.5), pushed outward
    t = 0.5
    lbl_pt = (1-t)**2 * start + 2*(1-t)*t * ctrl + t**2 * end
    outward_offset = seg_perp * (0.30 * bulge_sign)
    lbl_pos = lbl_pt + outward_offset

    ax.text(*lbl_pos, label, ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="#222",
            bbox=dict(boxstyle="round,pad=0.12", fc="white",
                      ec=color, lw=0.6, alpha=0.93), zorder=7)


# -- main ------------------------------------------------------------------
NODE_COLOR = {"add": "#3498db", "sub": "#e67e22",
              "mul": "#2ecc71", "div": "#9b59b6"}

def draw_automaton(input_dir: str, output_dir: str):
    _init_edge_params()
    edges_data = load_edges(input_dir)
    nodes_data = load_nodes(input_dir)
    pos = _positions()
    ops = ["add", "sub", "mul", "div"]

    vmax = max(float(e["mean_loss"]) for e in edges_data)

    fig, ax = plt.subplots(figsize=(11, 11))
    ax.set_aspect("equal")
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-5.2, 5.4)
    ax.axis("off")

    ax.set_title(
        "fp128 operator automaton \u2014 mean bits lost per transition\n"
        "oracle: MPFR 384 bits  \u00b7  10 000 samples  \u00b7  generator: mt19937 bit-cast",
        fontsize=11, pad=18, fontweight="bold")

    # -- edges ---------------------------------------------------------
    for e in edges_data:
        fr, to = e["from_op"], e["to_op"]
        mean = float(e["mean_loss"])
        col = _sev_color(mean, vmax)
        lw  = _edge_lw(mean, vmax)

        if fr == to:
            _draw_self_loop(ax, pos[fr], _SELF_ANGLE[fr],
                            f"{mean:.1f}b", col, lw)
        else:
            lbl = f"{fr}\u2192{to}: {mean:.1f}b"
            params = _EDGE_PARAMS[(fr, to)]
            _draw_arc(ax, pos[fr], pos[to], params, lbl, col, lw)

    # -- nodes ---------------------------------------------------------
    for op in ops:
        p = pos[op]
        mu = float(nodes_data[op]["mean_loss"])
        c = plt.Circle(p, NODE_R, fc=NODE_COLOR[op], ec="#2c3e50",
                         lw=3, zorder=10)
        ax.add_patch(c)
        ax.text(p[0], p[1] + 0.09, op.upper(), ha="center", va="center",
                fontsize=17, fontweight="bold", color="white", zorder=11)
        ax.text(p[0], p[1] - 0.20, f"\u03bc = {mu:.2f} b",
                ha="center", va="center",
                fontsize=9, color="white", fontweight="bold", zorder=11)

    # -- legend --------------------------------------------------------
    steps = [0, vmax * 0.25, vmax * 0.5, vmax]
    handles = [mpatches.Patch(color=_sev_color(s, vmax),
                              label=f"\u2248 {s:.0f} b lost") for s in steps]
    ax.legend(handles=handles, loc="lower center", ncol=4,
              fontsize=9, framealpha=0.92, bbox_to_anchor=(0.5, -0.01))

    fig.tight_layout()
    for fmt, dpi in (("png", 200), ("svg", None)):
        out = os.path.join(output_dir, f"fp128_operator_automaton.{fmt}")
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        print(f"  -> {out}")
    plt.close(fig)


# -- CLI -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir",  default="build/automata")
    ap.add_argument("--output-dir", default="docs/figures")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    draw_automaton(args.input_dir, args.output_dir)
    print("[done]")


if __name__ == "__main__":
    main()
