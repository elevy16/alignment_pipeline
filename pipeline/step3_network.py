"""Step 3 - build the coordination network and find its hubs.

Takes the pairwise numbers from Step 2 and asks the question the whole pipeline
is aimed at: **which positions are the coordination hubs?**

Two ways to get a network:

1. ``--dot graphout.dot`` - the real Bayesian network learned by BNOmics/BaNDyT.
   BNOmics writes each edge as ``"parent" -> "child" [... label="0.0897"]``,
   where the label is the edge score. This is the preferred input, but learning
   the network takes hours on a separate machine, so it is not part of a normal
   pipeline run.
2. no ``--dot`` (the default) - a network built directly from the Step 2 mutual
   information: every pair above the threshold becomes an edge weighted by MI.
   This is *not* a Bayesian network. MI is pairwise, so it cannot tell a direct
   coupling from two positions that are both coupled to a third; a BN can. Treat
   the MI network as a fast preview of where the coordination sits, and rerun
   with ``--dot`` when the BNOmics job finishes.

Either way the analysis afterwards is identical, and ``manifest.json`` records
which source was used.

Edge direction: a Bayesian network's arrow direction is not uniquely determined
by the data, so this step treats the graph as **undirected** for every headline
number and reports parents/children only as extra columns.

Outputs (in ``results/step3_network/``):

    node_degrees.csv      one row per position: connections, weighted degree
    hub_shortlist.csv     the top hubs, for a literature / mutation lookup
    top_edges.csv         every edge, strongest first, annotated with MI
    segment_summary.csv   coordination summed over blocks of the alignment
    network.dot           the analysed graph, in Graphviz format
    bnomics_job/          ready-to-run BNOmics job (input.csv + submitbn.py)
    figures/*.png
    manifest.json
"""

from __future__ import annotations

import re
import shutil

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import style
from .manifest import write_manifest
from .step1_filter import gap_tag

EDGE_RE = re.compile(r'"([^"]+)"\s*->\s*"([^"]+)"\s*\[[^\]]*label="([0-9.eE+-]+)')
NODE_RE = re.compile(r'^\s*"([^"]+)"\s*;\s*$', re.M)

SUBMITBN = '''#!/usr/bin/env python3
"""Learn a Bayesian network from the binned alignment with BNOmics/BaNDyT.

Usage (from this directory, with the interpreter that has bnomics installed):

    python3 submitbn.py input.csv

Writes graphout.dot and graphout.pdf next to the input. Then rerun step 3 of the
pipeline pointing at the .dot file:

    python run_pipeline.py --steps 3 --dot results/step3_network/bnomics_job/graphout.dot

Edit BNOMICS_PATH below to wherever the bnomics checkout lives. Note that the
compiled 'c' scoring functions (cMU here) only exist if `make` was run in that
checkout; fall back to 'MU' if the import complains.
"""

import sys

BNOMICS_PATH = "~/repos/bnomics"

sys.path.append(__import__("os").path.expanduser(BNOMICS_PATH))
import bnomics  # noqa: E402

dat = bnomics.dutils.loader(sys.argv[1] if len(sys.argv) > 1 else "input.csv")

# The alignment is already discretised into 7 classes by step 2, so no further
# binning here (this is why the pipeline feeds BNOmics the binned matrix).
srch = bnomics.search(dat, "cMU")
srch.restarts(nrestarts=50)
srch.dot("graphout")
'''


def read_dot(path):
    """Parse a BNOmics .dot file into a directed graph with 'score' on each edge."""
    txt = open(path).read()
    g = nx.DiGraph()
    g.add_nodes_from(NODE_RE.findall(txt))  # keeps disconnected nodes
    for parent, child, score in EDGE_RE.findall(txt):
        g.add_edge(parent, child, score=float(score))
    if g.number_of_edges() == 0:
        raise ValueError(f"{path}: no edges matched the BNOmics format "
                         '(expected \'"a" -> "b" [label="0.05"]\')')
    return g


def graph_from_mi(mi_df, threshold, max_edges):
    """Build an undirected graph from the Step 2 MI matrix."""
    names = list(mi_df.columns)
    mi = mi_df.to_numpy()
    iu = np.triu_indices(len(names), 1)
    vals = mi[iu]
    sel = vals > threshold
    si, sj, sv = iu[0][sel], iu[1][sel], vals[sel]
    order = np.argsort(sv)[::-1]
    trimmed = 0
    if max_edges is not None and len(order) > max_edges:
        trimmed = len(order) - max_edges
        order = order[:max_edges]

    g = nx.Graph()
    g.add_nodes_from(names)
    for k in order:
        g.add_edge(names[si[k]], names[sj[k]], score=float(sv[k]))
    return g, trimmed


def write_dot(g, path, title="network"):
    """Write the analysed graph back out in Graphviz format."""
    directed = g.is_directed()
    arrow = "->" if directed else "--"
    with open(path, "w") as fh:
        fh.write(f'{"digraph" if directed else "graph"} {title} {{\n')
        for n in g.nodes():
            fh.write(f'  "{n}";\n')
        for a, b, s in g.edges(data="score"):
            fh.write(f'  "{a}" {arrow} "{b}" [label="{s:.4f}"];\n')
        fh.write("}\n")


def aln_number(name):
    """'aln031' -> 31, so positions can be ordered along the alignment."""
    m = re.search(r"(\d+)", str(name))
    return int(m.group(1)) if m else -1


# ---------------------------------------------------------------- figures ----

def _fig_hub_profile(outdir, deg, quiet):
    ordered = deg.sort_values("aln_index").reset_index(drop=True)
    x = ordered["aln_index"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, col, label in [(axes[0], "weighted_degree", "weighted degree (sum of edge scores)"),
                           (axes[1], "connections", "number of connections")]:
        ax.bar(x, ordered[col], color=style.ACCENT, width=max(1.0, x.max() / 260))
        ax.set_ylabel(label, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_title("Where the coordination sits along the alignment")
    axes[1].set_xlabel("alignment column (original numbering)")
    # headroom so the rotated hub labels do not run into the title
    axes[0].set_ylim(0, ordered["weighted_degree"].max() * 1.5)

    top = deg.head(6)
    for _, r in top.iterrows():
        axes[0].annotate(r["position"], (r["aln_index"], r["weighted_degree"]),
                         textcoords="offset points", xytext=(0, 4),
                         ha="center", fontsize=8, rotation=90, color=style.INK)
    return style.save(fig, outdir / "hub_profile.png", quiet)


def _fig_segments(outdir, seg, quiet):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.bar(seg["segment"], seg["total_weighted_degree"],
                  color=style.ACCENT, width=0.68)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_ylabel("total weighted degree")
    ax.set_xlabel("block of the alignment (original columns)")
    ax.set_title("Which stretch of the alignment carries the coordination")
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(axis="x", visible=False)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
    return style.save(fig, outdir / "coordination_by_segment.png", quiet)


def _packed_layout(h, seed=1):
    """Lay out each connected component separately, then pack them into rows.

    A plain spring layout on a graph with many separate pieces flings the small
    pieces into the corners and squashes the interesting one into a dot. Laying
    each component out on its own and tiling them keeps every piece readable.
    """
    comps = sorted(nx.connected_components(h), key=len, reverse=True)
    boxes = []
    for nodes in comps:
        sub = h.subgraph(nodes)
        n = sub.number_of_nodes()
        if n == 1:
            p = {next(iter(nodes)): np.zeros(2)}
        else:
            p = nx.spring_layout(sub, seed=seed, iterations=400, weight="score",
                                 k=3.0 / np.sqrt(n))
            xy = np.array(list(p.values()))
            span = np.ptp(xy, axis=0)
            span[span == 0] = 1.0
            p = {k: (v - xy.min(axis=0)) / span - 0.5 for k, v in p.items()}
        boxes.append((p, max(1.0, np.sqrt(n)) * 1.25))  # (layout, box side)

    total = sum(w for _, w in boxes)
    # wide enough that the small satellite clusters tuck in beside the big one
    row_limit = max(boxes[0][1] * 1.9, total / max(1, int(np.sqrt(len(boxes)))))
    pos, x_cursor, y_cursor, row_h = {}, 0.0, 0.0, 0.0
    for p, w in boxes:
        if x_cursor > 0 and x_cursor + w > row_limit:
            y_cursor -= row_h * 1.15
            x_cursor, row_h = 0.0, 0.0
        for node, xy in p.items():
            pos[node] = np.array([x_cursor + w / 2 + xy[0] * w, y_cursor + xy[1] * w])
        x_cursor += w * 1.12
        row_h = max(row_h, w)
    return pos


def _draw_hub_labels(ax, hubs, pos, all_xy, n_iter=250):
    """Label the hubs without the labels landing on top of each other.

    The hubs are by definition in the busiest part of the graph, so a label
    drawn at each node overlaps its neighbours. Each label starts pushed away
    from the centre of the graph, then repels the others while staying tethered
    to its own node, and a leader line keeps the association clear.
    """
    span = float(np.ptp(all_xy, axis=0).max()) or 1.0
    centre = all_xy.mean(axis=0)
    min_sep, max_pull = 0.075 * span, 0.09 * span

    anchors = np.array([pos[n] for n in hubs])
    out = anchors - centre
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(norms > 1e-9, out / np.maximum(norms, 1e-9), np.array([0.0, 1.0]))
    lab = anchors + out * max_pull * 0.7

    for _ in range(n_iter):
        for i in range(len(lab)):
            for j in range(i + 1, len(lab)):
                d = lab[i] - lab[j]
                dist = float(np.linalg.norm(d))
                if dist < min_sep:
                    push = (d / dist if dist > 1e-9 else np.array([1.0, 0.0]))
                    push *= (min_sep - dist) / 2
                    lab[i] += push
                    lab[j] -= push
        off = lab - anchors
        dist = np.linalg.norm(off, axis=1, keepdims=True)
        too_far = dist > max_pull
        lab = np.where(too_far, anchors + off / np.maximum(dist, 1e-9) * max_pull, lab)

    for name, (lx, ly), (ax_, ay) in zip(hubs, lab, anchors):
        ax.annotate(name, (ax_, ay), xytext=(lx, ly), textcoords="data",
                    ha="center", va="center", fontsize=7.5, color=style.INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                    arrowprops=dict(arrowstyle="-", color=style.INK_SOFT,
                                    lw=0.5, shrinkA=0, shrinkB=3))


def _fig_network(outdir, g, deg, max_draw, quiet):
    """Draw the strongest edges; node colour = weighted degree, size = connections."""
    edges = sorted(g.edges(data="score"), key=lambda e: -e[2])[:max_draw]
    h = nx.Graph()
    h.add_weighted_edges_from([(a, b, s) for a, b, s in edges], weight="score")
    if h.number_of_nodes() == 0:
        return None

    wd = dict(zip(deg["position"], deg["weighted_degree"]))
    conn = dict(zip(deg["position"], deg["connections"]))
    nodes = list(h.nodes())
    vals = np.array([wd.get(n, 0.0) for n in nodes])
    sizes = np.array([26 + 30 * conn.get(n, 1) ** 0.65 for n in nodes])

    ramp = LinearSegmentedColormap.from_list("wd", ["#cfe3f0", "#0072B2", "#023c5a"])
    pos = _packed_layout(h)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    scores = np.array([d for _, _, d in h.edges(data="score")])
    nx.draw_networkx_edges(h, pos, ax=ax, edge_color=style.INK_SOFT,
                           width=0.4 + 2.2 * (scores / scores.max()), alpha=0.4)
    sc = nx.draw_networkx_nodes(h, pos, ax=ax, nodelist=nodes, node_size=sizes,
                                node_color=vals, cmap=ramp,
                                vmin=float(vals.min()), vmax=float(vals.max()),
                                edgecolors="white", linewidths=0.7)
    hubs = [n for n in deg.head(12)["position"] if n in h]
    if hubs:
        _draw_hub_labels(ax, hubs, pos, np.array([pos[n] for n in nodes]))
    n_comp = nx.number_connected_components(h)
    ax.set_title(f"Coordination network - strongest {h.number_of_edges()} edges, "
                 f"{n_comp} separate clusters\n"
                 f"(labelled: the 12 biggest hubs; node size = connections)")
    ax.set_axis_off()
    ax.margins(0.04)
    cb = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
    cb.set_label("weighted degree", fontsize=9)
    cb.outline.set_visible(False)
    return style.save(fig, outdir / "network.png", quiet)


def _fig_top_edges(outdir, edges, quiet):
    top = edges.head(20).iloc[::-1]
    labels = top["pos_a"] + " - " + top["pos_b"]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    bars = ax.barh(labels, top["score"], color=style.ACCENT, height=0.68)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlabel("edge score")
    ax.set_xlim(0, top["score"].max() * 1.18)
    ax.set_title("The 20 strongest coordinated pairs")
    ax.grid(axis="y", visible=False)
    return style.save(fig, outdir / "top_edges.png", quiet)


def _fig_hub_variability(outdir, deg, quiet):
    hubs = deg.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bars = ax.barh(hubs["position"], hubs["eff_states"], color=style.ACCENT, height=0.66)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.axvline(deg["eff_states"].median(), color=style.WARN, lw=1.6, ls="--",
               label=f"median over all positions ({deg['eff_states'].median():.1f})")
    ax.set_xlabel("effective number of classes used  (2^entropy, max 7)")
    ax.set_title("A hub has to vary - are these positions actually variable?")
    ax.set_xlim(0, hubs["eff_states"].max() * 1.45)   # room for the legend
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    return style.save(fig, outdir / "hub_variability.png", quiet)


# ------------------------------------------------------------------- main ----

def run(step2_dir, outdir, max_gap=0.005, mi_threshold=0.2, dot=None,
        max_edges=None, n_segments=10, quiet=False, version="1.0.0"):
    """Run Step 3. Returns a dict of headline numbers (also in manifest.json)."""
    style.apply_style()
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    tag = gap_tag(max_gap)

    print("[step 3] network analysis")

    mi_path = step2_dir / f"mi_{tag}.csv"
    sp_path = step2_dir / f"state_probs_{tag}.csv"
    if not mi_path.exists():
        raise FileNotFoundError(f"{mi_path} not found - run step 2 first")
    mi_df = pd.read_csv(mi_path, index_col=0)
    state_probs = pd.read_csv(sp_path)

    # --- 1. get a network ----------------------------------------------------
    trimmed = 0
    if dot is not None:
        g = read_dot(dot)
        source = f"bnomics_dot:{dot.name}"
        print(f"  network from BNOmics: {dot}")
    else:
        if max_edges is None:
            max_edges = 4 * mi_df.shape[0]
        g, trimmed = graph_from_mi(mi_df, mi_threshold, max_edges)
        source = f"mutual_information(threshold={mi_threshold:g})"
        print(f"  network from step 2 mutual information "
              f"(MI > {mi_threshold:g}, capped at {max_edges} edges)")
        if trimmed:
            print(f"  NOTE: {trimmed:,} further pairs cleared the threshold and were "
                  f"dropped to keep the network readable (raise --max-edges to keep them)")
    n_nodes, n_edges = g.number_of_nodes(), g.number_of_edges()
    print(f"  {n_nodes} positions, {n_edges} edges "
          f"({2 * n_edges / n_nodes:.1f} connections per position on average)")

    # --- 2. per-position degree ---------------------------------------------
    directed = g.is_directed()
    rows = []
    for n in g.nodes():
        row = {
            "position": n,
            "aln_index": aln_number(n),
            "connections": g.degree(n),
            "weighted_degree": round(g.degree(n, weight="score"), 4),
        }
        if directed:
            row["parents"] = g.in_degree(n)
            row["children"] = g.out_degree(n)
        rows.append(row)
    deg = pd.DataFrame(rows)

    # variability check: a position with one class everywhere cannot couple with
    # anything, so every real hub must be variable.
    deg = deg.merge(state_probs[["position", "entropy", "eff_states", "arity"]],
                    on="position", how="left")
    deg = deg.sort_values("weighted_degree", ascending=False).reset_index(drop=True)

    unmatched = int(deg["entropy"].isna().sum())
    if unmatched:
        print(f"  WARNING: {unmatched} network nodes have no step 2 entry - the .dot "
              "was probably learned from a different cutoff than step 2 produced")

    # --- 3. edges, annotated with the step 2 MI -----------------------------
    have_mi = set(mi_df.columns)

    def mi_of(a, b):
        if a in have_mi and b in have_mi:
            return round(float(mi_df.loc[a, b]), 4)
        return np.nan

    hub_set = set(deg.head(12)["position"])
    edges = pd.DataFrame([{
        "pos_a": a,
        "pos_b": b,
        "aln_distance": abs(aln_number(a) - aln_number(b)),
        "score": round(s, 4),
        "MI": mi_of(a, b),
        "hub_hub": bool(a in hub_set and b in hub_set),
    } for a, b, s in g.edges(data="score")])
    edges = edges.sort_values("score", ascending=False).reset_index(drop=True)

    # --- 4. coordination by block of the alignment --------------------------
    # The notebooks grouped positions by GPCR region (TM1, ICL1, ...). A plain
    # FASTA carries no region annotation, so the equivalent coarse view is
    # contiguous blocks of the original alignment.
    lo, hi = deg["aln_index"].min(), deg["aln_index"].max()
    bounds = np.linspace(lo, hi + 1, n_segments + 1).astype(int)
    seg_label = pd.cut(deg["aln_index"], bins=bounds, right=False,
                       labels=[f"{bounds[i]}-{bounds[i + 1] - 1}" for i in range(n_segments)])
    deg["segment"] = seg_label
    seg = (deg.groupby("segment", observed=False)
              .agg(positions=("position", "size"),
                   total_weighted_degree=("weighted_degree", "sum"),
                   mean_weighted_degree=("weighted_degree", "mean"),
                   total_connections=("connections", "sum"))
              .reset_index().round(3))

    # --- 5. figures ----------------------------------------------------------
    _fig_hub_profile(figdir, deg, quiet)
    _fig_segments(figdir, seg, quiet)
    _fig_network(figdir, g, deg, max_draw=min(300, n_edges), quiet=quiet)
    _fig_top_edges(figdir, edges, quiet)
    if deg["eff_states"].notna().any():
        _fig_hub_variability(figdir, deg, quiet)

    # --- 6. save tables ------------------------------------------------------
    hub_cols = [c for c in ["position", "aln_index", "connections", "weighted_degree",
                            "parents", "children", "entropy", "eff_states", "arity"]
                if c in deg.columns]
    deg[hub_cols + ["segment"]].to_csv(outdir / "node_degrees.csv", index=False)
    deg.head(15)[hub_cols].to_csv(outdir / "hub_shortlist.csv", index=False)
    edges.to_csv(outdir / "top_edges.csv", index=False)
    seg.to_csv(outdir / "segment_summary.csv", index=False)
    write_dot(g, outdir / "network.dot")

    print("  top hubs:")
    print("    " + deg.head(8)[hub_cols].to_string(index=False).replace("\n", "\n    "))

    # --- 7. the BNOmics job, ready to run elsewhere -------------------------
    jobdir = outdir / "bnomics_job"
    jobdir.mkdir(exist_ok=True)
    src = step2_dir / f"bnomics_input_{tag}.csv"
    if src.exists():
        shutil.copy(src, jobdir / "input.csv")
    sub = jobdir / "submitbn.py"
    sub.write_text(SUBMITBN)
    sub.chmod(0o755)

    results = {
        "network_source": source,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "directed": directed,
        "mean_connections": round(2 * n_edges / n_nodes, 2),
        "edges_dropped_by_cap": trimmed,
        "top_hubs": deg.head(10)["position"].tolist(),
        "max_edge_score": float(edges["score"].max()),
        "hub_eff_states_min": (round(float(deg.head(12)["eff_states"].min()), 2)
                               if deg["eff_states"].notna().any() else None),
        "all_positions_eff_states_median": (round(float(deg["eff_states"].median()), 2)
                                            if deg["eff_states"].notna().any() else None),
    }
    inputs = [mi_path, sp_path] + ([dot] if dot is not None else [])
    outputs = [p.name for p in outdir.iterdir() if p.is_file()] + \
              [f"figures/{p.name}" for p in figdir.iterdir()] + \
              [f"bnomics_job/{p.name}" for p in jobdir.iterdir()]
    write_manifest(outdir, "step3_network", inputs,
                   {"max_gap": max_gap, "mi_threshold": mi_threshold,
                    "dot": str(dot) if dot else None, "max_edges": max_edges,
                    "n_segments": n_segments},
                   results, outputs, version)
    print(f"  wrote {outdir}\n")
    return results
