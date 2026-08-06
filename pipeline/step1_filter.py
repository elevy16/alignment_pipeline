"""Step 1 - gap analysis and column filtering.

Reads an aligned FASTA, measures how empty every alignment column is, decides
which columns are worth keeping, and writes the filtered alignment plus the
per-position and per-sequence statistics the later steps depend on.

The question this step answers: *most columns of a multiple-sequence alignment
are mostly gaps - which ones carry enough real data to analyse?*

Outputs (in ``results/step1_filter/``):

    position_stats.csv     one row per ORIGINAL alignment column
    sequence_stats.csv     one row per sequence
    cutoff_curve.csv       how many columns survive each candidate cutoff
    conserved_positions.csv   the most conserved kept columns
    conservation_summary.csv  conservation / entropy, kept vs dropped
    consensus.txt          consensus residue per column + motif sanity check
    <stem>_filtered_<tag>.fasta   the filtered alignment
    figures/*.png
    manifest.json
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

from . import style
from .fasta import STD_AA, column_ids, masks, read_fasta, to_matrix, write_fasta
from .manifest import write_manifest

# Short conserved motifs to look for in the consensus, purely as a sanity check
# that the file was parsed correctly. Regex, IUPAC-ish: '.' is any residue.
# These are class A GPCR landmarks; finding them in an olfactory-receptor
# alignment is evidence the columns line up with real biology. Nothing in the
# pipeline depends on them being present.
SANITY_MOTIFS = {
    "D[ER]Y (3x50 activation switch)": r"D[ER]Y",
    "NP..Y (7x50 NPxxY motif)": r"NP..Y",
    "CW.P (6x48 toggle switch)": r"CW.P",
    "MAYDRY (OR-family 3x50 context)": r"MAYDR[YV]",
    "HTPMY (OR-family TM2/3 motif)": r"HTPMY",
}


def gap_tag(max_gap):
    """0.005 -> 'maxgap0p005'; used in output filenames so runs never collide."""
    return "maxgap" + f"{max_gap:g}".replace(".", "p")


def otsu_curve(x, nbins=256):
    """Otsu's between-class variance for every candidate threshold.

    Returns ``(threshold, candidate_thresholds, between_class_variance)``. The
    threshold is the one that separates the two groups best.

    Note: if the valley between the two groups is completely empty, the
    objective is flat right across it - every threshold in the gap makes the
    same split - and argmax then returns the low edge of the valley. On real gap
    distributions there are always a few columns scattered in the valley, so the
    maximum is a genuine one. Either way this number is only ever *reported*, as
    a check on the cutoff; nothing downstream depends on it.
    """
    hist, edges = np.histogram(x, bins=nbins, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    w1 = 1 - w0
    mu = np.cumsum(p * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.nan_to_num((mu[-1] * w0 - mu) ** 2 / (w0 * w1))
    return float(centers[np.argmax(between)]), centers, between


def otsu_threshold(x, nbins=256):
    """The threshold that best splits x into two groups (see `otsu_curve`)."""
    return otsu_curve(x, nbins)[0]


def kmeans_1d(x, n_iter=100):
    """1-D 2-means by Lloyd iteration. Returns (low_centre, high_centre, boundary)."""
    c_low, c_high = 0.0, 1.0
    for _ in range(n_iter):
        b = (c_low + c_high) / 2
        lo, hi = x[x < b], x[x >= b]
        c_low = lo.mean() if lo.size else c_low
        c_high = hi.mean() if hi.size else c_high
    return float(c_low), float(c_high), float((c_low + c_high) / 2)


def _column_identity_stats(arr, is_residue):
    """Per column: distinct residues, most common residue, its frequency, entropy.

    Identity statistics use only the 20 standard amino acids. 'X' (unknown) and
    'B' (ambiguous) count as present for occupancy but are not a real identity,
    so they are excluded here.
    """
    n_col = arr.shape[1]
    n_types = np.zeros(n_col, dtype=int)
    top_res = np.array([""] * n_col, dtype=object)
    conserv = np.full(n_col, np.nan)
    entropy = np.full(n_col, np.nan)
    n_nonstd = np.zeros(n_col, dtype=int)

    std = np.array(STD_AA)
    for j in range(n_col):
        col = arr[:, j][is_residue[:, j]]
        keep = np.isin(col, std)
        n_nonstd[j] = int((~keep).sum())
        col = col[keep]
        if col.size:
            vals, cnts = np.unique(col, return_counts=True)
            n_types[j] = len(vals)
            top_res[j] = vals[cnts.argmax()]
            conserv[j] = cnts.max() / col.size
            p = cnts / cnts.sum()
            entropy[j] = float(-(p * np.log2(p)).sum())
    return n_types, top_res, conserv, entropy, n_nonstd


# ---------------------------------------------------------------- figures ----

def _fig_composition(outdir, n_residue, n_dash, n_underscore, total, quiet):
    comp = {
        "amino acid (residue)": n_residue,
        "'-'  alignment gap": n_dash,
        "'_'  not applicable": n_underscore,
    }
    fig, ax = plt.subplots(figsize=(8, 2.6))
    vals = np.array(list(comp.values())) / total * 100
    bars = ax.barh(list(comp.keys()), vals, color=style.MAP_COLORS, height=0.62)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    ax.set_xlim(0, max(vals.max() * 1.25, 10))
    ax.invert_yaxis()
    ax.set_xlabel(f"share of all {total:,} cells (%)")
    ax.set_title("What the alignment is made of")
    ax.grid(axis="y", visible=False)
    return style.save(fig, outdir / "cell_composition.png", quiet)


def _fig_aa_usage(outdir, arr, is_residue, quiet):
    aa = pd.Series(arr[is_residue]).value_counts()
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar(aa.index, aa.values, color=style.INK, width=0.72)
    ax.set_ylabel("count")
    ax.set_xlabel("amino acid")
    ax.set_title("Amino-acid usage across every residue in the alignment")
    ax.grid(axis="x", visible=False)
    return style.save(fig, outdir / "amino_acid_usage.png", quiet)


def _fig_alignment_map(outdir, arr, is_dash, is_underscore, quiet):
    code = np.zeros(arr.shape, dtype=np.int8)  # 0 = residue
    code[is_dash] = 1
    code[is_underscore] = 2
    n_seq = arr.shape[0]
    step = max(1, n_seq // 1200)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(code[::step], aspect="auto", interpolation="nearest",
              cmap=ListedColormap(style.MAP_COLORS), vmin=0, vmax=2)
    ax.set_xlabel("alignment column")
    ax.set_ylabel(f"sequence (every {step} of {n_seq:,})" if step > 1
                  else f"sequence (all {n_seq:,})")
    ax.set_title("The alignment at a glance - filled blocks are shared structure")
    ax.legend(handles=[Patch(color=style.MAP_COLORS[0], label="residue"),
                       Patch(color=style.MAP_COLORS[1], label="'-' gap"),
                       Patch(color=style.MAP_COLORS[2], label="'_' not applicable")],
              loc="upper right", ncol=3, fontsize=8,
              frameon=True, framealpha=0.92, edgecolor="none")
    ax.grid(visible=False)
    return style.save(fig, outdir / "alignment_map.png", quiet)


def _fig_gap_along_alignment(outdir, gap_frac, max_gap, quiet):
    fig, ax = plt.subplots(figsize=(12, 3.6))
    x = np.arange(1, len(gap_frac) + 1)
    ax.fill_between(x, gap_frac, color=style.FILL)
    ax.plot(x, gap_frac, color=style.INK, lw=0.8)
    ax.axhline(max_gap, color=style.WARN, lw=1.6, ls="--",
               label=f"cutoff: keep if gap fraction <= {max_gap:g}")
    ax.set_xlim(1, len(gap_frac))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("alignment column")
    ax.set_ylabel("gap fraction")
    ax.set_title("How empty each column is, along the alignment")
    ax.legend(loc="upper right", fontsize=9)
    return style.save(fig, outdir / "gap_along_alignment.png", quiet)


def _fig_gap_distribution(outdir, gap_frac, max_gap, otsu_t, km_low, km_high, km_b,
                          t_grid, between_var, quiet):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.1))

    ax = axes[0]
    ax.hist(gap_frac, bins=60, color=style.FILL, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    for value, label, color, ls in [
        (max_gap, f"chosen cutoff {max_gap:g}", style.WARN, "-"),
        (otsu_t, f"Otsu {otsu_t:.2f}", style.INK_SOFT, "--"),
        (km_b, f"k-means valley {km_b:.2f}", style.INK, ":"),
    ]:
        ax.axvline(value, color=color, lw=1.8, ls=ls, label=label)
    ax.set_xlabel("gap fraction of a column")
    ax.set_ylabel("columns (log scale)")
    ax.set_title("Well filled, or nearly empty")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    hi = max(0.1, max_gap * 8)
    ax.hist(gap_frac, bins=np.arange(0, hi + hi / 20, hi / 20),
            color=style.FILL, edgecolor="white", linewidth=0.5)
    ax.axvline(max_gap, color=style.WARN, lw=1.8,
               label=f"chosen cutoff {max_gap:g}")
    ax.set_xlim(0, hi)
    ax.set_xlabel("gap fraction (zoomed on the filled end)")
    ax.set_ylabel("columns")
    ax.set_title("Zoom: the filled front")
    ax.legend(fontsize=8)

    # Otsu's objective itself: how well each candidate threshold separates the
    # two groups. A clean single peak means the split is well defined; a broad
    # flat top means many thresholds are equally good.
    ax = axes[2]
    ax.plot(t_grid, between_var, color=style.ACCENT, lw=1.8)
    ax.fill_between(t_grid, between_var, color=style.ACCENT, alpha=0.15)
    ax.axvline(otsu_t, color=style.INK, lw=1.6, ls="--",
               label=f"Otsu maximum @ {otsu_t:.2f}")
    ax.axvline(max_gap, color=style.WARN, lw=1.8,
               label=f"chosen cutoff {max_gap:g}")
    ax.set_xlabel("candidate threshold")
    ax.set_ylabel("between-class variance")
    ax.set_title("Otsu: where separation peaks")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    return style.save(fig, outdir / "gap_distribution.png", quiet)


def _fig_conservation_entropy(outdir, stats, quiet):
    """Conservation and entropy of the kept columns against the dropped ones.

    The notebooks compared four cutoffs here; with one cutoff the equivalent
    comparison is kept vs dropped. It is the payoff of the filtering: the
    dropped columns show the fake "perfect conservation" of a column only a
    handful of sequences occupy, and the kept columns do not.
    """
    kept = stats[stats["kept"]]
    dropped = stats[~stats["kept"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for ax, col, xlabel, rng in [
        (axes[0], "conservation", "conservation (freq of most common residue)", (0, 1)),
        (axes[1], "entropy", "Shannon entropy (bits)", (0, 4.4)),
    ]:
        for frame, name, color in [(kept, "kept", style.ACCENT),
                                   (dropped, "dropped", style.INK_SOFT)]:
            # a column that is 100% gaps has no residues, so no conservation
            # value at all - those columns simply have nothing to plot
            vals = frame[col].dropna()
            if len(vals):
                legend = (f"{name}  (n={len(vals)})" if len(vals) == len(frame)
                          else f"{name}  ({len(vals)} of {len(frame)} have residues)")
                ax.hist(vals, bins=25, range=rng, histtype="step", lw=2,
                        density=True, color=color, label=legend)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    axes[0].set_title("Conservation: kept vs dropped columns")
    axes[1].set_title("Entropy: 0 = invariant, higher = more mixed")
    return style.save(fig, outdir / "conservation_entropy.png", quiet)


def _fig_cutoff_curve(outdir, gap_frac, max_gap, quiet):
    grid = np.linspace(0, 1, 251)
    kept = [int((gap_frac <= c + 1e-12).sum()) for c in grid]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(grid, kept, color=style.ACCENT, lw=2)
    ax.axvline(max_gap, color=style.WARN, lw=1.8, ls="--",
               label=f"chosen cutoff {max_gap:g}  ->  "
                     f"{int((gap_frac <= max_gap + 1e-12).sum())} columns")
    ax.set_xlabel("cutoff (keep a column if its gap fraction <= x)")
    ax.set_ylabel("columns kept")
    ax.set_title("Columns kept as the cutoff loosens")
    ax.legend(fontsize=9, loc="lower right")
    return style.save(fig, outdir / "positions_kept_curve.png", quiet), pd.DataFrame(
        {"max_gap_frac": grid.round(4), "positions_kept": kept})


def _fig_sequence_occupancy(outdir, seq_occ, quiet):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(seq_occ * 100, bins=40, color=style.FILL, edgecolor="white", linewidth=0.5)
    ax.axvline(np.median(seq_occ) * 100, color=style.WARN, lw=1.8,
               label=f"median {np.median(seq_occ):.1%}")
    ax.set_xlabel("per-sequence occupancy (% of columns carrying a residue)")
    ax.set_ylabel("sequences")
    ax.set_title("Is any sequence mostly empty?")
    ax.legend(fontsize=9)
    return style.save(fig, outdir / "sequence_occupancy.png", quiet)


def _fig_conservation_vs_occupancy(outdir, stats, max_gap, quiet):
    fig, ax = plt.subplots(figsize=(7.6, 5))
    ax.scatter(stats["occupancy"] * 100, stats["conservation"], s=14,
               color=style.INK_SOFT, alpha=0.5, edgecolor="none", label="all columns")
    kept = stats[stats["kept"]]
    ax.scatter(kept["occupancy"] * 100, kept["conservation"], s=16,
               color=style.ACCENT, alpha=0.85, edgecolor="none", label="kept")
    ax.axvline((1 - max_gap) * 100, color=style.WARN, lw=1.8, ls="--",
               label=f"cutoff: occupancy >= {(1 - max_gap) * 100:.1f}%")
    ax.set_xlabel("occupancy (% of sequences with a residue)")
    ax.set_ylabel("conservation (frequency of the most common residue)")
    ax.set_title("Conservation only means something once the empty columns are gone")
    # the point cloud reaches into the corners, so this legend needs a backdrop
    ax.legend(fontsize=9, loc="lower left", frameon=True, framealpha=0.92,
              edgecolor="none")
    return style.save(fig, outdir / "conservation_vs_occupancy.png", quiet)


# ------------------------------------------------------------------- main ----

def run(fasta_path, outdir, max_gap=0.005, min_seq_occupancy=None,
        quiet=False, version="1.0.0"):
    """Run Step 1. Returns a dict of headline numbers (also in manifest.json)."""
    style.apply_style()
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    stem = fasta_path.stem
    tag = gap_tag(max_gap)

    print(f"[step 1] gap analysis and filtering  ({fasta_path.name})")

    # --- 1. load -------------------------------------------------------------
    ids, seqs = read_fasta(fasta_path)
    arr = to_matrix(seqs)
    n_seq, n_col = arr.shape
    cols = column_ids(n_col)
    is_dash, is_underscore, is_residue = masks(arr)
    print(f"  loaded {n_seq:,} sequences x {n_col:,} alignment columns")

    total = arr.size
    n_res, n_dash, n_und = int(is_residue.sum()), int(is_dash.sum()), int(is_underscore.sum())
    print(f"  cells: {n_res / total:.1%} residue, "
          f"{n_dash / total:.1%} '-' gap, {n_und / total:.1%} '_' not-applicable")

    # --- 2. per-sequence: are there junk rows? -------------------------------
    seq_occ = is_residue.mean(axis=1)
    dropped_ids = []
    if min_seq_occupancy is not None:
        keep_seq = seq_occ >= min_seq_occupancy
        dropped_ids = [i for i, k in zip(ids, keep_seq) if not k]
        if dropped_ids:
            print(f"  dropping {len(dropped_ids)} sequences below "
                  f"{min_seq_occupancy:.0%} occupancy")
            arr = arr[keep_seq]
            ids = [i for i, k in zip(ids, keep_seq) if k]
            seqs = [s for s, k in zip(seqs, keep_seq) if k]
            is_dash, is_underscore, is_residue = masks(arr)
            n_seq = arr.shape[0]
            seq_occ = is_residue.mean(axis=1)

    seq_stats = pd.DataFrame({
        "sequence_id": ids,
        "n_residue": is_residue.sum(axis=1),
        "n_empty": (~is_residue).sum(axis=1),
        "occupancy": seq_occ.round(4),
    })

    # --- 3. per-position stats ----------------------------------------------
    is_null = ~is_residue
    gap_frac = is_null.mean(axis=0)
    n_types, top_res, conserv, entropy, n_nonstd = _column_identity_stats(arr, is_residue)

    # --- 4. where would the data put the cutoff? ----------------------------
    otsu_t, t_grid, between_var = otsu_curve(gap_frac)
    km_low, km_high, km_b = kmeans_1d(gap_frac)
    separation = km_high - km_low
    print(f"  gap distribution: k-means centres {km_low:.3f} / {km_high:.3f} "
          f"(separation {separation:.2f}), valley {km_b:.2f}, Otsu {otsu_t:.2f}")

    # --- 5. apply the cutoff -------------------------------------------------
    kept_mask = gap_frac <= max_gap + 1e-12
    n_kept = int(kept_mask.sum())
    max_gaps_allowed = int(np.floor(max_gap * n_seq))
    print(f"  cutoff {max_gap:g} ({max_gaps_allowed} gap(s) allowed in {n_seq} sequences)"
          f"  ->  keep {n_kept} of {n_col} columns, drop {n_col - n_kept}")
    if n_kept < 2:
        raise ValueError(
            f"cutoff {max_gap:g} keeps only {n_kept} column(s) - nothing to analyse. "
            "Loosen --max-gap."
        )

    stats = pd.DataFrame({
        "aln_index": np.arange(1, n_col + 1),
        "column": cols,
        "n_seq": n_seq,
        "n_residue": is_residue.sum(axis=0),
        "n_empty": is_null.sum(axis=0),
        "gap_frac": gap_frac.round(6),
        "occupancy": (1 - gap_frac).round(6),
        "dash_frac": is_dash.mean(axis=0).round(6),
        "underscore_frac": is_underscore.mean(axis=0).round(6),
        "n_residue_types": n_types,
        "top_residue": top_res,
        "conservation": np.round(conserv, 4),
        "entropy": np.round(entropy, 4),
        "n_nonstandard": n_nonstd,
        "kept": kept_mask,
    })

    # --- 6. figures ----------------------------------------------------------
    _fig_composition(figdir, n_res, n_dash, n_und, total, quiet)
    _fig_aa_usage(figdir, arr, is_residue, quiet)
    _fig_alignment_map(figdir, arr, is_dash, is_underscore, quiet)
    _fig_gap_along_alignment(figdir, gap_frac, max_gap, quiet)
    _fig_gap_distribution(figdir, gap_frac, max_gap, otsu_t, km_low, km_high, km_b,
                          t_grid, between_var, quiet)
    _, curve = _fig_cutoff_curve(figdir, gap_frac, max_gap, quiet)
    _fig_sequence_occupancy(figdir, seq_occ, quiet)
    _fig_conservation_vs_occupancy(figdir, stats, max_gap, quiet)
    _fig_conservation_entropy(figdir, stats, quiet)

    # --- 7. write the filtered alignment ------------------------------------
    filtered_seqs = ["".join(row) for row in arr[:, kept_mask]]
    fasta_out = outdir / f"{stem}_filtered_{tag}.fasta"
    write_fasta(fasta_out, ids, filtered_seqs)

    # --- 8. consensus + motif sanity check ----------------------------------
    consensus = "".join(r if r else "-" for r in top_res)
    motif_hits = []
    for label, pattern in SANITY_MOTIFS.items():
        for m in re.finditer(pattern, consensus):
            motif_hits.append((label, m.group(0), m.start() + 1, m.end()))
    with open(outdir / "consensus.txt", "w") as fh:
        fh.write(f"# consensus (most common residue per column) for {fasta_path.name}\n")
        fh.write(f"# {n_col} columns; '-' where no standard residue is present\n\n")
        for i in range(0, n_col, 60):
            fh.write(f"{i + 1:>6}  {consensus[i:i + 60]}\n")
        fh.write("\n# motif sanity check (known landmarks found in the consensus)\n")
        if motif_hits:
            for label, hit, start, end in motif_hits:
                fh.write(f"#   {label:42s} {hit}  at columns {start}-{end}\n")
        else:
            fh.write("#   none of the reference motifs matched "
                     "(expected if this is not a GPCR alignment)\n")
    if motif_hits and not quiet:
        print(f"  motif sanity check: found "
              f"{', '.join(sorted({h[1] for h in motif_hits}))} in the consensus")

    top_conserved = (stats[stats["kept"]]
                     .sort_values(["conservation", "occupancy"], ascending=False)
                     .head(30)[["aln_index", "column", "top_residue", "conservation",
                                "entropy", "occupancy", "n_residue_types"]])

    # Conservation / entropy of the kept columns against the dropped ones. The
    # kept set should be MORE conserved and LOWER entropy on average; if it is
    # not, the cutoff is not doing what it is supposed to.
    cons_rows = []
    for name, frame in [("kept", stats[stats["kept"]]),
                        ("dropped", stats[~stats["kept"]]),
                        ("all", stats)]:
        cons_rows.append({
            "set": name,
            "n_positions": len(frame),
            "conservation_mean": round(frame["conservation"].mean(), 4),
            "conservation_median": round(frame["conservation"].median(), 4),
            "entropy_mean": round(frame["entropy"].mean(), 4),
            "entropy_median": round(frame["entropy"].median(), 4),
            "occupancy_mean": round(frame["occupancy"].mean(), 4),
        })
    cons_summary = pd.DataFrame(cons_rows)
    if not quiet:
        print("  conservation / entropy by set:")
        print("    " + cons_summary.to_string(index=False).replace("\n", "\n    "))

    # --- 9. save tables ------------------------------------------------------
    stats.to_csv(outdir / "position_stats.csv", index=False)
    seq_stats.to_csv(outdir / "sequence_stats.csv", index=False)
    curve.to_csv(outdir / "cutoff_curve.csv", index=False)
    top_conserved.to_csv(outdir / "conserved_positions.csv", index=False)
    cons_summary.to_csv(outdir / "conservation_summary.csv", index=False)

    results = {
        "n_seq": n_seq,
        "n_col": n_col,
        "positions_kept": n_kept,
        "positions_dropped": n_col - n_kept,
        "max_gaps_allowed": max_gaps_allowed,
        "sequences_dropped": dropped_ids,
        "cell_pct_residue": round(100 * n_res / total, 2),
        "cell_pct_dash": round(100 * n_dash / total, 2),
        "cell_pct_underscore": round(100 * n_und / total, 2),
        "seq_occupancy_min": round(float(seq_occ.min()), 4),
        "seq_occupancy_median": round(float(np.median(seq_occ)), 4),
        "seq_occupancy_max": round(float(seq_occ.max()), 4),
        "otsu_threshold": round(otsu_t, 4),
        "kmeans_low_centre": round(km_low, 4),
        "kmeans_high_centre": round(km_high, 4),
        "kmeans_valley": round(km_b, 4),
        "cluster_separation": round(separation, 4),
        "motifs_found": sorted({h[1] for h in motif_hits}),
        "conservation_mean_kept": cons_rows[0]["conservation_mean"],
        "conservation_mean_dropped": cons_rows[1]["conservation_mean"],
        "entropy_mean_kept": cons_rows[0]["entropy_mean"],
        "entropy_mean_dropped": cons_rows[1]["entropy_mean"],
    }
    outputs = [p.name for p in outdir.iterdir() if p.is_file()] + \
              [f"figures/{p.name}" for p in figdir.iterdir()]
    write_manifest(outdir, "step1_filter", [fasta_path],
                   {"max_gap": max_gap, "min_seq_occupancy": min_seq_occupancy,
                    "gap_chars": "-_.~"},
                   results, outputs, version)
    print(f"  wrote {outdir}\n")
    return results
