"""Step 2 - physicochemical binning and pairwise mutual information.

Recodes the kept columns from 20 amino acids into 6 physicochemical classes plus
a gap state, then measures which pairs of positions change together.

Why bin. A Bayesian network's conditional probability table grows like
``states^(parents+1)``. With a 20-letter alphabet that explodes and cannot be
estimated from a few hundred sequences; with 7 states it stays small. Amino acids
in the same class have similar size, charge and water affinity, so swapping
within a class usually preserves structure - the binning keeps the meaningful
variation and throws away the rest.

Why mutual information. MI is one number per pair of positions: ~0 when the two
are independent, larger when knowing the class at one tells you something about
the other. It is symmetric and measured in bits.

**Column naming.** This step re-reads the ORIGINAL FASTA and selects columns
using ``kept`` from Step 1's position_stats.csv. It deliberately does *not* read
the filtered FASTA, because FASTA has no header row: reloading a filtered file
renumbers its columns from 1 and every position label would silently point at the
wrong place.

Outputs (in ``results/step2_binning/``):

    binned_<tag>.csv        the alignment as class codes (sequence_id + aln names)
    bnomics_input_<tag>.csv the same matrix, headers only, ready for BNOmics
    state_probs_<tag>.csv   per-position class probabilities (the node priors)
    mi_<tag>.csv            the full position x position MI matrix
    mi_strong_<tag>.csv     pairs above the MI threshold, strongest first
    mi_summary_<tag>.csv    one-row headline summary of this run
    figures/*.png
    manifest.json
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import style
from .fasta import read_fasta, to_matrix
from .manifest import write_manifest
from .step1_filter import gap_tag

# 6 physicochemical classes + state 0 for "no residue".
#
#   1 aliphatic / nonpolar  A V L I M   hydrophobic; pack the membrane core
#   2 aromatic              F W Y       large flat rings; ligand stacking
#   3 polar (uncharged)     S T N Q C   hydrogen bonding
#   4 + charge (basic)      K R H       salt bridges, bind negative partners
#   5 - charge (acidic)     D E         the negative half of those salt bridges
#   6 special / structural  G P         Gly flexes, Pro kinks helices
#   0 gap                   - _ . ~     no residue present
#
# Judgment calls, stated openly: Cys is grouped with polar (it is polar and
# H-bonding) rather than split out for its disulfides; His is grouped with
# +charge (it is weakly basic). Both are defensible; both are conventions.
# Non-standard codes (X unknown, B/Z ambiguous, U, O, *) cannot be classified and
# are folded into state 0 so that every cell has a value.
CLASS = {
    **{a: 1 for a in "AVLIM"},
    **{a: 2 for a in "FWY"},
    **{a: 3 for a in "STNQC"},
    **{a: 4 for a in "KRH"},
    **{a: 5 for a in "DE"},
    **{a: 6 for a in "GP"},
    **{c: 0 for c in "-_.~XBZUO*"},
}
N_STATES = 7
MISS = 7  # sentinel for a character that is not in CLASS at all


def encode(arr):
    """Character matrix -> class codes (0-6), with MISS for unknown characters."""
    codes = np.full(arr.shape, MISS, dtype=np.int8)
    for ch, c in CLASS.items():
        codes[arr == ch] = c
    return codes


# ------------------------------------------------------- mutual information ---

def _mi_from_counts(counts):
    """MI in bits from a joint count table."""
    tot = counts.sum()
    if tot == 0:
        return 0.0
    p = counts / tot
    pi = p.sum(1, keepdims=True)
    pj = p.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nansum(p * np.log2(p / (pi * pj))))


def mi_pair(a, b, n_states=N_STATES):
    """MI of two coded columns, ignoring rows where either is MISS."""
    counts = (np.bincount(8 * a.astype(np.int64) + b.astype(np.int64), minlength=64)
              .reshape(8, 8)[:n_states, :n_states].astype(float))
    return _mi_from_counts(counts)


def mi_matrix(codes):
    """Full pairwise MI matrix.

    Vectorised: the joint counts for every pair of positions in a given pair of
    states is one matrix product of the two state indicator matrices, so the
    whole matrix costs 57 products instead of one Python loop per pair. Rows
    where either position is MISS are excluded pair-by-pair, exactly as
    ``mi_pair`` does.
    """
    n_seq, n_pos = codes.shape
    valid = (codes != MISS).astype(np.float32)
    tot = valid.T @ valid                                  # rows usable per pair

    # marg[s][i, j] = # rows where position i is in state s and position j is usable
    marg = np.stack([(codes == s).astype(np.float32).T @ valid for s in range(N_STATES)])

    mi = np.zeros((n_pos, n_pos), dtype=np.float64)
    safe_tot = np.where(tot > 0, tot, 1.0)
    for s in range(N_STATES):
        oh_s = (codes == s).astype(np.float32)
        for t in range(N_STATES):
            joint = (oh_s.T @ (codes == t).astype(np.float32)).astype(np.float64)
            denom = marg[s] * marg[t].T
            with np.errstate(divide="ignore", invalid="ignore"):
                term = (joint / safe_tot) * np.log2((joint * safe_tot) / denom)
            mi += np.where((joint > 0) & (denom > 0), term, 0.0)

    mi[tot == 0] = 0.0
    np.fill_diagonal(mi, 0.0)
    return np.maximum(mi, 0.0)


def mi_residue_only(a, b):
    """MI using only rows where BOTH positions carry a real residue (states 1-6).

    Throws away every gap, so what is left is residue-class coevolution with no
    contribution from two positions being deleted together.
    """
    m = (a >= 1) & (a <= 6) & (b >= 1) & (b <= 6)
    if m.sum() < 50:
        return np.nan
    counts = (np.bincount(7 * a[m].astype(np.int64) + b[m].astype(np.int64), minlength=49)
              .reshape(7, 7)[1:, 1:].astype(float))
    return _mi_from_counts(counts)


def null_floor(codes, n_draw=400, seed=0):
    """Mean MI of random pairs after shuffling one column.

    MI estimated from a finite sample is biased upward - two truly independent
    columns still score above zero, and the bias grows as the sample shrinks.
    Shuffling one column of a pair destroys any real relationship, so what is
    left is that bias. Any MI worth believing has to sit well above this floor.
    """
    rng = np.random.default_rng(seed)
    n_pos = codes.shape[1]
    vals = []
    while len(vals) < n_draw:
        i, j = rng.integers(n_pos, size=2)
        if i == j:
            continue
        vals.append(mi_pair(codes[:, i], rng.permutation(codes[:, j])))
    return float(np.mean(vals)), float(np.percentile(vals, 99))


# ---------------------------------------------------------------- figures ----

def _fig_arity(outdir, raw_types, binned_arity, quiet):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    axes[0].hist(raw_types, bins=np.arange(raw_types.min() - 0.5, raw_types.max() + 1.5),
                 color=style.INK_SOFT, edgecolor="white", linewidth=0.6)
    axes[0].set_title("Before binning: distinct amino acids")
    axes[0].set_xlabel("states per position (20-letter alphabet)")
    axes[0].set_ylabel("positions")
    axes[1].hist(binned_arity, bins=np.arange(0.5, N_STATES + 1.5),
                 color=style.ACCENT, edgecolor="white", linewidth=0.6)
    axes[1].set_title("After binning: distinct classes")
    axes[1].set_xlabel("states per position (7-state alphabet)")
    axes[1].set_xticks(range(1, N_STATES + 1))
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.suptitle("Binning caps how many states a network node can take", y=1.04,
                 fontsize=12, fontweight="bold")
    return style.save(fig, outdir / "arity_before_after.png", quiet)


def _fig_class_composition(outdir, probs, aln_index, quiet):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6),
                             gridspec_kw={"height_ratios": [2.2, 1]})

    ax = axes[0]
    x = np.arange(len(aln_index))
    bottom = np.zeros(len(aln_index))
    for s, name in enumerate(style.STATE_NAMES):
        ax.bar(x, probs[:, s], bottom=bottom, width=1.0,
               color=style.STATE_COLORS[s], label=name, linewidth=0)
        bottom += probs[:, s]
    ax.set_xlim(-0.5, len(aln_index) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of sequences")
    ax.set_xlabel("kept position (in alignment order)")
    ax.set_title("Class make-up of every kept position")
    ax.legend(ncol=7, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(visible=False)

    ax = axes[1]
    overall = probs.mean(axis=0)
    bars = ax.bar(style.STATE_NAMES, overall, color=style.STATE_COLORS, width=0.66)
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set_ylabel("mean share")
    ax.set_ylim(0, max(overall) * 1.28)
    ax.set_title("Average composition over all kept positions")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return style.save(fig, outdir / "class_composition.png", quiet)


def _fig_mi_distribution(outdir, vals, threshold, floor_mean, floor_p99, quiet):
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.hist(vals, bins=70, color=style.FILL, edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    ax.axvline(floor_mean, color=style.INK_SOFT, lw=1.8, ls=":",
               label=f"shuffle floor (mean) {floor_mean:.3f}")
    ax.axvline(floor_p99, color=style.INK, lw=1.6, ls="--",
               label=f"shuffle floor (99th pct) {floor_p99:.3f}")
    ax.axvline(threshold, color=style.WARN, lw=1.9,
               label=f"strong-pair threshold {threshold:g}")
    ax.set_xlabel("mutual information (bits)")
    ax.set_ylabel("position pairs (log scale)")
    ax.set_title("How much do pairs of positions know about each other?")
    ax.legend(fontsize=8)
    return style.save(fig, outdir / "mi_distribution.png", quiet)


def _fig_mi_heatmap(outdir, mi, aln_index, quiet):
    ramp = LinearSegmentedColormap.from_list("mi", ["#f7fafc", "#9ec6e3", "#0072B2", "#023c5a"])
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    vmax = float(np.percentile(mi[np.triu_indices(len(mi), 1)], 99.5)) or mi.max()
    im = ax.imshow(mi, cmap=ramp, vmin=0, vmax=vmax, interpolation="nearest")
    n = len(aln_index)
    ticks = np.linspace(0, n - 1, min(8, n)).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([aln_index[t] for t in ticks], rotation=90, fontsize=8)
    ax.set_yticks(ticks)
    ax.set_yticklabels([aln_index[t] for t in ticks], fontsize=8)
    ax.set_title("Mutual information between every pair of kept positions")
    ax.grid(visible=False)
    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("MI (bits)", fontsize=9)
    cb.outline.set_visible(False)
    return style.save(fig, outdir / "mi_heatmap.png", quiet)


def _fig_full_vs_residue(outdir, full, resid, threshold, quiet):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(full, resid, s=16, alpha=0.35, color=style.ACCENT, edgecolor="none")
    top = max(np.nanmax(full), np.nanmax(resid)) * 1.03
    ax.plot([0, top], [0, top], color=style.INK_SOFT, lw=1.2, ls="--",
            label="no gap effect (y = x)")
    ax.axhline(threshold, color=style.WARN, lw=1.1, ls=":")
    ax.axvline(threshold, color=style.WARN, lw=1.1, ls=":",
               label=f"threshold {threshold:g}")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("MI including gaps")
    ax.set_ylabel("MI on residue-only rows")
    ax.set_title("Does the coordination survive\nwhen gaps are ignored?")
    ax.legend(fontsize=8, loc="upper left")
    return style.save(fig, outdir / "mi_full_vs_residue_only.png", quiet)


def _fig_example_pair(outdir, codes, names, pairs, mi, quiet):
    x = np.arange(N_STATES)
    width = 0.26
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.6 * len(pairs), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, i, j) in zip(axes, pairs):
        a, b = codes[:, i], codes[:, j]
        m = (a != MISS) & (b != MISS)
        a, b = a[m], b[m]
        overall = np.bincount(b, minlength=N_STATES)[:N_STATES] / len(b)
        # the two most common classes at position A
        a_states = np.argsort(np.bincount(a, minlength=N_STATES)[:N_STATES])[::-1][:2]
        ax.bar(x - width, overall, width, color=style.INK_SOFT,
               label=f"{names[j]} overall")
        for k, s in enumerate(a_states):
            share = np.bincount(b[a == s], minlength=N_STATES)[:N_STATES] / max((a == s).sum(), 1)
            ax.bar(x + k * width, share, width,
                   color=style.STATE_COLORS[s] if s else style.GAP_COLOR,
                   label=f"when {names[i]} is {style.STATE_NAMES[s]}")
        ax.set_xticks(x)
        ax.set_xticklabels(style.STATE_NAMES, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{label}:  {names[i]} -> {names[j]}   (MI = {mi[i, j]:.2f})")
        ax.set_ylabel(f"chance of each class at the second position")
        ax.legend(fontsize=8)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Does knowing one position change what the other looks like?",
                 y=1.03, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return style.save(fig, outdir / "example_pairs.png", quiet)


# ------------------------------------------------------------------- main ----

def run(fasta_path, step1_dir, outdir, max_gap=0.005, mi_threshold=0.2,
        quiet=False, version="1.0.0"):
    """Run Step 2. Returns a dict of headline numbers (also in manifest.json)."""
    style.apply_style()
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    tag = gap_tag(max_gap)

    print("[step 2] binning and mutual information")

    # --- 1. reload the ORIGINAL alignment and select the kept columns --------
    stats_path = step1_dir / "position_stats.csv"
    if not stats_path.exists():
        raise FileNotFoundError(f"{stats_path} not found - run step 1 first")
    pos = pd.read_csv(stats_path)
    ids, seqs = read_fasta(fasta_path)
    arr = to_matrix(seqs)
    if arr.shape[1] != len(pos):
        raise ValueError(
            f"{fasta_path.name} has {arr.shape[1]} columns but step 1 recorded "
            f"{len(pos)} - the FASTA and the step 1 output do not match"
        )
    if len(ids) != int(pos["n_seq"].iloc[0]):
        # step 1 dropped sequences; re-apply that filter here
        keep_ids = set(pd.read_csv(step1_dir / "sequence_stats.csv")["sequence_id"])
        sel = [k for k, i in enumerate(ids) if i in keep_ids]
        arr = arr[sel]
        ids = [ids[k] for k in sel]

    mask = pos["kept"].to_numpy(dtype=bool)
    names = pos.loc[mask, "column"].tolist()      # ORIGINAL column names, preserved
    kept_index = pos.loc[mask, "aln_index"].to_numpy()
    sub = arr[:, mask]
    n_seq, n_pos = sub.shape
    print(f"  {n_seq:,} sequences x {n_pos} kept positions "
          f"({names[0]} ... {names[-1]}, original numbering)")

    # --- 2. bin ---------------------------------------------------------------
    codes = encode(sub)
    n_unknown = int((codes == MISS).sum())
    if n_unknown:
        bad = sorted(set(sub[codes == MISS].tolist()))
        print(f"  WARNING: {n_unknown} cells use characters outside the class map "
              f"({', '.join(bad)}) - treated as missing")
    states_used = sorted(set(np.unique(codes).tolist()) - {MISS})
    arity = np.array([len(set(np.unique(codes[:, j]).tolist()) - {MISS})
                      for j in range(n_pos)])
    print(f"  states in use: {[style.STATE_NAMES[s] for s in states_used]}"
          f"   arity {arity.min()}-{arity.max()} per position")

    # --- 3. per-position class probabilities (the node priors) --------------
    probs = np.zeros((n_pos, N_STATES))
    for j in range(n_pos):
        col = codes[:, j][codes[:, j] != MISS]
        probs[j] = np.bincount(col, minlength=N_STATES)[:N_STATES] / max(col.size, 1)
    # Shannon entropy of each position's class distribution, and the effective
    # number of classes it uses (2^entropy, max 7). A position with eff_states
    # near 1 is essentially invariant and cannot coordinate with anything.
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(probs > 0, probs * np.log2(probs), 0.0), axis=1)
    eff_states = 2 ** ent

    # --- 4. mutual information ----------------------------------------------
    mi = mi_matrix(codes)
    iu = np.triu_indices(n_pos, 1)
    vals = mi[iu]
    floor_mean, floor_p99 = null_floor(codes)
    strong = vals > mi_threshold
    print(f"  {len(vals):,} pairs | median MI {np.median(vals):.3f} | "
          f"max {vals.max():.3f} | shuffle floor {floor_mean:.3f}")
    print(f"  strong pairs (MI > {mi_threshold:g}): {int(strong.sum()):,} "
          f"({100 * strong.mean():.2f}%)")
    if floor_mean >= mi_threshold:
        print("  WARNING: the shuffle floor is at or above the strong-pair threshold. "
              "With this few sequences the threshold is not meaningful - raise "
              "--mi-threshold above the floor.")

    si, sj = iu[0][strong], iu[1][strong]
    order = np.argsort(mi[si, sj])[::-1]
    si, sj = si[order], sj[order]
    resid = np.array([mi_residue_only(codes[:, i], codes[:, j]) for i, j in zip(si, sj)])

    strong_tbl = pd.DataFrame({
        "pos_i": [names[i] for i in si],
        "pos_j": [names[j] for j in sj],
        # separation in ORIGINAL alignment columns (not in kept-position index),
        # so it means the same thing here as it does in step 3
        "aln_distance": np.abs(kept_index[si] - kept_index[sj]),
        "MI": mi[si, sj].round(4),
        "MI_residue_only": np.round(resid, 4),
    })

    # --- 5. figures ----------------------------------------------------------
    _fig_arity(figdir, pos.loc[mask, "n_residue_types"].to_numpy(), arity, quiet)
    _fig_class_composition(figdir, probs, names, quiet)
    _fig_mi_distribution(figdir, vals, mi_threshold, floor_mean, floor_p99, quiet)
    _fig_mi_heatmap(figdir, mi, names, quiet)
    if len(si):
        _fig_full_vs_residue(figdir, mi[si, sj], resid, mi_threshold, quiet)

    # One strongly linked pair and one independent pair, chosen from the data.
    # The independent pair is drawn only from genuinely variable positions - an
    # almost-invariant position is trivially independent of everything and makes
    # a useless comparison.
    variable = np.where(eff_states >= 2.5)[0]
    if len(variable) < 2:
        variable = np.where(arity >= 3)[0]
    top_i, top_j = np.unravel_index(np.argmax(mi), mi.shape)
    examples = [("Linked", int(top_i), int(top_j))]
    if len(variable) >= 2:
        vm = mi[np.ix_(variable, variable)] + np.eye(len(variable)) * 1e9
        li, lj = np.unravel_index(np.argmin(vm), vm.shape)
        examples.append(("Independent", int(variable[li]), int(variable[lj])))
    _fig_example_pair(figdir, codes, names, examples, mi, quiet)

    # --- 6. save tables ------------------------------------------------------
    binned = pd.DataFrame(np.where(codes == MISS, -1, codes), index=ids, columns=names)
    binned.index.name = "sequence_id"
    binned.to_csv(outdir / f"binned_{tag}.csv")
    # BNOmics wants variables only: position headers, no id column
    binned.to_csv(outdir / f"bnomics_input_{tag}.csv", index=False)

    cpt = pd.DataFrame(probs.round(4), columns=[f"P_{n}" for n in style.STATE_NAMES])
    cpt.insert(0, "position", names)
    cpt["arity"] = arity
    cpt["entropy"] = ent.round(4)
    cpt["eff_states"] = eff_states.round(2)
    cpt.to_csv(outdir / f"state_probs_{tag}.csv", index=False)

    pd.DataFrame(mi.round(5), index=names, columns=names).to_csv(outdir / f"mi_{tag}.csv")
    strong_tbl.to_csv(outdir / f"mi_strong_{tag}.csv", index=False)

    n_survive = int(np.nansum(resid > mi_threshold)) if len(resid) else 0
    summary = {
        "n_seq": n_seq,
        "n_positions": n_pos,
        "n_pairs": len(vals),
        "states_used": len(states_used),
        "mean_MI": round(float(vals.mean()), 4),
        "median_MI": round(float(np.median(vals)), 4),
        "max_MI": round(float(vals.max()), 4),
        "mi_threshold": mi_threshold,
        "n_strong": int(strong.sum()),
        "pct_strong": round(100 * float(strong.mean()), 3),
        "null_floor_mean": round(floor_mean, 4),
        "null_floor_p99": round(floor_p99, 4),
        "mean_MI_strong_full": round(float(np.mean(mi[si, sj])), 4) if len(si) else None,
        "mean_MI_strong_residue_only": (round(float(np.nanmean(resid)), 4)
                                        if len(resid) else None),
        "n_strong_surviving_gap_removal": n_survive,
    }
    pd.DataFrame([summary]).to_csv(outdir / f"mi_summary_{tag}.csv", index=False)

    outputs = [p.name for p in outdir.iterdir() if p.is_file()] + \
              [f"figures/{p.name}" for p in figdir.iterdir()]
    write_manifest(outdir, "step2_binning", [fasta_path, stats_path],
                   {"max_gap": max_gap, "mi_threshold": mi_threshold,
                    "n_states": N_STATES, "class_map": "6 classes + gap"},
                   summary, outputs, version)
    print(f"  wrote {outdir}\n")
    return summary
