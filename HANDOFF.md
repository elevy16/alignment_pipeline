# HANDOFF — alignment_pipeline

Everything needed to run, understand, extend or debug this pipeline after I leave.

`README.md` is the short version (what it does, one worked example). **This file is
the long version**: every design decision, every output file, what the numbers from
the bundled run actually mean, and what I would do next.

- [1. What this is and where it came from](#1-what-this-is-and-where-it-came-from)
- [2. Running it from scratch](#2-running-it-from-scratch)
- [3. The data](#3-the-data)
- [4. Step 1 — gap analysis and filtering](#4-step-1--gap-analysis-and-filtering)
- [5. Step 2 — binning and mutual information](#5-step-2--binning-and-mutual-information)
- [6. Step 3 — network analysis](#6-step-3--network-analysis)
- [7. The results in this repo](#7-the-results-in-this-repo)
- [8. Design decisions and the traps](#8-design-decisions-and-the-traps)
- [9. Extending it](#9-extending-it)
- [10. Troubleshooting](#10-troubleshooting)

---

## 1. What this is and where it came from

This pipeline is the three exploratory notebooks —
`step1_alignment_analysis.ipynb`, `step2_arity_binning.ipynb`,
`step3_network_analysis.ipynb` — turned into code that runs unattended, on any
alignment, with one command.

Two things changed in the conversion:

| notebooks | this pipeline |
|---|---|
| read a **wide CSV** (`master_array.csv`) whose header row named every column, e.g. `TM3 3x50` | reads an **aligned FASTA**, and names columns `aln001 … alnNNN` from their position in the input |
| carried a **ladder of four cutoffs** (0, 0.005, 0.06, 0.5) through every analysis | runs **one cutoff per invocation**, `--max-gap`, default `0.005` (the 0.5% cutoff) |
| GPCRdb region labels (TM1, ICL1, …) drove the region plots | a plain FASTA has no region annotation, so "by region" became **"by block of the alignment"** |
| conserved-position check used the Ballesteros–Weinstein `x50` anchors, which need the region labels | the check is now a **consensus motif scan** — the same idea, from the sequence alone |

Everything else — the gap statistics, the Otsu/k-means cutoff check, the 6-class
binning, mutual information, the shuffle floor, the residue-only MI comparison,
degree and weighted degree, the hub shortlist, the variability sanity check — is
the notebook logic, reorganised.

### Coverage map: notebook section → pipeline

Section by section, so you can see exactly what carried over and what could not.

**`step1_alignment_analysis.ipynb`**

| notebook section | in the pipeline |
|---|---|
| §1 load the data | `read_fasta` — FASTA instead of wide CSV |
| §1 parse region from column names | **N/A** — a FASTA has no region labels. Columns are named `alnNNN` by position instead. |
| §2 cell composition (`residue` / `_` / `-`) | `cell_composition.png`, per-column `dash_frac` / `underscore_frac` in `position_stats.csv` |
| §2 amino-acid usage sanity check | `amino_acid_usage.png` |
| §2 the alignment at a glance | `alignment_map.png` |
| §3 per-position gap analysis | `position_stats.csv` — all of it: gap fraction, occupancy, distinct residues, top residue, conservation |
| §4 gaps along the receptor | `gap_along_alignment.png` (no region shading) |
| §4 bimodal distribution, survivors per cutoff | `gap_distribution.png`, `positions_kept_curve.png`, `cutoff_curve.csv` |
| §5 cutoffs from the distribution (Otsu, k-means) | `otsu_curve`, `kmeans_1d` — reported in the run, in `manifest.json`, and drawn on `gap_distribution.png` (all 3 panels, including Otsu's objective) |
| §5 the four-rung ladder table | **replaced** by `cutoff_curve.csv` — 251 candidate cutoffs instead of 4, and `--max-gap` picks one |
| §6 region view — which regions survive | **N/A** — no region labels |
| §7 sequence completeness / junk rows | `sequence_stats.csv`, `sequence_occupancy.png`, and `--min-seq-occupancy` to act on it |
| §8 save the matrix + stats | filtered FASTA, `position_stats.csv`, `cutoff_curve.csv` |
| §9 `_` vs `-` split, by region | **partial** — the split is in `cell_composition.png` and per column in `position_stats.csv`; the *by-region* breakdown is N/A |
| §10 conservation & entropy | `entropy` in `position_stats.csv`, `conservation_summary.csv`, `conservation_entropy.png` (kept vs dropped, the single-cutoff version of the ladder comparison) |
| §10 spurious-conservation scatter | `conservation_vs_occupancy.png` |
| §10 `x50` anchor validation | **replaced** by the consensus motif scan in `consensus.txt` — same job (does known biology fall out?), done from sequence alone |

**`step2_arity_binning.ipynb`**

| notebook section | in the pipeline |
|---|---|
| §1 the 6-class + gap binning scheme | `CLASS` in `step2_binning.py` — identical, including the Cys and His calls |
| §2 load and slice the four cutoffs | one cutoff per run; columns selected via Step 1's `kept` flag |
| §3 arity / CPT / MI helpers | `arity`, `cpt`, `mi_pair`, `mi_matrix` — `mi_matrix` is vectorised, with `mi_pair` kept as the reference and a test asserting they agree |
| §4 arity before vs after binning | `arity_before_after.png` |
| §5 marginal CPT + binned matrix per cutoff | `state_probs_*.csv`, `binned_*.csv` |
| §5 BNOmics input (no `sequence_id`) | `bnomics_input_*.csv` |
| §5 class composition by region | `class_composition.png` — per position and overall, instead of per region |
| §6 do the `x50` anchors land in the right class? | **N/A** — needs `x50` labels; the Step 1 motif scan covers the same role |
| §7 MI per cutoff + shuffle floor | `mi_*.csv`, `mi_strong_*.csv`, `mi_summary_*.csv`, `null_floor`, `mi_distribution.png` |
| §7 strong-pair share across cutoffs | **N/A** at one cutoff — the number is `pct_strong` in `mi_summary_*.csv`; run several `--outdir`s to compare |
| §8 does coordination survive gap removal | `mi_residue_only`, `MI_residue_only` column, `mi_full_vs_residue_only.png` |
| §9 concrete linked vs independent example | `example_pairs.png` — the pairs are now **chosen from the data** (strongest, and the weakest among genuinely variable positions) rather than hard-coded |
| — | `mi_heatmap.png` is **new** — the whole MI matrix at a glance |

**`step3_network_analysis.ipynb`**

| notebook section | in the pipeline |
|---|---|
| §1 load the BNOmics `.dot` | `read_dot` — same regex, same "keep disconnected nodes" behaviour |
| §2 degree metrics per position | `node_degrees.csv` — parents, children, connections, weighted degree |
| §3 hub profile across the receptor | `hub_profile.png` — along the alignment rather than by region |
| §4 which regions carry the coordination | `segment_summary.csv`, `coordination_by_segment.png` — **blocks of the alignment** instead of regions |
| §5 top hubs for the mutation lookup | `hub_shortlist.csv` |
| §6 how variable are the hubs | `entropy` / `eff_states` in `node_degrees.csv`, `hub_variability.png` |
| §7 strongest pairs, with MI and `hub_hub` | `top_edges.csv`, `top_edges.png` |
| — | building the network **from MI** when no `.dot` exists is **new**, so the pipeline runs end to end without BNOmics |
| — | `network.png` and `network.dot` are **new** |

Everything marked N/A needs GPCRdb region or Ballesteros–Weinstein labels, which
a plain FASTA does not carry. If a column → region mapping ever becomes
available for these sequences, see [§9](#9-extending-it) for where it plugs in.

**The pipeline reproduces the earlier numbers exactly.** On
`class_II_OR_fixed.fasta` it keeps 254 / 280 / 303 / 313 columns at cutoffs
0 / 0.005 / 0.06 / 0.5, which matches the earlier run on the same file
column-for-column.

### Why filter by gaps at all

A multiple-sequence alignment inserts gap columns wherever any sequence has an
insertion, so most columns end up mostly empty. Two problems follow:

1. **Spurious conservation.** A column occupied by 5 of 334 sequences looks
   perfectly conserved if those 5 agree. It is not conserved; it is nearly absent.
2. **Nothing to measure.** Coevolution between two positions is estimated from
   sequences that have a residue at *both*. If either column is mostly gaps,
   there is almost no data behind the estimate.

Filtering on gap fraction removes both problems before any statistics are
computed. That is why it is Step 1.

---

## 2. Running it from scratch

### Requirements

Python 3.9 or newer and four standard scientific packages
(`numpy`, `pandas`, `matplotlib`, `networkx`). Nothing is compiled, nothing is
downloaded at run time, and no internet access is needed.

### Install

```bash
cd alignment_pipeline

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run

```bash
python3 run_pipeline.py
```

That is the whole thing: `data/class_II_OR_fixed.fasta` at a 0.5% gap cutoff,
into `results/`. It takes a few seconds and prints a running commentary. When it
finishes, `results/` holds 3 folders, 20 data files (CSV/FASTA/text/dot), 20 PNGs
and 3 `manifest.json` provenance files.

### Check it works

```bash
pip install pytest
python3 -m pytest -q                 # expect: 26 passed
```

The tests use `examples/example_alignment.fasta` — a synthetic alignment with a
coevolving pair planted in it — so they need no real data and prove the pipeline
finds a signal it was never told about. Run these first if anything looks wrong;
they will localise the problem faster than reading output.

### Other things you might run

```bash
# a different alignment
python3 run_pipeline.py --fasta /path/to/my.fasta --outdir my_results

# a looser cutoff (keep columns up to 50% gapped)
python3 run_pipeline.py --max-gap 0.5 --outdir results_occ50

# only re-do step 3, using a real Bayesian network
python3 run_pipeline.py --steps 3 --dot path/to/graphout.dot

# also drop sequences that are less than 50% filled
python3 run_pipeline.py --min-seq-occupancy 0.5

# see every option
python3 run_pipeline.py --help
```

**Use one `--outdir` per configuration.** Runs into different `--outdir`s are
fully independent. Runs into the *same* `--outdir` at different `--max-gap`
values only partly coexist: Step 2's files carry the cutoff in their names
(`mi_maxgap0p005.csv`), but Step 1's `position_stats.csv` and all of Step 3's
files do not, so they are overwritten. Each folder's `manifest.json` always says
which parameters produced what is currently in it.

---

## 3. The data

`data/class_II_OR_fixed.fasta` — **334 human olfactory receptor sequences, 466
alignment columns**, already aligned. This is the file the pipeline is set up to
run on by default.

Headers look like `>|hOR1A1|/1-309`: the receptor name between pipes, then the
residue range of the original unaligned sequence. The pipeline uses the header
only as a sequence id; it does not parse it.

Gap characters recognised: `-`, `_`, `.`, `~`. This file uses only `-`. The `_`
character appears in GPCRdb CSV exports, where it means "this position does not
apply to this receptor" as opposed to `-` meaning "a residue was deleted here".
Both count as empty; Step 1 reports them separately in case the distinction
matters for your input.

Non-standard residue codes (`X` unknown, `B`/`Z` ambiguous, `U`, `O`, `*`) count
as **present** for occupancy but are excluded from identity statistics
(conservation, entropy, distinct-residue counts) and are binned into the gap
state in Step 2. This alignment contains none.

**A caveat worth carrying forward:** these sequences are all human ORs and share
deep evolutionary history. Some of the coordination the pipeline finds will be
family structure rather than functional coupling — two positions can look coupled
simply because the receptors carrying one variant are close relatives. The
pipeline does not correct for this. A previous run using OR family labels
estimated that roughly a third of the signal in this set is family-explained,
which is *low* compared with other sets I worked on, but not zero. See
[§9](#9-extending-it).

---

## 4. Step 1 — gap analysis and filtering

**Code:** `pipeline/step1_filter.py` · **Output:** `results/step1_filter/`

### What it does

1. Reads the FASTA and checks it really is an alignment (every sequence the same
   length; duplicate ids rejected).
2. Classifies every cell as residue, `-` gap, or `_` not-applicable.
3. Per **sequence**: occupancy — the fraction of columns carrying a residue.
   This is the "are there junk rows?" check.
4. Per **column**: gap fraction, occupancy, how many distinct residues appear,
   the most common residue and its frequency (conservation), and Shannon entropy.
5. Asks the data where a cutoff would go, via **Otsu's method** and **1-D
   k-means** — a check on the cutoff you chose, not a replacement for it.
6. Applies `--max-gap` and writes the filtered alignment.
7. Builds the consensus sequence and scans it for known motifs, as a parsing
   sanity check.

### The cutoff

A column is kept when `gap_fraction <= max_gap`. With 334 sequences and
`--max-gap 0.005`, that allows `floor(0.005 × 334) = 1` gapped sequence per
column — so the kept columns are the ones present in **at least 333 of 334
sequences**.

Being explicit about that integer matters: at this cutoff the effective gap
fraction is 1/334 = 0.003, not 0.005. Step 1 prints the number of gaps allowed,
and `manifest.json` records it as `max_gaps_allowed`.

### Output files

| file | what is in it |
|---|---|
| `position_stats.csv` | **one row per original column** — `aln_index`, `column`, `gap_frac`, `occupancy`, `dash_frac`, `underscore_frac`, `n_residue_types`, `top_residue`, `conservation`, `entropy`, `n_nonstandard`, `kept`. The `kept` flag is what Step 2 reads. Start here for any "why was this column dropped?" question. |
| `sequence_stats.csv` | one row per sequence — residues, empties, occupancy |
| `cutoff_curve.csv` | columns surviving each of 251 candidate cutoffs from 0 to 1 — the data behind the cutoff curve figure. Use it to see how sensitive your column count is to the cutoff. |
| `conserved_positions.csv` | the 30 most conserved kept columns |
| `conservation_summary.csv` | mean/median conservation, entropy and occupancy for the **kept**, **dropped** and **all** sets — the one-glance check that the cutoff did what it was meant to |
| `consensus.txt` | the consensus residue per column, wrapped 60 to a line, plus the motif scan result |
| `class_II_OR_fixed_filtered_maxgap0p005.fasta` | the filtered alignment — **an output to look at, not an input to Step 2** (see [§8](#8-design-decisions-and-the-traps)) |
| `manifest.json` | input checksum, parameters, headline results, the exact command |

### Figures

| figure | what to look for |
|---|---|
| `cell_composition.png` | how much of the alignment is residue vs gap overall |
| `amino_acid_usage.png` | should look like a normal amino-acid distribution; if it does not, the file was parsed wrong |
| `alignment_map.png` | the whole alignment as one picture. Vertical blocks of colour = regions all sequences share; orange stripes = insertion columns. This is the fastest way to see whether an alignment is sane. |
| `gap_along_alignment.png` | gap fraction column by column, with the cutoff drawn on it |
| `gap_distribution.png` | three panels: the histogram the cutoff sits on with Otsu and k-means marked, a zoom on the filled end, and Otsu's objective itself — a flat-topped curve means many thresholds separate the clumps equally well, a sharp peak means the split is well defined |
| `conservation_entropy.png` | conservation and entropy of the **kept** columns against the **dropped** ones. The dropped set spikes at conservation 1.0 / entropy 0 — that is the spurious "perfect conservation" of columns only a handful of sequences occupy. The kept set does not. This is the picture that justifies filtering first. |
| `positions_kept_curve.png` | columns kept as the cutoff loosens — the flat stretches are where the choice is robust |
| `sequence_occupancy.png` | if this has a left tail, some sequences are junk and `--min-seq-occupancy` is worth using |
| `conservation_vs_occupancy.png` | the spurious-conservation picture: the near-empty columns on the left with fake 100% conservation, and the cutoff line sitting to their right |

### What this step found on the olfactory data

```
334 sequences x 466 columns
cells: 67.4% residue, 32.6% '-' gap, 0.0% '_' not-applicable
gap distribution: k-means centres 0.010 / 0.972 (separation 0.96), valley 0.49, Otsu 0.47
cutoff 0.005 (1 gap allowed in 334 sequences) -> keep 280 of 466 columns, drop 186
```

- **The distribution is sharply bimodal** — cluster centres at 0.01 and 0.97,
  separation 0.96. Columns are either nearly full or nearly empty; very few sit
  in between. That is what makes gap filtering a clean operation on this data
  rather than an arbitrary one.
- **Otsu (0.47) and k-means (0.49) both land near 0.5**, in the empty valley.
  That is where pure statistics would draw a single line. The 0.5% cutoff used
  here is far stricter *on purpose* — it answers a different question ("which
  positions are essentially universal?") rather than "where do the two clumps
  divide?".
- **No junk sequences.** Every sequence occupies 64–77% of columns (median 67%),
  so nothing needed dropping row-wise. Cleaning here is purely column-wise.
- **Filtering did what it is supposed to.** Of the 186 dropped columns, 51 are
  100% gaps (no residue at all), and the 135 that do have residues pile up at
  conservation 1.0 / entropy 0 — a column occupied by two sequences that happen
  to agree. The kept columns show no such spike. Mean conservation is 0.54 kept
  vs 0.51 dropped, but the *shape* in `conservation_entropy.png` is the real
  story, not the means.
- **The motif scan passed.** The consensus contains `MAYDRY` at columns 162–167
  and `NPLIY` at 380–384 — the D[E]RY and NPxxY motifs, the two textbook class A
  GPCR landmarks. Nothing told the pipeline to look there; they fall out of the
  per-column conservation scores. If the FASTA had been parsed wrongly — columns
  misaligned, sequences truncated — these would be scattered, not contiguous and
  in the right order. **This is the single most valuable check in Step 1.**

---

## 5. Step 2 — binning and mutual information

**Code:** `pipeline/step2_binning.py` · **Output:** `results/step2_binning/`

### The binning scheme

| code | class | amino acids | shared property |
|---|---|---|---|
| 1 | aliphatic / nonpolar | A V L I M | hydrophobic — pack the membrane core and helix interior |
| 2 | aromatic | F W Y | large flat rings — π-stacking onto ligands |
| 3 | polar (uncharged) | S T N Q C | hydrogen bonding |
| 4 | + charge (basic) | K R H | salt bridges, bind negative partners |
| 5 | − charge (acidic) | D E | the negative half of those salt bridges |
| 6 | special / structural | G P | Gly flexes (hinges), Pro kinks helices |
| 0 | gap | `-` `_` `.` `~` and `X` `B` `Z` `U` `O` `*` | no usable residue |

Two judgment calls, stated openly because both are conventions rather than facts:
**Cys is grouped with polar** (it is polar and H-bonding) rather than split out
for its disulfide chemistry, and **His is grouped with +charge** (it is weakly
basic, and only partly protonated at physiological pH). Change them in
`CLASS` at the top of `step2_binning.py` if your question needs different groups
— nothing else depends on the specific grouping.

**Why bin at all.** Two reasons, and the second is the load-bearing one:

1. Swapping an amino acid within a class usually preserves structure and
   function, so the classes keep the meaningful variation and discard noise.
2. A Bayesian network node with `k` states and `p` parents needs a table of
   `k^(p+1)` probabilities. With 20 letters and 2 parents that is 8,000 numbers
   to estimate from 334 sequences — hopeless. With 7 states it is 343 — feasible.

### Mutual information

For each pair of positions, MI is one number in bits: 0 when the two are
independent, larger as knowing one tells you more about the other. It is
symmetric, and it catches any kind of dependence, not just linear correlation.

It is computed here in a vectorised way — the joint counts for a given pair of
states across *all* position pairs is one matrix product, so the whole 280×280
matrix costs 57 matrix products rather than 39,060 Python loop iterations. Rows
where either position is missing are excluded pair by pair. There is a slow
reference implementation (`mi_pair`) alongside it, and a test asserts the two
agree to 1e-9 — if you ever modify `mi_matrix`, that test is your safety net.

### Three checks that come with it

1. **The shuffle floor** (`null_floor`). MI estimated from a finite sample is
   biased upward: two genuinely independent columns still score above zero, and
   the bias grows as the sample shrinks. Shuffling one column of a pair destroys
   any real relationship, so whatever MI remains is that bias. Here the floor is
   **0.024 bits** (99th percentile 0.075) against a 0.2 threshold — comfortable.
   **If the floor ever approaches your threshold, the threshold is meaningless**
   and Step 2 prints a warning saying so. That happens with small alignments; try
   the example file with only 40 sequences and you will see it fire.
2. **Residue-only MI.** Each strong pair is recomputed using only the sequences
   where *both* positions carry a real residue. This throws away all gap
   information, so what is left is pure residue-class coevolution. If a pair's MI
   collapses, its "coordination" was really two positions being deleted together.
3. **Effective states.** `2^entropy` per position — how many classes a position
   really uses. A position stuck on one class cannot be coordinated with
   anything, so this is what makes a hub claim believable in Step 3.

### Output files

| file | what is in it |
|---|---|
| `binned_maxgap0p005.csv` | the alignment as class codes, with sequence ids and `alnNNN` headers — the human-readable copy |
| `bnomics_input_maxgap0p005.csv` | the same matrix with **no id column** — variables only, which is what BNOmics expects |
| `state_probs_maxgap0p005.csv` | per position: probability of each of the 7 classes, plus `arity`, `entropy`, `eff_states`. These are the node priors of a Bayesian network — a node with no parents has exactly this table. |
| `mi_maxgap0p005.csv` | the full 280 × 280 MI matrix, labelled with position names |
| `mi_strong_maxgap0p005.csv` | pairs above the threshold, strongest first, with `MI_residue_only` beside `MI` |
| `mi_summary_maxgap0p005.csv` | one row: every headline number from this step |
| `manifest.json` | provenance |

### Figures

| figure | what to look for |
|---|---|
| `arity_before_after.png` | the 20-letter alphabet collapsing to 7 states — binning caps node cardinality |
| `class_composition.png` | the class make-up of every kept position, plus the average |
| `mi_distribution.png` | the MI histogram with the shuffle floor and threshold drawn on it. **The gap between the floor and the threshold is how much room your signal has.** |
| `mi_heatmap.png` | the whole MI matrix — bright off-diagonal blocks are coupled stretches |
| `mi_full_vs_residue_only.png` | strong pairs, MI with gaps against MI without. Points on the diagonal are real residue coevolution; points falling toward the x-axis were carried by shared gaps. |
| `example_pairs.png` | the concrete version: one linked pair and one independent pair, showing how the class distribution at the second position shifts (or does not) with the first |

### What this step found

```
334 sequences x 280 kept positions (aln031 ... aln399, original numbering)
39,060 pairs | median MI 0.033 | max 0.551 | shuffle floor 0.024
strong pairs (MI > 0.2): 196 (0.50%)
```

- **196 of 39,060 pairs clear 0.2 bits** — half a percent. Coordination is
  specific, not diffuse; the great majority of position pairs are independent.
- **The strongest pair is `aln208`–`aln336` at 0.55 bits.** They are 128 columns
  apart in sequence, so this is not a neighbour effect.
- **Gaps are not driving it.** Mean MI over strong pairs is 0.250 with gaps and
  0.247 on residue-only rows, and 183 of 196 pairs stay above 0.2 when gaps are
  removed entirely. **This is expected at a 0.5% cutoff and is close to a
  formality here** — a column can have at most one gap, so there is almost no gap
  information available to inflate anything. The check earns its keep at loose
  cutoffs: rerun with `--max-gap 0.5` and the two numbers separate.
- **Median MI (0.033) sits just above the shuffle floor (0.024).** That is the
  expected picture: most pairs are noise, and the interesting ones are far out in
  the tail.

---

## 6. Step 3 — network analysis

**Code:** `pipeline/step3_network.py` · **Output:** `results/step3_network/`

### Where the network comes from

**Default: from Step 2's mutual information.** Every pair above `--mi-threshold`
becomes an edge weighted by its MI, capped at `--max-edges` (default 4 × the
number of positions) so the picture stays readable. The run prints how many pairs
were dropped by the cap, if any.

**Preferred: a real Bayesian network,** via `--dot`. BNOmics/BaNDyT learns the
structure and writes a Graphviz file whose edges look like
`"parent" -> "child" [style=bold, label="0.0897"]`, where the label is the edge
score. Step 3 parses those directly.

**The difference matters.** MI is *pairwise*: if position A drives both B and C,
then B and C will show high MI with each other even though nothing connects them.
A Bayesian network conditions on the other parents and can tell those apart. So:

> The MI network is a fast, honest preview of **where** the coordination sits. It
> is not a claim about which couplings are direct. Rerun with `--dot` when the
> BNOmics job finishes.

`manifest.json` records which source was used, in the `network_source` field, so
you never have to guess which kind of network a result folder holds.

### Running BNOmics

Step 3 writes `results/step3_network/bnomics_job/` containing `input.csv` (the
binned matrix, variables only) and `submitbn.py`. On a machine with bnomics
installed:

```bash
cd results/step3_network/bnomics_job
# edit BNOMICS_PATH at the top of submitbn.py to point at your checkout
python3 submitbn.py input.csv          # writes graphout.dot and graphout.pdf
```

Then feed the result back in:

```bash
python3 run_pipeline.py --steps 3 --dot results/step3_network/bnomics_job/graphout.dot
```

Practical notes from doing this before: the run takes **hours**, not minutes
(50 restarts over a few hundred variables); memory sat around 360 MB for a
comparable job, nowhere near a limit; watch progress with `tail run.log`; and the
compiled `cMU` scoring function only exists if `make` was run in the bnomics
checkout — fall back to `"MU"` in `submitbn.py` if the import complains.

### The metrics

- **connections** — how many edges touch a position (undirected degree).
- **weighted degree** — the sum of those edges' scores. This is the headline
  ranking: it rewards a position that is coupled *strongly* to many others, not
  just one that has many weak links.
- **parents / children** — only when the network came from a `.dot`. Reported,
  but **do not lean on them**: a Bayesian network's edge directions are not
  uniquely determined by the data — several orientations can score identically —
  so direction is the least trustworthy thing in the output. Every headline
  number here is deliberately undirected.
- **by segment** — the alignment split into `--n-segments` contiguous blocks,
  with weighted degree summed per block. This is the stand-in for the notebooks'
  "by region" analysis, which needed GPCRdb region labels that a FASTA does not
  carry.

### Output files

| file | what is in it |
|---|---|
| `node_degrees.csv` | every position: connections, weighted degree, entropy, effective states, arity, segment |
| `hub_shortlist.csv` | the top 15 — the list to take to a mutation database or the literature |
| `top_edges.csv` | every edge, strongest first, with `aln_distance`, the Step 2 `MI`, and `hub_hub` flagging pairs where both ends are hubs |
| `segment_summary.csv` | coordination totalled per block of the alignment |
| `network.dot` | the analysed graph in Graphviz format — open it in any dot viewer, or `dot -Tpdf network.dot -o network.pdf` |
| `bnomics_job/` | `input.csv` + `submitbn.py`, ready to run |
| `manifest.json` | provenance, including `network_source` |

### Figures

| figure | what to look for |
|---|---|
| `hub_profile.png` | weighted degree and connection count along the alignment, top hubs labelled. Coordination should look clustered, not uniform. |
| `coordination_by_segment.png` | which stretch of the alignment carries the coordination |
| `network.png` | the graph itself — node colour is weighted degree, node size is connections, the 12 biggest hubs labelled. Components are laid out separately and tiled so small clusters stay readable. |
| `top_edges.png` | the 20 strongest pairs, named |
| `hub_variability.png` | the sanity check — every hub's effective state count against the median. **A hub with `eff_states` near 1 is a bug, not a finding.** |

### What this step found

```
network from step 2 mutual information (MI > 0.2, capped at 1120 edges)
280 positions, 196 edges (1.4 connections per position on average)
```

Top hubs:

| position | connections | weighted degree | eff_states |
|---|---|---|---|
| `aln208` | 29 | 8.01 | 4.82 |
| `aln336` | 26 | 7.42 | 2.78 |
| `aln149` | 23 | 6.22 | 3.47 |
| `aln252` | 19 | 4.66 | 3.46 |
| `aln285` | 16 | 4.13 | 2.14 |
| `aln212` | 16 | 4.11 | 4.45 |

- **The network is sparse and concentrated.** 208 of 280 positions have **no**
  edges at all; the 196 edges pile onto a few dozen positions. Coordination is a
  property of a small subset, which is the result you want — a network where
  everything connects to everything is measuring redundancy, not coupling.
- **Every hub is genuinely variable.** All 12 top hubs sit above the
  all-position median of 2.09 effective classes (lowest hub 2.14, hub mean 3.47
  against 2.27 overall — 52% of positions fall below even the weakest hub). So
  the hubs are not invariant positions dressed up as coordinated ones. Note the
  flip side, though: **invariant positions cannot appear here by construction.**
  A position that never changes carries no information and so can never couple
  with anything. The famous invariant microswitches are absent by design, not
  because the method missed them — and conversely, "is a hub" is partly "is
  variable", so weighted degree should never be read as an importance ranking on
  its own.
- **Coordination clusters in three blocks** — columns 252–288 (weighted degree
  31.2), 326–362 (18.7) and 141–177 (14.8) carry most of it, while 289–325 and
  104–140 are nearly silent.
- **The couplings are long-range.** Median separation between the two ends of an
  edge is about 75 columns, and only 18 of 196 edges join positions within 4
  columns of each other. So this is not neighbouring-residue autocorrelation.

**What it does not tell you:** whether these couplings are physically close in
3-D, and how much is shared ancestry rather than function. Both are in
[§9](#9-extending-it).

---

## 7. The results in this repo

`results/` holds a complete run of the default configuration
(`data/class_II_OR_fixed.fasta`, `--max-gap 0.005`), committed so you can read
the outputs without running anything.

```
results/
├── step1_filter/     7 files + 9 figures   (280 of 466 columns kept)
├── step2_binning/    6 files + 6 figures   (39,060 pairs, 196 strong)
└── step3_network/    5 files + 5 figures + bnomics_job/   (196 edges)
```

Delete the folder and rerun to regenerate it; the run is deterministic (the one
random element, the shuffle floor, is seeded).

Every step's `manifest.json` records the input file's SHA-256, the parameters,
the headline results, the Python version and the exact command line. If you find
a stray CSV a year from now, the manifest in its folder says what produced it.

---

## 8. Design decisions and the traps

### ⚠️ The renumbering trap — the one that would have silently ruined everything

**FASTA has no header row.** So if you filter an alignment, write it to disk, and
read the filtered file back, the first *surviving* column becomes column 1. On
this data the filter keeps original columns 31, 32, 33, 58… and a reloaded
filtered file would call them `aln001, aln002, aln003, aln004`. Every hub would
then point at the wrong residue, and **nothing in the output would look wrong** —
the numbers would all be plausible.

How this pipeline avoids it: **Step 2 re-reads the original FASTA** and selects
columns using the `kept` flag in Step 1's `position_stats.csv`. It never reads
the filtered FASTA. Position names are assigned once from the input alignment and
carried through unchanged, so `aln208` means the 208th column of the input at
every stage, in every file.

Two guards enforce this: Step 2 refuses to run if the FASTA's column count does
not match what Step 1 recorded (`test_step2_refuses_a_mismatched_alignment`), and
a test asserts the MI matrix's column names are exactly Step 1's kept columns
(`test_step2_uses_original_column_numbering`). **If you refactor, keep both.**

The filtered FASTA is still written, because it is genuinely useful to look at
and to hand to other tools. It is an output, not an intermediate.

### Why one cutoff instead of the notebooks' ladder

The notebooks carried four cutoffs through every analysis to compare them. For a
reusable pipeline that made every function take a list, every output a
dictionary, and every figure a grid. One cutoff per run is simpler, and running
four cutoffs is four commands with four `--outdir`s — which also keeps their
outputs from being confused with each other. The default, `0.005`, is the cutoff
this pipeline was asked for.

### Why the gap is its own state rather than missing data

Every cell needs a value for a Bayesian network, and the *pattern* of insertions
and deletions can itself carry signal — two positions deleted together is a real
observation about those sequences. So gaps get state 0. The consequence is that
MI at a loose cutoff mixes residue coevolution with gap co-occurrence, which is
exactly why the residue-only comparison in Step 2 exists. At the 0.5% default
there is almost no gap information left, so the two agree.

### Why non-standard residues are folded into the gap state

`X`, `B`, `Z`, `U`, `O`, `*` cannot be assigned a physicochemical class. Dropping
those sequences would lose real data; leaving them as a separate state would add
a class that means "we do not know". Folding them into state 0 keeps every cell
valued. They are excluded from Step 1's identity statistics either way, and
Step 1 reports `n_nonstandard` per column so you can see if any column is
affected. This alignment has none.

### Why figures are PNG and matplotlib is headless

`style.py` sets the `Agg` backend at import, so the pipeline never tries to open
a window. It runs the same over SSH, in a cron job, or on a cluster node.

### Why the colours are what they are

`style.py` holds every colour used anywhere. The six class colours are the
Okabe-Ito palette, the standard colourblind-safe set for scientific figures; they
were checked with a palette validator for lightness, chroma, and separation under
deuteranopia/protanopia/tritanopia (worst adjacent pair ΔE 11.0). Classes are
assigned colours **in a fixed order and never cycled**, so a class is the same
colour in every figure of every step. The gap state gets a neutral grey because
it is an absence, not a category. Three of the six sit below 3:1 contrast against
white, which is why every figure using them also carries a legend — identity is
never colour-alone.

---

## 9. Extending it

Roughly in order of how much they would strengthen the result:

1. **Run the real Bayesian network.** Everything is prepared in
   `results/step3_network/bnomics_job/`. The MI network cannot separate direct
   couplings from shared drivers; the BN can. This is the biggest single upgrade
   and needs no new code — just `--dot`.
2. **Test the couplings against a 3-D structure.** Coevolving positions should
   tend to be physically close — that is the principle contact prediction and
   AlphaFold are built on. Map `top_edges.csv` onto an OR structure or model and
   measure Cβ–Cβ distances for the top edges against a random-pair baseline. A
   clear enrichment would be strong independent evidence that the signal is real.
3. **Control for phylogeny.** These 334 sequences are relatives, so some
   coordination is shared ancestry rather than function. Two standard approaches:
   sequence reweighting (down-weight near-identical sequences, e.g. by 80%
   identity clusters), or a group null — recompute MI within each OR family and
   compare with the across-family value. The family labels can be derived from
   the `hORnn` headers. This is the most important *scientific* gap in the current
   output.
4. **Compare cutoffs systematically.** Run several `--max-gap` values into
   separate `--outdir`s and compare `mi_summary_*.csv` across them. If the same
   hubs top the list at 0, 0.005 and 0.06, that is a robustness result worth
   reporting; if they move, the cutoff choice is doing more work than it should.
5. **Look up the hubs.** `hub_shortlist.csv` is the list to take to a mutation
   database or the literature. Positions the network flags that are already known
   to matter for ligand binding or activation would be a direct validation.
6. **Add region labels.** If a mapping from alignment column to structural region
   is available for these receptors, `--n-segments` blocks could be replaced by
   real regions, restoring the notebooks' region plots. The hook is
   `deg["segment"]` in `step3_network.run`.

### Where to make changes

| you want to | edit |
|---|---|
| change the amino-acid classes | `CLASS` at the top of `pipeline/step2_binning.py` |
| add a gap character | `GAP_CHARS` in `pipeline/fasta.py` |
| change colours or plot style | `pipeline/style.py` — everything visual is there |
| add a motif to the sanity scan | `SANITY_MOTIFS` at the top of `pipeline/step1_filter.py` |
| add a command-line option | `parse_args` in `run_pipeline.py`, then thread it to the step's `run()` |
| add a figure | a `_fig_*` function in the relevant step, called from its `run()` |

Each step is a module with one `run()` function that reads files and writes
files. They communicate only through the output directory, which is why
`--steps 3` can rerun on its own.

---

## 10. Troubleshooting

**`sequences are not aligned - lengths range 301-324`**
The input is unaligned sequences, not an alignment. Align it first (MAFFT,
MUSCLE, Clustal Omega) and pass the aligned output.

**`cutoff 0 keeps only 1 column(s) - nothing to analyse`**
The cutoff is too strict for this alignment — with many sequences, almost every
column has at least one gap. Loosen `--max-gap`, and look at
`cutoff_curve.csv` or `positions_kept_curve.png` to pick a value.

**`WARNING: the shuffle floor is at or above the strong-pair threshold`**
There are too few sequences for the MI estimate to be trustworthy at that
threshold. Either raise `--mi-threshold` above the reported floor, or accept that
this alignment cannot support pairwise coevolution analysis. Do not ignore this
one — it means the "strong" pairs may be pure sampling noise.

**`WARNING: N network nodes have no step 2 entry`**
The `.dot` was learned from a different cutoff than the Step 2 files in that
folder. Rerun Step 2 at the cutoff the network was built from, or point `--dot`
at the matching network.

**`... not found - run step 1 first` / `run step 2 first`**
Steps read each other's outputs from `--outdir`. Either run the earlier step or
point `--outdir` at a folder that already has it.

**`NOTE: N further pairs cleared the threshold and were dropped`**
Not an error — the edge cap kept the network drawable. `mi_strong_*.csv` from
Step 2 still has every pair. Raise `--max-edges` if you want them all in the
network.

**The figures look empty or wrong**
Run `python3 -m pytest -q` first. If the tests pass, the pipeline is working and
the problem is in the input — check `alignment_map.png` and
`amino_acid_usage.png`, which show parsing problems immediately.

**A result and its figures disagree**
Check the folder's `manifest.json`. Most likely two runs with different
parameters wrote into the same `--outdir`. Use one output directory per
configuration.
