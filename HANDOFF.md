# Handoff — alignment_pipeline

Notes for running, understanding and extending this pipeline. `README.md` is the
short version; this file covers the details: what each step does, what the output
files are, what the bundled run found, and what I would do next.

- [1. Background](#1-background)
- [2. Running it](#2-running-it)
- [3. The data](#3-the-data)
- [4. Step 1: gap filtering](#4-step-1-gap-filtering)
- [5. Step 2: binning and mutual information](#5-step-2-binning-and-mutual-information)
- [6. Step 3: network analysis](#6-step-3-network-analysis)
- [7. Results in this repo](#7-results-in-this-repo)
- [8. The renumbering trap](#8-the-renumbering-trap)
- [9. Where to go next](#9-where-to-go-next)
- [10. Troubleshooting](#10-troubleshooting)

---

## 1. Background

This pipeline started as three exploratory notebooks (gap analysis, amino-acid
binning, network analysis) and was turned into code that runs on any aligned FASTA
with one command. Two things changed along the way:

- The notebooks read a wide CSV with named columns (GPCRdb positions like
  `TM3 3x50`). A FASTA has no column names, so columns are now called
  `aln001 ... alnNNN` after their position in the input file.
- The notebooks compared four gap cutoffs side by side. The pipeline runs one
  cutoff per command (`--max-gap`, default 0.005). To compare cutoffs, run it
  several times with a different `--outdir` each time.

Because there are no region labels in a FASTA, the notebooks' "by region" plots
are now "by block of the alignment" (`--n-segments`). The check against known
conserved motifs (the `x50` positions) is now a motif scan of the consensus
sequence.

**Why filter by gaps at all.** Most columns in a multiple-sequence alignment are
mostly gaps. A column that only 5 of 334 sequences occupy looks perfectly
conserved if those 5 agree, but it is really just nearly empty. Also, coevolution
between two positions can only be estimated from sequences that have a residue at
both, so a mostly-empty column has almost no data behind it. Filtering first
removes both problems.

---

## 2. Running it

Needs Python 3.9+ and `numpy`, `pandas`, `matplotlib`, `networkx`. No internet
access is needed at run time.

```bash
cd alignment_pipeline
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python3 run_pipeline.py              # bundled data, default cutoff, into results/
```

Check that it works (these tests use a small synthetic alignment, no real data):

```bash
pip install pytest
python3 -m pytest -q
```

Other things you might run:

```bash
# a different alignment
python3 run_pipeline.py --fasta /path/to/my.fasta --outdir my_results

# filtering only
python3 run_pipeline.py --fasta /path/to/my.fasta --steps 1 --outdir my_results

# a looser cutoff
python3 run_pipeline.py --max-gap 0.5 --outdir results_occ50

# re-do step 3 using a real Bayesian network
python3 run_pipeline.py --steps 3 --dot path/to/graphout.dot

# also drop sequences that are less than 50% filled
python3 run_pipeline.py --min-seq-occupancy 0.5

# all options
python3 run_pipeline.py --help
```

**Use one `--outdir` per configuration.** Step 2's files have the cutoff in their
names, but Step 1's `position_stats.csv` and all of Step 3's files do not, so
running two cutoffs into the same folder overwrites some of them. Each folder's
`manifest.json` records which parameters produced what is in it.

---

## 3. The data

`data/class_II_OR_fixed.fasta` has 334 human olfactory receptor sequences and 466
alignment columns, already aligned. It is the default input.

Headers look like `>|hOR1A1|/1-309`: the receptor name, then the residue range of
the original sequence. The pipeline only uses the header as an id.

Gap characters recognised: `-`, `_`, `.`, `~`. This file only uses `-`. Both
count as empty; Step 1 reports `-` and `_` separately in case the difference
matters for your input. Non-standard residue codes (`X`, `B`, `Z`, `U`, `O`, `*`)
count as present for occupancy but are left out of conservation and entropy, and
go into the gap state in Step 2. This alignment has none.

**A caveat.** These sequences are all human ORs and share a lot of evolutionary
history. Some of the coordination the pipeline finds will be family structure, not
function: two positions can look coupled just because the receptors carrying one
variant are close relatives. The pipeline does not correct for this. An earlier run
using OR family labels suggested roughly a third of the signal in this set is
explained by family, which is low compared with other sets I looked at, but not
zero.

---

## 4. Step 1: gap filtering

Code: `pipeline/step1_filter.py`. Output: `results/step1_filter/`.

What it does:

1. Reads the FASTA and checks it is a real alignment (all sequences the same
   length, no duplicate ids).
2. For each sequence, works out how much of it is filled (to spot junk rows).
3. For each column, works out the gap fraction, the number of distinct residues,
   the most common residue and how common it is (conservation), and entropy.
4. Reports where Otsu's method and 1-D k-means would put a cutoff, as a check on
   the one you chose.
5. Applies `--max-gap` and writes the filtered alignment.
6. Builds a consensus sequence and looks for known GPCR motifs in it, as a check
   that the file was read correctly.

**The cutoff.** A column is kept when its gap fraction is at most `--max-gap`.
With 334 sequences and 0.005, that allows `floor(0.005 x 334) = 1` gapped sequence
per column, so kept columns are present in at least 333 of 334 sequences. The
effective cutoff is therefore 1/334 = 0.003. Step 1 prints the number of gaps
allowed, and `manifest.json` records it as `max_gaps_allowed`.

**Main output files** (in `results/step1_filter/`):

| file | contents |
|---|---|
| `position_stats.csv` | one row per original column: gap fraction, occupancy, conservation, entropy, and a `kept` flag. Start here for "why was this column dropped?" |
| `class_II_OR_fixed_filtered_maxgap0p005.fasta` | the filtered alignment (an output to look at, not an input to Step 2; see section 8) |
| `sequence_stats.csv` | one row per sequence, with its occupancy |
| `cutoff_curve.csv` | columns kept at 251 candidate cutoffs from 0 to 1 |
| `conservation_summary.csv` | conservation and entropy for kept vs dropped columns |
| `consensus.txt` | consensus residue per column, plus the motif check |
| `manifest.json` | input checksum, parameters, headline results, exact command |

The `figures/` folder has nine plots. The most useful are `alignment_map.png` (the
whole alignment in one picture, good for spotting a badly parsed file),
`gap_distribution.png` (where the cutoff sits relative to the data) and
`conservation_entropy.png` (shows the empty columns' fake conservation).

**What it found on the olfactory data:**

```
334 sequences x 466 columns
cutoff 0.005 (1 gap allowed in 334 sequences) -> keep 280 of 466 columns, drop 186
```

- Gap fractions are strongly bimodal: columns are either nearly full or nearly
  empty (cluster centres 0.01 and 0.97). That makes the filtering clean here.
- Otsu (0.47) and k-means (0.49) both land near 0.5. The 0.5% default is much
  stricter on purpose: it asks which positions are essentially universal, not where
  the two groups divide.
- No junk sequences. Every sequence fills 64-77% of columns.
- Of the 186 dropped columns, 51 are 100% gaps, and the rest pile up at
  conservation 1.0 (a column occupied by two sequences that happen to agree). The
  kept columns do not show this.
- The motif check passed. The consensus contains `MAYDRY` (columns 162-167) and
  `NPLIY` (380-384), the standard class A GPCR landmarks. Nothing told the pipeline
  to look there, so this is a good sign the columns line up.

---

## 5. Step 2: binning and mutual information

Code: `pipeline/step2_binning.py`. Output: `results/step2_binning/`.

**Binning.** The 20 amino acids are grouped into 6 classes plus a gap state:

| code | class | amino acids |
|---|---|---|
| 1 | aliphatic | A V L I M |
| 2 | aromatic | F W Y |
| 3 | polar | S T N Q C |
| 4 | + charge | K R H |
| 5 | - charge | D E |
| 6 | special | G P |
| 0 | gap | `-` `_` `.` `~`, and `X B Z U O *` |

Cys is grouped with polar and His with + charge. Both are judgment calls; change
them in `CLASS` at the top of `step2_binning.py` if you want something different.

I bin for two reasons. Swapping an amino acid within a class usually keeps the
structure, so the classes keep the meaningful variation. And a Bayesian network
node with `k` states and `p` parents needs `k^(p+1)` probabilities: with 20 states
and 2 parents that is 8,000 numbers from 334 sequences, but with 7 states it is
343.

**Mutual information (MI)** is computed for every pair of positions, in bits. It
is 0 for independent positions and larger the more one tells you about the other.
`mi_matrix` is vectorised for speed, and `mi_pair` is a slow reference version; a
test checks that they agree.

Three checks come with it:

1. **Shuffle floor.** MI estimated from a finite sample is biased upward, so two
   independent columns still score above 0. Shuffling one column of a pair removes
   any real relationship, and the MI that is left is that bias. Here it is 0.024
   bits, against a 0.2 threshold. If the floor ever gets close to the threshold,
   the threshold means nothing, and Step 2 prints a warning (small alignments do
   this).
2. **Residue-only MI.** Each strong pair is recomputed using only the sequences
   with a real residue at both positions. If a pair's MI collapses, it was really
   two positions being deleted together.
3. **Effective states.** `2^entropy` per position, which is how many classes a
   position really uses. A position stuck on one class cannot be coordinated with
   anything.

**Main output files:** `mi_*.csv` (full matrix), `mi_strong_*.csv` (pairs above the
threshold), `state_probs_*.csv`, `binned_*.csv`, `bnomics_input_*.csv`,
`mi_summary_*.csv`, `manifest.json`, plus six figures.

**What it found:**

```
334 sequences x 280 kept positions
39,060 pairs | median MI 0.033 | max 0.551 | shuffle floor 0.024
strong pairs (MI > 0.2): 196 (0.50%)
```

- Only half a percent of pairs are strong, so coordination is specific, not
  everywhere.
- The strongest pair is `aln208`-`aln336` at 0.55 bits, 128 columns apart.
- Gaps are not driving it: 183 of the 196 pairs stay above 0.2 on residue-only
  rows. This is expected at a 0.5% cutoff, where almost no gap information is left.
  Try `--max-gap 0.5` to see the two numbers separate.

---

## 6. Step 3: network analysis

Code: `pipeline/step3_network.py`. Output: `results/step3_network/`.

By default the network is built from the Step 2 MI: every pair above
`--mi-threshold` is an edge, weighted by its MI. You can instead pass a real
Bayesian network from BNOmics with `--dot`.

The difference matters. MI is pairwise: if position A drives both B and C, then B
and C show high MI with each other even though nothing connects them directly. A
Bayesian network can tell those apart. So the MI network shows *where* the
coordination is, not which couplings are direct. `manifest.json` records which kind
was used (`network_source`).

To run BNOmics, Step 3 writes `bnomics_job/` with an `input.csv` and a
`submitbn.py`. On a machine with BNOmics installed:

```bash
cd results/step3_network/bnomics_job
# edit BNOMICS_PATH at the top of submitbn.py to point at your BNOmics checkout
python3 submitbn.py input.csv        # writes graphout.dot and graphout.pdf
cd ../../..
python3 run_pipeline.py --steps 3 --dot results/step3_network/bnomics_job/graphout.dot
```

The run takes hours (50 restarts over a few hundred variables). If it complains
about the compiled `cMU` scoring function, you need to run `make` in the BNOmics
checkout, or switch to `"MU"` in `submitbn.py`.

**Metrics.** *Connections* is the number of edges touching a position. *Weighted
degree* adds up the scores of those edges and is the main ranking. Parents and
children are only available from a `.dot`, and I would not rely on them, because
edge directions in a Bayesian network are not uniquely determined by the data.

**Main output files:** `node_degrees.csv`, `hub_shortlist.csv` (top 15),
`top_edges.csv`, `segment_summary.csv`, `network.dot`, `bnomics_job/`,
`manifest.json`, plus five figures.

**What it found:**

```
280 positions, 196 edges (1.4 connections per position on average)
```

| position | connections | weighted degree | eff_states |
|---|---|---|---|
| `aln208` | 29 | 8.01 | 4.82 |
| `aln336` | 26 | 7.42 | 2.78 |
| `aln149` | 23 | 6.22 | 3.47 |
| `aln252` | 19 | 4.66 | 3.46 |
| `aln285` | 16 | 4.13 | 2.14 |
| `aln212` | 16 | 4.11 | 4.45 |

- The network is sparse: 208 of 280 positions have no edges, and the 196 edges
  concentrate on a few dozen positions.
- The hubs are all variable positions (effective states above the median of 2.09).
  Invariant positions cannot show up here by construction, since a position that
  never changes cannot be coupled with anything. So "is a hub" partly means "is
  variable", and weighted degree should not be read as an importance ranking on its
  own.
- Coordination is concentrated in three blocks (columns 252-288, 326-362 and
  141-177).
- Couplings are long-range: the median distance between the two ends of an edge is
  about 75 columns, and only 18 of 196 edges join positions within 4 columns.

This does not tell you whether the coupled positions are close together in 3-D, or
how much is shared ancestry rather than function (see section 9).

---

## 7. Results in this repo

`results/` is a complete run of the default configuration (the bundled FASTA at
`--max-gap 0.005`), committed so you can read the outputs without running anything.
The run is deterministic (the shuffle is seeded), so deleting the folder and
rerunning regenerates it.

Each step's `manifest.json` records the input file's SHA-256, the parameters, the
headline results, the Python version and the exact command, so a stray file found
months later can be traced to what made it.

---

## 8. The renumbering trap

FASTA has no header row. If you filter an alignment, save it, and read the filtered
file back in, the first surviving column becomes column 1. On this data the filter
keeps original columns 31, 32, 33, 58, ..., and a reloaded filtered file would call
them `aln001, aln002, aln003, aln004`. Every hub would then point at the wrong
residue, and nothing in the output would look wrong.

The pipeline avoids this by having Step 2 re-read the original FASTA and pick
columns using the `kept` flag in Step 1's `position_stats.csv`. It never reads the
filtered FASTA. Names are assigned once, from the input, and carried through
unchanged, so `aln208` always means the 208th column of the input.

Two tests guard this (`test_step2_refuses_a_mismatched_alignment` and
`test_step2_uses_original_column_numbering`). If you change the code, keep both.

---

## 9. Where to go next

Roughly in order of how much each would strengthen the result:

1. **Run the real Bayesian network.** Everything is set up in `bnomics_job/`. The
   MI network cannot separate direct couplings from shared drivers; the Bayesian
   network can.
2. **Check the couplings against a 3-D structure.** Coevolving positions should
   tend to be close together. Map `top_edges.csv` onto an OR structure or model and
   compare C-beta distances for the top edges against random pairs.
3. **Control for phylogeny.** These sequences are relatives. Either down-weight
   near-identical sequences (for example by 80% identity clusters), or recompute MI
   within each OR family and compare. Family labels can be taken from the `hORnn`
   headers. This is the biggest scientific gap in the current output.
4. **Compare cutoffs.** Run `--max-gap` at 0, 0.005 and 0.06 into separate folders
   and see whether the same hubs come out on top.
5. **Look up the hubs.** `hub_shortlist.csv` is the list to take to a mutation
   database or the literature.
6. **Add region labels.** If a column-to-region mapping exists for these receptors,
   it can replace the `--n-segments` blocks (the hook is `deg["segment"]` in
   `step3_network.run`).

**Where to change things:**

| you want to | edit |
|---|---|
| change the amino-acid classes | `CLASS` in `pipeline/step2_binning.py` |
| add a gap character | `masks()` in `pipeline/fasta.py`, and `CLASS` in `pipeline/step2_binning.py` |
| change plot colours or style | `pipeline/style.py` |
| add a motif to the sanity scan | `SANITY_MOTIFS` in `pipeline/step1_filter.py` |
| add a command-line option | `parse_args` in `run_pipeline.py`, then pass it to the step's `run()` |

Each step is a module with one `run()` function that reads and writes files in the
output folder. That is why `--steps 3` can rerun on its own.

---

## 10. Troubleshooting

**`sequences are not aligned - lengths range 301-324`**
The input is unaligned sequences. Align it first (MAFFT, MUSCLE or Clustal Omega).

**`cutoff 0 keeps only 1 column(s) - nothing to analyse`**
The cutoff is too strict. With many sequences, almost every column has a gap.
Loosen `--max-gap`; `cutoff_curve.csv` shows how many columns each value keeps.

**`WARNING: the shuffle floor is at or above the strong-pair threshold`**
Too few sequences for the MI estimate to be trusted at that threshold. Raise
`--mi-threshold` above the reported floor, or accept that the alignment is too small
for pairwise coevolution analysis. Don't ignore this one.

**`WARNING: N network nodes have no step 2 entry`**
The `.dot` was learned at a different cutoff than the Step 2 files in that folder.
Rerun Step 2 at the matching cutoff, or point `--dot` at the matching network.

**`... not found - run step 1 first` / `run step 2 first`**
Steps read each other's outputs from `--outdir`. Run the earlier step, or point
`--outdir` at a folder that already has it.

**`NOTE: N further pairs cleared the threshold and were dropped`**
Not an error. The edge cap keeps the network readable. `mi_strong_*.csv` still has
every pair; raise `--max-edges` to include them all.

**Figures look empty or wrong**
Run `python3 -m pytest -q`. If the tests pass, the problem is in the input: check
`alignment_map.png` and `amino_acid_usage.png`, which show parsing problems quickly.

**A result and its figure disagree**
Check the folder's `manifest.json`. Most likely two runs with different parameters
wrote into the same `--outdir`.
