# alignment_pipeline

Alignment preprocessing for coevolution analysis: **filter alignment positions by
how gappy they are**, bin the surviving residues into physicochemical classes,
measure which positions change together, and pull out the coordination hubs.

Takes an **aligned FASTA** and writes every table, figure and provenance file it
produces into one output folder.

```bash
python3 run_pipeline.py
```

That runs the whole thing on `data/class_II_OR_fixed.fasta` (334 olfactory
receptor sequences, 466 alignment columns) at a **0.5% gap cutoff**, and takes a
few seconds.

## Just need the filtering?

Step 1 is the gap filter, and it runs on its own:

```bash
python3 run_pipeline.py --fasta your_alignment.fasta --steps 1 --outdir your_results
```

The filtered alignment is written to
`your_results/step1_filter/<your_file>_filtered_maxgap0p005.fasta`. In the same
folder, `position_stats.csv` lists every original column and whether it was kept.
Use `--max-gap` to change the cutoff (the default, 0.005, keeps columns that are
gapped in at most 0.5% of sequences). Columns keep their original numbers; see
"Positions keep their original numbers" below.

Two things to know about new data:

- With fewer than 200 sequences, the default 0.005 allows no gaps at all (0.5% of
  199 sequences is less than one), so only completely filled columns are kept. If
  that leaves too few columns, try `--max-gap 0.05`, and look at `cutoff_curve.csv`
  to see how many columns each cutoff would keep.
- Every sequence needs a unique name in its `>` header, or the run stops with an
  error.

---

## What the pipeline does

```
  aligned FASTA
       |
       v
  [ STEP 1 ]  gap analysis + filtering
       |        how empty is every column? keep the well-filled ones
       |        -> position_stats.csv, filtered FASTA, 9 figures
       v
  [ STEP 2 ]  binning + mutual information
       |        20 amino acids -> 6 chemical classes + gap
       |        which pairs of positions change together?
       |        -> mi_*.csv, state_probs_*.csv, BNOmics input, 6 figures
       v
  [ STEP 3 ]  network analysis
                which positions are the coordination hubs?
                -> node_degrees.csv, top_edges.csv, network.dot, 5 figures
```

### Step 1 — filter positions by gaps

Most columns in a multiple-sequence alignment are mostly gaps. A column that only
5 of 334 sequences occupy tells you nothing, and worse, it looks *perfectly
conserved* because those 5 sequences happen to agree.

So for every column the pipeline measures the **gap fraction** — the share of
sequences with no residue there — and keeps a column only if that fraction is at
or below the cutoff. At the default `--max-gap 0.005` a column may be gapped in
at most 0.5% of sequences (1 sequence in 334).

The choice of cutoff is checked against the data rather than assumed: Step 1 also
reports where **Otsu's method** and **1-D k-means** would put a dividing line,
and plots the whole distribution with the cutoff drawn on it.

### Step 2 — bin, then measure coevolution

The 20 amino acids collapse into 6 physicochemical classes plus a gap state:

| code | class | amino acids | why they group |
|---|---|---|---|
| 1 | aliphatic | A V L I M | hydrophobic — pack the membrane core |
| 2 | aromatic | F W Y | big flat rings — ligand stacking |
| 3 | polar | S T N Q C | hydrogen bonding |
| 4 | + charge | K R H | salt bridges |
| 5 | − charge | D E | the other half of those salt bridges |
| 6 | special | G P | Gly flexes, Pro kinks helices |
| 0 | gap | `-` `_` | no residue present |

Two reasons: swapping an amino acid *within* a class usually preserves structure,
so the classes keep the meaningful variation; and a Bayesian network's
probability table grows like `states^(parents+1)`, so 7 states is tractable where
20 is not.

Then **mutual information** for every pair of positions — one number per pair,
near 0 when the two are independent, larger when knowing the class at one tells
you something about the other.

Step 2 also measures the **noise floor**: it shuffles one column of a pair, which
destroys any real relationship, and reports the MI that survives. Any pair worth
believing has to score well above that floor.

### Step 3 — find the hubs

Turns the pairs into a network and ranks positions by **connections** and
**weighted degree** (connections plus the strength of each). By default the
network is built from the Step 2 mutual information. Point it at a real Bayesian
network instead with `--dot`:

```bash
python3 run_pipeline.py --steps 3 --dot results/step3_network/bnomics_job/graphout.dot
```

Step 3 also writes `results/step3_network/bnomics_job/` — an `input.csv` and a
`submitbn.py` ready to run under BNOmics/BaNDyT on whatever machine has it
installed.

---

## Worked example

`examples/example_alignment.fasta` is a small synthetic alignment: 200 sequences
× 24 columns, with **columns 7 and 18 deliberately locked together** (whenever
column 7 is a positive residue, column 18 is too) plus a few columns made
artificially gappy. It exists so you can see the pipeline find something you
already know is there.

```bash
python3 run_pipeline.py \
    --fasta examples/example_alignment.fasta \
    --outdir example_results \
    --max-gap 0.05
```

```
[step 1] gap analysis and filtering  (example_alignment.fasta)
  loaded 200 sequences x 24 alignment columns
  cells: 87.5% residue, 12.5% '-' gap, 0.0% '_' not-applicable
  gap distribution: k-means centres 0.021 / 0.850 (separation 0.83), valley 0.44, Otsu 0.35
  cutoff 0.05 (10 gap(s) allowed in 200 sequences)  ->  keep 19 of 24 columns, drop 5

[step 2] binning and mutual information
  200 sequences x 19 kept positions (aln001 ... aln024, original numbering)
  states in use: ['aliphatic', 'aromatic', 'polar', '+charge', '-charge', 'special']   arity 1-6 per position
  171 pairs | median MI 0.061 | max 1.000 | shuffle floor 0.056
  strong pairs (MI > 0.2): 2 (1.17%)

[step 3] network analysis
  network from step 2 mutual information (MI > 0.2, capped at 76 edges)
  19 positions, 2 edges (0.2 connections per position on average)
  top hubs:
    position  aln_index  connections  weighted_degree  entropy  eff_states  arity
      aln007          7            1           0.9999   0.9999        2.00      2
      aln018         18            1           0.9999   0.9999        2.00      2
```

Reading that:

- **5 columns dropped** — the ones made gappy on purpose (columns 5, 10, 15, 20, 23).
- **`aln007` and `aln018` come out on top with MI ≈ 1.0** — the planted pair,
  recovered without being told about it. MI of 1.0 bit means knowing one position
  tells you the other exactly.
- **`aln015` is gone but `aln007` is still `aln007`.** Filtering never renumbers
  positions — see the warning below.
- **The shuffle floor is 0.056** and the planted pair scores 1.0, so it is not a
  small-sample artefact.

The same command on real data is just a different `--fasta` and `--max-gap`.

---

## Positions keep their original numbers

Columns are named `aln001 … alnNNN` from the **input** alignment, and those names
never change. `aln208` means the 208th column of the original file at every stage.

This matters because **FASTA has no header row**. If you filter an alignment, save
it, and read the filtered file back in, its first surviving column becomes column
1. Every position label shifts and every hub points at the wrong residue, with no
error to tell you. Step 2 therefore re-reads the *original* FASTA and selects columns using
Step 1's table, and never reads the filtered FASTA. The filtered FASTA is an
output for you to look at, not an input to the next step.

---

## Options

| flag | default | what it does |
|---|---|---|
| `--fasta` | `data/class_II_OR_fixed.fasta` | input alignment |
| `--outdir` | `results/` | where everything is written |
| `--max-gap` | `0.005` | keep a column if at most this fraction of sequences are gapped there |
| `--min-seq-occupancy` | *(off)* | drop sequences less filled than this |
| `--mi-threshold` | `0.2` | MI above which a pair counts as strongly coordinated |
| `--dot` | *(none)* | analyse a BNOmics `.dot` in step 3 instead of the MI network |
| `--max-edges` | `4 × positions` | cap on edges in the MI-derived network |
| `--n-segments` | `10` | blocks the alignment is split into for the step 3 summary |
| `--steps` | `1,2,3` | run only some steps |
| `--quiet` | off | do not list every figure |

Common cutoffs on the bundled olfactory data:

| `--max-gap` | meaning | columns kept (of 466) |
|---|---|---|
| `0` | no gaps at all — the universal core | 254 |
| `0.005` | ≥99.5% full **(default)** | 280 |
| `0.06` | ≥94% full | 303 |
| `0.5` | ≥50% full — majority rule | 313 |

---

## Install and run

Needs Python 3.9+ and four standard packages.

```bash
cd alignment_pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 run_pipeline.py
```

Tests (no real data needed, a few seconds):

```bash
pip install pytest
python3 -m pytest -q          # 26 passed
```

---

## Layout

```
alignment_pipeline/
├── run_pipeline.py            the entry point - start here
├── pipeline/
│   ├── fasta.py               FASTA I/O and the column-naming convention
│   ├── step1_filter.py        gap analysis and filtering
│   ├── step2_binning.py       class binning and mutual information
│   ├── step3_network.py       network build, hubs, edges
│   ├── style.py               shared colours and plot style
│   └── manifest.py            provenance records
├── data/class_II_OR_fixed.fasta      the olfactory alignment
├── examples/example_alignment.fasta  the tiny worked example
├── tests/test_pipeline.py
├── results/                   a complete run, committed so you can read it
│   ├── step1_filter/
│   ├── step2_binning/
│   └── step3_network/
├── HANDOFF.md                 the long version: every file, every number
└── README.md                  this file
```

`HANDOFF.md` explains what each output file contains, how to read the figures,
what the numbers from the bundled run mean, and what to do next.

Every step writes a `manifest.json` recording the input checksum, the parameters
and the exact command — so a result found on disk months from now can be traced
back to what produced it.
