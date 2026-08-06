#!/usr/bin/env python3
"""Run the alignment coevolution pipeline end to end.

    python run_pipeline.py                                  # the defaults below
    python run_pipeline.py --fasta data/other.fasta         # a different alignment
    python run_pipeline.py --max-gap 0.06                   # a looser gap cutoff
    python run_pipeline.py --steps 3 --dot path/graphout.dot  # rerun step 3 on a real BN

Defaults: ``data/class_II_OR_fixed.fasta`` at a 0.5% gap cutoff, writing to
``results/``. Every output - tables, figures, manifests - lands under the output
directory, so a run is entirely self-contained.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pipeline import __version__, step1_filter, step2_binning, step3_network

HERE = Path(__file__).resolve().parent
DEFAULT_FASTA = HERE / "data" / "class_II_OR_fixed.fasta"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Gap filtering, physicochemical binning and coevolution "
                    "network analysis of a FASTA alignment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--fasta", type=Path, default=DEFAULT_FASTA,
                   help="input alignment (aligned FASTA)")
    p.add_argument("--outdir", type=Path, default=HERE / "results",
                   help="where every output goes")
    p.add_argument("--max-gap", type=float, default=0.005,
                   help="keep a column if at most this fraction of sequences are "
                        "gapped there (0.005 = the 0.5%% cutoff)")
    p.add_argument("--min-seq-occupancy", type=float, default=None,
                   help="drop sequences with less than this fraction of columns "
                        "filled (default: keep every sequence)")
    p.add_argument("--mi-threshold", type=float, default=0.2,
                   help="mutual information above which a pair counts as strongly "
                        "coordinated (bits)")
    p.add_argument("--dot", type=Path, default=None,
                   help="a BNOmics graphout.dot to analyse in step 3 instead of "
                        "building the network from mutual information")
    p.add_argument("--max-edges", type=int, default=None,
                   help="cap on edges in the MI-derived network "
                        "(default: 4x the number of positions)")
    p.add_argument("--n-segments", type=int, default=10,
                   help="how many blocks to split the alignment into for the "
                        "step 3 summary")
    p.add_argument("--steps", default="1,2,3",
                   help="which steps to run, comma separated")
    p.add_argument("--quiet", action="store_true",
                   help="do not print every figure as it is written")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    steps = {int(s) for s in str(args.steps).replace(" ", "").split(",") if s}
    bad = steps - {1, 2, 3}
    if bad:
        sys.exit(f"unknown step(s): {sorted(bad)} - valid steps are 1, 2, 3")

    if not args.fasta.exists():
        sys.exit(f"input alignment not found: {args.fasta}")
    if not 0 <= args.max_gap <= 1:
        sys.exit(f"--max-gap must be between 0 and 1, got {args.max_gap}")
    if args.dot is not None and not args.dot.exists():
        sys.exit(f"--dot file not found: {args.dot}")

    d1 = args.outdir / "step1_filter"
    d2 = args.outdir / "step2_binning"
    d3 = args.outdir / "step3_network"
    for d in (d1, d2, d3):
        d.mkdir(parents=True, exist_ok=True)

    print(f"alignment_pipeline {__version__}")
    print(f"  input   : {args.fasta}")
    print(f"  output  : {args.outdir}")
    print(f"  cutoff  : keep columns with <= {args.max_gap:g} gap fraction "
          f"({args.max_gap * 100:g}%)\n")
    t0 = time.time()

    if 1 in steps:
        step1_filter.run(args.fasta, d1, max_gap=args.max_gap,
                         min_seq_occupancy=args.min_seq_occupancy,
                         quiet=args.quiet, version=__version__)
    if 2 in steps:
        step2_binning.run(args.fasta, d1, d2, max_gap=args.max_gap,
                          mi_threshold=args.mi_threshold,
                          quiet=args.quiet, version=__version__)
    if 3 in steps:
        step3_network.run(d2, d3, max_gap=args.max_gap,
                          mi_threshold=args.mi_threshold, dot=args.dot,
                          max_edges=args.max_edges, n_segments=args.n_segments,
                          quiet=args.quiet, version=__version__)

    print(f"pipeline complete in {time.time() - t0:.1f}s -> {args.outdir}")


if __name__ == "__main__":
    main()
