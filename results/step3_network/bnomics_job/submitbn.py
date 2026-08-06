#!/usr/bin/env python3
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
