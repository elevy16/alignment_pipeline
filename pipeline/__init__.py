"""Alignment coevolution pipeline: gap filtering -> physicochemical binning -> network.

Three steps, mirroring the step1/step2/step3 notebooks, but driven from a FASTA
alignment instead of a wide CSV:

    step1_filter   gap analysis and column filtering
    step2_binning  amino-acid class binning + pairwise mutual information
    step3_network  network build, hub / edge analysis, BNOmics job files

Run everything with ``python run_pipeline.py`` from the repository root.
"""

__version__ = "1.0.0"
