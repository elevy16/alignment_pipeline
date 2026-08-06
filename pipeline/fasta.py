"""FASTA reading/writing and the shared alignment conventions.

The notebooks started from a wide CSV whose header row named every column
("TM3 3x50"). A FASTA file has no header row, so this module fixes the naming
convention the whole pipeline uses:

    column i (1-based, in the ORIGINAL alignment) -> "aln001", "aln002", ...

Those names are assigned once, from the input alignment, and never reassigned.
That matters: if you filter an alignment, save it as FASTA and read it back, the
first surviving column becomes column 1 and every position label is silently
wrong. Step 2 therefore re-reads the *original* FASTA and selects columns using
the kept-position table from Step 1, rather than reading the filtered FASTA.
"""

from __future__ import annotations

import numpy as np

# Characters that mean "no amino acid here".
#   '-'  alignment gap / deletion: the position exists for this sequence but no
#        residue is present.
#   '_'  not applicable: the position is not part of this sequence at all
#        (GPCRdb exports use this; plain FASTA usually does not).
#   '.'  and '~' are gap characters in some alignment formats.
GAP_CHARS = ("-", "_", ".", "~")

# The 20 standard amino acids. Anything else that is not a gap ('X' unknown,
# 'B' ambiguous Asn/Asp, 'Z', 'U', 'O', '*') counts as present for occupancy but
# is excluded from identity statistics (conservation, entropy, arity).
STD_AA = list("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(path):
    """Read an aligned FASTA file.

    Returns ``(ids, seqs)`` as two lists of equal length. Sequences are
    uppercased. Raises ValueError if the file is empty or the sequences are not
    all the same length (i.e. it is not an alignment).
    """
    ids, seqs = [], []
    chunks = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if chunks is not None:
                    seqs.append("".join(chunks))
                ids.append(line[1:].strip())
                chunks = []
            else:
                if chunks is None:
                    raise ValueError(f"{path}: sequence data before the first '>' header")
                chunks.append(line)
    if chunks is not None:
        seqs.append("".join(chunks))

    if not ids:
        raise ValueError(f"{path}: no sequences found")

    seqs = [s.upper() for s in seqs]
    widths = {len(s) for s in seqs}
    if len(widths) != 1:
        lo, hi = min(widths), max(widths)
        raise ValueError(
            f"{path}: sequences are not aligned - lengths range {lo}-{hi}. "
            "This pipeline expects an alignment (every sequence the same length)."
        )

    if len(set(ids)) != len(ids):
        seen, dupes = set(), set()
        for i in ids:
            (dupes if i in seen else seen).add(i)
        raise ValueError(f"{path}: duplicate sequence ids, e.g. {sorted(dupes)[:3]}")

    return ids, seqs


def write_fasta(path, ids, seqs, width=60):
    """Write a FASTA file, wrapping sequence lines at `width` characters."""
    with open(path, "w") as fh:
        for name, seq in zip(ids, seqs):
            fh.write(f">{name}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i:i + width] + "\n")


def to_matrix(seqs):
    """Sequences -> an (n_seq x n_col) numpy array of single characters."""
    return np.array([list(s) for s in seqs], dtype="<U1")


def column_ids(n_col):
    """['aln001', 'aln002', ...] - stable names for the ORIGINAL columns."""
    pad = max(3, len(str(n_col)))
    return [f"aln{i:0{pad}d}" for i in range(1, n_col + 1)]


def masks(arr):
    """Split the character matrix into the three boolean masks used everywhere.

    Returns ``(is_dash, is_underscore, is_residue)``; ``is_dash | is_underscore``
    is not quite "all empty" when '.'/'~' are present, so use ``~is_residue``
    for emptiness.
    """
    is_dash = arr == "-"
    is_underscore = arr == "_"
    is_other_gap = (arr == ".") | (arr == "~")
    is_residue = ~(is_dash | is_underscore | is_other_gap)
    return is_dash, is_underscore, is_residue
