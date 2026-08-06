"""Tests for the alignment pipeline.

Run from the repository root:

    python3 -m pytest -q

The end-to-end test uses examples/example_alignment.fasta (200 synthetic
sequences with one planted coevolving pair), so it needs no real data and
finishes in a couple of seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import fasta, step1_filter, step2_binning, step3_network  # noqa: E402

EXAMPLE = ROOT / "examples" / "example_alignment.fasta"


# ------------------------------------------------------------------ fasta ----

def test_read_fasta_basic(tmp_path):
    p = tmp_path / "a.fasta"
    p.write_text(">one\nACD\nEF\n>two\nGHIKL\n")
    ids, seqs = fasta.read_fasta(p)
    assert ids == ["one", "two"]
    assert seqs == ["ACDEF", "GHIKL"]      # wrapped lines are joined


def test_read_fasta_rejects_ragged(tmp_path):
    p = tmp_path / "a.fasta"
    p.write_text(">one\nACD\n>two\nGH\n")
    with pytest.raises(ValueError, match="not aligned"):
        fasta.read_fasta(p)


def test_read_fasta_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "a.fasta"
    p.write_text(">one\nACD\n>one\nGHI\n")
    with pytest.raises(ValueError, match="duplicate"):
        fasta.read_fasta(p)


def test_column_ids_are_padded_and_original():
    assert fasta.column_ids(9)[:2] == ["aln001", "aln002"]
    assert fasta.column_ids(1200)[0] == "aln0001"


def test_masks_treat_every_gap_character_as_empty():
    arr = fasta.to_matrix(["A-_.~"])
    is_dash, is_underscore, is_residue = fasta.masks(arr)
    assert is_residue.tolist() == [[True, False, False, False, False]]
    assert is_dash.sum() == 1 and is_underscore.sum() == 1


def test_write_then_read_roundtrip(tmp_path):
    p = tmp_path / "b.fasta"
    fasta.write_fasta(p, ["x", "y"], ["ACDEFGHIKL", "MNPQRSTVWY"], width=4)
    assert fasta.read_fasta(p) == (["x", "y"], ["ACDEFGHIKL", "MNPQRSTVWY"])


# ------------------------------------------------------------------ step1 ----

def test_gap_tag_is_filename_safe():
    assert step1_filter.gap_tag(0.005) == "maxgap0p005"
    assert step1_filter.gap_tag(0.5) == "maxgap0p5"
    assert step1_filter.gap_tag(0) == "maxgap0"


def test_otsu_and_kmeans_split_a_two_clump_distribution():
    x = np.concatenate([np.full(50, 0.02), np.full(50, 0.97)])
    lo, hi, valley = step1_filter.kmeans_1d(x)
    assert lo == pytest.approx(0.02, abs=0.01)
    assert hi == pytest.approx(0.97, abs=0.01)
    assert 0.4 < valley < 0.6

    # Otsu's objective is exactly flat across an empty valley - every threshold
    # between the two clumps splits them identically - so argmax lands on the
    # low edge of the valley. What matters is that it separates the clumps.
    t = step1_filter.otsu_threshold(x)
    assert 0.02 <= t < 0.97
    assert int((x <= t).sum()) == 50


def test_filter_keeps_exactly_the_columns_under_the_cutoff(tmp_path):
    # 10 sequences x 4 columns: two clean, one with a single gap (10%), one
    # that is nothing but gaps.
    seqs = ["AKLG"] * 9 + ["A-L-"]
    seqs = [s[:3] + "-" for s in seqs]          # column 4 is all gaps
    p = tmp_path / "c.fasta"
    fasta.write_fasta(p, [f"s{i}" for i in range(10)], seqs)

    out = tmp_path / "out"
    res = step1_filter.run(p, out, max_gap=0.0, quiet=True)
    assert res["positions_kept"] == 2           # the two clean columns only

    res = step1_filter.run(p, tmp_path / "out2", max_gap=0.1, quiet=True)
    assert res["positions_kept"] == 3           # ...plus the 10% column

    stats = pd.read_csv(out / "position_stats.csv")
    assert stats["column"].tolist() == ["aln001", "aln002", "aln003", "aln004"]
    assert stats["gap_frac"].tolist() == [0.0, 0.1, 0.0, 1.0]
    assert stats["kept"].tolist() == [True, False, True, False]


def test_conservation_summary_covers_kept_dropped_and_all(tmp_path):
    out = tmp_path / "out"
    step1_filter.run(EXAMPLE, out, max_gap=0.05, quiet=True)
    summary = pd.read_csv(out / "conservation_summary.csv")

    assert summary["set"].tolist() == ["kept", "dropped", "all"]
    kept, dropped, everything = (summary.set_index("set").loc[s]
                                 for s in ["kept", "dropped", "all"])
    assert kept["n_positions"] + dropped["n_positions"] == everything["n_positions"]
    # the whole point of the cutoff: kept columns are the well-occupied ones
    assert kept["occupancy_mean"] > dropped["occupancy_mean"]


def test_otsu_curve_peaks_at_the_threshold_it_returns():
    x = np.concatenate([np.full(60, 0.05), np.full(40, 0.9)])
    t, grid, between = step1_filter.otsu_curve(x)
    assert len(grid) == len(between)
    assert grid[int(np.argmax(between))] == pytest.approx(t)
    assert step1_filter.otsu_threshold(x) == pytest.approx(t)


def test_filter_refuses_a_cutoff_that_keeps_nothing(tmp_path):
    p = tmp_path / "d.fasta"
    fasta.write_fasta(p, ["a", "b"], ["A-", "--"])
    with pytest.raises(ValueError, match="nothing to analyse"):
        step1_filter.run(p, tmp_path / "out", max_gap=0.0, quiet=True)


# ------------------------------------------------------------------ step2 ----

def test_every_standard_amino_acid_has_a_class():
    for aa in fasta.STD_AA:
        assert step2_binning.CLASS[aa] in range(1, 7)
    assert step2_binning.CLASS["-"] == 0
    assert step2_binning.CLASS["X"] == 0      # unknown folds into the gap state


def test_encode_flags_unmapped_characters():
    codes = step2_binning.encode(fasta.to_matrix(["AK-?"]))
    assert codes.tolist() == [[1, 4, 0, step2_binning.MISS]]


def test_mi_is_zero_for_independent_columns():
    rng = np.random.default_rng(0)
    a = rng.integers(1, 7, 20000).astype(np.int8)
    b = rng.integers(1, 7, 20000).astype(np.int8)
    assert step2_binning.mi_pair(a, b) < 0.01


def test_mi_of_a_column_with_itself_is_its_entropy():
    rng = np.random.default_rng(0)
    a = rng.integers(1, 5, 4000).astype(np.int8)
    p = np.bincount(a)[1:] / len(a)
    assert step2_binning.mi_pair(a, a) == pytest.approx(-(p * np.log2(p)).sum(), abs=1e-9)


def test_mi_matrix_agrees_with_the_pairwise_function():
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 7, (400, 6)).astype(np.int8)
    codes[rng.random(codes.shape) < 0.05] = step2_binning.MISS   # scatter some missing
    mi = step2_binning.mi_matrix(codes)
    for i in range(6):
        for j in range(6):
            if i != j:
                assert mi[i, j] == pytest.approx(
                    step2_binning.mi_pair(codes[:, i], codes[:, j]), abs=1e-9)
    assert np.allclose(np.diag(mi), 0)
    assert np.allclose(mi, mi.T)


def test_residue_only_mi_ignores_the_gap_state():
    # two columns that agree perfectly on residues but where gaps also co-occur
    a = np.array([1] * 100 + [2] * 100 + [0] * 100, dtype=np.int8)
    b = np.array([3] * 100 + [4] * 100 + [0] * 100, dtype=np.int8)
    assert step2_binning.mi_pair(a, b) == pytest.approx(np.log2(3), abs=1e-9)
    assert step2_binning.mi_residue_only(a, b) == pytest.approx(1.0, abs=1e-9)


def test_null_floor_is_small_with_plenty_of_sequences():
    rng = np.random.default_rng(2)
    codes = rng.integers(1, 7, (8000, 10)).astype(np.int8)
    mean, p99 = step2_binning.null_floor(codes, n_draw=60)
    assert mean < 0.02 and p99 >= mean


# ------------------------------------------------------------------ step3 ----

def test_read_dot_parses_the_bnomics_edge_format(tmp_path):
    p = tmp_path / "g.dot"
    p.write_text('digraph G {\n  "aln001";\n  "aln002";\n  "aln009";\n'
                 '  "aln001" -> "aln002" [style=bold, label="0.0897" ];\n}\n')
    g = step3_network.read_dot(p)
    assert g.number_of_nodes() == 3          # the disconnected node is kept
    assert g["aln001"]["aln002"]["score"] == pytest.approx(0.0897)


def test_read_dot_rejects_a_file_with_no_edges(tmp_path):
    p = tmp_path / "g.dot"
    p.write_text('digraph G {\n  "aln001";\n}\n')
    with pytest.raises(ValueError, match="no edges"):
        step3_network.read_dot(p)


def test_graph_from_mi_respects_the_threshold_and_the_cap():
    names = ["aln001", "aln002", "aln003"]
    mi = pd.DataFrame([[0, 0.9, 0.3], [0.9, 0, 0.1], [0.3, 0.1, 0]],
                      index=names, columns=names)
    g, trimmed = step3_network.graph_from_mi(mi, threshold=0.2, max_edges=None)
    assert g.number_of_edges() == 2 and trimmed == 0
    g, trimmed = step3_network.graph_from_mi(mi, threshold=0.2, max_edges=1)
    assert g.number_of_edges() == 1 and trimmed == 1
    assert g.has_edge("aln001", "aln002")    # the cap keeps the strongest


def test_aln_number_orders_positions_along_the_alignment():
    assert step3_network.aln_number("aln031") == 31
    assert step3_network.aln_number("no-digits") == -1


# -------------------------------------------------------------- end to end ----

def test_pipeline_end_to_end_finds_the_planted_pair(tmp_path):
    """The example alignment has columns 7 and 18 locked together by design."""
    assert EXAMPLE.exists(), "examples/example_alignment.fasta is missing"
    d1, d2, d3 = tmp_path / "s1", tmp_path / "s2", tmp_path / "s3"

    r1 = step1_filter.run(EXAMPLE, d1, max_gap=0.05, quiet=True)
    assert r1["n_seq"] == 200 and r1["n_col"] == 24
    assert r1["positions_kept"] == 19
    assert "DRY" in r1["motifs_found"]                      # the planted motif

    r2 = step2_binning.run(EXAMPLE, d1, d2, max_gap=0.05, quiet=True)
    strong = pd.read_csv(d2 / "mi_strong_maxgap0p05.csv")
    top = strong.iloc[0]
    assert {top["pos_i"], top["pos_j"]} == {"aln007", "aln018"}
    assert top["MI"] > 0.99                                 # a perfect lock
    assert r2["null_floor_mean"] < r2["mi_threshold"]

    r3 = step3_network.run(d2, d3, max_gap=0.05, quiet=True)
    edges = pd.read_csv(d3 / "top_edges.csv")
    assert {edges.iloc[0]["pos_a"], edges.iloc[0]["pos_b"]} == {"aln007", "aln018"}
    assert r3["network_source"].startswith("mutual_information")

    for d, names in [
        (d1, ["position_stats.csv", "sequence_stats.csv", "cutoff_curve.csv",
              "conserved_positions.csv", "conservation_summary.csv",
              "consensus.txt", "manifest.json"]),
        (d2, ["binned_maxgap0p05.csv", "bnomics_input_maxgap0p05.csv",
              "state_probs_maxgap0p05.csv", "mi_maxgap0p05.csv", "manifest.json"]),
        (d3, ["node_degrees.csv", "hub_shortlist.csv", "top_edges.csv",
              "network.dot", "manifest.json"]),
    ]:
        for name in names:
            assert (d / name).exists(), f"missing {d.name}/{name}"
        assert list((d / "figures").glob("*.png")), f"no figures in {d.name}"
    assert (d3 / "bnomics_job" / "submitbn.py").exists()


def test_step2_uses_original_column_numbering(tmp_path):
    """Filtering must not renumber positions - aln007 has to stay aln007."""
    d1, d2 = tmp_path / "s1", tmp_path / "s2"
    step1_filter.run(EXAMPLE, d1, max_gap=0.05, quiet=True)
    step2_binning.run(EXAMPLE, d1, d2, max_gap=0.05, quiet=True)

    kept = pd.read_csv(d1 / "position_stats.csv").query("kept")["column"].tolist()
    mi_cols = pd.read_csv(d2 / "mi_maxgap0p05.csv", index_col=0).columns.tolist()
    assert mi_cols == kept
    assert mi_cols[0] == "aln001" and "aln015" not in mi_cols   # aln015 was 95% gaps


def test_step2_refuses_a_mismatched_alignment(tmp_path):
    """Feeding step 2 a different FASTA than step 1 saw must fail loudly."""
    d1, d2 = tmp_path / "s1", tmp_path / "s2"
    step1_filter.run(EXAMPLE, d1, max_gap=0.05, quiet=True)
    other = tmp_path / "other.fasta"
    fasta.write_fasta(other, ["a", "b"], ["ACDEF", "GHIKL"])
    with pytest.raises(ValueError, match="do not match"):
        step2_binning.run(other, d1, d2, max_gap=0.05, quiet=True)
