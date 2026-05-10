"""Phase 3 plan 02 — CSV writer (matches src/path.rs::load_coeffs)."""

import csv

import numpy as np
import pytest

from preprocess.coeffs import CoefficientSet
from preprocess.csv_writer import write_csv


def test_csv_header_and_no_comment_line(tmp_path):
    cs = CoefficientSet(
        ks=np.array([1, -1, 0], dtype=np.int64),
        cs=np.array([0.5 + 0j, 0.5 + 0j, 0 + 0j], dtype=np.complex128),
    )
    out = tmp_path / "test.csv"
    write_csv(cs, out)
    text = out.read_text()
    assert not text.startswith("#"), "CSV must NOT start with comment line"
    lines = text.strip().split("\n")
    assert lines[0] == "k,re,im"
    assert lines[1] == "1,0.500000000,0.000000000"


def test_csv_roundtrips_via_stdlib(tmp_path):
    cs = CoefficientSet(
        ks=np.array([1, 0], dtype=np.int64),
        cs=np.array([1 + 0.5j, 0.1 - 0.2j], dtype=np.complex128),
    )
    out = tmp_path / "rt.csv"
    write_csv(cs, out)
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0] == {"k": "1", "re": "1.000000000", "im": "0.500000000"}
    assert rows[1] == {"k": "0", "re": "0.100000000", "im": "-0.200000000"}


def test_csv_refuses_unsorted(tmp_path):
    cs = CoefficientSet(
        ks=np.array([1, 2], dtype=np.int64),
        cs=np.array([0.1 + 0j, 0.9 + 0j], dtype=np.complex128),  # ascending — wrong
    )
    with pytest.raises(RuntimeError, match="unsorted"):
        write_csv(cs, tmp_path / "bad.csv")
