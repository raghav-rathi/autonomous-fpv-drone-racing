"""The paired comparison of two evaluations over the same flights (`scripts/compare_runs.py`)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_runs  # noqa: E402


def test_mcnemar_exact_is_the_two_sided_binomial_tail():
    assert compare_runs.mcnemar_exact(0, 0) == 1.0
    assert compare_runs.mcnemar_exact(7, 7) == 1.0
    assert compare_runs.mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)
    assert compare_runs.mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 2**10)  # P(X <= 1) of Binomial(10, 1/2), doubled
    assert compare_runs.mcnemar_exact(3, 12) == compare_runs.mcnemar_exact(12, 3)


def test_compare_counts_the_flights_that_changed():
    """Three laps = 18 gates; a crash is an outcome above 0; a flight can also fail without crashing."""
    a = {"t": dict(gates=[18, 18, 3, 20, 0, 18], outcome=[0, 0, 1, 0, 0, 2], lap=6.0, pose_wrong=0.05)}
    b = {"t": dict(gates=[18, 2, 18, 20, 18, 18], outcome=[0, 1, 0, 0, 0, 0], lap=6.1, pose_wrong=0.01)}
    r = compare_runs.compare(a, b)["t"]
    assert (r["gained"], r["lost"]) == (2, 1)
    assert (r["a_3laps"], r["b_3laps"]) == (4 / 6, 5 / 6)
    assert (r["a_crash"], r["b_crash"]) == (2 / 6, 1 / 6)
    assert (r["a_nocrash_fail"], r["b_nocrash_fail"]) == (1 / 6, 0.0)
    assert r["p_mcnemar"] == pytest.approx(1.0)  # 2 against 1 says nothing


def test_compare_pairs_by_flight_number_when_the_runs_cover_different_slices():
    a = {"t": dict(gates=[18, 0, 18], outcome=[0, 0, 0], lap=6.0, pose_wrong=0.0, ids=[0, 1, 2])}
    b = {"t": dict(gates=[18, 18, 0], outcome=[0, 0, 1], lap=6.0, pose_wrong=0.0, ids=[1, 2, 3])}
    r = compare_runs.compare(a, b)["t"]
    assert r["flights"] == 2  # flights 1 and 2
    assert (r["gained"], r["lost"]) == (1, 0)  # flight 1: lost by a, completed by b; flight 2: completed by both
