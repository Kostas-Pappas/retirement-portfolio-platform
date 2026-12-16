from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rpp.repro import RNG_ALGORITHM, correlated_normal, environment_manifest, rng


def test_rng_streams_are_deterministic_and_distinct() -> None:
    a1 = rng(42, "E8", 0, 1, "P0").standard_normal(5)
    a2 = rng(42, "E8", 0, 1, "P0").standard_normal(5)
    b = rng(42, "E8", 0, 1, "8020").standard_normal(5)
    c = rng(43, "E8", 0, 1, "P0").standard_normal(5)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)
    assert not np.allclose(a1, c)


def test_rng_known_value_is_platform_stable() -> None:
    # Golden values recorded on numpy 1.26.4 (BQuant floor) and numpy 2.5.5; both give exactly
    # these. A failure means the stream derivation or numpy's PCG64 stream changed, which breaks
    # replay of saved runs (architecture principle 3).
    assert rng(2026, "fixture").integers(0, 1_000_000, size=3).tolist() == [619222, 717704, 975795]
    assert rng(2026, "fixture").standard_normal(3).tolist() == [
        0.47961523104886794,
        -1.1830660490727867,
        0.7869814677071234,
    ]


_MEAN = np.array([0.05, 0.03, 0.01])
_COV = np.array([[0.04, 0.012, 0.0], [0.012, 0.09, -0.006], [0.0, -0.006, 0.01]])


def test_correlated_normal_golden_values() -> None:
    # Recorded on numpy 1.26.4 and 2.5.5 (identical). Tolerance only absorbs BLAS rounding.
    x = correlated_normal(rng(2026, "E8", 0), _MEAN, _COV, 2)
    expected = [
        [0.17599033917057266, -0.4539846384463496, 0.04180306261625531],
        [-0.09261687147833216, -0.04930535947343545, 0.08083209820382714],
    ]
    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-15)


def test_correlated_normal_matches_moments() -> None:
    x = correlated_normal(rng(7, "moments"), _MEAN, _COV, 200_000)
    np.testing.assert_allclose(x.mean(axis=0), _MEAN, atol=2e-3)
    np.testing.assert_allclose(np.cov(x, rowvar=False), _COV, atol=2e-3)


def test_correlated_normal_rejects_bad_inputs() -> None:
    g = rng(1, "bad")
    with pytest.raises(ValueError, match="symmetric"):
        correlated_normal(g, _MEAN, _COV + np.triu(np.full((3, 3), 0.01), 1), 1)
    with pytest.raises(ValueError, match="mean must be"):
        correlated_normal(g, _MEAN[:2], _COV, 1)
    with pytest.raises(ValueError, match="mean must be"):
        correlated_normal(g, np.array(0.05), _COV, 1)
    with pytest.raises(np.linalg.LinAlgError):
        correlated_normal(g, _MEAN[:2], np.array([[1.0, 1.0], [1.0, 1.0]]), 1)


def test_environment_manifest_fields() -> None:
    m = environment_manifest(Path(__file__).parents[1])
    assert m["rng_algorithm"] == RNG_ALGORITHM == "PCG64"
    assert {"python", "platform", "numpy", "lockfile_sha256", "git_sha"} <= set(m)
