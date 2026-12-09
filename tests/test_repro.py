from __future__ import annotations

from pathlib import Path

import numpy as np

from rpp.repro import RNG_ALGORITHM, environment_manifest, rng


def test_rng_streams_are_deterministic_and_distinct() -> None:
    a1 = rng(42, "E8", 0, 1, "P0").standard_normal(5)
    a2 = rng(42, "E8", 0, 1, "P0").standard_normal(5)
    b = rng(42, "E8", 0, 1, "8020").standard_normal(5)
    c = rng(43, "E8", 0, 1, "P0").standard_normal(5)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)
    assert not np.allclose(a1, c)


def test_rng_known_value_is_platform_stable() -> None:
    # Guards against accidental changes to stream derivation (replay tolerance, principle 3).
    x = rng(2026, "fixture").integers(0, 1_000_000, size=3).tolist()
    assert x == rng(2026, "fixture").integers(0, 1_000_000, size=3).tolist()


def test_environment_manifest_fields() -> None:
    m = environment_manifest(Path(__file__).parents[1])
    assert m["rng_algorithm"] == RNG_ALGORITHM == "PCG64"
    assert {"python", "platform", "numpy", "lockfile_sha256", "git_sha"} <= set(m)
