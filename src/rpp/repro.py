"""Reproducibility helpers (architecture principle 3).

* :func:`environment_manifest` records what a run needs for tolerance-bounded replay: Python and
  platform, the dependency lockfile hash and the code git SHA. Solver versions and settings are
  added by the steps that use solvers.
* :func:`rng` gives a PCG64 generator whose stream depends only on a root seed and a tuple of
  stable keys (e.g. ``("E8", batch, path, policy)``), so streams can be assigned explicitly
  and recorded.
* :func:`correlated_normal` draws correlated normals as ``standard_normal @ cholesky(cov).T``.
  ``Generator.multivariate_normal`` is not used: its fixed-seed draws differ between numpy
  1.26 (BQuant) and 2.x, which would break cross-environment replay.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rpp.storage.hashing import sha256_file

RNG_ALGORITHM = "PCG64"


def _git_sha(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _git_dirty(repo: Path) -> bool | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip())


def environment_manifest(repo_root: Path) -> dict[str, Any]:
    lock = repo_root / "uv.lock"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "lockfile_sha256": sha256_file(lock) if lock.is_file() else None,
        "git_sha": _git_sha(repo_root),
        "git_dirty": _git_dirty(repo_root),
        "rng_algorithm": RNG_ALGORITHM,
    }


def _key_to_int(key: object) -> int:
    digest = hashlib.sha256(repr(key).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def rng(root_seed: int, *keys: object) -> np.random.Generator:
    """Deterministic generator for a named stream. Same (seed, keys) -> same stream everywhere."""
    spawn_key = tuple(_key_to_int(k) for k in keys)
    ss = np.random.SeedSequence(entropy=root_seed, spawn_key=spawn_key)
    return np.random.Generator(np.random.PCG64(ss))


def correlated_normal(
    gen: np.random.Generator,
    mean: NDArray[np.float64],
    cov: NDArray[np.float64],
    size: int,
) -> NDArray[np.float64]:
    """``size`` draws from N(mean, cov), shape ``(size, n)``, stable across numpy 1.26 and 2.x.

    Uses the lower Cholesky factor ``L`` (``cov = L @ L.T``) and ``Z @ L.T`` with ``Z`` standard
    normal. ``cov`` must be symmetric positive definite. It is never repaired: a matrix that the
    Cholesky factorisation rejects raises ``numpy.linalg.LinAlgError``. A nearly singular matrix
    can still factorise, so callers must check conditioning where it matters.
    """
    mean_arr = np.asarray(mean, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    if mean_arr.ndim != 1 or cov_arr.shape != (mean_arr.shape[0], mean_arr.shape[0]):
        raise ValueError(f"mean must be (n,) and cov (n, n); got {mean_arr.shape}, {cov_arr.shape}")
    if not np.allclose(cov_arr, cov_arr.T, rtol=0.0, atol=1e-12):
        raise ValueError("cov must be symmetric")
    n = mean_arr.shape[0]
    chol = np.linalg.cholesky(cov_arr)
    z = gen.standard_normal((size, n))
    out: NDArray[np.float64] = mean_arr + z @ chol.T
    return out
