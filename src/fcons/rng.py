"""Deterministic seed derivation.

Every random choice in this project is derived from the experiment seed plus a *namespaced path*
(problem uid, agent id, round, condition, ...). Nothing uses a global RNG and nothing depends on
call order, so an interrupted run resumed later reproduces exactly the same choices. This is what
makes the store idempotent (charter §10).
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable

import numpy as np

_MASK64 = (1 << 64) - 1


def _canon(parts: Iterable[Any]) -> str:
    out = []
    for p in parts:
        if isinstance(p, float):
            # repr of a float is exact and round-trippable; avoids platform formatting drift
            out.append(repr(p))
        else:
            out.append(str(p))
    return "\x1f".join(out)


def derive_seed(namespace: str, *parts: Any) -> int:
    """A stable 63-bit seed from a namespace and an arbitrary key path.

    Stable across processes, platforms and Python versions (blake2b, not ``hash()``).
    """
    h = hashlib.blake2b(
        (namespace + "\x1e" + _canon(parts)).encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(h, "big") & (_MASK64 >> 1)


def rng(namespace: str, *parts: Any) -> np.random.Generator:
    """A fresh numpy Generator for this exact key path."""
    return np.random.default_rng(derive_seed(namespace, *parts))


def stable_unit_interval(namespace: str, *parts: Any) -> float:
    """A deterministic value in [0, 1) for this key path — used for split assignment."""
    h = hashlib.blake2b(
        (namespace + "\x1e" + _canon(parts)).encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(h, "big") / 2.0**64
