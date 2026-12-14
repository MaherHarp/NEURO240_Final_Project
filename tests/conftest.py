"""Shared fixtures and helpers for the CPU test suite.

These tests are adversarial: they encode the charter's guarantees as executable checks and are
written to *fail* when the implementation does not provide them (charter §10: "Test actual risks,
not restatements of the implementation").

Everything here is a fixture, never experimental data. No network, no model, no GPU. The two problem
sets below are the only generated objects the suite needs:

``small_set``
    n=24 problems, bound to ``evidence_round=3``. Used for every unit-level assertion. Small enough
    that a failure is inspectable by hand.
``stat_set``
    n=1200 problems, bound. Used only for the statistical properties that need sample size
    (observation reliability, conditional independence across agents, label-order balance,
    uid-does-not-predict-state). Generation costs ~0.3 s, so it stays session-scoped.

Statistical tolerances are always derived from a stated number of sigmas of the binomial standard
error rather than hardcoded, so a tolerance can be read as "how surprising would this have to be".
"""
from __future__ import annotations

import math
from typing import Iterable

import pytest

from fcons.config import ProtocolConfig, TaskConfig
from fcons.task import Observation, Problem, ProblemTruth, bind_protocol, generate_problem_set

#: Rounds of the frozen protocol, used to sweep "every round" assertions.
PROTOCOL = ProtocolConfig()
EVIDENCE_ROUND = PROTOCOL.evidence_round

SMALL_CONFIG = TaskConfig(n_problems=24)
STAT_CONFIG = TaskConfig(n_problems=1200)


# ------------------------------------------------------------------------------------- tolerances
def binom_tol(p: float, n: int, sigmas: float = 4.5) -> float:
    """``sigmas`` standard errors of a Binomial(n, p) proportion.

    4.5 sigma is the default: with a few dozen simultaneous checks in one test, a 2- or 3-sigma
    bound would fire on noise alone, and a genuine leak or imbalance is a gross effect, not a
    2-sigma one.
    """
    return sigmas * math.sqrt(max(p * (1.0 - p), 1e-9) / n)


# --------------------------------------------------------------------------- synthetic evidence
def obs(
    source_id: str,
    points_to: int,
    reliability: float,
    *,
    delivery_round: int = 0,
    owner: str = "A1",
    kind: str = "private",
) -> Observation:
    """A hand-built observation, for the Bayesian reference tests."""
    return Observation(
        source_id=source_id,
        points_to=points_to,
        reliability=reliability,
        delivery_round=delivery_round,
        owner=owner,
        kind=kind,
    )


# ------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def protocol() -> ProtocolConfig:
    return PROTOCOL


@pytest.fixture(scope="session")
def small_config() -> TaskConfig:
    return SMALL_CONFIG


@pytest.fixture(scope="session")
def _small_raw() -> tuple[list[Problem], dict[str, ProblemTruth]]:
    return generate_problem_set(SMALL_CONFIG)


@pytest.fixture(scope="session")
def small_set(_small_raw) -> tuple[list[Problem], dict[str, ProblemTruth]]:
    """n=24 problems bound to the protocol's evidence round, plus their truths."""
    problems, truths = _small_raw
    return bind_protocol(problems, EVIDENCE_ROUND), truths


@pytest.fixture(scope="session")
def unbound_set(_small_raw) -> tuple[list[Problem], dict[str, ProblemTruth]]:
    """The same n=24 set *before* ``bind_protocol`` — new evidence must be invisible."""
    problems, truths = _small_raw
    return problems, truths


@pytest.fixture()
def problems(small_set) -> list[Problem]:
    return small_set[0]


@pytest.fixture()
def truths(small_set) -> dict[str, ProblemTruth]:
    return small_set[1]


@pytest.fixture(params=SMALL_CONFIG.label_pairs, ids=lambda pair: "+".join(pair))
def problem(small_set, request) -> Problem:
    """One representative non-control problem, once per configured label pair.

    Parsing, injection and rendering are all label-pair sensitive: ``other_label`` below exists
    precisely because a label from the *other* configured pair must never parse for this problem,
    and a test that only ever saw ``TYPE-K``/``TYPE-M`` would not notice a rule that happened to be
    written for that pair alone. Every test taking a single problem therefore runs against both.
    """
    wanted = frozenset(request.param)
    return next(
        p
        for p in small_set[0]
        if not p.is_control and frozenset(p.label_map) == wanted
    )


@pytest.fixture(scope="session")
def stat_set() -> tuple[list[Problem], dict[str, ProblemTruth]]:
    """n=1200 problems bound to the protocol, for the statistical checks only."""
    problems, truths = generate_problem_set(STAT_CONFIG)
    return bind_protocol(problems, EVIDENCE_ROUND), truths


# --------------------------------------------------------------------------------------- helpers
def other_label(problem: Problem, cfg: TaskConfig = SMALL_CONFIG) -> str:
    """A displayed label from a *different* label pair — must never parse for this problem."""
    for pair in cfg.label_pairs:
        for lab in pair:
            if lab not in problem.label_map:
                return lab
    raise AssertionError("every configured label pair is in use by this problem")


def flatten_keys(obj: object, prefix: str = "") -> Iterable[str]:
    """Every dict key reachable inside a nested dict/list structure, as dotted paths."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            yield str(k)
            yield from flatten_keys(v, path)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from flatten_keys(v, prefix)
