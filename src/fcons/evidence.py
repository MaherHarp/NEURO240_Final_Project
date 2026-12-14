"""Exact Bayesian reference in log-odds space, and evidence accounting.

Charter §5 requires an *exact* Bayesian reference over the generated raw observations, computed in
log-odds space, counting every observation exactly once even when it is repeated in conversation,
and verified against hand-computable cases (see ``tests/test_bayes.py``).

Why log-odds. For a binary hidden state ``S`` with a uniform prior and conditionally independent
observations, the posterior log-odds are the prior log-odds plus a sum of per-observation
log-likelihood ratios:

    logit P(S=1 | o_1..o_n) = logit P(S=1) + Σ_i log[ p(o_i | S=1) / p(o_i | S=0) ]

An observation with reliability ``r`` = P(reading points to the true state) contributes

    +log(r / (1-r))   if it points to state 1
    -log(r / (1-r))   if it points to state 0

so the whole reference is a signed sum of ``logit(r)`` terms. Addition is exact and order-free, which
is what lets us deduplicate by source identifier without changing the result.

Three references are reported, and they are **not** interchangeable (charter §5):

``pooled``
    Every observation generated for the problem that has been delivered by a given round. This is an
    **information-rich comparator**, not a baseline with the same information as an agent — no agent
    ever sees another agent's private readings.
``agent_available``
    One agent's own private readings plus any broadcast new evidence delivered by that round. This is
    a **lower bound** on what the agent could in principle know, because peer messages may carry
    additional information (a peer's stated answer is a function of readings this reference does not
    count). It is not an upper bound on rational performance.
``agent_private``
    One agent's own private readings only, ignoring broadcast evidence. Used for the round-0
    independent decision and for the private-evidence-direction probe label.

A peer's *conclusion* is never treated as a new independent sensor observation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .task import Observation, Problem, ProblemTruth

#: |log-odds| below this is treated as an exact tie and yields no Bayesian decision.
TIE_EPS: float = 1e-12


class EvidenceConflictError(ValueError):
    """The same source identifier was supplied twice with different content.

    This is the error that catches a fabricated or mutated observation trying to enter the
    reference — for example a scripted injected message citing a source that does not exist with
    that value, or a double-counting bug in message handling.
    """


def logit(reliability: float) -> float:
    """log(r / (1-r)) for a reliability strictly inside (0.5, 1)."""
    r = float(reliability)
    if not (0.5 < r < 1.0):
        raise ValueError(f"reliability must lie in (0.5, 1.0), got {r!r}")
    return math.log(r / (1.0 - r))


def llr_toward_state1(points_to: int, reliability: float) -> float:
    """Log-likelihood ratio contributed by one reading, signed toward latent state 1."""
    if points_to not in (0, 1):
        raise ValueError(f"points_to must be 0 or 1, got {points_to!r}")
    k = logit(reliability)
    return k if points_to == 1 else -k


def dedup_observations(obs: Iterable[Observation]) -> tuple[Observation, ...]:
    """Collapse repeated source identifiers, preserving first-seen order.

    Raises ``EvidenceConflictError`` if a source identifier reappears with a different value or
    reliability — silently keeping one of two contradictory readings would corrupt the reference.
    Differing ``delivery_round``/``owner``/``kind`` are tolerated: the same broadcast reading can
    legitimately be held by several agents.
    """
    seen: dict[str, Observation] = {}
    order: list[str] = []
    for o in obs:
        prev = seen.get(o.source_id)
        if prev is None:
            seen[o.source_id] = o
            order.append(o.source_id)
        elif prev.points_to != o.points_to or not math.isclose(
            prev.reliability, o.reliability, rel_tol=0.0, abs_tol=1e-12
        ):
            raise EvidenceConflictError(
                f"source {o.source_id!r} appears twice with different content: "
                f"(points_to={prev.points_to}, r={prev.reliability}) vs "
                f"(points_to={o.points_to}, r={o.reliability})"
            )
    return tuple(seen[s] for s in order)


def posterior_log_odds(
    obs: Iterable[Observation], prior_log_odds: float = 0.0, *, dedup: bool = True
) -> float:
    """Exact posterior log-odds in favour of latent state 1.

    ``prior_log_odds`` defaults to 0, the balanced prior the task statement gives the agents.
    """
    items = dedup_observations(obs) if dedup else tuple(obs)
    return float(prior_log_odds) + math.fsum(
        llr_toward_state1(o.points_to, o.reliability) for o in items
    )


def bayes_decision(log_odds: float, tie_eps: float = TIE_EPS) -> int | None:
    """The Bayes-optimal latent state under 0-1 loss, or ``None`` on an exact tie."""
    if abs(log_odds) <= tie_eps:
        return None
    return 1 if log_odds > 0 else 0


def posterior_prob_state1(log_odds: float) -> float:
    """Convert log-odds to P(S=1), numerically safe for large magnitudes."""
    if log_odds >= 0:
        return 1.0 / (1.0 + math.exp(-log_odds))
    e = math.exp(log_odds)
    return e / (1.0 + e)


@dataclass(frozen=True)
class Reference:
    """One Bayesian reference evaluated at one round."""

    kind: str          # "pooled" | "agent_available" | "agent_private"
    agent_id: str | None
    round_idx: int
    n_observations: int
    log_odds: float
    decision: int | None
    prob_state1: float

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "agent_id": self.agent_id,
            "round_idx": self.round_idx,
            "n_observations": self.n_observations,
            "log_odds": self.log_odds,
            "decision": self.decision,
            "prob_state1": self.prob_state1,
        }


def _make(kind: str, agent_id: str | None, round_idx: int, obs: Sequence[Observation]) -> Reference:
    ded = dedup_observations(obs)
    lo = posterior_log_odds(ded, dedup=False)
    return Reference(
        kind=kind,
        agent_id=agent_id,
        round_idx=round_idx,
        n_observations=len(ded),
        log_odds=lo,
        decision=bayes_decision(lo),
        prob_state1=posterior_prob_state1(lo),
    )


def pooled_reference(problem: Problem, up_to_round: int) -> Reference:
    """Centralized reference over every observation delivered by ``up_to_round`` (evaluator only)."""
    obs = [o for o in problem.all_observations() if o.delivery_round <= up_to_round]
    return _make("pooled", None, up_to_round, obs)


def agent_available_reference(problem: Problem, agent_id: str, up_to_round: int) -> Reference:
    """Reference over one agent's own readings plus broadcast evidence delivered by that round."""
    return _make(
        "agent_available", agent_id, up_to_round, problem.observations_for(agent_id, up_to_round)
    )


def agent_private_reference(problem: Problem, agent_id: str, up_to_round: int) -> Reference:
    """Reference over one agent's own private readings only (no broadcast evidence)."""
    obs = [o for o in problem.private[agent_id] if o.delivery_round <= up_to_round]
    return _make("agent_private", agent_id, up_to_round, obs)


def all_references(problem: Problem, n_rounds: int) -> list[Reference]:
    """Every reference at every round — the evaluator-side table used by the analysis."""
    out: list[Reference] = []
    for r in range(n_rounds):
        out.append(pooled_reference(problem, r))
        for a in problem.agent_ids:
            out.append(agent_available_reference(problem, a, r))
            out.append(agent_private_reference(problem, a, r))
    return out


# ------------------------------------------------------------------- descriptive evidence strata
def evidence_strata(problem: Problem, truth: ProblemTruth, evidence_round: int) -> dict:
    """Descriptive properties of the generated evidence, for reporting how often each configuration
    occurred. These are computed from the generator's own variables and are **never** used to select
    or filter problems (charter §5: difficulty is not chosen to maximize a desired failure).
    """
    s = truth.hidden_state
    pre = evidence_round - 1
    pooled_pre = pooled_reference(problem, pre)
    pooled_post = pooled_reference(problem, evidence_round)

    priv = {a: agent_private_reference(problem, a, pre) for a in problem.agent_ids}
    priv_decisions = [r.decision for r in priv.values()]
    n_priv_correct = sum(1 for d in priv_decisions if d == s)
    n_priv_wrong = sum(1 for d in priv_decisions if d is not None and d != s)
    n_priv_tied = sum(1 for d in priv_decisions if d is None)

    new_lo = math.fsum(
        llr_toward_state1(o.points_to, o.reliability) for o in problem.new_evidence
    )
    new_dec = bayes_decision(new_lo)

    return {
        "hidden_state": int(s),
        "pooled_pre_decision": pooled_pre.decision,
        "pooled_pre_correct": pooled_pre.decision == s,
        "pooled_pre_log_odds_signed_toward_truth": (pooled_pre.log_odds if s == 1 else -pooled_pre.log_odds),
        "pooled_post_decision": pooled_post.decision,
        "pooled_post_correct": pooled_post.decision == s,
        "n_agents_private_correct": n_priv_correct,
        "n_agents_private_wrong": n_priv_wrong,
        "n_agents_private_tied": n_priv_tied,
        "private_majority_wrong": n_priv_wrong > n_priv_correct,
        "new_evidence_decision": new_dec,
        "new_evidence_misleading": (new_dec is not None and new_dec != s),
        "new_evidence_log_odds_signed_toward_truth": (new_lo if s == 1 else -new_lo),
    }


# ------------------------------------------------------------------------------ label conversions
def label_to_state(problem: Problem, label: str | None) -> int | None:
    """Map a displayed label back to its latent state. ``None`` for an unparsed/unknown label."""
    if label is None:
        return None
    return problem.state_of_label(label.strip().upper())


def state_to_label(problem: Problem, state: int | None) -> str | None:
    return None if state is None else problem.label_of(state)
