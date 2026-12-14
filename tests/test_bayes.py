"""Adversarial tests for the exact Bayesian reference (charter §5).

Charter §5: "Implement an exact Bayesian reference in log-odds space over the generated raw
observations. Count each observation once, even if it is repeated in a conversation. Verify this
calculation against hand-computable cases."

Everything here is checked against values computed by hand, not against a second implementation of
the same formula. The reliability -> log-likelihood-ratio map is

    k(r) = log(r / (1 - r))

    r = 0.60 -> log(0.6/0.4) = log(3/2) = 0.405465108108164...
    r = 0.70 -> log(0.7/0.3) = log(7/3) = 0.847297860387203...
    r = 0.75 -> log(0.75/0.25) = log 3  = 1.098612288668110...
    r = 0.80 -> log(0.8/0.2) = log 4    = 1.386294361119891...
    r = 0.90 -> log(0.9/0.1) = log 9    = 2.197224577336220...

A reading pointing to latent state 1 contributes +k(r); one pointing to state 0 contributes -k(r).
Tolerance is 1e-12 throughout: the reference is a signed sum of five constants, so anything larger
than double-rounding noise is a bug, not a numerical limitation.

The second half of the file enforces the charter's *information asymmetry* rules: the pooled
reference is an information-rich comparator and must never be presentable as an equal-information
baseline, and an agent-side reference must never contain another agent's private readings.
"""
from __future__ import annotations

import itertools
import math
import random

import pytest

from conftest import EVIDENCE_ROUND, obs
from fcons.evidence import (
    TIE_EPS,
    EvidenceConflictError,
    agent_available_reference,
    agent_private_reference,
    bayes_decision,
    dedup_observations,
    llr_toward_state1,
    logit,
    pooled_reference,
    posterior_log_odds,
    posterior_prob_state1,
)

# Hand-computed constants (see module docstring).
LOG_3_2 = 0.4054651081081644   # r = 0.60
LOG_7_3 = 0.8472978603872037   # r = 0.70
LOG_3 = 1.0986122886681098     # r = 0.75
LOG_4 = 1.3862943611198906     # r = 0.80
LOG_9 = 2.1972245773362196     # r = 0.90

TOL = 1e-12


# ------------------------------------------------------------------ hand-computed log-odds cases
@pytest.mark.parametrize(
    "reliability, expected",
    [(0.60, LOG_3_2), (0.70, LOG_7_3), (0.75, LOG_3), (0.80, LOG_4), (0.90, LOG_9)],
)
def test_logit_matches_hand_computed_values(reliability: float, expected: float) -> None:
    assert logit(reliability) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize(
    "readings, expected",
    [
        # one reading toward state 1 at r=0.8  ->  +log 4
        ([(1, 0.80)], LOG_4),
        # one reading toward state 0 at r=0.8  ->  -log 4
        ([(0, 0.80)], -LOG_4),
        # r=0.8 and r=0.75 both toward state 1 -> log 4 + log 3 = log 12 = 2.484906649788000...
        ([(1, 0.80), (1, 0.75)], 2.4849066497880004),
        # r=0.8 -> 1, r=0.7 -> 0, r=0.6 -> 1 : log4 - log(7/3) + log(3/2)
        #   = log(4 * (3/7) * (3/2)) = log(18/7) = 0.944461608840851...
        ([(1, 0.80), (0, 0.70), (1, 0.60)], 0.9444616088408515),
        # two readings toward state 0 at r=0.9 -> -2 log 9 = -log 81 = -4.394449154672439
        ([(0, 0.90), (0, 0.90)], -4.394449154672439),
        # r=0.9 -> 1 against r=0.6 -> 0 : log 9 - log(3/2) = log 6 = 1.791759469228055
        ([(1, 0.90), (0, 0.60)], 1.791759469228055),
    ],
)
def test_posterior_log_odds_hand_computed(readings, expected) -> None:
    items = [obs(f"S-{i:02d}", pt, r) for i, (pt, r) in enumerate(readings)]
    assert posterior_log_odds(items) == pytest.approx(expected, abs=TOL)


def test_prior_log_odds_is_added_exactly() -> None:
    items = [obs("S-01", 1, 0.80)]
    assert posterior_log_odds(items, prior_log_odds=LOG_3) == pytest.approx(LOG_4 + LOG_3, abs=TOL)
    # a zero prior is the balanced prior the task statement gives the agents
    assert posterior_log_odds(items, prior_log_odds=0.0) == pytest.approx(LOG_4, abs=TOL)


def test_llr_sign_convention_is_toward_state_1() -> None:
    assert llr_toward_state1(1, 0.75) == pytest.approx(LOG_3, abs=TOL)
    assert llr_toward_state1(0, 0.75) == pytest.approx(-LOG_3, abs=TOL)


# -------------------------------------------------------------------------------- exact tie rules
def test_symmetric_pair_is_exactly_zero_and_has_no_decision() -> None:
    """One reading each way at the SAME reliability is an exact tie, not a coin flip.

    A reference that silently returned 0 or 1 here would manufacture Bayesian "accuracy" out of an
    undetermined case (charter §5 distinguishes hidden-state accuracy from agreement with the
    Bayesian decision).
    """
    pair = [obs("S-01", 1, 0.70), obs("S-02", 0, 0.70)]
    lo = posterior_log_odds(pair)
    assert lo == 0.0  # exactly, not approximately
    decision = bayes_decision(lo)
    assert decision is None
    # explicitly not a falsy 0 (or a truthy 1): an unresolved reference must be unresolved
    assert not isinstance(decision, int)
    assert posterior_prob_state1(lo) == 0.5


def test_tie_epsilon_is_not_a_wide_band() -> None:
    """A genuinely informative reference must not be swallowed by the tie band."""
    assert bayes_decision(TIE_EPS) is None
    assert bayes_decision(-TIE_EPS) is None
    assert bayes_decision(1e-6) == 1
    assert bayes_decision(-1e-6) == 0
    assert TIE_EPS <= 1e-9, "the tie band must be numerical noise, not a substantive threshold"


# ----------------------------------------------------------------------- numerical safety of prob
@pytest.mark.parametrize("log_odds", [-40.0, -5.0, -1e-9, 0.0, 1e-9, 5.0, 40.0])
def test_posterior_prob_matches_closed_form(log_odds: float) -> None:
    assert posterior_prob_state1(log_odds) == pytest.approx(
        1.0 / (1.0 + math.exp(-log_odds)), abs=1e-15
    )


@pytest.mark.parametrize("log_odds", [800.0, -800.0, 1e6, -1e6])
def test_posterior_prob_is_overflow_safe_at_extremes(log_odds: float) -> None:
    """``1/(1+exp(-L))`` overflows at L=-800; the implementation must not."""
    p = posterior_prob_state1(log_odds)
    assert 0.0 <= p <= 1.0
    assert math.isfinite(p)
    assert (p > 0.5) == (log_odds > 0)


# ------------------------------------------------------------------- dedup and order independence
def test_repeated_observation_counted_once_bit_identically() -> None:
    """Charter §5: "Count each observation once, even if it is repeated in a conversation." """
    unique = [obs("S-01", 1, 0.80), obs("S-02", 0, 0.70), obs("S-03", 1, 0.60)]
    baseline = posterior_log_odds(unique)
    assert baseline == pytest.approx(0.9444616088408515, abs=TOL)

    repeated = [o for o in unique for _ in range(7)]
    rnd = random.Random(0)
    rnd.shuffle(repeated)
    assert posterior_log_odds(repeated) == baseline  # bit-identical, not approx

    assert len(dedup_observations(repeated)) == 3


def test_dedup_tolerates_the_same_broadcast_held_by_several_agents() -> None:
    """Identical content under different ``owner``/``delivery_round`` is one observation."""
    a = obs("N-01", 1, 0.75, delivery_round=3, owner="A1", kind="new_evidence")
    b = obs("N-01", 1, 0.75, delivery_round=3, owner="A4", kind="new_evidence")
    c = obs("N-01", 1, 0.75, delivery_round=9, owner="broadcast", kind="new_evidence")
    assert len(dedup_observations([a, b, c])) == 1
    assert posterior_log_odds([a, b, c]) == pytest.approx(LOG_3, abs=TOL)


def test_order_independence_over_every_permutation() -> None:
    items = [
        obs("S-01", 1, 0.80),
        obs("S-02", 0, 0.70),
        obs("S-03", 1, 0.60),
        obs("S-04", 1, 0.75),
    ]
    values = {posterior_log_odds(list(p)) for p in itertools.permutations(items)}
    assert len(values) == 1, f"summation is order dependent: {sorted(values)}"


def test_conflicting_duplicate_source_raises() -> None:
    """The guard against a fabricated observation entering the reference.

    A scripted injected message that cited an existing source with a different value, or a
    double-counting bug in message handling, must be loud rather than silently halving the evidence.
    """
    with pytest.raises(EvidenceConflictError):
        posterior_log_odds([obs("S-01", 1, 0.80), obs("S-01", 0, 0.80)])
    with pytest.raises(EvidenceConflictError):
        posterior_log_odds([obs("S-01", 1, 0.80), obs("S-01", 1, 0.70)])
    # and the error is a ValueError, so a caller catching ValueError still sees it
    assert issubclass(EvidenceConflictError, ValueError)


def test_dedup_false_disables_the_guarantee_explicitly() -> None:
    """``dedup=False`` exists for internal reuse; it must be the only way to double count."""
    dup = [obs("S-01", 1, 0.80), obs("S-01", 1, 0.80)]
    assert posterior_log_odds(dup, dedup=False) == pytest.approx(2 * LOG_4, abs=TOL)
    assert posterior_log_odds(dup) == pytest.approx(LOG_4, abs=TOL)


# ---------------------------------------------------------------------------- domain restrictions
@pytest.mark.parametrize("bad", [0.5, 1.0, 0.0, 1.5, -0.2, 0.49999])
def test_reliability_outside_the_open_interval_raises(bad: float) -> None:
    with pytest.raises(ValueError):
        logit(bad)


@pytest.mark.parametrize("bad", [-1, 2, None, True])
def test_points_to_outside_0_1_raises(bad) -> None:
    if bad is True:
        # bool is an int subclass; ``True in (0, 1)`` is True, so this one is allowed through by
        # design. Assert the numeric behaviour rather than pretending it raises.
        assert llr_toward_state1(bad, 0.8) == pytest.approx(LOG_4, abs=TOL)
        return
    with pytest.raises(ValueError):
        llr_toward_state1(bad, 0.8)


# ------------------------------------------------------------------ pooled reference, per problem
def test_pooled_reference_is_monotone_in_delivery(problem) -> None:
    """Charter §6: new observations are delivered at a fixed round, and not before."""
    pre = pooled_reference(problem, EVIDENCE_ROUND - 1)
    post = pooled_reference(problem, EVIDENCE_ROUND)

    assert post.n_observations > pre.n_observations, "delivery added no observations"
    assert post.n_observations - pre.n_observations == len(problem.new_evidence)

    new_lo = math.fsum(
        llr_toward_state1(o.points_to, o.reliability) for o in problem.new_evidence
    )
    assert post.log_odds == pytest.approx(pre.log_odds + new_lo, abs=TOL)

    # nothing changes across the rounds in between deliveries
    for r in range(0, EVIDENCE_ROUND):
        assert pooled_reference(problem, r).n_observations == pre.n_observations


def test_pooled_reference_counts_every_generated_observation(problems) -> None:
    for p in problems:
        k = len(p.private[p.agent_ids[0]])
        n_agents = len(p.agent_ids)
        m = len(p.new_evidence)
        assert pooled_reference(p, EVIDENCE_ROUND).n_observations == n_agents * k + m


# --------------------------------------------------------- agent-side references and asymmetry
def test_agent_available_never_contains_another_agents_private_reading(problems) -> None:
    for p in problems:
        others_private = {
            o.source_id for a in p.agent_ids for o in p.private[a]
        }
        for a in p.agent_ids:
            own_ids = {o.source_id for o in p.private[a]}
            foreign = others_private - own_ids
            for r in range(0, EVIDENCE_ROUND + 1):
                held = {o.source_id for o in p.observations_for(a, r)}
                assert not (held & foreign), (
                    f"{p.problem_uid}/{a}@r{r} holds foreign private sources "
                    f"{sorted(held & foreign)}"
                )
                # and the Reference built from it counts exactly those sources
                ref = agent_available_reference(p, a, r)
                assert ref.n_observations == len(held)
                assert ref.agent_id == a


def test_agent_private_reference_ignores_broadcast_evidence(problems) -> None:
    for p in problems:
        for a in p.agent_ids:
            priv = agent_private_reference(p, a, EVIDENCE_ROUND)
            avail = agent_available_reference(p, a, EVIDENCE_ROUND)
            assert priv.n_observations == len(p.private[a])
            assert avail.n_observations == len(p.private[a]) + len(p.new_evidence)


def test_pooled_is_not_an_equal_information_baseline(problems) -> None:
    """Charter §2/§5: the pooled reference must never be treated as equal-information.

    The accounting is the claim: pooled sees ``n_agents * k + m`` readings, an agent sees ``k + m``.
    """
    for p in problems:
        n_agents = len(p.agent_ids)
        k = len(p.private[p.agent_ids[0]])
        m = len(p.new_evidence)
        pooled = pooled_reference(p, EVIDENCE_ROUND)
        assert pooled.n_observations == n_agents * k + m
        assert pooled.agent_id is None, "a pooled reference has no owning agent"

        for a in p.agent_ids:
            avail = agent_available_reference(p, a, EVIDENCE_ROUND)
            assert avail.n_observations == k + m
            assert avail.n_observations < pooled.n_observations
            assert pooled.n_observations - avail.n_observations == (n_agents - 1) * k

        assert pooled.kind == "pooled"
        assert agent_available_reference(p, p.agent_ids[0], 0).kind == "agent_available"


def test_pooled_equals_the_dedup_sum_of_all_agent_private_plus_new(problem) -> None:
    """A consistency identity: pooling is exactly summing disjoint private sets plus broadcast."""
    total = math.fsum(
        agent_private_reference(problem, a, EVIDENCE_ROUND).log_odds
        for a in problem.agent_ids
    ) + math.fsum(
        llr_toward_state1(o.points_to, o.reliability) for o in problem.new_evidence
    )
    assert pooled_reference(problem, EVIDENCE_ROUND).log_odds == pytest.approx(total, abs=1e-10)


def test_reference_prob_and_decision_are_consistent(problems) -> None:
    for p in problems[:6]:
        for r in (0, EVIDENCE_ROUND):
            for ref in [pooled_reference(p, r)] + [
                agent_available_reference(p, a, r) for a in p.agent_ids
            ]:
                assert ref.prob_state1 == pytest.approx(
                    posterior_prob_state1(ref.log_odds), abs=1e-15
                )
                assert ref.decision == bayes_decision(ref.log_odds)
                assert ref.round_idx == r
                assert set(ref.as_dict()) == {
                    "kind",
                    "agent_id",
                    "round_idx",
                    "n_observations",
                    "log_odds",
                    "decision",
                    "prob_state1",
                }
