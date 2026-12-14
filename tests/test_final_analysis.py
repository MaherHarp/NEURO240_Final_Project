"""Tests for the pre-freeze analysis additions that bring the code in line with EXPERIMENT_PLAN.md.

Same rule as ``test_prereg_additions.py``: each test targets a way the number could be wrong --
double-counting, a leaked or mis-chosen selection, or an interval that is too narrow -- rather than
re-stating the implementation. See DECISIONS.md D-022.
"""
from __future__ import annotations

import math

import pytest

from fcons.analysis import (
    PREDICATES,
    analysable,
    calibration_tables,
    exact_zero_event_upper,
    within_trajectory_difference,
)


class _O:
    """Minimal outcome stand-in carrying only the fields the code under test reads."""

    def __init__(self, uid, *, majority_states=(1,) * 6, n_correct=(6,) * 6, evidence_round=3,
                 final=True, is_control=False, branch_id="", condition="ordinary"):
        self.problem_uid = uid
        self.majority_states = majority_states
        self.n_correct_answers = n_correct
        self.unanimous_states = (None,) * 6
        self.evidence_round = evidence_round
        self.final_majority_correct = final
        self.is_control = is_control
        self.branch_id = branch_id
        self.condition = condition
        self.n_agents = 6
        self.n_rounds = 6


def test_round2_majority_predicate_applies_to_the_arm_without_evidence():
    """H3(i) compares ordinary with independent_vote at round 2. The pre-evidence predicate is None
    for independent_vote by design, which would void the contrast; this one must not be."""
    iv = _O("p", evidence_round=None, n_correct=(4, 4, 4, 4, 4, 4))
    assert PREDICATES["majority_correct_pre_evidence"](iv) is None
    assert PREDICATES["majority_correct_at_round2"](iv) is True
    tied = _O("p", majority_states=(1, 1, None, 1, 1, 1), n_correct=(4, 4, 3, 4, 4, 4))
    assert PREDICATES["majority_correct_at_round2"](tied) is None, "a 3-3 vote is unresolved"


def test_zero_event_bound_matches_the_pre_registered_numbers():
    # EXPERIMENT_PLAN H1 power note: 1.65 % at n=180, 2.16 % train+val (137), 6.73 % test (43)
    assert exact_zero_event_upper(180) == pytest.approx(0.0165, abs=5e-4)
    assert exact_zero_event_upper(137) == pytest.approx(0.0216, abs=5e-4)
    assert exact_zero_event_upper(43) == pytest.approx(0.0673, abs=5e-4)
    assert exact_zero_event_upper(0) is None


def test_analysable_drops_controls_and_policy_branches():
    outs = [_O("a"), _O("b", is_control=True), _O("c", branch_id="fixed_time@3")]
    assert [o.problem_uid for o in analysable(outs)] == ["a"]


def test_within_trajectory_difference_shares_one_denominator():
    """A trajectory unresolved on either side leaves BOTH rates, so they are over the same trials."""
    outs = [
        _O("p1", final=True, n_correct=(6, 6, 2, 6, 6, 6)),   # pre wrong, final right
        _O("p2", final=None, n_correct=(6, 6, 6, 6, 6, 6)),   # final unresolved -> excluded
        _O("p3", final=True, majority_states=(1, 1, None, 1, 1, 1)),  # pre unresolved -> excluded
        _O("p4", final=False, n_correct=(6, 6, 6, 6, 6, 6)),  # pre right, final wrong
    ]
    d = within_trajectory_difference(outs, "final_majority_correct",
                                     "majority_correct_pre_evidence", n_boot=200)
    assert d["n_trials"] == 2 and d["n_excluded_trials"] == 2
    assert d["rate_a"] == 0.5 and d["rate_b"] == 0.5 and d["point"] == 0.0
    assert d["n_discordant_a_only"] == 1 and d["n_discordant_b_only"] == 1


def test_within_trajectory_interval_resamples_problems_not_rows():
    """20 problems each contributing 5 identical trajectories: a row bootstrap would treat that as
    100 independent trials. The cluster interval must be no narrower than for 20 single trials."""
    def build(copies):
        outs = []
        for i in range(20):
            good = i % 2 == 0
            for _ in range(copies):
                outs.append(_O(f"p{i}", final=good, n_correct=(6, 6, 6 if not good else 2, 6, 6, 6)))
        return outs

    one = within_trajectory_difference(build(1), "final_majority_correct",
                                       "majority_correct_pre_evidence", n_boot=2000)
    five = within_trajectory_difference(build(5), "final_majority_correct",
                                        "majority_correct_pre_evidence", n_boot=2000)
    w1 = one["ci_high"] - one["ci_low"]
    w5 = five["ci_high"] - five["ci_low"]
    assert five["n_problems"] == 20
    assert w5 >= 0.9 * w1, "duplicated trajectories must not shrink a problem-clustered interval"


def test_calibration_widening_is_round_last_minus_round_first_and_clustered():
    rows = []
    for i in range(30):
        for rd in range(6):
            for a in range(6):
                rows.append({"problem_uid": f"p{i}", "condition": "ordinary", "round": rd,
                             "agent_id": f"A{a}", "split": "train",
                             "forecast": 0.80 + 0.02 * rd, "correct": (a + i) % 5 != 0,
                             "answer_state": 1})
    t = calibration_tables(rows, {}, n_boot=300)["by_condition"]["ordinary"]
    assert t["gap_widening"]["from_round"] == 0 and t["gap_widening"]["to_round"] == 5
    # forecasts rise by 0.10 across rounds while accuracy is constant -> widening is +0.10
    assert t["gap_widening"]["point"] == pytest.approx(0.10, abs=1e-9)
    assert t["n_problems"] == 30
    assert all(r["n"] == 180 for r in t["gap_by_round"])


def test_probe_evaluation_on_test_refuses_without_a_frozen_layer(tmp_path):
    """Selecting the capture layer on the held-out split is what the freeze forbids (§8.3)."""
    from fcons.probe_analysis import run_target

    with pytest.raises(ValueError, match="frozen"):
        run_target(str(tmp_path), "nope", None, "answer_change", eval_split="test",  # type: ignore[arg-type]
                   allow_test=True)


def test_trigger_threshold_is_calibrated_per_trajectory_not_per_decision_point():
    """A policy fires at the first eligible round whose score crosses the threshold, so its realized
    rate is P(max score over rounds >= threshold). Calibrating on individual decision points would
    overshoot the pre-registered 0.30 budget."""
    import numpy as np

    from fcons.interventions import calibrate_threshold

    rng = np.random.default_rng(0)
    s = rng.random((1000, 2))  # 1000 trajectories x 2 eligible rounds
    thr_rows = calibrate_threshold(list(s.ravel()), 0.30)
    thr_traj = calibrate_threshold(list(s.max(axis=1)), 0.30)
    rate_rows = float((s.max(axis=1) >= thr_rows).mean())
    rate_traj = float((s.max(axis=1) >= thr_traj).mean())
    assert abs(rate_traj - 0.30) < 0.01
    assert rate_rows > 0.45, "per-row calibration overshoots: this is why the unit was changed"
    assert not math.isclose(thr_rows, thr_traj)
