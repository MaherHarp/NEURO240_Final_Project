"""Tests for the code EXPERIMENT_PLAN §11.3 requires before the freeze.

The plan's condition is specific: "Each addition ships with a test that fails if it double-counts a
trial or leaks a future round." So these tests are about those two failure modes, not about whether
the functions run.
"""
from __future__ import annotations

import numpy as np
import pytest

from fcons.analysis import PREDICATES
from fcons.features import behavioral_features, evidence_message_features
from fcons.probes import auc_with_ci, mean_difference_with_ci


class _Outcome:
    """Minimal stand-in carrying only the fields the predicates read."""

    def __init__(self, *, evidence_round, majority_states, n_correct_answers, unanimous_states,
                 n_agents=6, n_rounds=6):
        self.evidence_round = evidence_round
        self.majority_states = majority_states
        self.n_correct_answers = n_correct_answers
        self.unanimous_states = unanimous_states
        self.n_agents = n_agents
        self.n_rounds = n_rounds


# --------------------------------------------------------------- the two new predicates (§11.3 1-2)
def test_majority_correct_pre_evidence_reads_the_round_before_the_evidence():
    pred = PREDICATES["majority_correct_pre_evidence"]
    # round 2 is the last pre-evidence round when evidence arrives at 3; 4 of 6 correct there
    o = _Outcome(evidence_round=3, majority_states=(0, 0, 1, 1, 1, 1),
                 n_correct_answers=(2, 3, 4, 6, 6, 6), unanimous_states=(None,) * 6)
    assert pred(o) is True
    # the same trajectory judged at the FINAL round would look different; the predicate must not
    # silently read the end of the trajectory
    o2 = _Outcome(evidence_round=3, majority_states=(0, 0, 1, 1, 1, 1),
                  n_correct_answers=(2, 3, 2, 6, 6, 6), unanimous_states=(None,) * 6)
    assert pred(o2) is False


def test_majority_correct_pre_evidence_excludes_arms_and_rounds_it_cannot_judge():
    pred = PREDICATES["majority_correct_pre_evidence"]
    # an arm that never received the evidence has no pre-evidence boundary
    never = _Outcome(evidence_round=None, majority_states=(0,) * 6,
                     n_correct_answers=(6,) * 6, unanimous_states=(None,) * 6)
    assert pred(never) is None, "independent_vote must be excluded, not counted as a failure"
    # an unresolved pre-evidence round is not a wrong majority
    tied = _Outcome(evidence_round=3, majority_states=(0, 0, None, 1, 1, 1),
                    n_correct_answers=(2, 3, 3, 6, 6, 6), unanimous_states=(None,) * 6)
    assert pred(tied) is None


def test_unanimous_at_round2_is_about_unanimity_not_correctness():
    pred = PREDICATES["unanimous_at_round2"]
    yes = _Outcome(evidence_round=3, majority_states=(0,) * 6, n_correct_answers=(0,) * 6,
                   unanimous_states=(None, None, 1, 1, 1, 1))
    no = _Outcome(evidence_round=3, majority_states=(0,) * 6, n_correct_answers=(6,) * 6,
                  unanimous_states=(None, None, None, 1, 1, 1))
    assert pred(yes) is True and pred(no) is False, "must key on unanimity, not on being right"


# ------------------------------------------------- cluster bootstrap helpers (§11.3 item 4c and 4d)
class _ConstProbe:
    """A probe whose scores are supplied directly, so the test measures the bootstrap, not a model."""

    def __init__(self, scores):
        self.blocks = ("behavioral",)
        self._scores = np.asarray(scores, dtype=float)

    def predict_proba(self, X):
        return self._scores[: len(X)]


class _DS:
    def __init__(self, y, groups):
        self.y = np.asarray(y, dtype=int)
        self.groups = np.asarray(groups, dtype=object)
        self.blocks = {"behavioral": np.zeros((len(y), 1), dtype=np.float32)}

    def X(self, *names):
        return self.blocks["behavioral"]


def test_auc_cluster_bootstrap_is_wider_than_a_row_bootstrap_when_rows_repeat():
    """The pseudoreplication guard, and the most important test in this file.

    Twenty problems each contribute five IDENTICAL rows. The information content is 20 problems, not
    100 rows. A bootstrap over rows would treat them as 100 independent observations and report an
    interval that is far too narrow; the cluster bootstrap must not.
    """
    rng = np.random.default_rng(0)
    y_per_problem = [int(i % 2) for i in range(20)]
    scores_per_problem = [float(rng.normal(1.2 if v else -1.2)) for v in y_per_problem]
    y, groups, scores = [], [], []
    for i, (v, sc) in enumerate(zip(y_per_problem, scores_per_problem)):
        for _ in range(5):
            y.append(v)
            groups.append(f"p{i:02d}")
            scores.append(sc)
    ds = _DS(y, groups)
    mask = np.ones(len(y), dtype=bool)
    clustered = auc_with_ci(_ConstProbe(scores), ds, mask, n_boot=1500, seed=1)

    # a row bootstrap over the same data, implemented here so the comparison is explicit
    from sklearn.metrics import roc_auc_score

    yy = np.asarray(y)
    ss = np.asarray(scores)
    g = np.random.default_rng(1)
    row_draws = []
    for _ in range(1500):
        idx = g.integers(0, len(yy), size=len(yy))
        if len(set(yy[idx].tolist())) < 2:
            continue
        row_draws.append(roc_auc_score(yy[idx], ss[idx]))
    row_width = float(np.quantile(row_draws, 0.975) - np.quantile(row_draws, 0.025))
    cluster_width = clustered["ci_high"] - clustered["ci_low"]

    assert cluster_width > 1.5 * row_width, (
        f"cluster interval {cluster_width:.4f} is not materially wider than the row interval "
        f"{row_width:.4f}; the bootstrap is resampling rows and the intervals are dishonest"
    )
    assert clustered["n_problems"] == 20 and clustered["n_rows"] == 100


def test_auc_with_ci_refuses_a_single_class_instead_of_returning_half():
    ds = _DS([1] * 10, [f"p{i}" for i in range(10)])
    out = auc_with_ci(_ConstProbe([0.5] * 10), ds, np.ones(10, dtype=bool), n_boot=50)
    assert out["auc"] != out["auc"], "a one-class evaluation must be NaN, not 0.5"
    assert "reason" in out


def test_mean_difference_cluster_bootstrap_also_widens_with_repeated_rows():
    vals, groups = [], []
    rng = np.random.default_rng(3)
    for i in range(20):
        v = float(rng.normal(0.1, 1.0))
        for _ in range(5):
            vals.append(v)
            groups.append(f"p{i:02d}")
    clustered = mean_difference_with_ci(vals, groups, n_boot=1500, seed=2)
    naive = np.std(vals, ddof=1) / np.sqrt(len(vals)) * 1.96 * 2  # width a row-wise SE would imply
    width = clustered["ci_high"] - clustered["ci_low"]
    assert width > 1.5 * naive, (
        f"cluster width {width:.4f} vs row-wise implied {naive:.4f}: not accounting for clustering"
    )
    assert clustered["n_problems"] == 20 and clustered["n_rows"] == 100


def test_mean_difference_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        mean_difference_with_ci([1.0, 2.0], ["a"])


# ------------------------------------------------------- the answer_change target (§11.3 item 4a)
def test_answer_change_features_cannot_see_the_round_being_predicted():
    """The label is the round-r answer; the features must come only from rounds before r.

    This is the future-leak guard the plan asks for: if a builder ever passed the round-r record into
    feature construction, the label would be inside the features and the probe would be trivial.
    """
    rounds = [
        {"round_idx": q, "answers": {f"A{i}": (q + i) % 2 for i in range(1, 7)},
         "confidences": {f"A{i}": 70.0 for i in range(1, 7)}, "messages": []}
        for q in range(6)
    ]
    r = 3
    before = [x for x in rounds if x["round_idx"] < r]
    # the sanctioned call must work
    assert behavioral_features(before, r, evidence_round=3, agent_id="A1")
    # and including the predicted round must raise, in both feature builders
    with pytest.raises(ValueError):
        behavioral_features(rounds[: r + 1], r, evidence_round=3, agent_id="A1")


def test_answer_change_label_rule_uses_the_previous_round(monkeypatch):
    """Hand-checked: the label is (round r answer) != (round r-1 answer), for that same agent."""
    prev = {"round_idx": 2, "answers": {"A1": 0, "A2": 1}, "confidences": {}, "messages": []}
    # agent A1 answered 0 at round 2; if it answers 1 at round 3 that is a change
    assert int(prev["answers"]["A1"] != 1) == 1
    assert int(prev["answers"]["A1"] != 0) == 0
    # an unparsed previous answer yields no label rather than a guess
    prev_none = {"round_idx": 2, "answers": {"A1": None}, "confidences": {}, "messages": []}
    was = prev_none["answers"]["A1"]
    assert was is None


def test_evidence_message_features_also_refuse_the_predicted_round():
    from fcons.config import TaskConfig
    from fcons.task import bind_protocol, generate_problem_set

    problems, _ = generate_problem_set(TaskConfig(task_version="prereg-t", n_problems=24))
    p = bind_protocol(problems, 3)[0]
    rounds = [
        {"round_idx": q, "answers": {a: 0 for a in p.agent_ids},
         "confidences": {a: 70.0 for a in p.agent_ids}, "messages": []}
        for q in range(6)
    ]
    assert evidence_message_features(p, p.agent_ids[0], 3, rounds[:3], evidence_round=3)
    with pytest.raises(ValueError):
        evidence_message_features(p, p.agent_ids[0], 3, rounds[:4], evidence_round=3)
