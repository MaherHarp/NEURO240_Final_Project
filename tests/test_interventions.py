"""The intervention information restriction and the policy-branch machinery (charter section 9).

Self-contained on purpose: it builds its own fixtures rather than importing conftest, because the
properties under test are exactly the ones a shared fixture could quietly weaken.

What is checked here is the part of charter section 9 that a reader has to take on trust otherwise:
that the reassessing agent really does see only its own raw evidence, that a policy branch really
does reuse the recorded pre-intervention prefix instead of re-simulating it, and that the assessment
really is returned through one fixed protocol identical across policies.
"""
from __future__ import annotations

import pytest

from fcons.communication import Cell, TrajectoryRunner, injection_assignment
from fcons.config import ExperimentConfig, TaskConfig
from fcons.interventions import (
    PolicySpec,
    calibrate_threshold,
    decide,
    eligible_rounds,
    reassessment_report,
    realized_rate,
    select_reassessor,
)
from fcons.mock import MockBackend
from fcons.runner import build_problem_set, runs_dir
from fcons.store import RunStore

CFG = ExperimentConfig(
    "interventions-test",
    task=TaskConfig(task_version="itest-v1", n_problems=24),
    conditions=("inject_wrong",),
)


@pytest.fixture(scope="module")
def world():
    problems, truths, _ = build_problem_set(CFG)
    return problems, truths


@pytest.fixture()
def runner(tmp_path, world):
    problems, truths = world
    be = MockBackend()
    store = RunStore.open(runs_dir(str(tmp_path)), "mock_itest", config=CFG, create=True)
    store.write_problems(problems, truths)
    tr = TrajectoryRunner(
        store=store,
        protocol=CFG.protocol,
        model_cfg=CFG.model,
        model_identity=be.identity,
        generate_fn=be.generate,
        capture_activations=True,
        decode_hash=be.decode_hash,
        task_config_hash=CFG.task.hash,
        run_id="mock_itest",
        injection_sources=injection_assignment(problems, CFG.protocol),
    )
    yield tr, store, problems, truths
    store.close()


def _two_train(problems):
    return [p for p in problems if p.split == "train"][:2]


def test_eligible_rounds_exclude_the_final_round():
    """A reassessment delivered at the last round is read by nobody, so triggering there would
    spend compute that cannot change the outcome."""
    elig = eligible_rounds(CFG.protocol)
    assert elig, "there must be at least one eligible post-evidence decision point"
    assert min(elig) == CFG.protocol.evidence_round
    assert max(elig) == CFG.protocol.n_rounds - 2
    assert CFG.protocol.n_rounds - 1 not in elig


def test_reassessor_is_chosen_without_outcome_information():
    agents = [f"A{i}" for i in range(1, 7)]
    rec = {
        "answers": {"A1": 1, "A2": 1, "A3": 0, "A4": 1, "A5": 1, "A6": None},
        "confidences": {"A1": 80, "A2": 75, "A3": 55, "A4": 90, "A5": 70, "A6": None},
    }
    assert select_reassessor(rec, agents) == "A3"

    # an agent whose answer did not parse is considered last, even at a low confidence
    rec2 = {
        "answers": {"A1": 1, "A2": None, "A3": 0},
        "confidences": {"A1": 80, "A2": 10, "A3": 55},
    }
    assert select_reassessor(rec2, ["A1", "A2", "A3"]) == "A3"

    # ties break deterministically by agent id, so the rule cannot drift between policies
    rec3 = {"answers": {"A1": 1, "A2": 1}, "confidences": {"A1": 60, "A2": 60}}
    assert select_reassessor(rec3, ["A1", "A2"]) == "A1"


def test_threshold_calibration_hits_the_target_call_rate():
    scores = [i / 100 for i in range(100)]
    for target in (0.1, 0.25, 0.5):
        thr = calibrate_threshold(scores, target)
        rate = sum(1 for s in scores if s >= thr) / len(scores)
        assert abs(rate - target) <= 0.02, f"target {target} gave realized {rate}"
    with pytest.raises(ValueError):
        calibrate_threshold([], 0.3)
    with pytest.raises(ValueError):
        calibrate_threshold(scores, 0.0)


def test_scored_policy_sees_no_information_from_the_round_it_triggers_on(world):
    """The trigger must be computable before the round's answers exist."""
    problems, _ = world
    p = _two_train(problems)[0]
    rounds = [
        {"round_idx": r, "answers": {a: 0 for a in p.agent_ids},
         "confidences": {a: 70.0 for a in p.agent_ids}, "messages": []}
        for r in range(CFG.protocol.n_rounds)
    ]
    seen: list[int] = []

    def score_fn(r, before):
        seen.extend(int(x["round_idx"]) for x in before)
        assert all(int(x["round_idx"]) < r for x in before)
        return 1.0 if r == eligible_rounds(CFG.protocol)[-1] else 0.0

    spec = PolicySpec("behavioral", "scored", threshold=0.5)
    d = decide(spec, problem=p, rounds=rounds, protocol=CFG.protocol, score_fn=score_fn)
    assert d.fires and d.round_idx == eligible_rounds(CFG.protocol)[-1]
    assert seen, "score_fn was never called"


def test_random_matched_policy_respects_its_target_rate(world):
    problems, _ = world
    pool = [p for p in problems][:60]
    rounds = lambda p: [
        {"round_idx": r, "answers": {a: 0 for a in p.agent_ids},
         "confidences": {a: 70.0 for a in p.agent_ids}, "messages": []}
        for r in range(CFG.protocol.n_rounds)
    ]
    spec = PolicySpec("random_matched", "random", target_rate=0.3)
    ds = [decide(spec, problem=p, rounds=rounds(p), protocol=CFG.protocol) for p in pool]
    assert 0.15 <= realized_rate(ds) <= 0.50, realized_rate(ds)
    # and it is deterministic given the problem, so the comparator is reproducible
    again = [decide(spec, problem=p, rounds=rounds(p), protocol=CFG.protocol) for p in pool]
    assert [d.fires for d in ds] == [d.fires for d in again]


def test_branch_reuses_the_prefix_and_delivers_one_fixed_report(runner):
    tr, store, problems, truths = runner
    sel = _two_train(problems)
    t0 = eligible_rounds(CFG.protocol)[0]

    base = tr.run_wave(
        [Cell(p, "inject_wrong", 0, truths[p.problem_uid].hidden_state) for p in sel]
    )
    branch_id = f"fixed_time@{t0}"
    treated = tr.run_wave(
        [Cell(p, "inject_wrong", 0, truths[p.problem_uid].hidden_state, branch_id) for p in sel],
        prefix_rounds={i: [r for r in base[i].rounds if r["round_idx"] <= t0] for i in range(len(sel))},
        reassessments={i: (t0, select_reassessor(base[i].rounds[t0], sel[i].agent_ids))
                       for i in range(len(sel))},
    )

    for i, t in enumerate(treated):
        assert len(t.rounds) == CFG.protocol.n_rounds
        # the reused prefix is the untreated conversation itself, not a re-simulation
        for a, b in zip(t.rounds[: t0 + 1], base[i].rounds[: t0 + 1]):
            assert {k: v for k, v in a.items() if k != "branch_id"} == {
                k: v for k, v in b.items() if k != "branch_id"
            }
        # a replayed prefix is not fresh work: the branch pays only for the rounds after it
        assert t.n_model_calls < base[i].n_model_calls
        assert t.intervention is not None and t.intervention["trigger_round"] == t0

    reassess = [r for r in store.iter_responses() if r.call_kind == "reassessment"]
    assert len(reassess) == len(sel)
    for r in reassess:
        # charter section 9: own raw evidence only, social discussion and own history removed
        assert "Reports from the other analysts" not in r.prompt_text
        assert "Your previous answers" not in r.prompt_text
        assert "An independent reassessment was requested" not in r.prompt_text
        assert "NEW readings" in r.prompt_text          # delivered observations ARE available
        assert "Your own readings" in r.prompt_text
        # and nothing that would hand it the answer
        for forbidden in ("hidden", "true state", "correct answer", "ground truth", "bayes"):
            assert forbidden not in r.prompt_text.lower()

    post = [
        r for r in store.iter_responses()
        if r.branch_id == branch_id and r.round_idx > t0 and r.call_kind == "round"
    ]
    assert post, "no post-intervention rounds were generated"
    assert all("An independent reassessment was requested" in r.prompt_text for r in post)


def test_reassessment_prompt_cannot_carry_a_report(world):
    """A reassessing agent must never be shown another reassessment (charter section 9)."""
    from fcons.prompts import render_prompt

    problems, _ = world
    p = problems[0]
    with pytest.raises(ValueError):
        render_prompt(
            p, "A1", 4, condition="ordinary", own_history=[], received=[], kind="reassessment",
            reassessment_report=reassessment_report("A2", p.label_of(0), 80.0),
        )
