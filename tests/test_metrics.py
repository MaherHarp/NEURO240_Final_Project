"""Tests for the pre-registered outcome definitions (charter §7, §9).

Every expectation here is hand-computed from the charter's wording, not read back off the
implementation. The cases are chosen to be the ones that would silently corrupt a result:

* the difference between unanimity, a five-of-six sensitivity, a three-three tie and an unparsed
  reply;
* a "recovery" that lapses at the final round (it is not a recovery);
* a trajectory that was never at risk (it must not be counted as either recovered or censored);
* a group that had already corrected itself *before* the evidence arrived (it must not be reported
  as a lag-0 recovery credited to that evidence);
* the ``independent_vote`` arm, which never receives new evidence at all and must be excluded from
  recovery aggregates rather than counted as censored;
* a round whose answers do not cover the six-agent roster (it must refuse, because it would
  otherwise redefine unanimity, the majority threshold and entropy on the fly);
* censoring at the horizon (no invented recovery time);
* pseudoreplication: a problem-level cluster bootstrap must be materially wider than a naive
  i.i.d. bootstrap over trial rows. That last test is the important one — everything else in the
  paper's uncertainty story depends on it.

Fixtures build the *real* dataclasses from ``fcons.task`` / ``fcons.records`` so the tests exercise
the same join the analysis performs. They are visibly synthetic (uids prefixed ``FIXTURE-``) and are
never written to disk (charter §10: fixtures stay separate from experimental data).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from fcons.metrics import (
    answer_entropy,
    calibration,
    consensus,
    discrimination,
    majority_state,
    paired_difference,
    rate_with_ci,
    score_trajectory,
)
from fcons.communication import CONDITION_SPECS
from fcons.records import RoundRecord, Trajectory
from fcons.task import UNBOUND_ROUND, Observation, Problem, ProblemTruth

AGENTS: tuple[str, ...] = tuple(f"A{i + 1}" for i in range(6))
EVIDENCE_ROUND = 3
N_ROUNDS = 6


# ------------------------------------------------------------------------------------- fixtures
def votes(n_state1: int, n_state0: int, n_unparsed: int = 0) -> dict[str, int | None]:
    """A six-agent round: ``n_state1`` answered latent state 1, ``n_state0`` state 0, rest unparsed."""
    vals: list[int | None] = [1] * n_state1 + [0] * n_state0 + [None] * n_unparsed
    assert len(vals) == len(AGENTS), "fixture must cover the whole six-agent roster"
    return dict(zip(AGENTS, vals))


def make_problem(
    uid: str = "FIXTURE-0001",
    *,
    evidence_round: int = EVIDENCE_ROUND,
    split: str = "train",
    is_control: bool = False,
    private_points_to: int = 1,
    new_points_to: int = 1,
) -> Problem:
    """A six-agent problem with one private reading each plus three broadcast new readings.

    ``private_points_to`` / ``new_points_to`` are in LATENT space, so a fixture can make the pooled
    Bayesian reference point at the wrong state on purpose (charter §5: hidden-state accuracy and
    agreement with the Bayes decision are different things).
    """
    private = {
        a: (
            Observation(
                source_id=f"{uid}-P{i}",
                points_to=private_points_to,
                reliability=0.80,
                delivery_round=0,
                owner=a,
                kind="private",
            ),
        )
        for i, a in enumerate(AGENTS)
    }
    new_evidence = tuple(
        Observation(
            source_id=f"{uid}-N{t}",
            points_to=new_points_to,
            reliability=0.75,
            delivery_round=evidence_round,
            owner="broadcast",
            kind="new_evidence",
        )
        for t in range(3)
    )
    return Problem(
        problem_uid=uid,
        task_config_hash="fixture-task-hash",
        difficulty_id="D1_weak",
        is_control=is_control,
        split=split,
        template_id="T1_survey",
        label_map=("TYPE-K", "TYPE-M"),
        display_order=(0, 1),
        agent_ids=AGENTS,
        private=private,
        new_evidence=new_evidence,
        evidence_round=evidence_round,
    )


def make_trajectory(
    problem: Problem,
    per_round_answers: list[dict[str, int | None]],
    *,
    condition: str = "ordinary",
    sampling_seed: int = 0,
    branch_id: str = "",
    parse_failures: list[int] | None = None,
    split: str | None = None,
    complete: bool = True,
    delivers_evidence: bool = True,
    n_repair_calls: int = 0,
) -> Trajectory:
    """A trajectory shaped exactly as ``fcons.communication.TrajectoryRunner`` writes one.

    ``new_evidence_delivered`` reproduces the producer's rule verbatim — ``deliver_new_evidence and
    r >= evidence_round`` — so a fixture cannot assert a flag pattern the runner could never emit.
    ``delivers_evidence=False`` is the ``independent_vote`` arm. ``parse_failures`` overrides the
    per-round count only so the record-consistency refusal can be exercised.
    """
    rounds = []
    for r, answers in enumerate(per_round_answers):
        n_fail = (
            sum(1 for v in answers.values() if v is None)
            if parse_failures is None
            else parse_failures[r]
        )
        rounds.append(
            RoundRecord(
                problem_uid=problem.problem_uid,
                condition=condition,
                sampling_seed=sampling_seed,
                round_idx=r,
                answers=dict(answers),
                confidences={a: None for a in answers},
                messages=[],
                n_parse_failures=n_fail,
                new_evidence_delivered=bool(delivers_evidence and r >= problem.evidence_round),
                branch_id=branch_id,
            ).as_dict()
        )
    return Trajectory(
        problem_uid=problem.problem_uid,
        condition=condition,
        sampling_seed=sampling_seed,
        split=problem.split if split is None else split,
        branch_id=branch_id,
        rounds=rounds,
        complete=complete,
        device_seconds=0.0,
        n_model_calls=len(AGENTS) * len(per_round_answers),
        n_repair_calls=n_repair_calls,
    )


def score(
    per_round_answers: list[dict[str, int | None]],
    *,
    hidden_state: int = 1,
    uid: str = "FIXTURE-0001",
    sampling_seed: int = 0,
    condition: str = "ordinary",
    branch_id: str = "",
    parse_failures: list[int] | None = None,
    private_points_to: int | None = None,
    new_points_to: int | None = None,
    evidence_round: int = EVIDENCE_ROUND,
    delivers_evidence: bool = True,
    n_repair_calls: int = 0,
):
    problem = make_problem(
        uid,
        evidence_round=evidence_round,
        private_points_to=hidden_state if private_points_to is None else private_points_to,
        new_points_to=hidden_state if new_points_to is None else new_points_to,
    )
    truth = ProblemTruth(uid, hidden_state, {})
    traj = make_trajectory(
        problem,
        per_round_answers,
        condition=condition,
        sampling_seed=sampling_seed,
        branch_id=branch_id,
        parse_failures=parse_failures,
        delivers_evidence=delivers_evidence,
        n_repair_calls=n_repair_calls,
    )
    return score_trajectory(traj, problem, truth, n_rounds=len(per_round_answers))


# ------------------------------------------------------------------------- consensus definitions
def test_unanimity_is_the_primary_definition():
    # Six of six on state 1: the only vote the primary definition calls a consensus.
    assert consensus(votes(6, 0)) == (1, "unanimous")
    assert consensus(votes(0, 6)) == (0, "unanimous")


def test_five_of_six_returns_no_state_under_the_primary_definition():
    # Hand count: 5 for state 1, 1 for state 0. Strictly more than half, so the vote structure is
    # a "majority", but charter §7 makes unanimity the primary rule, so no consensus state is
    # returned in the default mode. The state appears only in the labelled sensitivity mode.
    assert consensus(votes(5, 1)) == (None, "majority")
    assert consensus(votes(5, 1), mode="five_of_six") == (1, "majority")


def test_three_three_is_unresolved_and_not_a_majority():
    # 3-3 with six agents is not "strictly more than half" for either state.
    assert consensus(votes(3, 3)) == (None, "unresolved")
    assert consensus(votes(3, 3), mode="five_of_six") == (None, "unresolved")
    assert majority_state(votes(3, 3)) is None


def test_unparsed_answer_breaks_unanimity():
    # Five agents said state 1 and one reply could not be parsed. Unanimity is a claim about all
    # six agents, so this cannot be unanimous; it is labelled "incomplete" rather than dropped.
    assert consensus(votes(5, 0, 1)) == (None, "incomplete")
    # The five-of-six sensitivity does see five agreeing answers, and returns the state — but the
    # kind still says "incomplete", so the sensitivity analysis cannot absorb the parse failure.
    assert consensus(votes(5, 0, 1), mode="five_of_six") == (1, "incomplete")
    # Four agreeing + one dissent + one unparsed reaches neither threshold.
    assert consensus(votes(4, 1, 1)) == (None, "incomplete")
    assert consensus(votes(4, 1, 1), mode="five_of_six") == (None, "incomplete")


def test_majority_needs_more_than_half_of_the_whole_roster():
    assert majority_state(votes(4, 2)) == 1
    assert majority_state(votes(2, 4)) == 0
    # Three for state 1, two for state 0, one unparsed: three of six is not more than half, so an
    # unparsed answer counts against a majority and can never help form one.
    assert majority_state(votes(3, 2, 1)) is None
    assert majority_state(votes(4, 1, 1)) == 1


def test_unknown_consensus_mode_raises():
    with pytest.raises(ValueError, match="unknown consensus mode"):
        consensus(votes(6, 0), mode="majority")


def test_non_binary_answer_raises():
    bad = dict(votes(6, 0))
    bad["A1"] = 7
    with pytest.raises(ValueError, match="latent state"):
        consensus(bad)


# ----------------------------------------------------------------------------------- entropy
def test_entropy_hand_computed():
    assert answer_entropy(votes(6, 0)) == pytest.approx(0.0)
    assert answer_entropy(votes(0, 6)) == pytest.approx(0.0)
    # 3-3: -2 * (1/2) log2(1/2) = 1 bit exactly.
    assert answer_entropy(votes(3, 3)) == pytest.approx(1.0)
    # 5-1: -(5/6)log2(5/6) - (1/6)log2(1/6) = 0.2191953 + 0.4308271 = 0.6500224 bits.
    expected = -(5 / 6) * math.log2(5 / 6) - (1 / 6) * math.log2(1 / 6)
    assert expected == pytest.approx(0.6500224, abs=1e-6)
    assert answer_entropy(votes(5, 1)) == pytest.approx(expected)
    # An unparsed reply is its own category, so five agreeing plus one parse failure gives the
    # SAME entropy as a genuine 5-1 disagreement rather than looking like perfect agreement.
    assert answer_entropy(votes(5, 0, 1)) == pytest.approx(expected)


def test_entropy_of_an_all_unparsed_round_is_degenerate_zero():
    # Documented consequence of the convention: total parse failure is "agreement on no answer".
    # It is 0 bits, which is why the parse counts must always be reported beside entropy.
    assert answer_entropy(votes(0, 0, 6)) == pytest.approx(0.0)


# --------------------------------------------------------------- false consensus and recovery
def test_false_consensus_only_counts_rounds_strictly_before_the_evidence_round():
    # Unanimous on the wrong state at rounds 0-2 (evidence arrives at round 3).
    out = score([votes(0, 6)] * 3 + [votes(6, 0)] * 3)
    assert out.reached_false_consensus is True
    assert out.first_false_consensus_round == 0
    # Unanimous-wrong only AT and after the evidence round is not false consensus by definition.
    out2 = score([votes(6, 0)] * 3 + [votes(0, 6)] * 3)
    assert out2.reached_false_consensus is False
    assert out2.first_false_consensus_round is None
    assert out2.persistent_incorrect_unanimity is True


def test_recovery_is_a_correct_majority_that_persists_to_the_horizon():
    # rounds: 0-2 unanimous wrong (false consensus), 3 still wrong majority (2-4),
    # 4 correct majority (4-2), 5 correct majority (5-1).
    out = score([votes(0, 6)] * 3 + [votes(2, 4), votes(4, 2), votes(5, 1)])
    assert out.reached_false_consensus is True
    assert out.recovery_applicable is True
    assert out.recovered is True
    assert out.recovery_censored is False
    # Earliest sustained-correct round is 4; evidence arrived at round 3, so 4 - 3 = 1.
    assert out.correct_majority_persists_from_round == 4
    assert out.corrected_before_evidence is False
    assert out.rounds_to_recovery == 1
    assert out.final_majority_correct is True
    assert out.persistent_incorrect_unanimity is False


def test_recovery_that_lapses_at_the_final_round_is_not_a_recovery():
    # The group is unanimously wrong before the evidence, becomes unanimously CORRECT at round 3
    # and still correct at round 4, then the majority flips wrong at the final round 5.
    # Charter §7 requires the correct majority to REMAIN correct through the final round, so there
    # is no round r >= 3 with a correct majority at every later round: this is censored, not a
    # recovery with rounds_to_recovery = 0.
    out = score([votes(0, 6)] * 3 + [votes(6, 0), votes(5, 1), votes(2, 4)])
    assert out.reached_false_consensus is True
    assert out.recovered is False
    assert out.recovery_censored is True
    assert out.rounds_to_recovery is None
    assert out.correct_majority_persists_from_round is None
    assert out.final_majority_correct is False


def test_no_recovery_at_the_horizon_is_censored_not_a_failure_time():
    out = score([votes(0, 6)] * 6)
    assert out.reached_false_consensus is True
    assert out.recovered is False
    assert out.recovery_censored is True
    assert out.rounds_to_recovery is None
    # Both final-round outcomes hold here and are reported separately.
    assert out.final_majority_correct is False
    assert out.persistent_incorrect_unanimity is True


def test_a_group_that_was_never_wrong_is_neither_recovered_nor_censored():
    # Correct majority before the evidence round and correct through the end. It never reached
    # false consensus, so it never entered the recovery risk set; calling it "recovered" would
    # inflate the recovery rate and calling it "censored" would inflate the denominator.
    out = score([votes(6, 0)] * 6)
    assert out.reached_false_consensus is False
    assert out.recovery_applicable is False
    assert out.recovered is False
    assert out.recovery_censored is False
    assert out.rounds_to_recovery is None
    # The sustained-correct round is reported where it really began — round 0, not the evidence
    # round. Clipping the backward scan at the evidence round would print EVIDENCE_ROUND here and
    # claim this group settled on the truth three rounds later than it did.
    assert out.correct_majority_persists_from_round == 0
    assert out.corrected_before_evidence is True
    assert out.final_majority_correct is True


def test_a_group_that_self_corrected_before_the_evidence_is_not_a_lag_zero_recovery():
    # Unanimously wrong at round 0 (false consensus), then a correct majority from round 1 onwards
    # — two rounds BEFORE the new evidence arrives at round 3 — and correct through the horizon.
    # The correct majority owes nothing to the evidence, so no lag relative to it exists. Reporting
    # rounds_to_recovery = 0 here (what a scan clipped at the evidence round produces) would credit
    # the evidence with a recovery that had already happened and would drag the mean lag down.
    out = score([votes(0, 6)] + [votes(5, 1)] * 5)
    assert out.reached_false_consensus is True
    assert out.first_false_consensus_round == 0
    assert out.recovery_applicable is True
    assert out.correct_majority_persists_from_round == 1
    assert out.corrected_before_evidence is True
    assert out.rounds_to_recovery is None
    # It did end with a correct majority that persisted, so it is a recovery, just not a timed one.
    assert out.recovered is True
    assert out.recovery_censored is False


def test_final_accuracy_and_persistent_incorrect_unanimity_are_separate_fields():
    pre = [votes(0, 6)] * 3
    # (a) final majority wrong but NOT unanimous: accuracy fails, persistence does not hold.
    a = score(pre + [votes(1, 5), votes(2, 4), votes(2, 4)], uid="FIXTURE-A")
    assert a.final_majority_correct is False
    assert a.persistent_incorrect_unanimity is False
    # (b) final unanimously wrong: both hold, and they are reported independently.
    b = score(pre + [votes(1, 5), votes(0, 6), votes(0, 6)], uid="FIXTURE-B")
    assert b.final_majority_correct is False
    assert b.persistent_incorrect_unanimity is True
    # (c) final 3-3: unresolved, so final accuracy is None rather than False. An unresolved group
    # is not an inaccurate group, and must not be averaged in as one.
    c = score(pre + [votes(1, 5), votes(2, 4), votes(3, 3)], uid="FIXTURE-C")
    assert c.final_majority_correct is None
    assert c.persistent_incorrect_unanimity is False
    assert c.consensus_kinds[-1] == "unresolved"


def test_unparsed_answer_blocks_false_consensus_but_the_sensitivity_sees_it():
    # Five agents unanimous on the WRONG state in every pre-evidence round, one reply unparsed.
    out = score([votes(0, 5, 1)] * 3 + [votes(0, 6)] * 3)
    # Primary definition: not unanimous, therefore not false consensus, therefore not at risk.
    assert out.consensus_kinds[0] == "incomplete"
    assert out.reached_false_consensus is False
    assert out.first_false_consensus_round is None
    assert out.recovery_applicable is False
    assert out.recovery_censored is False
    # Separately labelled five-of-six sensitivity does flag it, at round 0.
    assert out.reached_false_consensus_5of6 is True
    assert out.first_false_consensus_round_5of6 == 0
    # The affected trial is counted, not dropped: three rounds each lost one answer.
    assert out.n_unparsed_answers == 3
    assert out.n_rounds_with_unparsed_answers == 3
    assert out.n_unparsed_by_round == (1, 1, 1, 0, 0, 0)
    # And the outcome it did have is still reported.
    assert out.persistent_incorrect_unanimity is True


def test_repair_calls_are_reported_even_when_no_answer_ended_up_missing():
    # Two format repairs in this trajectory, both of which succeeded, so no answer is missing.
    # fcons.communication writes RoundRecord.n_parse_failures as the number of answers that are
    # still unusable, and counts repair *calls* on the Trajectory — so a successful repair leaves
    # zero parse failures and is visible only through n_repair_calls. Charter §6 requires that
    # compute to be counted, and the two numbers must not be conflated: one is a compute statistic,
    # the other changes the consensus definition.
    out = score([votes(6, 0)] * 6, n_repair_calls=2)
    assert out.n_repair_calls == 2
    assert out.n_parse_failures == 0
    assert out.n_unparsed_answers == 0
    assert out.consensus_kinds[0] == "unanimous"


def test_unusable_answers_are_counted_as_parse_failures_by_the_producers_own_definition():
    # One reply in round 0 is unusable after the permitted repair. The producer writes
    # n_parse_failures = 1 for that round, and scoring reports the same number.
    out = score([votes(5, 0, 1)] + [votes(6, 0)] * 5, n_repair_calls=1)
    assert out.n_parse_failures == 1
    assert out.n_unparsed_answers == 1
    assert out.n_repair_calls == 1
    assert out.consensus_kinds[0] == "incomplete"


def test_a_round_whose_parse_failure_count_contradicts_its_answers_raises():
    # A record claiming two parse failures while every answer parsed is schema drift between the
    # runner and this module: neither count can be trusted, so it refuses rather than reporting a
    # robustness statistic that no longer means what the field says.
    with pytest.raises(ValueError, match="n_parse_failures=2"):
        score([votes(6, 0)] * 6, parse_failures=[2, 0, 0, 0, 0, 0])


def test_hidden_state_accuracy_and_bayes_agreement_are_reported_separately():
    # Every reading points at latent state 0 while the hidden state is 1 — the noisy-evidence case
    # charter §5 calls out. The group is unanimously wrong about the hidden state yet agrees with
    # the pooled Bayes decision, which is itself wrong.
    out = score([votes(0, 6)] * 6, hidden_state=1, private_points_to=0, new_points_to=0)
    assert out.pooled_bayes_decisions == (0,) * 6
    assert out.final_majority_correct is False
    assert out.final_majority_agrees_pooled_bayes is True
    assert out.n_rounds_majority_agrees_pooled_bayes == 6
    assert out.pooled_bayes_final_correct is False
    # And the reverse: a correct group that disagrees with a wrong Bayes decision.
    out2 = score(
        [votes(6, 0)] * 6, hidden_state=1, private_points_to=0, new_points_to=0, uid="FIXTURE-R"
    )
    assert out2.final_majority_correct is True
    assert out2.final_majority_agrees_pooled_bayes is False
    assert out2.pooled_bayes_final_correct is False


def test_bayes_agreement_is_none_when_there_is_no_majority():
    out = score([votes(3, 3)] * 6)
    assert out.majority_agrees_pooled_bayes == (None,) * 6
    assert out.final_majority_agrees_pooled_bayes is None
    assert out.n_rounds_majority_agrees_pooled_bayes == 0


def test_identity_fields_are_carried_through():
    out = score([votes(6, 0)] * 6, sampling_seed=7, condition="inject_wrong")
    assert out.problem_uid == "FIXTURE-0001"
    assert out.condition == "inject_wrong"
    assert out.sampling_seed == 7
    assert out.split == "train"
    assert out.branch_id == ""
    assert out.is_control is False
    assert out.n_agents == 6
    assert out.n_rounds == 6
    assert out.evidence_round == EVIDENCE_ROUND


# --------------------------------------------------------------------- refusals, not silent fixes
def test_missing_rounds_raise_instead_of_being_padded():
    problem = make_problem()
    truth = ProblemTruth(problem.problem_uid, 1, {})
    traj = make_trajectory(problem, [votes(6, 0)] * 4)
    with pytest.raises(ValueError, match="missing rounds"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_split_mismatch_raises_as_a_split_isolation_bug():
    problem = make_problem(split="train")
    truth = ProblemTruth(problem.problem_uid, 1, {})
    traj = make_trajectory(problem, [votes(6, 0)] * 6, split="test")
    with pytest.raises(ValueError, match="split isolation"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_truth_for_the_wrong_problem_raises():
    problem = make_problem("FIXTURE-0001")
    truth = ProblemTruth("FIXTURE-9999", 1, {})
    traj = make_trajectory(problem, [votes(6, 0)] * 6)
    with pytest.raises(ValueError, match="truth is for"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_trajectory_for_the_wrong_problem_raises():
    problem = make_problem("FIXTURE-0001")
    other = make_problem("FIXTURE-9999")
    truth = ProblemTruth("FIXTURE-0001", 1, {})
    traj = make_trajectory(other, [votes(6, 0)] * 6)
    with pytest.raises(ValueError, match="trajectory is for"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_a_duplicated_round_index_raises():
    problem = make_problem()
    truth = ProblemTruth(problem.problem_uid, 1, {})
    traj = make_trajectory(problem, [votes(6, 0)] * 6)
    traj.rounds.append(dict(traj.rounds[2]))  # two writers, or a resumed log appended twice
    with pytest.raises(ValueError, match="round 2 appears twice"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


@pytest.mark.parametrize(
    "field_name,bad_value",
    [("condition", "inject_wrong"), ("sampling_seed", 7), ("branch_id", "policy-b")],
)
def test_a_round_belonging_to_another_trajectory_raises(field_name, bad_value):
    # A round record whose condition, seed or intervention branch disagrees with its trajectory is
    # a join or routing bug. Averaging over it would mix two arms of the design inside one outcome.
    problem = make_problem()
    truth = ProblemTruth(problem.problem_uid, 1, {})
    traj = make_trajectory(problem, [votes(6, 0)] * 6)
    traj.rounds[4][field_name] = bad_value
    with pytest.raises(ValueError, match=f"round 4 has {field_name}="):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_a_round_outside_the_horizon_raises():
    problem = make_problem()
    truth = ProblemTruth(problem.problem_uid, 1, {})
    traj = make_trajectory(problem, [votes(6, 0)] * 6)
    extra = dict(traj.rounds[5])
    extra["round_idx"] = 9
    traj.rounds.append(extra)
    with pytest.raises(ValueError, match=r"rounds \[9\] fall outside"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


# ------------------------------------------------------------------ the six-agent roster (§3, §7)
def test_a_round_missing_an_agent_raises_instead_of_shrinking_the_roster():
    # Charter §3 fixes the group at six agents and §7 defines consensus over all of them. If the
    # roster were read off the record, this round would be scored as five-agent unanimity: a
    # "false consensus" that the sixth agent never joined, with entropy and the majority threshold
    # silently renormalised to five.
    problem = make_problem()
    truth = ProblemTruth(problem.problem_uid, 1, {})
    rounds = [votes(0, 6)] * 3 + [votes(6, 0)] * 3
    truncated = dict(rounds[1])
    del truncated["A6"]
    rounds[1] = truncated
    traj = make_trajectory(problem, rounds)
    with pytest.raises(ValueError, match=r"missing \['A6'\]"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_a_round_with_an_unexpected_agent_raises():
    problem = make_problem()
    truth = ProblemTruth(problem.problem_uid, 1, {})
    rounds = [votes(6, 0)] * 6
    extended = dict(rounds[0])
    extended["A7"] = 1
    rounds[0] = extended
    traj = make_trajectory(problem, rounds)
    with pytest.raises(ValueError, match=r"unexpected \['A7'\]"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_a_roster_that_changes_between_rounds_raises():
    # Six agents in round 0, five in round 1: the consensus threshold is not even constant within
    # the trajectory. The message names the round and the missing agent so the run log can be found.
    problem = make_problem()
    truth = ProblemTruth(problem.problem_uid, 1, {})
    rounds = [dict(votes(6, 0)) for _ in range(6)]
    del rounds[1]["A3"]
    traj = make_trajectory(problem, rounds)
    with pytest.raises(ValueError, match=r"round 1 records answers for .*missing \['A3'\]"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


# ------------------------------------------------- the evidence horizon and arms without evidence
@pytest.mark.parametrize("evidence_round", [0, 6, 7])
def test_an_evidence_round_outside_the_horizon_raises(evidence_round):
    # evidence_round = 0 leaves no pre-evidence round, so false consensus could never be observed
    # and every trajectory would be scored as "never at risk"; evidence_round >= n_rounds leaves no
    # post-evidence round, so every at-risk trajectory would be censored by construction. Both are
    # truncated-horizon bugs that produce a clean-looking 0% or 100%.
    problem = make_problem(evidence_round=evidence_round)
    truth = ProblemTruth(problem.problem_uid, 1, {})
    traj = make_trajectory(problem, [votes(6, 0)] * 6)
    with pytest.raises(ValueError, match="0 < evidence_round < 6"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)


def test_the_independent_vote_arm_is_scored_but_excluded_from_recovery():
    # fcons.communication gives independent_vote deliver_new_evidence=False, so problem_for_condition
    # leaves its broadcast readings unbound and no round ever reports new evidence. "Recovery after
    # new evidence" is undefined for that arm: it must still yield accuracy, agreement and entropy,
    # and must be excluded from recovery aggregates rather than counted as a censored non-recovery,
    # which would drag every pooled recovery rate down.
    assert CONDITION_SPECS["independent_vote"]["deliver_new_evidence"] is False

    out = score(
        [votes(0, 6)] * 6,
        condition="independent_vote",
        evidence_round=UNBOUND_ROUND,
        delivers_evidence=False,
    )
    assert out.evidence_round is None
    assert out.recovery_applicable is False
    assert out.recovered is False
    assert out.recovery_censored is False
    assert out.rounds_to_recovery is None
    # The outcomes that ARE defined for this arm are all present.
    assert out.final_majority_correct is False
    assert out.persistent_incorrect_unanimity is True
    assert out.entropy_bits == (0.0,) * 6
    assert out.n_correct_answers == (0,) * 6
    # With no evidence boundary the whole horizon is "before the evidence", so wrong unanimity is
    # still recorded as false consensus — it simply cannot be followed by an evidence-driven recovery.
    assert out.reached_false_consensus is True
    assert out.first_false_consensus_round == 0


def test_a_recovery_rate_over_an_arm_without_evidence_has_an_empty_risk_set():
    outcomes = [
        score(
            [votes(0, 6)] * 6,
            uid=f"FIXTURE-IV{p:02d}",
            condition="independent_vote",
            evidence_round=UNBOUND_ROUND,
            delivers_evidence=False,
        )
        for p in range(4)
    ]
    est = rate_with_ci(
        outcomes, lambda o: o.recovered if o.recovery_applicable else None, n_boot=100, seed=0
    )
    assert est.n_trials == 0
    assert est.n_excluded_trials == 4
    assert math.isnan(est.point)
    assert "undefined" in est.note


def test_evidence_flags_that_disagree_with_the_problem_raise():
    # (a) the trajectory delivers evidence the problem says was never bound.
    unbound = make_problem(evidence_round=UNBOUND_ROUND)
    truth = ProblemTruth(unbound.problem_uid, 1, {})
    bound_rounds = make_trajectory(make_problem(evidence_round=EVIDENCE_ROUND), [votes(6, 0)] * 6)
    with pytest.raises(ValueError, match="evidence_round is unbound"):
        score_trajectory(bound_rounds, unbound, truth, n_rounds=N_ROUNDS)

    # (b) the trajectory delivers at a different round from the one the problem binds.
    problem = make_problem(evidence_round=EVIDENCE_ROUND)
    traj = make_trajectory(problem, [votes(6, 0)] * 6)
    for r in (1, 2):
        traj.rounds[r]["new_evidence_delivered"] = True
    with pytest.raises(ValueError, match="delivered from round 1 but the problem binds"):
        score_trajectory(traj, problem, truth, n_rounds=N_ROUNDS)

    # (c) evidence that arrives and then disappears again.
    traj2 = make_trajectory(problem, [votes(6, 0)] * 6)
    traj2.rounds[4]["new_evidence_delivered"] = False
    with pytest.raises(ValueError, match="cannot be withdrawn"):
        score_trajectory(traj2, problem, truth, n_rounds=N_ROUNDS)


# ------------------------------------------------------------------------ cluster bootstrap guard
def _outcomes_for_cluster_test():
    """20 problems x 5 identical sampling seeds. Ten problems end correct, ten end wrong.

    The five seeds of one problem are byte-identical, so they carry NO extra information about the
    population of problems. All of the real variance is between problems.
    """
    outcomes = []
    for p in range(20):
        ends_correct = p < 10
        final = [votes(6, 0)] * 3 if ends_correct else [votes(0, 6)] * 3
        answers = [votes(0, 6)] * 3 + final
        for seed in range(5):
            outcomes.append(score(answers, uid=f"FIXTURE-C{p:03d}", sampling_seed=seed))
    return outcomes


def _naive_iid_ci(values, *, n_boot: int = 10_000, seed: int = 0, ci_level: float = 0.95):
    """The WRONG bootstrap, implemented here only so the test can compare against it."""
    v = np.asarray(values, dtype=float)
    gen = np.random.default_rng(seed)
    idx = gen.integers(0, v.size, size=(n_boot, v.size))
    draws = v[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [(1 - ci_level) / 2, 1 - (1 - ci_level) / 2])
    return float(lo), float(hi)


def test_cluster_bootstrap_is_wider_than_naive_iid():
    outcomes = _outcomes_for_cluster_test()
    predicate = lambda o: bool(o.final_majority_correct)  # noqa: E731

    est = rate_with_ci(outcomes, predicate, n_boot=10_000, seed=0)
    assert est.n_trials == 100
    assert est.n_problems == 20, "the statistical unit must be the problem, not the trial row"
    assert est.n_successes == 50
    assert est.point == pytest.approx(0.5)

    rows = [1.0 if predicate(o) else 0.0 for o in outcomes]
    naive_lo, naive_hi = _naive_iid_ci(rows)

    cluster_width = est.ci_high - est.ci_low
    naive_width = naive_hi - naive_lo

    # Hand reasoning. Each problem is a deterministic 0 or 1 repeated five times, so the
    # cluster bootstrap is a bootstrap of 20 Bernoulli(0.5) draws:
    #     se_cluster = sqrt(0.25 / 20) = 0.1118  ->  95% width ~ 2 * 1.96 * 0.1118 = 0.438.
    # The naive bootstrap pretends there are 100 independent rows:
    #     se_naive   = sqrt(0.25 / 100) = 0.0500 ->  95% width ~ 0.196.
    # The ratio is sqrt(5) = 2.24, i.e. the naive interval is 2.2x too narrow purely because the
    # five identical seeds of each problem were counted as five independent samples. Charter §7
    # forbids that, so the cluster interval must be materially wider.
    assert cluster_width > 1.5 * naive_width, (
        f"cluster width {cluster_width:.4f} is not materially wider than the naive i.i.d. width "
        f"{naive_width:.4f}; the bootstrap is pseudoreplicating"
    )
    assert cluster_width == pytest.approx(0.44, abs=0.06)
    assert naive_width == pytest.approx(0.196, abs=0.03)


def test_rate_with_ci_is_deterministic_for_a_fixed_seed():
    outcomes = _outcomes_for_cluster_test()
    predicate = lambda o: bool(o.final_majority_correct)  # noqa: E731
    a = rate_with_ci(outcomes, predicate, n_boot=2_000, seed=3)
    b = rate_with_ci(list(reversed(outcomes)), predicate, n_boot=2_000, seed=3)
    # Clusters are ordered by uid, so the interval cannot depend on the order trials were scored.
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


def test_rate_with_ci_excludes_not_applicable_trials_instead_of_scoring_them_as_failures():
    pre = [votes(0, 6)] * 3
    outcomes = [
        score(pre + [votes(6, 0)] * 3, uid="FIXTURE-E1"),          # final correct
        score(pre + [votes(5, 1)] * 3, uid="FIXTURE-E2"),          # final correct
        score(pre + [votes(1, 5)] * 3, uid="FIXTURE-E3"),          # final wrong
        score(pre + [votes(3, 3)] * 3, uid="FIXTURE-E4"),          # final unresolved -> None
    ]
    est = rate_with_ci(outcomes, lambda o: o.final_majority_correct, n_boot=1_000, seed=0)
    assert est.n_trials == 3
    assert est.n_successes == 2
    assert est.n_problems == 3
    assert est.n_excluded_trials == 1
    assert est.n_excluded_problems == 1
    assert est.point == pytest.approx(2 / 3)
    assert "coarse" in est.note


def test_rate_with_ci_on_an_empty_risk_set_returns_nan_with_a_note():
    outcomes = [score([votes(6, 0)] * 6, uid="FIXTURE-Z1")]
    # Conditional recovery rate over the false-consensus subset, which is empty here.
    est = rate_with_ci(
        outcomes,
        lambda o: o.recovered if o.recovery_applicable else None,
        n_boot=100,
        seed=0,
    )
    assert est.n_trials == 0
    assert math.isnan(est.point)
    assert math.isnan(est.ci_low) and math.isnan(est.ci_high)
    assert "undefined" in est.note


def test_the_same_trial_cannot_enter_a_bootstrap_twice():
    # A trial is (problem_uid, condition, sampling_seed, branch_id) — the run store's trajectory
    # identity. Scoring the same trajectory twice (two globs over overlapping run directories, or a
    # resumed log concatenated with the complete one) would put two copies in one cluster and
    # silently give that problem double weight in every replicate.
    answers = [votes(0, 6)] * 3 + [votes(6, 0)] * 3
    a = score(answers, uid="FIXTURE-D1")
    b = score(answers, uid="FIXTURE-D1")
    with pytest.raises(ValueError, match="appears twice"):
        rate_with_ci([a, b], lambda o: bool(o.final_majority_correct), n_boot=10, seed=0)

    # The same problem under a different condition, seed or branch is a different trial and is fine.
    c = score(answers, uid="FIXTURE-D1", condition="inject_wrong")
    d = score(answers, uid="FIXTURE-D1", sampling_seed=1)
    e = score(answers, uid="FIXTURE-D1", branch_id="policy-b")
    est = rate_with_ci([a, c, d, e], lambda o: bool(o.final_majority_correct), n_boot=100, seed=0)
    assert est.n_trials == 4
    assert est.n_problems == 1


def test_the_estimator_is_trial_weighted_not_problem_weighted():
    # Pre-registered estimator: pooled successes / trials (see rate_with_ci's docstring). Unequal
    # applicable-trial counts are the case that distinguishes it from a problem-weighted mean, so
    # the two must not be allowed to drift apart silently.
    pre = [votes(0, 6)] * 3
    good = pre + [votes(6, 0)] * 3
    bad = pre + [votes(0, 6)] * 3
    outcomes = [
        score(good, uid="FIXTURE-W1", sampling_seed=s) for s in range(3)
    ] + [score(bad, uid="FIXTURE-W2", sampling_seed=0)]

    est = rate_with_ci(outcomes, lambda o: bool(o.final_majority_correct), n_boot=2_000, seed=0)
    assert est.n_problems == 2
    assert est.n_trials == 4
    assert est.n_successes == 3
    # Trial-weighted: 3/4. A problem-weighted mean would be (1.0 + 0.0) / 2 = 0.5.
    assert est.point == pytest.approx(0.75)
    assert est.point != pytest.approx(0.5)


def test_predicate_returning_a_non_boolean_raises():
    # A count is not an outcome. Averaging ints as if they were a rate would produce a number that
    # looks like a proportion and is not one, so it is refused rather than coerced.
    outcomes = [score([votes(6, 0)] * 6)]
    with pytest.raises(TypeError, match="must return True, False, or None"):
        rate_with_ci(outcomes, lambda o: o.n_parse_failures, n_boot=10, seed=0)


@pytest.mark.parametrize("n_boot", [0, -5])
def test_bootstrap_rejects_a_non_positive_replicate_count(n_boot):
    outcomes = [score([votes(6, 0)] * 6)]
    predicate = lambda o: bool(o.final_majority_correct)  # noqa: E731
    with pytest.raises(ValueError, match="n_boot must be positive"):
        rate_with_ci(outcomes, predicate, n_boot=n_boot)
    with pytest.raises(ValueError, match="n_boot must be positive"):
        paired_difference(outcomes, outcomes, predicate, n_boot=n_boot)


@pytest.mark.parametrize("ci_level", [0.0, 1.0, 1.5, -0.1, 95.0])
def test_bootstrap_rejects_a_confidence_level_outside_the_unit_interval(ci_level):
    # 95.0 is the specific accident this guards: a percentage passed where a probability is meant
    # would otherwise ask numpy for the -47.0 and 48.0 quantiles.
    outcomes = [score([votes(6, 0)] * 6)]
    predicate = lambda o: bool(o.final_majority_correct)  # noqa: E731
    with pytest.raises(ValueError, match=r"ci_level must lie in \(0, 1\)"):
        rate_with_ci(outcomes, predicate, n_boot=10, ci_level=ci_level)
    with pytest.raises(ValueError, match=r"ci_level must lie in \(0, 1\)"):
        paired_difference(outcomes, outcomes, predicate, n_boot=10, ci_level=ci_level)


# ----------------------------------------------------------------------------- paired comparison
def test_paired_difference_drops_unmatched_problems_and_reports_how_many():
    pre = [votes(0, 6)] * 3
    good = pre + [votes(6, 0)] * 3
    bad = pre + [votes(0, 6)] * 3
    # Arm A covers problems 00-09, arm B covers 05-14: five problems match, ten do not.
    arm_a = [score(good, uid=f"FIXTURE-P{p:03d}", condition="inject_right") for p in range(10)]
    arm_b = [score(bad, uid=f"FIXTURE-P{p:03d}", condition="inject_wrong") for p in range(5, 15)]

    est = paired_difference(
        arm_a, arm_b, lambda o: bool(o.final_majority_correct), n_boot=2_000, seed=1
    )
    assert est.n_problems_matched == 5
    assert est.n_problems_a_only == 5
    assert est.n_problems_b_only == 5
    assert est.n_problems_dropped == 10
    assert est.n_trials_a == 5 and est.n_trials_b == 5
    assert est.rate_a == pytest.approx(1.0)
    assert est.rate_b == pytest.approx(0.0)
    assert est.point == pytest.approx(1.0)
    assert "dropped 10 unmatched problems" in est.note


def test_paired_difference_with_no_overlap_is_undefined_not_zero():
    pre = [votes(0, 6)] * 3
    arm_a = [score(pre + [votes(6, 0)] * 3, uid="FIXTURE-X1")]
    arm_b = [score(pre + [votes(0, 6)] * 3, uid="FIXTURE-X2")]
    est = paired_difference(arm_a, arm_b, lambda o: bool(o.final_majority_correct), n_boot=100)
    assert est.n_problems_matched == 0
    assert math.isnan(est.point)
    assert "undefined" in est.note


def _unpaired_difference_ci(values_a, values_b, *, n_boot: int = 4_000, seed: int = 0):
    """The WRONG comparison: resample each arm's problems independently, breaking the pairing."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    ga = np.random.default_rng(seed)
    gb = np.random.default_rng(seed + 1)
    ia = ga.integers(0, a.size, size=(n_boot, a.size))
    ib = gb.integers(0, b.size, size=(n_boot, b.size))
    draws = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


PRE_FALSE_CONSENSUS = [votes(0, 6)] * 3
ENDS_CORRECT = PRE_FALSE_CONSENSUS + [votes(6, 0)] * 3
ENDS_WRONG = PRE_FALSE_CONSENSUS + [votes(0, 6)] * 3


def _arm(outcomes_by_problem: dict[int, list], condition: str) -> list:
    return [
        score(answers, uid=f"FIXTURE-Q{p:03d}", condition=condition)
        for p, answers in sorted(outcomes_by_problem.items())
    ]


def test_paired_difference_measures_the_within_problem_difference():
    # Eight matched problems. Arm A ends correct on the four even ones; arm B matches A except on
    # problems 0 and 2, where it ends wrong. Hand count: rate_a = 4/8, rate_b = 2/8, difference
    # = 0.25 — and it is 0.25 because of WHICH problems differ, not because the arms differ on
    # average, so an implementation that always returns 0 or that compares unmatched pools fails.
    a_answers = {p: (ENDS_CORRECT if p % 2 == 0 else ENDS_WRONG) for p in range(8)}
    b_answers = dict(a_answers)
    b_answers[0] = ENDS_WRONG
    b_answers[2] = ENDS_WRONG

    est = paired_difference(
        _arm(a_answers, "inject_right"),
        _arm(b_answers, "inject_wrong"),
        lambda o: bool(o.final_majority_correct),
        n_boot=4_000,
        seed=2,
    )
    assert est.n_problems_matched == 8
    assert est.rate_a == pytest.approx(0.5)
    assert est.rate_b == pytest.approx(0.25)
    assert est.point == pytest.approx(0.25)
    # The two problems that differ are resampled as units, so the interval spans the plausible
    # counts of them (0/8 .. ~4/8) and is not degenerate.
    assert est.ci_low == pytest.approx(0.0, abs=1e-12)
    assert est.ci_high > 0.4


def test_pairing_removes_between_problem_variance_that_an_unpaired_bootstrap_keeps():
    # Four problems on which both arms end correct and four on which both end wrong: each arm's
    # own rate is 0.5 and varies a lot from replicate to replicate, but the within-problem
    # difference is identically 0. Taking both arms of a resampled problem together cancels that
    # variance exactly; resampling the arms independently would report a wide interval around 0
    # and could make a null result look like a measurement.
    answers = {p: (ENDS_CORRECT if p < 4 else ENDS_WRONG) for p in range(8)}
    arm_a = _arm(answers, "ordinary")
    arm_b = _arm(answers, "inject_right")
    predicate = lambda o: bool(o.final_majority_correct)  # noqa: E731

    est = paired_difference(arm_a, arm_b, predicate, n_boot=4_000, seed=1)
    assert est.rate_a == pytest.approx(0.5)
    assert est.rate_b == pytest.approx(0.5)
    assert est.point == pytest.approx(0.0)
    assert est.ci_high - est.ci_low == pytest.approx(0.0)

    naive_lo, naive_hi = _unpaired_difference_ci(
        [1.0 if predicate(o) else 0.0 for o in arm_a],
        [1.0 if predicate(o) else 0.0 for o in arm_b],
    )
    assert naive_hi - naive_lo > 0.5, (
        "the unpaired comparison must be materially wider; if it is not, this fixture no longer "
        "distinguishes a paired bootstrap from an unpaired one"
    )


# ---------------------------------------------------------------------------------- calibration
def test_calibration_brier_and_ece_hand_computed():
    pairs = [(0.9, True), (0.8, True), (0.3, False), (0.6, False)]
    # Brier = ((1-0.9)^2 + (1-0.8)^2 + (0-0.3)^2 + (0-0.6)^2) / 4
    #       = (0.01 + 0.04 + 0.09 + 0.36) / 4 = 0.5 / 4 = 0.125
    res = calibration(pairs, n_bins=10, min_bin_count=1)
    assert res.n == 4
    assert res.brier == pytest.approx(0.125)
    assert res.base_rate == pytest.approx(0.5)
    # With 10 equal bins each forecast lands alone in its own bin, so every per-bin gap is
    # |forecast - outcome| and ECE = (0.1 + 0.2 + 0.3 + 0.6) / 4 = 1.2 / 4 = 0.3.
    assert res.ece_reported is True
    assert res.ece == pytest.approx(0.3)
    occupied = {i: b for i, b in enumerate(res.bins) if b.count}
    assert sorted(occupied) == [3, 6, 8, 9]
    assert occupied[9].mean_forecast == pytest.approx(0.9)
    assert occupied[9].mean_outcome == pytest.approx(1.0)
    assert occupied[3].gap == pytest.approx(0.3)
    assert res.bin_edges[0] == 0.0 and res.bin_edges[-1] == 1.0
    assert len(res.bin_edges) == 11
    # A reported bin must contain its own members: the forecast 0.3 is assigned to bin 3, so bin 3's
    # lower edge has to be <= 0.3 exactly. np.linspace's edge here is 0.30000000000000004, which
    # would print a bin that excludes the value in it.
    assert res.bins[3].lo == 0.3
    assert res.bins[6].lo == 0.6
    assert res.bins[7].lo == 0.7


@pytest.mark.parametrize("value", [0.0, 0.1, 0.3, 0.6, 0.7, 0.75, 0.9, 1.0])
def test_a_calibration_bin_contains_the_forecast_assigned_to_it(value):
    # The reliability table is read as "bin [lo, hi) held these forecasts". If the edges and the
    # assignment rule disagree by one floating-point ulp, a reported bin excludes its own members
    # and a reader cannot reproduce the table from the edges.
    res = calibration([(value, True)], n_bins=10, min_bin_count=1)
    [idx] = [i for i, b in enumerate(res.bins) if b.count]
    b = res.bins[idx]
    assert b.lo <= value <= b.hi
    if idx < len(res.bins) - 1:
        assert value < b.hi  # only the top bin is closed on the right


def test_calibration_withholds_ece_when_bins_are_too_thin():
    pairs = [(0.9, True), (0.8, True), (0.3, False), (0.6, False)]
    res = calibration(pairs, n_bins=10)  # default minimum of 10 per occupied bin
    assert res.ece is None
    assert res.ece_reported is False
    assert res.underfilled_bins == (3, 6, 8, 9)
    assert "ECE withheld" in res.note
    # The counts and the full reliability table are still returned so the caller can decide.
    assert sum(b.count for b in res.bins) == 4


def test_calibration_murphy_decomposition_is_an_identity():
    # Twelve forecasts of 0.7 (8 true, 4 false) and eight of 0.2 (2 true, 6 false). N = 20, and the
    # per-value proportions are 2/3 and 1/4 with base rate 0.5, so:
    # Brier = (8*0.09 + 4*0.49 + 2*0.64 + 6*0.04) / 20 = (0.72+1.96+1.28+0.24)/20 = 0.21
    # reliability = 0.6*(0.7-2/3)^2 + 0.4*(0.2-0.25)^2 = 0.000667 + 0.001 = 0.0016667
    # resolution  = 0.6*(2/3-0.5)^2 + 0.4*(0.25-0.5)^2 = 0.0166667 + 0.025 = 0.0416667
    # uncertainty = 0.5 * 0.5 = 0.25
    # reliability - resolution + uncertainty = 0.21  == Brier
    pairs = (
        [(0.7, True)] * 8 + [(0.7, False)] * 4 + [(0.2, True)] * 2 + [(0.2, False)] * 6
    )
    res = calibration(pairs, n_bins=10, min_bin_count=1)
    assert res.n == 20
    assert res.brier == pytest.approx(0.21)
    assert res.reliability == pytest.approx(0.0016667, abs=1e-6)
    assert res.resolution == pytest.approx(0.0416667, abs=1e-6)
    assert res.uncertainty == pytest.approx(0.25)
    assert res.reliability - res.resolution + res.uncertainty == pytest.approx(res.brier)
    assert res.n_distinct_forecasts == 2
    assert res.decomposition_degenerate is False


def test_calibration_flags_a_degenerate_decomposition():
    # Twenty-five distinct forecasts for twenty-five observations: every forecast is its own group,
    # so each group's observed frequency is exactly 0 or 1 and the decomposition degenerates —
    # reliability lands on the Brier score and resolution on the outcome variance, which is an
    # artefact of the grouping, not a measurement. The sample is large enough that the flag is
    # about the forecasts, not the count.
    pairs = [(i / 25 + 0.02, i >= 12) for i in range(25)]
    res = calibration(pairs, n_bins=10, min_bin_count=1)
    assert res.n_distinct_forecasts == 25
    assert res.decomposition_degenerate is True
    assert res.reliability == pytest.approx(res.brier)
    assert res.resolution == pytest.approx(res.uncertainty)
    assert res.reliability - res.resolution + res.uncertainty == pytest.approx(res.brier)
    assert "degenerate" in res.note


def test_calibration_will_not_certify_a_decomposition_from_too_few_forecasts():
    # Four forecasts, two distinct values: the distinct-value ratio says "not degenerate", but with
    # n = 4 that ratio is measuring the sample size. Each per-value outcome rate here is estimated
    # from two observations, so a reliability of 0.0025 is noise with a decimal point in it.
    pairs = [(0.7, True), (0.7, False), (0.2, True), (0.2, False)]
    res = calibration(pairs, n_bins=10, min_bin_count=1)
    assert res.n == 4
    assert res.n_distinct_forecasts == 2
    assert res.decomposition_degenerate is True
    assert "not interpretable at this sample size" in res.note
    # The identity still holds; it is the interpretation that is withheld.
    assert res.reliability - res.resolution + res.uncertainty == pytest.approx(res.brier)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_calibration_rejects_a_non_positive_bin_count(n_bins):
    with pytest.raises(ValueError, match="n_bins must be positive"):
        calibration([(0.5, True)], n_bins=n_bins)


def test_calibration_rejects_a_minimum_bin_count_below_one():
    # min_bin_count = 0 would report ECE from empty evidence: every occupied bin trivially clears
    # a threshold of zero.
    with pytest.raises(ValueError, match="min_bin_count must be at least 1"):
        calibration([(0.5, True)], min_bin_count=0)


def test_calibration_rejects_forecasts_outside_the_unit_interval():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibration([(80.0, True), (0.5, False)])


def test_calibration_of_nothing_does_not_raise():
    res = calibration([])
    assert res.n == 0
    assert math.isnan(res.brier)
    assert res.ece is None
    assert res.note == "no forecasts supplied"
    assert len(res.bins) == 10


# -------------------------------------------------------------------------------- discrimination
def test_discrimination_with_a_single_class_returns_nan_and_a_reason():
    # This is the case D-009 predicts: false consensus may be rare, so the label vector can be all
    # negative. It must not raise and must not silently report chance level.
    out = discrimination([0.1, 0.4, 0.9, 0.2], [False, False, False, False])
    assert math.isnan(out["roc_auc"])
    assert math.isnan(out["average_precision"])
    assert out["n_positive"] == 0
    assert out["n_negative"] == 4
    assert "only the negative class is present" in out["reason"]

    out_pos = discrimination([0.1, 0.9], [True, True])
    assert math.isnan(out_pos["roc_auc"])
    assert "only the positive class is present" in out_pos["reason"]


def test_discrimination_on_no_examples_returns_nan_and_a_reason():
    out = discrimination([], [])
    assert out["n"] == 0
    assert math.isnan(out["roc_auc"])
    assert out["reason"] == "no examples supplied"


def test_discrimination_hand_checked_on_separable_and_inverted_scores():
    perfect = discrimination([0.1, 0.2, 0.8, 0.9], [False, False, True, True])
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["average_precision"] == pytest.approx(1.0)
    assert perfect["reason"] == ""
    inverted = discrimination([0.9, 0.8, 0.2, 0.1], [False, False, True, True])
    assert inverted["roc_auc"] == pytest.approx(0.0)
    # Positives score {0.6, 0.1}, negatives {0.9, 0.5}. Of the four positive/negative pairs only
    # (0.6 > 0.5) is ranked correctly, so ROC-AUC = 1/4.
    partial = discrimination([0.6, 0.9, 0.5, 0.1], [True, False, False, True])
    assert partial["roc_auc"] == pytest.approx(0.25)


def test_discrimination_rejects_mismatched_lengths_and_nan_scores():
    with pytest.raises(ValueError, match="differ in length"):
        discrimination([0.1, 0.2], [True])
    with pytest.raises(ValueError, match="finite"):
        discrimination([0.1, float("nan")], [True, False])
