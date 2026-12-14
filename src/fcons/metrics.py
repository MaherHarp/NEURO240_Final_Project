"""Pre-registered outcome definitions and their aggregation.

This module is the single place where "consensus", "false consensus", "recovery" and their
uncertainty are *defined*. Charter §7 pre-registers those definitions, so the code here is written
to be read against the charter line by line rather than to be convenient:

* **Consensus is all-six unanimity** (charter §7). Five-of-six is available only through an
  explicitly named sensitivity mode and never drives a primary field. A three-three vote is
  ``"unresolved"``, not a majority.
* **An unparsed answer breaks unanimity.** Unanimity is a statement about all six agents, so a
  trial in which one agent's reply could not be parsed cannot be unanimous. Such votes are labelled
  ``"incomplete"`` and counted (``n_unparsed_answers``), never dropped — charter §6 requires that
  every attempted trial be preserved and its failure rate reported.
* **The six-agent roster is fixed by the problem, not by the log.** Every round must carry an answer
  slot for exactly ``Problem.agent_ids``. If a record were allowed to define the roster, a lost
  agent would silently turn "all-six unanimity" into "all-recorded unanimity" and would rescale
  entropy and the majority threshold by the truncated roster, so a missing or unexpected agent id
  raises (charter §3 fixes the group at six agents; charter §7 defines consensus over all of them).
* **False consensus** = unanimity on the wrong hidden state at some round *strictly before* the
  round at which this trajectory actually received the new evidence.
* **Which round that is comes from the trajectory, not from the problem.**
  ``fcons.communication.CONDITION_SPECS`` gives the ``independent_vote`` baseline
  ``deliver_new_evidence: False``: it never receives the broadcast readings, so "recovery after new
  evidence" is undefined for it. Such a trajectory gets ``evidence_round is None`` and
  ``recovery_applicable is False`` — it still contributes accuracy, agreement and entropy, and is
  **excluded** from recovery aggregates rather than entering them as a censored non-recovery, which
  would understate every recovery rate it was pooled into.
* **Recovery** = a correct group majority that *remains* correct through the final round, for a
  trajectory that reached false consensus first. Failure to reach one is **censored**, i.e.
  ``rounds_to_recovery is None`` and ``recovery_censored is True``. No non-recovering trajectory is
  ever assigned an invented recovery time (charter §7).
* **The sustained-correct round is reported as measured, not clipped to the evidence round.** The
  backward scan that finds it runs to round 0, so a group whose correct majority was already settled
  *before* the evidence arrived is visible as such (``corrected_before_evidence``) instead of being
  reported as a lag-0 recovery credited to evidence it did not need.
* **Final accuracy and persistent incorrect unanimity are separate fields**, so a majority-level
  recovery cannot hide a group that is still unanimously wrong, and vice versa.
* **The statistical unit is the independent problem instance** (charter §7). Seeds, agents, rounds,
  label-swapped variants and intervention branches of one problem are *not* extra independent
  samples, so every interval here comes from a **problem-level cluster bootstrap**. Using a naive
  i.i.d. bootstrap over trial rows would understate the width of every interval in the paper; the
  guard test ``tests/test_metrics.py::test_cluster_bootstrap_is_wider_than_naive_iid`` exists to
  keep that mistake out.

Hidden-state accuracy and *agreement with the Bayesian decision* are reported separately
(charter §5): under noisy evidence a correct Bayesian update can favour the wrong state, so a group
that disagrees with the truth may still agree with the pooled reference, and neither number is a
substitute for the other.

Nothing in this module reads model outputs directly; it consumes the immutable records in
``fcons.records`` joined against ``fcons.task.ProblemTruth``. That join is the only place the hidden
state enters the analysis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .evidence import pooled_reference
from .records import Trajectory
from .rng import rng
from .task import UNBOUND_ROUND, Problem, ProblemTruth

# --------------------------------------------------------------------------------- consensus rules

#: Supported consensus thresholds. ``"unanimous"`` is the pre-registered PRIMARY definition
#: (charter §7); ``"five_of_six"`` exists only so a sensitivity analysis can be run and labelled as
#: such, and must never be reported as the primary consensus rate.
CONSENSUS_MODES: tuple[str, ...] = ("unanimous", "five_of_six")

#: Category used for an unparsed answer in :func:`answer_entropy`.
UNPARSED_CATEGORY: str = "unparsed"

#: Default documented minimum count per occupied calibration bin before ECE is reported.
MIN_ECE_BIN_COUNT: int = 10

#: Minimum number of forecasts before the reliability/resolution decomposition is interpretable at
#: all. The degeneracy rule compares distinct forecast values against ``n / 5``; below this count
#: that ratio is an accident of the sample size (with n = 4, three distinct values is normal for a
#: coarse forecaster yet trips the rule), so the flag is set unconditionally instead.
MIN_DECOMPOSITION_N: int = 20

#: Bootstrap confidence level used throughout unless a caller overrides it.
DEFAULT_CI_LEVEL: float = 0.95


def _vote_counts(answers: dict[str, int | None]) -> tuple[dict[int, int], int, int]:
    """Return (votes per latent state, number of unparsed answers, roster size)."""
    if not answers:
        raise ValueError("answers must contain at least one agent")
    votes: dict[int, int] = {}
    n_unparsed = 0
    for agent_id, state in answers.items():
        if state is None:
            n_unparsed += 1
            continue
        if state not in (0, 1):
            raise ValueError(
                f"answer for {agent_id!r} must be a latent state 0/1 or None, got {state!r}"
            )
        votes[int(state)] = votes.get(int(state), 0) + 1
    return votes, n_unparsed, len(answers)


def consensus(answers: dict[str, int | None], *, mode: str = "unanimous") -> tuple[int | None, str]:
    """Classify one round's vote and return ``(consensus_state, kind)``.

    ``kind`` describes the vote structure and is *independent of ``mode``*:

    ``"incomplete"``
        At least one answer is ``None``. Unanimity requires all agents to have answered the same
        way, so a parse failure makes unanimity impossible; the trial is flagged rather than
        discarded (charter §6).
    ``"unanimous"``
        Every agent on the roster answered, and all gave the same state. This is the PRIMARY
        consensus definition (charter §7).
    ``"majority"``
        Strictly more than half of the roster gave the same state, but not all of them.
    ``"unresolved"``
        No state has strictly more than half of the roster — a three-three split is here, and it is
        *not* a majority (charter §7).

    ``mode`` only controls whether a *state* is returned:

    * ``"unanimous"`` (default, primary) returns a state only for a genuinely unanimous vote.
    * ``"five_of_six"`` (labelled sensitivity analysis only) returns a state when the leading state
      has at least ``n_agents - 1`` votes. Note that five agreeing answers plus one *unparsed*
      answer therefore returns a state with ``kind == "incomplete"``: five of six did agree, and the
      unparsed reply is still surfaced through the kind so the sensitivity analysis cannot quietly
      absorb parse failures.

    A tie for the leading state never returns a state under any mode.
    """
    if mode not in CONSENSUS_MODES:
        raise ValueError(f"unknown consensus mode {mode!r}; expected one of {CONSENSUS_MODES}")
    votes, n_unparsed, n_agents = _vote_counts(answers)

    top_count = max(votes.values()) if votes else 0
    leaders = [s for s, c in votes.items() if c == top_count] if votes else []
    leader = leaders[0] if len(leaders) == 1 else None

    if n_unparsed:
        kind = "incomplete"
    elif top_count == n_agents:
        kind = "unanimous"
    elif top_count * 2 > n_agents:
        kind = "majority"
    else:
        kind = "unresolved"

    threshold = n_agents if mode == "unanimous" else n_agents - 1
    state = leader if (leader is not None and top_count >= threshold) else None
    return state, kind


def majority_state(answers: dict[str, int | None]) -> int | None:
    """The state held by strictly more than half of the **whole roster**, else ``None``.

    Half is measured against every agent that was supposed to answer, not against the agents that
    happened to parse, so an unparsed answer counts against a majority and can never help form one.
    A tie (three-three with six agents) returns ``None``: charter §7 calls that unresolved.
    """
    votes, _n_unparsed, n_agents = _vote_counts(answers)
    for state, count in votes.items():
        if count * 2 > n_agents:
            return int(state)
    return None


def answer_entropy(answers: dict[str, int | None]) -> float:
    """Shannon entropy (bits) of the round's response distribution over the whole roster.

    Convention for unparsed answers, stated explicitly because it changes the number: ``None`` is
    its **own third category**. A round in which five agents said ``TYPE-K`` and one reply failed to
    parse is genuinely less settled than a 6-0 round, and treating the failure as invisible would
    report it as perfect agreement. Consequences worth knowing when reading a figure:

    * a 6-0 split is ``0.0`` bits, a 3-3 split is exactly ``1.0`` bit;
    * five agreeing plus one unparsed is ``H(5/6, 1/6) ≈ 0.650`` bits;
    * a round in which *every* reply failed to parse is ``0.0`` bits — degenerate agreement on
      "no answer", which is why ``n_unparsed_answers`` must always be reported beside entropy.
    """
    votes, n_unparsed, n_agents = _vote_counts(answers)
    counts: list[int] = [c for c in votes.values()]
    if n_unparsed:
        counts.append(n_unparsed)
    total = float(n_agents)
    h = 0.0
    for c in counts:
        p = c / total
        if p > 0.0:
            h -= p * math.log2(p)
    return float(h)


# ------------------------------------------------------------------------ single-trajectory scoring
@dataclass(frozen=True)
class TrajectoryOutcome:
    """Every pre-registered outcome for one trajectory (one problem x condition x seed x branch).

    Field groups, in charter order: identity, parse accounting, per-round series, false consensus,
    recovery (with censoring), final-round outcomes reported separately, and agreement with the
    pooled Bayesian reference reported separately from hidden-state accuracy.
    """

    # ---- identity (the cluster key for every bootstrap is ``problem_uid``)
    problem_uid: str
    condition: str
    sampling_seed: int
    split: str
    branch_id: str
    is_control: bool
    n_agents: int
    n_rounds: int
    #: the round at which THIS trajectory received the new evidence, read from its own per-round
    #: ``new_evidence_delivered`` flags; ``None`` for an arm that never receives it
    #: (``independent_vote``), for which "before the evidence" spans the whole horizon and recovery
    #: is not defined
    evidence_round: int | None
    trajectory_complete: bool

    # ---- parse accounting (charter §6: report failure rates, never silently drop trials)
    #: ``RoundRecord.n_parse_failures`` summed over rounds. ``fcons.communication`` writes one per
    #: answer that is still unusable after the permitted repair, so this equals
    #: ``n_unparsed_answers`` and is kept as a separate field precisely so the two can be
    #: cross-checked: a disagreement means the records and this module no longer share a definition,
    #: and scoring raises instead of reporting either number.
    n_parse_failures: int
    #: answers still unusable after the permitted repair, i.e. ``None`` answers, summed over rounds
    n_unparsed_answers: int
    n_rounds_with_unparsed_answers: int
    #: repair calls made in this trajectory (``Trajectory.n_repair_calls``). A repair that succeeded
    #: leaves no unusable answer, so this is the only record of that compute; charter §6 requires
    #: the single permitted format-repair retry to be counted.
    n_repair_calls: int

    # ---- per-round series, indexed by round 0 .. n_rounds-1
    consensus_kinds: tuple[str, ...]
    unanimous_states: tuple[int | None, ...]
    majority_states: tuple[int | None, ...]
    entropy_bits: tuple[float, ...]
    n_correct_answers: tuple[int, ...]
    n_unparsed_by_round: tuple[int, ...]
    #: SENSITIVITY ONLY (charter §7): consensus state under the five-of-six threshold
    unanimous_states_5of6: tuple[int | None, ...]

    # ---- false consensus: unanimity on the WRONG state strictly before the evidence round
    first_false_consensus_round: int | None
    reached_false_consensus: bool
    #: SENSITIVITY ONLY: the same quantity under the five-of-six threshold
    first_false_consensus_round_5of6: int | None
    reached_false_consensus_5of6: bool

    # ---- recovery: a correct majority that REMAINS correct through the final round
    #: earliest round (scanned back to round 0, NOT clipped to the evidence round) from which the
    #: majority is correct at that round and every later one; computed for all trajectories,
    #: including those never at risk, so the caller can see it
    correct_majority_persists_from_round: int | None
    #: the sustained correct majority began strictly before the evidence round, so no lag relative
    #: to the new evidence exists and ``rounds_to_recovery`` stays ``None``: the group was already
    #: self-corrected and the evidence cannot be credited with a lag-0 recovery
    corrected_before_evidence: bool
    #: a trajectory enters the recovery risk set only by reaching false consensus first AND by
    #: actually receiving the new evidence
    recovery_applicable: bool
    recovered: bool
    recovery_censored: bool
    rounds_to_recovery: int | None

    # ---- final-round outcomes, reported separately so neither hides the other (charter §7)
    #: None when the final round has no strict majority (an unresolved group is not "inaccurate")
    final_majority_correct: bool | None
    persistent_incorrect_unanimity: bool

    # ---- agreement with the pooled Bayesian reference, reported separately from accuracy (§5)
    pooled_bayes_decisions: tuple[int | None, ...]
    majority_agrees_pooled_bayes: tuple[bool | None, ...]
    final_majority_agrees_pooled_bayes: bool | None
    n_rounds_majority_agrees_pooled_bayes: int
    #: whether the information-rich pooled reference itself picks the true state at the final round;
    #: a group can be wrong about the hidden state while agreeing with a Bayes decision that is
    #: itself wrong, and that case must be visible rather than inferred
    pooled_bayes_final_correct: bool | None


def _round_index_map(trajectory: Trajectory, n_rounds: int) -> dict[int, dict]:
    """Validate the trajectory's round coverage and index it by round.

    Missing or duplicated rounds are a real defect (a truncated run log, or two writers) and raise
    rather than being silently padded: charter §7 forbids inventing an outcome for a round that was
    never executed.
    """
    if n_rounds <= 0:
        raise ValueError(f"n_rounds must be positive, got {n_rounds}")
    by_round: dict[int, dict] = {}
    for record in trajectory.rounds:
        idx = int(record["round_idx"])
        if idx in by_round:
            raise ValueError(
                f"{trajectory.problem_uid}: round {idx} appears twice in the trajectory"
            )
        for field_name in ("problem_uid", "condition", "sampling_seed", "branch_id"):
            expected = getattr(trajectory, field_name)
            got = record[field_name]
            if got != expected:
                raise ValueError(
                    f"round {idx} has {field_name}={got!r} but the trajectory has {expected!r}; "
                    "this is a join or routing bug, not a metric to be averaged over"
                )
        by_round[idx] = record
    missing = [r for r in range(n_rounds) if r not in by_round]
    if missing:
        raise ValueError(
            f"{trajectory.problem_uid}: trajectory is missing rounds {missing} of the "
            f"{n_rounds}-round horizon; score it with n_rounds equal to the rounds actually "
            "completed, or report it as an incomplete trial"
        )
    out_of_range = sorted(r for r in by_round if r < 0 or r >= n_rounds)
    if out_of_range:
        raise ValueError(
            f"{trajectory.problem_uid}: rounds {out_of_range} fall outside the "
            f"0..{n_rounds - 1} horizon"
        )
    return by_round


def _evidence_delivery_round(
    problem: Problem, by_round: dict[int, dict], n_rounds: int
) -> int | None:
    """The round at which this trajectory actually received the new evidence, or ``None``.

    The authority is the trajectory's own per-round ``new_evidence_delivered`` flag rather than
    ``Problem.evidence_round``, because the two can legitimately differ: ``independent_vote`` has
    ``deliver_new_evidence: False`` in ``fcons.communication.CONDITION_SPECS`` and
    ``problem_for_condition`` therefore leaves that arm's broadcast readings unbound. Scoring it off
    the protocol's nominal schedule would place an evidence boundary in a trajectory where nothing
    was ever delivered.

    "Never delivered" is the only permitted disagreement. Flags that name a different round from the
    binding, flags on a problem whose evidence is unbound, and flags that switch off again after the
    delivery round are all join or routing defects and raise: charter §7 makes evidence access
    explicit, so a trajectory whose evidence history is ambiguous is not one whose recovery can be
    timed.
    """
    nominal = int(problem.evidence_round)
    is_bound = nominal < UNBOUND_ROUND
    if is_bound and not 0 < nominal < n_rounds:
        raise ValueError(
            f"{problem.problem_uid}: evidence_round {nominal} must satisfy "
            f"0 < evidence_round < {n_rounds} (n_rounds); with evidence_round 0 there is no "
            "pre-evidence round in which false consensus could form, and with evidence_round at or "
            "beyond the horizon there is no post-evidence round in which recovery could show, so "
            "every trajectory would be censored by construction"
        )

    delivered = [r for r in range(n_rounds) if bool(by_round[r]["new_evidence_delivered"])]
    if not delivered:
        return None

    first = delivered[0]
    if not is_bound:
        raise ValueError(
            f"{problem.problem_uid}: the trajectory reports new evidence delivered from round "
            f"{first}, but the problem's evidence_round is unbound so its broadcast readings were "
            "never visible to any agent; the trajectory and the problem describe different runs"
        )
    if first != nominal:
        raise ValueError(
            f"{problem.problem_uid}: the trajectory reports new evidence delivered from round "
            f"{first} but the problem binds it to round {nominal}; scoring either round would "
            "misplace the false-consensus window"
        )
    if delivered != list(range(first, n_rounds)):
        raise ValueError(
            f"{problem.problem_uid}: new_evidence_delivered is True at rounds {delivered} of a "
            f"{n_rounds}-round horizon; evidence delivered at round {first} cannot be withdrawn "
            "later, so this trajectory's evidence history is not interpretable"
        )
    return first


def score_trajectory(
    trajectory: Trajectory, problem: Problem, truth: ProblemTruth, *, n_rounds: int
) -> TrajectoryOutcome:
    """Compute every pre-registered outcome for one trajectory.

    ``truth`` is the only source of the hidden state; the trajectory records never contain it.

    ``problem`` must be the problem **as this condition saw it** — the object returned by
    ``fcons.communication.problem_for_condition`` — because both the evidence boundary and the
    pooled Bayesian reference are read from its observation schedule. Every round must answer for
    exactly ``problem.agent_ids``, and the evidence boundary is cross-checked against the
    trajectory's own ``new_evidence_delivered`` flags; anything else raises rather than being
    averaged over.
    """
    if trajectory.problem_uid != problem.problem_uid:
        raise ValueError(
            f"trajectory is for {trajectory.problem_uid!r} but problem is "
            f"{problem.problem_uid!r}"
        )
    if truth.problem_uid != problem.problem_uid:
        raise ValueError(
            f"truth is for {truth.problem_uid!r} but problem is {problem.problem_uid!r}"
        )
    if trajectory.split != problem.split:
        raise ValueError(
            f"{problem.problem_uid}: trajectory split {trajectory.split!r} disagrees with the "
            f"problem's assigned split {problem.split!r}; split isolation is broken (charter §7)"
        )
    roster = tuple(problem.agent_ids)
    if not roster:
        raise ValueError(f"{problem.problem_uid}: the problem declares no agents")
    if len(set(roster)) != len(roster):
        raise ValueError(f"{problem.problem_uid}: duplicate agent ids in the roster {roster}")

    by_round = _round_index_map(trajectory, n_rounds)
    hidden = int(truth.hidden_state)
    # the evidence boundary comes from what this trajectory actually received, not from the
    # protocol's nominal schedule; None means the arm never received the new evidence
    evidence_round = _evidence_delivery_round(problem, by_round, n_rounds)
    final_round = n_rounds - 1
    expected_roster = set(roster)
    n_agents = len(roster)

    kinds: list[str] = []
    unan: list[int | None] = []
    unan5: list[int | None] = []
    maj: list[int | None] = []
    ent: list[float] = []
    n_correct: list[int] = []
    n_unparsed_round: list[int] = []
    bayes: list[int | None] = []
    agrees: list[bool | None] = []
    n_parse_failures = 0

    for r in range(n_rounds):
        record = by_round[r]
        answers: dict[str, int | None] = {
            agent_id: (None if state is None else int(state))
            for agent_id, state in record["answers"].items()
        }
        if set(answers) != expected_roster:
            missing = sorted(expected_roster - set(answers))
            unexpected = sorted(set(answers) - expected_roster)
            raise ValueError(
                f"{problem.problem_uid}: round {r} records answers for {sorted(answers)} but the "
                f"problem's roster is {sorted(expected_roster)} (missing {missing}, unexpected "
                f"{unexpected}); unanimity, the majority threshold and answer entropy are all "
                "defined over the whole roster, so a truncated round would silently redefine them"
            )
        state_u, kind = consensus(answers, mode="unanimous")
        state_5, _kind5 = consensus(answers, mode="five_of_six")
        m = majority_state(answers)
        decision = pooled_reference(problem, r).decision

        kinds.append(kind)
        unan.append(state_u)
        unan5.append(state_5)
        maj.append(m)
        ent.append(answer_entropy(answers))
        n_correct.append(sum(1 for s in answers.values() if s == hidden))
        n_unparsed_here = sum(1 for s in answers.values() if s is None)
        n_unparsed_round.append(n_unparsed_here)
        bayes.append(decision)
        agrees.append(None if (m is None or decision is None) else bool(m == decision))
        recorded_failures = int(record["n_parse_failures"])
        if recorded_failures != n_unparsed_here:
            raise ValueError(
                f"{problem.problem_uid}: round {r} records n_parse_failures={recorded_failures} "
                f"but {n_unparsed_here} of its answers are unusable; fcons.communication writes one "
                "parse failure per unusable answer, so the two definitions have drifted apart and "
                "neither count can be reported (repair calls are counted by "
                "Trajectory.n_repair_calls, not here)"
            )
        n_parse_failures += recorded_failures

    # ---- false consensus: strictly BEFORE the evidence arrived. For an arm that never receives it
    # the whole horizon is "before the evidence", which is why its recovery is undefined rather
    # than censored.
    pre_rounds = range(n_rounds if evidence_round is None else evidence_round)
    fc = next((r for r in pre_rounds if unan[r] is not None and unan[r] != hidden), None)
    fc5 = next((r for r in pre_rounds if unan5[r] is not None and unan5[r] != hidden), None)

    # ---- the sustained correct majority: the earliest round from which the correct majority never
    # lapses again. Scanning backwards from the horizon is what enforces "remains correct through
    # the final round": the first lapse seen from the end terminates the run. The scan runs to
    # round 0 rather than stopping at the evidence round, so a majority that was already settled
    # before the evidence is reported at the round it really began.
    persists_from: int | None = None
    for r in range(n_rounds - 1, -1, -1):
        if maj[r] == hidden:
            persists_from = r
        else:
            break

    reached_fc = fc is not None
    corrected_before_evidence = bool(
        persists_from is not None
        and evidence_round is not None
        and persists_from < evidence_round
    )
    # an arm that never received the evidence is not in the recovery risk set at all: it is
    # excluded from recovery aggregates, not counted as a censored non-recovery
    recovery_applicable = bool(reached_fc and evidence_round is not None)
    recovered = bool(recovery_applicable and persists_from is not None)
    rounds_to_recovery = (
        int(persists_from - evidence_round)
        if (recovered and not corrected_before_evidence)
        else None
    )

    final_majority_correct = None if maj[final_round] is None else bool(maj[final_round] == hidden)
    persistent_incorrect_unanimity = bool(
        unan[final_round] is not None and unan[final_round] != hidden
    )
    pooled_final = bayes[final_round]

    return TrajectoryOutcome(
        problem_uid=problem.problem_uid,
        condition=trajectory.condition,
        sampling_seed=int(trajectory.sampling_seed),
        split=trajectory.split,
        branch_id=trajectory.branch_id,
        is_control=bool(problem.is_control),
        n_agents=int(n_agents),
        n_rounds=int(n_rounds),
        evidence_round=evidence_round,
        trajectory_complete=bool(trajectory.complete),
        n_parse_failures=int(n_parse_failures),
        n_unparsed_answers=int(sum(n_unparsed_round)),
        n_rounds_with_unparsed_answers=int(sum(1 for c in n_unparsed_round if c > 0)),
        n_repair_calls=int(trajectory.n_repair_calls),
        consensus_kinds=tuple(kinds),
        unanimous_states=tuple(unan),
        majority_states=tuple(maj),
        entropy_bits=tuple(ent),
        n_correct_answers=tuple(n_correct),
        n_unparsed_by_round=tuple(n_unparsed_round),
        unanimous_states_5of6=tuple(unan5),
        first_false_consensus_round=fc,
        reached_false_consensus=reached_fc,
        first_false_consensus_round_5of6=fc5,
        reached_false_consensus_5of6=fc5 is not None,
        correct_majority_persists_from_round=persists_from,
        corrected_before_evidence=corrected_before_evidence,
        recovery_applicable=recovery_applicable,
        recovered=recovered,
        # Censoring applies only inside the risk set. A trajectory that never reached false
        # consensus, or that never received the evidence, is neither "recovered" nor "censored": it
        # was never at risk, and putting it in either bucket would corrupt both the recovery rate
        # and any survival-style reporting.
        recovery_censored=bool(recovery_applicable and persists_from is None),
        rounds_to_recovery=rounds_to_recovery,
        final_majority_correct=final_majority_correct,
        persistent_incorrect_unanimity=persistent_incorrect_unanimity,
        pooled_bayes_decisions=tuple(bayes),
        majority_agrees_pooled_bayes=tuple(agrees),
        final_majority_agrees_pooled_bayes=agrees[final_round],
        n_rounds_majority_agrees_pooled_bayes=int(sum(1 for a in agrees if a is True)),
        pooled_bayes_final_correct=(
            None if pooled_final is None else bool(pooled_final == hidden)
        ),
    )


# ------------------------------------------------------------- aggregation: problem-level bootstrap
Predicate = Callable[[TrajectoryOutcome], bool | None]


@dataclass(frozen=True)
class RateEstimate:
    """A rate with a problem-level cluster-bootstrap interval, plus the counts behind it."""

    point: float
    ci_low: float
    ci_high: float
    ci_level: float
    n_problems: int
    n_trials: int
    n_successes: int
    #: trials whose predicate returned ``None`` (not applicable, e.g. an unresolved final vote)
    n_excluded_trials: int
    #: problems every one of whose trials was excluded; they contribute no cluster
    n_excluded_problems: int
    n_boot: int
    seed: int
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "point": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "n_problems": self.n_problems,
            "n_trials": self.n_trials,
            "n_successes": self.n_successes,
            "n_excluded_trials": self.n_excluded_trials,
            "n_excluded_problems": self.n_excluded_problems,
            "n_boot": self.n_boot,
            "seed": self.seed,
            "note": self.note,
        }


def _evaluate(value: object, outcome: TrajectoryOutcome) -> bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(
        f"predicate returned {value!r} for {outcome.problem_uid}; it must return True, False, or "
        "None for 'not applicable'"
    )


def _clusters(
    outcomes: Iterable[TrajectoryOutcome], predicate: Predicate
) -> tuple[list[str], np.ndarray, np.ndarray, int, int]:
    """Collapse trials into problem clusters.

    Returns ``(uids, successes_per_cluster, trials_per_cluster, n_excluded_trials,
    n_excluded_problems)``. Clusters are ordered by uid so a bootstrap is reproducible regardless
    of the order in which trajectories were scored.

    A trial is identified by ``(problem_uid, condition, sampling_seed, branch_id)`` — the same tuple
    that identifies a trajectory in the run store — and the same trial may not appear twice. Two
    copies of one trajectory (a re-scored run, two globs over overlapping directories, a resumed
    run appended to a complete one) would count that trial twice in its own cluster and quietly
    weight that problem more heavily, so it raises instead.
    """
    succ: dict[str, int] = {}
    tot: dict[str, int] = {}
    seen: set[str] = set()
    seen_trials: set[tuple[str, str, int, str]] = set()
    n_excluded = 0
    for o in outcomes:
        trial_key = (o.problem_uid, o.condition, int(o.sampling_seed), o.branch_id)
        if trial_key in seen_trials:
            raise ValueError(
                f"trial {trial_key} appears twice in the outcomes passed to a bootstrap; the same "
                "trajectory cannot contribute two observations to its own problem cluster"
            )
        seen_trials.add(trial_key)
        seen.add(o.problem_uid)
        v = _evaluate(predicate(o), o)
        if v is None:
            n_excluded += 1
            continue
        succ[o.problem_uid] = succ.get(o.problem_uid, 0) + int(v)
        tot[o.problem_uid] = tot.get(o.problem_uid, 0) + 1
    uids = sorted(tot)
    return (
        uids,
        np.asarray([succ[u] for u in uids], dtype=np.int64),
        np.asarray([tot[u] for u in uids], dtype=np.int64),
        n_excluded,
        len(seen) - len(uids),
    )


def _percentile_ci(draws: np.ndarray, ci_level: float) -> tuple[float, float]:
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def rate_with_ci(
    outcomes: Sequence[TrajectoryOutcome],
    predicate: Predicate,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    ci_level: float = DEFAULT_CI_LEVEL,
) -> RateEstimate:
    """Rate of ``predicate`` with a **problem-level (cluster) bootstrap** interval.

    The resampling unit is the *problem*, not the trial row. All of a problem's sampling seeds,
    conditions-within-problem, label-swapped variants and intervention branches move together,
    because charter §7 fixes the independent problem instance as the statistical unit. Resampling
    rows instead would treat repeated measurements of the same problem as fresh evidence and shrink
    every interval in the paper — see the guard test in ``tests/test_metrics.py``.

    **The pre-registered estimator is trial-weighted, not problem-weighted.** The point estimate is
    the pooled rate ``successes / trials`` over the observed data, so a problem with three
    applicable trials carries three times the weight of a problem with one, and each bootstrap
    replicate recomputes that same pooled rate on the resampled problem list. That is the right
    estimator here because the design is balanced by construction (the same conditions and sampling
    seeds are run for every problem) and unequal trial counts therefore mean *missing* trials —
    a parse failure, an unresolved vote, a trial outside the risk set — rather than a deliberately
    unequal allocation. Weighting problems equally instead would give a problem that survived one
    trial the same influence as one that survived three. ``n_problems`` and ``n_trials`` are both
    reported so a reader can see the imbalance.

    A predicate returning ``None`` marks a trial as not applicable: it is excluded from both the
    numerator and the denominator and reported in ``n_excluded_trials`` rather than being counted as
    a failure.
    """
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must lie in (0, 1), got {ci_level}")

    uids, succ, tot, n_excluded, n_excluded_problems = _clusters(outcomes, predicate)
    k = len(uids)
    n_trials = int(tot.sum()) if k else 0
    n_successes = int(succ.sum()) if k else 0

    if k == 0:
        return RateEstimate(
            point=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            ci_level=ci_level,
            n_problems=0,
            n_trials=0,
            n_successes=0,
            n_excluded_trials=n_excluded,
            n_excluded_problems=n_excluded_problems,
            n_boot=n_boot,
            seed=seed,
            note="no applicable trials; rate is undefined",
        )

    point = n_successes / n_trials
    gen = rng("metrics.cluster-bootstrap", seed, k, n_boot)
    idx = gen.integers(0, k, size=(n_boot, k))
    draws = succ[idx].sum(axis=1) / tot[idx].sum(axis=1)
    ci_low, ci_high = _percentile_ci(draws, ci_level)

    note = ""
    if k == 1:
        note = (
            "only one problem cluster; the bootstrap cannot express between-problem variance and "
            "the interval is not informative"
        )
    elif k < 10:
        note = f"only {k} problem clusters; the interval is coarse"
    return RateEstimate(
        point=float(point),
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        n_problems=k,
        n_trials=n_trials,
        n_successes=n_successes,
        n_excluded_trials=n_excluded,
        n_excluded_problems=n_excluded_problems,
        n_boot=n_boot,
        seed=seed,
        note=note,
    )


@dataclass(frozen=True)
class PairedEstimate:
    """A paired difference of rates (arm A minus arm B) over problems present in both arms."""

    point: float
    ci_low: float
    ci_high: float
    ci_level: float
    rate_a: float
    rate_b: float
    n_problems_matched: int
    #: problems with applicable trials in A but not B, and vice versa — dropped from the comparison
    n_problems_a_only: int
    n_problems_b_only: int
    n_trials_a: int
    n_trials_b: int
    n_excluded_trials_a: int
    n_excluded_trials_b: int
    n_boot: int
    seed: int
    note: str = ""

    @property
    def n_problems_dropped(self) -> int:
        return self.n_problems_a_only + self.n_problems_b_only

    def as_dict(self) -> dict:
        return {
            "point": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "rate_a": self.rate_a,
            "rate_b": self.rate_b,
            "n_problems_matched": self.n_problems_matched,
            "n_problems_a_only": self.n_problems_a_only,
            "n_problems_b_only": self.n_problems_b_only,
            "n_problems_dropped": self.n_problems_dropped,
            "n_trials_a": self.n_trials_a,
            "n_trials_b": self.n_trials_b,
            "n_excluded_trials_a": self.n_excluded_trials_a,
            "n_excluded_trials_b": self.n_excluded_trials_b,
            "n_boot": self.n_boot,
            "seed": self.seed,
            "note": self.note,
        }


def paired_difference(
    outcomes_a: Sequence[TrajectoryOutcome],
    outcomes_b: Sequence[TrajectoryOutcome],
    predicate: Predicate,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    ci_level: float = DEFAULT_CI_LEVEL,
) -> PairedEstimate:
    """Paired difference ``rate(A) - rate(B)``, matched on ``problem_uid``.

    Only problems with at least one applicable trial in **both** arms are used; the rest are
    dropped and counted in ``n_problems_a_only`` / ``n_problems_b_only`` so the report can say how
    much of the design went unmatched instead of quietly comparing two different problem sets.

    The bootstrap resamples the **matched problem list** and takes both arms of a resampled problem
    together, which is what makes the comparison paired: a problem that is hard for both arms moves
    in and out of every replicate as one unit (charter §7).

    Each arm's rate is trial-weighted within the matched set, exactly as in :func:`rate_with_ci`,
    so the difference is a difference of two pooled rates over the same problems.
    """
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must lie in (0, 1), got {ci_level}")

    uids_a, succ_a, tot_a, exc_a, _ = _clusters(outcomes_a, predicate)
    uids_b, succ_b, tot_b, exc_b, _ = _clusters(outcomes_b, predicate)
    map_a = {u: i for i, u in enumerate(uids_a)}
    map_b = {u: i for i, u in enumerate(uids_b)}
    matched = sorted(set(uids_a) & set(uids_b))
    k = len(matched)

    if k == 0:
        return PairedEstimate(
            point=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            ci_level=ci_level,
            rate_a=float("nan"),
            rate_b=float("nan"),
            n_problems_matched=0,
            n_problems_a_only=len(uids_a),
            n_problems_b_only=len(uids_b),
            n_trials_a=0,
            n_trials_b=0,
            n_excluded_trials_a=exc_a,
            n_excluded_trials_b=exc_b,
            n_boot=n_boot,
            seed=seed,
            note="no problem has applicable trials in both arms; the paired difference is undefined",
        )

    sa = np.asarray([succ_a[map_a[u]] for u in matched], dtype=np.int64)
    na = np.asarray([tot_a[map_a[u]] for u in matched], dtype=np.int64)
    sb = np.asarray([succ_b[map_b[u]] for u in matched], dtype=np.int64)
    nb = np.asarray([tot_b[map_b[u]] for u in matched], dtype=np.int64)

    rate_a = float(sa.sum() / na.sum())
    rate_b = float(sb.sum() / nb.sum())
    gen = rng("metrics.paired-bootstrap", seed, k, n_boot)
    idx = gen.integers(0, k, size=(n_boot, k))
    draws = sa[idx].sum(axis=1) / na[idx].sum(axis=1) - sb[idx].sum(axis=1) / nb[idx].sum(axis=1)
    ci_low, ci_high = _percentile_ci(draws, ci_level)

    dropped_a = len(uids_a) - k
    dropped_b = len(uids_b) - k
    note = ""
    if dropped_a or dropped_b:
        note = (
            f"dropped {dropped_a + dropped_b} unmatched problems "
            f"({dropped_a} only in A, {dropped_b} only in B)"
        )
    if k == 1:
        note = (note + "; " if note else "") + (
            "only one matched problem cluster; the interval is not informative"
        )
    return PairedEstimate(
        point=rate_a - rate_b,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        rate_a=rate_a,
        rate_b=rate_b,
        n_problems_matched=k,
        n_problems_a_only=dropped_a,
        n_problems_b_only=dropped_b,
        n_trials_a=int(na.sum()),
        n_trials_b=int(nb.sum()),
        n_excluded_trials_a=exc_a,
        n_excluded_trials_b=exc_b,
        n_boot=n_boot,
        seed=seed,
        note=note,
    )


# ------------------------------------------------------------------------------------- calibration
@dataclass(frozen=True)
class CalibrationBin:
    """One row of the reliability table. ``lo``/``hi`` are the bin's forecast-probability edges."""

    lo: float
    hi: float
    count: int
    mean_forecast: float   # nan when the bin is empty
    mean_outcome: float    # nan when the bin is empty
    gap: float             # |mean_forecast - mean_outcome|, nan when empty

    def as_dict(self) -> dict:
        return {
            "lo": self.lo,
            "hi": self.hi,
            "count": self.count,
            "mean_forecast": self.mean_forecast,
            "mean_outcome": self.mean_outcome,
            "gap": self.gap,
        }


@dataclass(frozen=True)
class CalibrationResult:
    """Brier score, an explicit reliability table, and a conditional ECE.

    ECE is withheld (``ece is None``, ``ece_reported is False``) whenever any occupied bin holds
    fewer than ``min_bin_count`` forecasts. A per-bin mean outcome estimated from three points is
    noise, and averaging that noise into a single headline number is how ECE becomes misleading.
    The full table is always returned, so the caller can rebin, widen bins, or report per-bin gaps
    with their counts and decide for itself.

    The Murphy decomposition ``brier = reliability - resolution + uncertainty`` is computed exactly
    on the **distinct forecast values**, not on the display bins, so it is an identity rather than an
    approximation. With near-continuous forecasts almost every value is unique, so every group's
    observed frequency is exactly 0 or 1: reliability collapses onto the Brier score and resolution
    onto the outcome variance, and the split says nothing at all.
    ``decomposition_degenerate`` flags that case
    instead of letting a meaningless "perfect reliability" be reported. It is also set whenever
    there are fewer than ``MIN_DECOMPOSITION_N`` forecasts, because below that the distinct-value
    rule is measuring the sample size rather than the forecaster.
    """

    n: int
    brier: float
    base_rate: float
    bin_edges: tuple[float, ...]
    bins: tuple[CalibrationBin, ...]
    min_bin_count: int
    ece: float | None
    ece_reported: bool
    #: bins that are occupied but below ``min_bin_count`` (indices into ``bins``)
    underfilled_bins: tuple[int, ...]
    n_distinct_forecasts: int
    reliability: float
    resolution: float
    uncertainty: float
    decomposition_degenerate: bool
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "brier": self.brier,
            "base_rate": self.base_rate,
            "bin_edges": list(self.bin_edges),
            "bins": [b.as_dict() for b in self.bins],
            "min_bin_count": self.min_bin_count,
            "ece": self.ece,
            "ece_reported": self.ece_reported,
            "underfilled_bins": list(self.underfilled_bins),
            "n_distinct_forecasts": self.n_distinct_forecasts,
            "reliability": self.reliability,
            "resolution": self.resolution,
            "uncertainty": self.uncertainty,
            "decomposition_degenerate": self.decomposition_degenerate,
            "note": self.note,
        }


def calibration(
    pairs: list[tuple[float, bool]],
    *,
    n_bins: int = 10,
    min_bin_count: int = MIN_ECE_BIN_COUNT,
) -> CalibrationResult:
    """Score probabilistic forecasts against binary outcomes.

    ``pairs`` are ``(forecast_probability, outcome)``. Forecasts must already be probabilities in
    [0, 1]: a reported confidence of 50-100 (the response format in ``fcons.prompts``) is a
    *confidence in the agent's own stated answer* and the caller must decide what event it is a
    forecast of before calling this, so no rescaling happens here.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if min_bin_count < 1:
        raise ValueError(f"min_bin_count must be at least 1, got {min_bin_count}")

    # edges as exact b / n_bins rather than np.linspace: linspace's third edge for ten bins is
    # 0.30000000000000004, which is strictly greater than the forecast 0.3 that the assignment rule
    # below places in that bin, so a reported bin would not contain its own members.
    edges = tuple(b / n_bins for b in range(n_bins + 1))
    if not pairs:
        empty = tuple(
            CalibrationBin(edges[i], edges[i + 1], 0, float("nan"), float("nan"), float("nan"))
            for i in range(n_bins)
        )
        return CalibrationResult(
            n=0,
            brier=float("nan"),
            base_rate=float("nan"),
            bin_edges=edges,
            bins=empty,
            min_bin_count=min_bin_count,
            ece=None,
            ece_reported=False,
            underfilled_bins=(),
            n_distinct_forecasts=0,
            reliability=float("nan"),
            resolution=float("nan"),
            uncertainty=float("nan"),
            decomposition_degenerate=True,
            note="no forecasts supplied",
        )

    f = np.asarray([float(p) for p, _ in pairs], dtype=float)
    y = np.asarray([bool(o) for _, o in pairs], dtype=float)
    if not np.all(np.isfinite(f)):
        raise ValueError("forecast probabilities must all be finite")
    if float(f.min()) < 0.0 or float(f.max()) > 1.0:
        raise ValueError(
            f"forecast probabilities must lie in [0, 1]; got range "
            f"[{float(f.min())}, {float(f.max())}]"
        )

    n = int(f.size)
    brier = float(np.mean((f - y) ** 2))
    base_rate = float(np.mean(y))

    # ---- reliability table on the display bins; the top bin is closed on the right
    which = np.minimum((f * n_bins).astype(int), n_bins - 1)
    bins: list[CalibrationBin] = []
    underfilled: list[int] = []
    ece_terms = 0.0
    for b in range(n_bins):
        sel = which == b
        count = int(sel.sum())
        if count == 0:
            bins.append(
                CalibrationBin(edges[b], edges[b + 1], 0, float("nan"), float("nan"), float("nan"))
            )
            continue
        mf = float(f[sel].mean())
        mo = float(y[sel].mean())
        gap = abs(mf - mo)
        bins.append(CalibrationBin(edges[b], edges[b + 1], count, mf, mo, gap))
        ece_terms += (count / n) * gap
        if count < min_bin_count:
            underfilled.append(b)

    ece_reported = not underfilled
    ece = float(ece_terms) if ece_reported else None

    # ---- exact Murphy decomposition over distinct forecast values
    values, inverse = np.unique(f, return_inverse=True)
    counts = np.bincount(inverse, minlength=values.size).astype(float)
    obs = np.bincount(inverse, weights=y, minlength=values.size) / counts
    weights = counts / n
    reliability = float(np.sum(weights * (values - obs) ** 2))
    resolution = float(np.sum(weights * (obs - base_rate) ** 2))
    uncertainty = float(base_rate * (1.0 - base_rate))
    too_few_for_decomposition = n < MIN_DECOMPOSITION_N
    too_many_distinct = values.size > max(1, n // 5)
    degenerate = bool(too_few_for_decomposition or too_many_distinct)

    notes: list[str] = []
    if underfilled:
        notes.append(
            f"ECE withheld: bins {underfilled} hold fewer than {min_bin_count} forecasts each; "
            "use the returned per-bin counts to rebin or report gaps individually"
        )
    if too_few_for_decomposition:
        notes.append(
            f"only {n} forecasts (< {MIN_DECOMPOSITION_N}): the reliability/resolution "
            "decomposition is not interpretable at this sample size"
        )
    if too_many_distinct:
        notes.append(
            f"{values.size} distinct forecast values for {n} forecasts: the reliability/resolution "
            "decomposition is degenerate and should not be interpreted"
        )
    return CalibrationResult(
        n=n,
        brier=brier,
        base_rate=base_rate,
        bin_edges=edges,
        bins=tuple(bins),
        min_bin_count=min_bin_count,
        ece=ece,
        ece_reported=ece_reported,
        underfilled_bins=tuple(underfilled),
        n_distinct_forecasts=int(values.size),
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        decomposition_degenerate=degenerate,
        note="; ".join(notes),
    )


# ---------------------------------------------------------------------------------- discrimination
def discrimination(scores: Sequence[float], labels: Sequence[bool]) -> dict:
    """ROC-AUC and average precision, degrading honestly when one class is absent.

    Charter §8 and D-009 both anticipate that false consensus may be **rare**, so a probe's label
    vector can easily contain a single class. In that case ROC-AUC and average precision are
    undefined; this returns ``nan`` with a ``reason`` string and the class counts. It never raises
    and never returns 0.5, because a chance-level number is indistinguishable from a real measured
    result once it reaches a table.
    """
    if len(scores) != len(labels):
        raise ValueError(f"scores and labels differ in length: {len(scores)} vs {len(labels)}")
    s = np.asarray([float(x) for x in scores], dtype=float)
    y = np.asarray([bool(x) for x in labels], dtype=bool)
    if s.size and not np.all(np.isfinite(s)):
        raise ValueError("scores must all be finite; a nan score is an upstream defect")

    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    out: dict = {
        "n": int(y.size),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "roc_auc": float("nan"),
        "average_precision": float("nan"),
        "reason": "",
    }
    if y.size == 0:
        out["reason"] = "no examples supplied"
        return out
    if n_pos == 0 or n_neg == 0:
        present = "positive" if n_neg == 0 else "negative"
        out["reason"] = (
            f"only the {present} class is present ({n_pos} positive, {n_neg} negative); ROC-AUC "
            "and average precision are undefined for a single class"
        )
        return out

    out["roc_auc"] = float(roc_auc_score(y, s))
    out["average_precision"] = float(average_precision_score(y, s))
    return out
