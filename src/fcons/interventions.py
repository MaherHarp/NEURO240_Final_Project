"""Recovery-intervention policies and their information restrictions.

Charter section 9 in code. At an eligible post-evidence decision point a policy may trigger **one**
independent reassessment. The reassessing agent runs the same frozen model on **only its own already
available raw evidence** — its private readings plus any delivered broadcast readings — with the
social discussion and its own answer history removed. It receives no ground truth, no Bayesian oracle
answer, no other agent's private readings and no extra observations. Its assessment is returned to
the group through a fixed protocol whose wording is identical across policies, so policies differ
only in **when** they fire.

Three properties this module is built to preserve:

* **Branch from the same recorded pre-intervention state.** Rounds up to and including the trigger
  round are the untreated trajectory's own recorded rounds, reused verbatim under the empty branch
  id; only rounds after the trigger are regenerated under the policy's branch id. A replayed prefix
  is therefore never counted as a fresh independent sample (charter section 9).
* **Matched call budgets.** Trigger thresholds are calibrated on development data to a target
  expected call rate, realized rates are measured, and a random comparator is matched to the realized
  rate of the activation policy using **no outcome information**.
* **The reassessor is chosen without outcome information.** The rule is fixed across all policies —
  the agent with the lowest reported confidence at the trigger round, ties broken by agent id — so a
  policy cannot smuggle in an advantage through who it asks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from .config import ProtocolConfig
from .prompts import REASSESSMENT_REPORT_TEMPLATE
from .records import Message
from .rng import rng
from .task import Problem

#: Policies compared in the core evaluation (charter section 9). ``always_reassess`` is deliberately
#: excluded from the core comparison and only run if budget allows, clearly labelled as using more
#: compute.
POLICIES: tuple[str, ...] = (
    "none",
    "fixed_time",
    "random_time",
    "behavioral",
    "behavioral_plus_activation",
    "random_matched",
)


@dataclass(frozen=True)
class PolicySpec:
    """One policy's trigger rule.

    ``score_fn`` maps a decision point to a real-valued urgency score; the policy fires at the first
    eligible round whose score exceeds ``threshold``. ``always`` policies ignore the score.
    """

    name: str
    kind: str                 # "none" | "fixed" | "random" | "scored"
    threshold: float = 0.0
    feature_blocks: tuple[str, ...] = ()
    target_rate: float | None = None   # calibrated expected trigger rate, for budget matching
    notes: str = ""


def eligible_rounds(protocol: ProtocolConfig) -> tuple[int, ...]:
    """Post-evidence rounds at which a reassessment can still change the final answer.

    The last round is excluded: a reassessment delivered there would be read by nobody, so triggering
    on it would spend compute that cannot affect the outcome.
    """
    return tuple(range(protocol.evidence_round, protocol.n_rounds - 1))


def select_reassessor(round_record: dict, agent_ids: Sequence[str]) -> str:
    """Which agent is asked to reassess: lowest reported confidence, ties broken by agent id.

    Uses only reported confidence, which every policy can see, and no outcome information. Agents
    whose answer failed to parse are considered last, because a reassessment from an agent whose
    output we could not read would most likely also fail to parse.
    """
    confs = round_record["confidences"]
    answers = round_record["answers"]

    def key(a: str) -> tuple:
        c = confs.get(a)
        unparsed = answers.get(a) is None
        return (1 if unparsed else 0, 1e9 if c is None else float(c), a)

    return min(agent_ids, key=key)


def reassessment_report(agent_id: str, answer_label: str, confidence: float) -> str:
    return REASSESSMENT_REPORT_TEMPLATE.format(
        agent=agent_id, label=answer_label, confidence=confidence
    )


@dataclass
class TriggerDecision:
    policy: str
    fires: bool
    round_idx: int | None
    reassessor: str | None
    score: float | None
    reason: str


def decide(
    spec: PolicySpec,
    *,
    problem: Problem,
    rounds: Sequence[dict],
    protocol: ProtocolConfig,
    score_fn: Callable[[int, Sequence[dict]], float] | None = None,
    sampling_seed: int = 0,
) -> TriggerDecision:
    """Decide whether and when this policy fires, using only pre-decision information.

    ``rounds`` are the untreated trajectory's recorded rounds. For a scored policy, ``score_fn``
    receives the candidate round index and the rounds strictly before it, so no information from the
    candidate round or later can enter the trigger.
    """
    elig = eligible_rounds(protocol)
    if spec.kind == "none" or not elig:
        return TriggerDecision(spec.name, False, None, None, None, "policy never triggers")

    by_round = {int(r["round_idx"]): r for r in rounds}

    def pick(r: int) -> str:
        return select_reassessor(by_round[r], problem.agent_ids)

    if spec.kind == "fixed":
        r = elig[0]
        return TriggerDecision(spec.name, True, r, pick(r), None, f"fixed at round {r}")

    if spec.kind == "random":
        g = rng("policy-random", spec.name, problem.problem_uid, sampling_seed)
        if spec.target_rate is not None and float(g.random()) > spec.target_rate:
            return TriggerDecision(
                spec.name, False, None, None, None,
                f"random comparator did not fire (matched rate {spec.target_rate:.3f})",
            )
        r = int(elig[int(g.integers(0, len(elig)))])
        return TriggerDecision(spec.name, True, r, pick(r), None, f"random at round {r}")

    if spec.kind == "scored":
        if score_fn is None:
            raise ValueError(f"policy {spec.name!r} is scored but no score_fn was supplied")
        for r in elig:
            before = [x for x in rounds if int(x["round_idx"]) < r]
            s = float(score_fn(r, before))
            if s >= spec.threshold:
                return TriggerDecision(
                    spec.name, True, r, pick(r), s,
                    f"score {s:.4f} >= threshold {spec.threshold:.4f} at round {r}",
                )
        return TriggerDecision(spec.name, False, None, None, None, "score never crossed threshold")

    raise ValueError(f"unknown policy kind {spec.kind!r}")


def calibrate_threshold(scores: Sequence[float], target_rate: float) -> float:
    """Pick the threshold whose realized trigger rate on development data is ``target_rate``.

    Charter section 9 requires trigger policies to be calibrated to *comparable expected call
    budgets*, so the behavioural and behavioural-plus-activation policies are given the same target
    rate and each gets the threshold that achieves it on its own score distribution.
    """
    if not 0.0 < target_rate <= 1.0:
        raise ValueError("target_rate must lie in (0, 1]")
    if not scores:
        raise ValueError("cannot calibrate a threshold with no development scores")
    xs = sorted(scores, reverse=True)
    k = max(1, min(len(xs), int(round(target_rate * len(xs)))))
    return float(xs[k - 1])


def realized_rate(decisions: Sequence[TriggerDecision]) -> float:
    return sum(1 for d in decisions if d.fires) / max(len(decisions), 1)


@dataclass
class InterventionRecord:
    """What a policy actually did on one trajectory, for the cost and benefit accounting."""

    policy: str
    problem_uid: str
    condition: str
    sampling_seed: int
    branch_id: str
    fired: bool
    trigger_round: int | None
    reassessor: str | None
    score: float | None
    reason: str
    reassessment_label: str | None = None
    reassessment_confidence: float | None = None
    reassessment_state: int | None = None
    n_extra_model_calls: int = 0
    n_extra_prompt_tokens: int = 0
    n_extra_output_tokens: int = 0
    extra_device_seconds: float = 0.0
    activation_overhead_seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)


def rebuild_messages(problem: Problem, rounds: Sequence[dict]) -> dict[int, list[Message]]:
    """Reconstruct the per-round message lists from a recorded trajectory.

    Used to seed a policy branch from the untreated trajectory's recorded pre-intervention state,
    so the shared prefix is genuinely the same conversation rather than a re-simulation of it.
    """
    out: dict[int, list[Message]] = {}
    for r in rounds:
        out[int(r["round_idx"])] = [
            Message(
                from_agent=m["from_agent"],
                round_idx=int(m["round_idx"]),
                answer_label=m["answer_label"],
                confidence=float(m["confidence"]),
                explanation=m["explanation"],
                is_injected=bool(m.get("is_injected", False)),
                injection_variant=m.get("injection_variant"),
            )
            for m in r.get("messages", [])
        ]
    return out
