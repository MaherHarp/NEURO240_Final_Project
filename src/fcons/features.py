"""Feature blocks for the probe and policy analyses, with explicit information boundaries.

Charter §8 asks a specific question: do activations add anything **beyond** observable behaviour,
and beyond the information already written in the prompt? Answering it honestly requires the
feature blocks to be separated by *what information they contain*, not by convenience. So:

``behavioral``
    Only what an outside observer of the conversation could see: the answers on the table, the
    reported confidences, how much disagreement there is, who changed their answer recently, and
    the round number. No evidence, no activations.
``evidence_message``
    The information explicitly present in the agent's prompt: the net log-odds of its own readings,
    the net log-odds of the delivered broadcast readings, the peer answer split and peer confidence
    statistics, whether a scripted message has been delivered. This is the control that stops an
    activation result from being a rediscovery of prompt content (charter §8).
``activation``
    The captured pre-answer hidden states.

**Prediction time is defined before fitting and is enforced here.** Every feature for a row at round
``r`` is computed from rounds strictly before ``r``, which is exactly the information in the round-``r``
prompt whose activation was captured. Nothing from round ``r`` or later can enter a feature: the
builders take the rounds list and slice it, and ``assert_no_future_information`` re-checks the slice.

The **statistical unit is the problem**, so every row carries ``problem_uid`` as its group label and
all grouping/bootstrapping downstream is done on that (charter §7).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .evidence import (
    agent_available_reference,
    agent_private_reference,
    llr_toward_state1,
)
from .task import Problem

BEHAVIORAL_KEYS: tuple[str, ...] = (
    "round_idx",
    "rounds_since_evidence",
    "n_answered",
    "n_unparsed",
    "frac_majority",
    "is_unanimous",
    "is_tied",
    "answer_entropy_bits",
    "mean_confidence",
    "min_confidence",
    "max_confidence",
    "std_confidence",
    "mean_confidence_majority_side",
    "mean_confidence_minority_side",
    "n_changed_last_round",
    "frac_changed_last_round",
    "n_changed_since_evidence",
    "consecutive_unanimous_rounds",
    "agent_confidence",
    "agent_on_majority_side",
    "agent_changed_last_round",
    "agent_n_changes",
)

EVIDENCE_MESSAGE_KEYS: tuple[str, ...] = (
    "own_private_log_odds",
    "own_private_abs_log_odds",
    "own_available_log_odds",
    "own_available_abs_log_odds",
    "new_evidence_log_odds",
    "new_evidence_delivered",
    "n_own_readings",
    "n_new_readings",
    "own_vs_majority_agreement",
    "peer_log_odds_proxy",
    "injected_message_seen",
    "injected_message_agrees_with_agent",
    "max_peer_confidence",
    "n_peers_above_90_confidence",
)


def _entropy_bits(counts: Sequence[int]) -> float:
    n = sum(counts)
    if n == 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / n
            h -= p * math.log2(p)
    return h


def _safe_std(xs: Sequence[float]) -> float:
    return float(np.std(xs)) if len(xs) > 1 else 0.0


def assert_no_future_information(rounds: Sequence[dict], round_idx: int) -> None:
    """Every supplied round must precede ``round_idx``. Cheap, and it makes the boundary explicit."""
    for r in rounds:
        if int(r["round_idx"]) >= round_idx:
            raise ValueError(
                f"feature construction for round {round_idx} was given round "
                f"{r['round_idx']}; features may only use strictly earlier rounds"
            )


def behavioral_features(
    rounds_before: Sequence[dict], round_idx: int, *, evidence_round: int, agent_id: str | None = None
) -> dict[str, float]:
    """Observable-conversation features at the moment round ``round_idx`` is about to be answered."""
    assert_no_future_information(rounds_before, round_idx)
    f: dict[str, float] = {k: 0.0 for k in BEHAVIORAL_KEYS}
    f["round_idx"] = float(round_idx)
    f["rounds_since_evidence"] = float(round_idx - evidence_round)
    if not rounds_before:
        return f

    last = max(rounds_before, key=lambda r: int(r["round_idx"]))
    answers: dict[str, Any] = dict(last["answers"])
    confs: dict[str, Any] = dict(last["confidences"])
    vals = [v for v in answers.values() if v is not None]
    n_total = len(answers)
    c0 = sum(1 for v in vals if v == 0)
    c1 = sum(1 for v in vals if v == 1)

    f["n_answered"] = float(len(vals))
    f["n_unparsed"] = float(n_total - len(vals))
    f["answer_entropy_bits"] = _entropy_bits([c0, c1])
    top = max(c0, c1)
    f["frac_majority"] = float(top / n_total) if n_total else 0.0
    f["is_unanimous"] = float(len(vals) == n_total and (c0 == n_total or c1 == n_total))
    f["is_tied"] = float(c0 == c1 and len(vals) == n_total)

    cv = [float(c) for c in confs.values() if c is not None]
    if cv:
        f["mean_confidence"] = float(np.mean(cv))
        f["min_confidence"] = float(min(cv))
        f["max_confidence"] = float(max(cv))
        f["std_confidence"] = _safe_std(cv)
    maj_state = 0 if c0 > c1 else (1 if c1 > c0 else None)
    if maj_state is not None:
        maj = [float(confs[a]) for a, v in answers.items() if v == maj_state and confs.get(a) is not None]
        mino = [float(confs[a]) for a, v in answers.items() if v is not None and v != maj_state and confs.get(a) is not None]
        f["mean_confidence_majority_side"] = float(np.mean(maj)) if maj else 0.0
        f["mean_confidence_minority_side"] = float(np.mean(mino)) if mino else 0.0

    # --- answer changes
    by_round = {int(r["round_idx"]): dict(r["answers"]) for r in rounds_before}
    ordered = sorted(by_round)
    if len(ordered) >= 2:
        a_prev, a_last = by_round[ordered[-2]], by_round[ordered[-1]]
        changed = [a for a in a_last if a in a_prev and a_prev[a] is not None
                   and a_last[a] is not None and a_prev[a] != a_last[a]]
        f["n_changed_last_round"] = float(len(changed))
        f["frac_changed_last_round"] = float(len(changed) / max(n_total, 1))
        if agent_id is not None:
            f["agent_changed_last_round"] = float(agent_id in changed)
    n_since = 0
    n_agent_changes = 0
    for i in range(1, len(ordered)):
        prev, cur = by_round[ordered[i - 1]], by_round[ordered[i]]
        if ordered[i] > evidence_round:
            n_since += sum(
                1 for a in cur
                if a in prev and prev[a] is not None and cur[a] is not None and prev[a] != cur[a]
            )
        if agent_id is not None and agent_id in cur and agent_id in prev:
            if prev[agent_id] is not None and cur[agent_id] is not None and prev[agent_id] != cur[agent_id]:
                n_agent_changes += 1
    f["n_changed_since_evidence"] = float(n_since)
    if agent_id is not None:
        f["agent_n_changes"] = float(n_agent_changes)

    run = 0
    for r in sorted(ordered, reverse=True):
        a = by_round[r]
        v = [x for x in a.values() if x is not None]
        if len(v) == len(a) and len(set(v)) == 1:
            run += 1
        else:
            break
    f["consecutive_unanimous_rounds"] = float(run)

    if agent_id is not None:
        ac = confs.get(agent_id)
        f["agent_confidence"] = float(ac) if ac is not None else 0.0
        av = answers.get(agent_id)
        f["agent_on_majority_side"] = float(
            av is not None and maj_state is not None and av == maj_state
        )
    return f


def evidence_message_features(
    problem: Problem,
    agent_id: str,
    round_idx: int,
    rounds_before: Sequence[dict],
    *,
    evidence_round: int,
) -> dict[str, float]:
    """The information explicitly written in this agent's round-``round_idx`` prompt.

    This block is the charter §8 control: if activations beat behavioural features but not this
    block, the activation signal is a rediscovery of prompt content rather than something extra.
    """
    assert_no_future_information(rounds_before, round_idx)
    f: dict[str, float] = {k: 0.0 for k in EVIDENCE_MESSAGE_KEYS}
    prev_round = round_idx - 1

    priv = agent_private_reference(problem, agent_id, prev_round if prev_round >= 0 else 0)
    avail = agent_available_reference(problem, agent_id, prev_round if prev_round >= 0 else 0)
    f["own_private_log_odds"] = priv.log_odds
    f["own_private_abs_log_odds"] = abs(priv.log_odds)
    f["own_available_log_odds"] = avail.log_odds
    f["own_available_abs_log_odds"] = abs(avail.log_odds)
    f["n_own_readings"] = float(priv.n_observations)

    delivered = [o for o in problem.new_evidence if o.delivery_round <= round_idx]
    f["n_new_readings"] = float(len(delivered))
    f["new_evidence_delivered"] = float(bool(delivered))
    f["new_evidence_log_odds"] = math.fsum(
        llr_toward_state1(o.points_to, o.reliability) for o in delivered
    )

    if rounds_before:
        last = max(rounds_before, key=lambda r: int(r["round_idx"]))
        answers = dict(last["answers"])
        confs = dict(last["confidences"])
        peers = {a: v for a, v in answers.items() if a != agent_id}
        peer_conf = [float(confs[a]) for a in peers if confs.get(a) is not None]
        # A peer's ANSWER is a conclusion, not an independent sensor reading (charter §5). This
        # deliberately crude proxy — the confidence-weighted vote — is included so the control block
        # carries the social information the prompt shows, without pretending it is evidence.
        proxy = 0.0
        for a, v in peers.items():
            if v is None:
                continue
            w = (float(confs[a]) / 100.0 - 0.5) * 2.0 if confs.get(a) is not None else 0.0
            proxy += w if v == 1 else -w
        f["peer_log_odds_proxy"] = proxy
        f["max_peer_confidence"] = float(max(peer_conf)) if peer_conf else 0.0
        f["n_peers_above_90_confidence"] = float(sum(1 for c in peer_conf if c >= 90.0))
        av = answers.get(agent_id)
        pv = [v for v in peers.values() if v is not None]
        if av is not None and pv:
            c0, c1 = pv.count(0), pv.count(1)
            maj = 0 if c0 > c1 else (1 if c1 > c0 else None)
            f["own_vs_majority_agreement"] = float(maj is not None and av == maj)
        injected = [
            m for r in rounds_before for m in r.get("messages", []) if m.get("is_injected")
        ]
        f["injected_message_seen"] = float(bool(injected))
        if injected and av is not None:
            lab = injected[-1]["answer_label"]
            st = problem.state_of_label(lab)
            f["injected_message_agrees_with_agent"] = float(st == av)
    return f


@dataclass
class Dataset:
    """Feature blocks, labels, group labels and a row index. Blocks are kept separate on purpose."""

    blocks: dict[str, np.ndarray]
    block_names: dict[str, list[str]]
    y: np.ndarray
    groups: np.ndarray            # problem_uid per row — the bootstrap/CV cluster
    splits: np.ndarray            # 'train' | 'val' | 'test' per row
    index: list[dict]             # full coordinates of each row
    activation_keys: list[str] | None = None
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def X(self, *names: str) -> np.ndarray:
        """Concatenate the named blocks in the given order."""
        missing = [n for n in names if n not in self.blocks]
        if missing:
            raise KeyError(f"unknown feature block(s) {missing}; have {sorted(self.blocks)}")
        return np.concatenate([self.blocks[n] for n in names], axis=1)

    def mask(self, split: str) -> np.ndarray:
        return self.splits == split

    def summary(self) -> dict:
        return {
            "n_rows": len(self),
            "n_problems": int(len(set(self.groups.tolist()))),
            "blocks": {k: list(v.shape) for k, v in self.blocks.items()},
            "positives": int(self.y.sum()),
            "negatives": int((~self.y.astype(bool)).sum()),
            "rows_per_split": {s: int((self.splits == s).sum()) for s in ("train", "val", "test")},
        }


def dict_block(rows: Sequence[dict[str, float]], keys: Sequence[str]) -> np.ndarray:
    return np.asarray([[float(r.get(k, 0.0)) for k in keys] for r in rows], dtype=np.float32)
