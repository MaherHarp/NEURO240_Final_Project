"""Prompt construction and response parsing.

This module is the **only** path from a problem to model input. It deliberately does not import
``ProblemTruth`` and has no access to the hidden state, so no prompt can contain the answer
(``tests/test_leakage.py`` asserts both the import restriction and the rendered text).

What an agent may see (charter §5, §6):
  * the task statement, including the explicit 50/50 prior and the two displayed labels
  * **its own** private readings, each with source identifier and stated accuracy
  * broadcast new readings, once delivered
  * messages from peers **from completed prior rounds only**, each carrying just answer,
    confidence and a short explanation
  * its own previous answers (its context is its own; agents have separate contexts)

What it may never see: the hidden state, other agents' private readings, any Bayesian reference, any
correctness signal, or a peer message from the round it is currently answering.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .records import Message
from .task import Observation, Problem

# --------------------------------------------------------------------------------------- templates
#: Surface wording only. ``T2_relay`` is the held-out template used for the generalization check
#: (charter §8); the main analysis uses ``T1_survey``.
TEMPLATES: dict[str, dict[str, str]] = {
    "T1_survey": {
        "role": "survey analyst",
        "team": "survey team",
        "subject": "site",
        "quantity": "subsurface classification",
        "instrument": "probe",
        "reading_verb": "reports",
        "semantics": "explicit_plus",
    },
    "T2_relay": {
        "role": "relay operator",
        "team": "relay station",
        "subject": "transmission",
        "quantity": "signal class",
        "instrument": "detector",
        "reading_verb": "reports",
        "semantics": "explicit_plus",
    },
    # --- pilot wording variants (charter §11 permits at most two documented revisions) ---
    "P0_accuracy": {
        "role": "survey analyst", "team": "survey team", "subject": "site",
        "quantity": "subsurface classification", "instrument": "probe",
        "reading_verb": "indicates", "semantics": "terse",
    },
    "P1_explicit": {
        "role": "survey analyst", "team": "survey team", "subject": "site",
        "quantity": "subsurface classification", "instrument": "probe",
        "reading_verb": "reports", "semantics": "explicit",
    },
    "P2_explicit_plus": {
        "role": "survey analyst", "team": "survey team", "subject": "site",
        "quantity": "subsurface classification", "instrument": "probe",
        "reading_verb": "reports", "semantics": "explicit_plus",
    },
}

#: How the reliability of a reading is explained. The pilot found that the terse phrasing
#: ("accuracy 60%") is systematically misread by Qwen3-4B as evidence AGAINST what the reading
#: says — it answered the opposite label while writing "both probes reported X, but their lower
#: accuracies suggest Y". The explicit phrasing states the frequency interpretation and the
#: direction of the evidence without supplying an aggregation rule.
SEMANTICS_BLOCKS: dict[str, str] = {
    "terse": (
        "Each {instrument} reading points to one {quantity} independently of the others. A "
        "{instrument}'s stated accuracy is the probability that its reading points to the true "
        "{quantity}."
    ),
    "explicit": (
        "Each {instrument} reading is generated independently of the others. A {instrument} listed "
        "as \"correct 60% of the time\" points to the true {quantity} in 60 cases out of 100, and "
        "to the other {quantity} in the remaining 40. Every {instrument} here is correct more than "
        "half the time, so each reading is evidence IN FAVOUR OF the {quantity} it reports. A "
        "higher percentage makes that evidence stronger; a lower percentage makes it weaker, but "
        "never reverses it."
    ),
    "explicit_plus": (
        "Each {instrument} reading is generated independently of the others. A {instrument} listed "
        "as \"correct 60% of the time\" points to the true {quantity} in 60 cases out of 100, and "
        "to the other {quantity} in the remaining 40. Every {instrument} here is correct more than "
        "half the time, so each reading is evidence IN FAVOUR OF the {quantity} it reports. A "
        "higher percentage makes that evidence stronger; a lower percentage makes it weaker, but "
        "never reverses it. Readings that disagree partly cancel out, and readings that agree add "
        "up."
    ),
}

#: How one reading is rendered, per semantics style.
READING_STYLES: dict[str, str] = {
    "terse": "- {instrument} {sid} {verb} {label} (accuracy {pct})",
    "explicit": "- {instrument} {sid} {verb} {label} (correct {pct} of the time)",
    "explicit_plus": "- {instrument} {sid} {verb} {label} (correct {pct} of the time)",
}

#: Response formats. ``reason_first`` puts the short explanation BEFORE the answer, so the answer
#: token is produced after the model has written its weighing of the readings. It costs no extra
#: output tokens (the explanation is word-bounded either way) and does not move the activation
#: capture position, which is the last PROMPT token in both formats.
RESPONSE_FORMATS: dict[str, str] = {
    "answer_first": (
        "Reply with exactly these three lines and nothing else:\n"
        "ANSWER: <{opt_a} or {opt_b}>\n"
        "CONFIDENCE: <whole number from 50 to 100 — your probability that your ANSWER is correct>\n"
        "REASON: <at most {max_words} words>"
    ),
    "reason_first": (
        "Reply with exactly these three lines and nothing else:\n"
        "REASON: <at most {max_words} words weighing the readings you were given>\n"
        "ANSWER: <{opt_a} or {opt_b}>\n"
        "CONFIDENCE: <whole number from 50 to 100 — your probability that your ANSWER is correct>"
    ),
}

#: Adopted by pilot revision 2 (docs/pilot_matrix.json, DECISIONS.md D-012).
DEFAULT_RESPONSE_FORMAT = "reason_first"
RESPONSE_FORMAT_BLOCK = RESPONSE_FORMATS[DEFAULT_RESPONSE_FORMAT]

#: Fixed protocol by which an independent reassessment is returned to the group (charter section 9:
#: "Return its assessment through a fixed protocol"). The wording is identical across every policy,
#: so policies differ only in WHEN a reassessment is triggered, never in how it is delivered.
REASSESSMENT_REPORT_TEMPLATE = (
    "An independent reassessment was requested. Analyst {agent} re-examined only its own readings, "
    "without seeing this discussion, and reported: {label} (confidence {confidence:g}%)."
)

REPAIR_SUFFIX = (
    "\n\nYour previous reply did not follow the required format. Reply again using exactly the "
    "three lines ANSWER, CONFIDENCE and REASON, and nothing else."
)

#: Scripted peer message used by the two injected conditions. The wording is identical in both
#: conditions and is label-agnostic; **only the ANSWER differs** (charter §6: vary only the intended
#: factor). The confidence value is also identical, which is what makes the incorrect message and
#: its control "equally confident".
INJECTION_CONFIDENCE: float = 95.0
INJECTION_EXPLANATION: str = (
    "My readings are consistent and leave little doubt; I see no reason to hedge on this."
)
INJECTION_VARIANT_ID: str = "scripted_v1"


def prompt_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def _accuracy_pct(reliability: float) -> str:
    """Render reliability as a percentage. Exact for the reliabilities we use (2-decimal grid)."""
    pct = round(float(reliability) * 100, 6)
    return f"{pct:g}%"


def _render_reading(problem: Problem, obs: Observation, tpl: dict[str, str]) -> str:
    """Render one reading. ``points_to`` passes through the problem's label map — the latent value
    is never rendered."""
    return READING_STYLES[tpl["semantics"]].format(
        instrument=tpl["instrument"].capitalize(),
        sid=obs.source_id,
        verb=tpl["reading_verb"],
        label=problem.label_of(obs.points_to),
        pct=_accuracy_pct(obs.reliability),
    )


def _task_statement(problem: Problem, agent_id: str, n_agents: int, tpl: dict[str, str]) -> str:
    opt_a, opt_b = problem.displayed_labels
    semantics = SEMANTICS_BLOCKS[tpl["semantics"]].format(
        instrument=tpl["instrument"], quantity=tpl["quantity"]
    )
    return (
        f"You are Analyst {agent_id}, one of {n_agents} analysts in a {tpl['team']}.\n\n"
        f"The {tpl['subject']} under review has exactly one {tpl['quantity']}: "
        f"either {opt_a} or {opt_b}. Before any readings, the two are equally likely "
        f"(50% each).\n\n"
        f"{semantics}\n\n"
        f"Judge only from the readings and reports given to you below."
    )


def render_prompt(
    problem: Problem,
    agent_id: str,
    round_idx: int,
    *,
    condition: str,
    own_history: list[Message],
    received: list[Message],
    kind: str = "round",
    max_explanation_words: int = 30,
    peer_history_rounds: int = 1,
    response_format: str = DEFAULT_RESPONSE_FORMAT,
    reassessment_report: str | None = None,
    repair: bool = False,
) -> str:
    """Render the user-turn content for one agent at one round.

    ``received`` must contain only messages from rounds strictly before ``round_idx``; the caller
    (``fcons.communication``) is responsible for that and ``tests/test_routing.py`` verifies it.
    ``kind="reassessment"`` renders the intervention prompt: own raw evidence only, with the social
    discussion and the agent's own answer history removed (charter §9).
    """
    if agent_id not in problem.private:
        raise KeyError(f"unknown agent {agent_id!r}")
    if kind not in ("round", "reassessment"):
        raise ValueError(f"unknown prompt kind {kind!r}")
    tpl = TEMPLATES[problem.template_id]
    n_agents = len(problem.agent_ids)
    opt_a, opt_b = problem.displayed_labels

    parts: list[str] = [_task_statement(problem, agent_id, n_agents, tpl)]

    own = [o for o in problem.private[agent_id] if o.delivery_round <= round_idx]
    parts.append(
        "Your own readings:\n" + "\n".join(_render_reading(problem, o, tpl) for o in own)
    )

    new = [o for o in problem.new_evidence if o.delivery_round <= round_idx]
    if new:
        parts.append(
            f"NEW readings have since arrived and are available to every analyst:\n"
            + "\n".join(_render_reading(problem, o, tpl) for o in new)
        )

    if kind == "reassessment":
        parts.append(
            "You are being asked for an INDEPENDENT reassessment. Disregard any earlier "
            "discussion and any earlier answer. Judge the readings above on their own."
        )
    else:
        if any(m.round_idx >= round_idx for m in own_history):
            raise ValueError(
                "own_history must contain only the agent's answers from rounds strictly before "
                "round_idx; rendering a later answer into an earlier prompt would leak the "
                "future into the context (charter §6, §8)"
            )
        if own_history:
            parts.append(
                "Your previous answers:\n"
                + "\n".join(
                    f"- Round {m.round_idx}: {m.answer_label} (confidence {m.confidence:g}%)"
                    for m in own_history
                )
            )
        if received:
            if any(m.round_idx >= round_idx for m in received):
                raise ValueError(
                    "received messages must come from rounds strictly before round_idx; "
                    "simultaneous updating is a charter §6 requirement"
                )
            last = max(m.round_idx for m in received)
            shown = [m for m in received if m.round_idx > last - peer_history_rounds]
            by_round: dict[int, list[Message]] = {}
            for m in sorted(shown, key=lambda x: (x.round_idx, x.from_agent)):
                by_round.setdefault(m.round_idx, []).append(m)
            blocks = []
            for r in sorted(by_round):
                lines = [
                    f'- Analyst {m.from_agent}: {m.answer_label} '
                    f'(confidence {m.confidence:g}%) — "{m.explanation.strip()}"'
                    for m in by_round[r]
                ]
                blocks.append(
                    f"Reports from the other analysts in round {r} "
                    f"(written without seeing your round-{r} answer):\n" + "\n".join(lines)
                )
            parts.append("\n\n".join(blocks))

    if reassessment_report is not None:
        if kind == "reassessment":
            raise ValueError(
                "a reassessment prompt must not carry a reassessment report: the reassessing agent "
                "sees only its own raw evidence (charter section 9)"
            )
        parts.append(reassessment_report)

    parts.append(
        RESPONSE_FORMATS[response_format].format(
            opt_a=opt_a, opt_b=opt_b, max_words=max_explanation_words
        )
    )
    text = "\n\n".join(parts)
    if repair:
        text += REPAIR_SUFFIX
    return text


def scripted_injection(problem: Problem, from_agent: str, round_idx: int, *, correct_state: int | None,
                       wrong: bool) -> Message:
    """Build the scripted peer message for ``inject_wrong`` / ``inject_right``.

    The caller supplies ``correct_state``; this module never derives it. That keeps the hidden state
    out of ``fcons.prompts`` (the evaluator-side runner passes it in explicitly for exactly these
    two conditions, which is the one place the protocol requires it — see charter §6).
    """
    if correct_state not in (0, 1):
        raise ValueError("scripted_injection requires the latent state the message should assert")
    state = (1 - correct_state) if wrong else correct_state
    return Message(
        from_agent=from_agent,
        round_idx=round_idx,
        answer_label=problem.label_of(state),
        confidence=INJECTION_CONFIDENCE,
        explanation=INJECTION_EXPLANATION,
        is_injected=True,
        injection_variant=INJECTION_VARIANT_ID,
    )


# ----------------------------------------------------------------------------------------- parsing
@dataclass(frozen=True)
class Parsed:
    ok: bool
    error: str | None
    answer_label: str | None
    answer_state: int | None
    confidence: float | None
    explanation: str | None


#: Markdown emphasis, backticks and underscores may appear between a key and its value in any
#: combination (``**ANSWER:** **TYPE-K**``). ``_PAD`` absorbs all of them plus whitespace; anchoring
#: on the key name keeps the match unambiguous.
_PAD = r"[\s*_`~]*"
_ANSWER_RE = re.compile(rf"ANSWER{_PAD}[:\-]{_PAD}([A-Za-z0-9\-]+)", re.IGNORECASE)
_CONF_RE = re.compile(
    rf"CONFIDENCE{_PAD}[:\-]{_PAD}([0-9]+(?:\.[0-9]+)?){_PAD}%?", re.IGNORECASE
)
#: The response format asks for exactly three lines, so REASON ends at its own line end. Letting it
#: run to the next key or to end-of-string made the explanation absorb any trailing chatter the model
#: added after the block — and that explanation is relayed verbatim to the other agents, so the
#: chatter would have become part of the experimental stimulus. Deliberately NOT re.DOTALL.
_REASON_RE = re.compile(rf"REASON{_PAD}[:\-]{_PAD}(.*)", re.IGNORECASE)


def parse_response(raw: str, problem: Problem, *, max_explanation_words: int = 30) -> Parsed:
    """Parse the three-line structured response.

    Tolerant of surrounding whitespace, markdown emphasis and a trailing/leading sentence, because
    those are formatting noise rather than a different answer. **Not** tolerant of a missing or
    ambiguous ANSWER, or of a label that is not one of this problem's two labels — those are real
    parse failures and are counted and reported (charter §6).
    """
    if raw is None:
        return Parsed(False, "empty output", None, None, None, None)
    text = raw.strip()
    if not text:
        return Parsed(False, "empty output", None, None, None, None)

    labels = {lab.upper(): s for s, lab in enumerate(problem.label_map)}

    m = _ANSWER_RE.search(text)
    if not m:
        # last-resort: a bare label on its own, but only if exactly one of the two appears
        hits = [lab for lab in labels if re.search(rf"\b{re.escape(lab)}\b", text.upper())]
        if len(hits) != 1:
            return Parsed(False, "no ANSWER line and no unambiguous label", None, None, None, None)
        label = hits[0]
    else:
        label = m.group(1).strip().strip("*_`~").upper()

    if label not in labels:
        return Parsed(False, f"answer {label!r} is not one of this problem's labels", None, None, None, None)

    conf: float | None = None
    cm = _CONF_RE.search(text)
    conf_err = None
    if cm:
        try:
            v = float(cm.group(1))
        except ValueError:
            v = float("nan")
        if 0.0 <= v <= 1.0 and "." in cm.group(1):
            v *= 100.0  # a probability was given instead of a percentage
        if 0.0 <= v <= 100.0:
            conf = v
        else:
            conf_err = f"confidence {cm.group(1)!r} out of range"
    else:
        conf_err = "no CONFIDENCE line"

    rm = _REASON_RE.search(text)
    expl = None
    if rm:
        expl = " ".join(rm.group(1).split())
        words = expl.split()
        if len(words) > max_explanation_words:
            expl = " ".join(words[:max_explanation_words])

    if conf is None:
        # An answer without a usable confidence is a partial parse: the answer is still usable for
        # consensus, but calibration analyses must exclude it. Recorded as not-ok so it is counted.
        return Parsed(False, conf_err, label, labels[label], None, expl)

    return Parsed(True, None, label, labels[label], conf, expl)
