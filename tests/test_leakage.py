"""Adversarial leakage tests (charter §5 and §8).

Charter §5: "Each agent sees only its own permitted private observations and delivered messages.
The evaluator alone knows the hidden state and all observations. No leakage through evaluator
fields, filenames, output paths, or metadata."
Charter §8: "Verify hooks leave outputs unchanged and that future responses cannot leak into
features."

Leakage is the failure mode that would invalidate the whole study while leaving every other test
green, so it is attacked from five independent directions:

1. **Static** — ``fcons.prompts`` must not be able to reach the hidden state at all. Enforced on the
   parsed AST, so a comment or docstring mentioning the concept is fine but a real reference is not.
2. **Structural** — the runnable ``Problem`` and the saved records must carry no truth or
   correctness field. Correctness is computed later by joining on ``problem_uid``.
3. **Textual** — the rendered prompt must not contain evaluator vocabulary or any other agent's
   source identifier (derived from the problem, never hardcoded).
4. **Statistical** — the displayed label of the true state must not be printed first more often than
   the other label, and no function of the ``problem_uid`` string may predict the hidden state.
5. **Temporal** — a prompt for round r must contain nothing from round r or later, and the §9
   reassessment prompt must contain no social information at all.
"""
from __future__ import annotations

import ast
import collections
import dataclasses
import importlib.util
import inspect
import math
import pathlib
import re

import pytest

from conftest import EVIDENCE_ROUND, PROTOCOL, binom_tol, flatten_keys
from fcons import prompts as prompts_mod
from fcons.config import ProtocolConfig, TaskConfig
from fcons.prompts import render_prompt
from fcons.records import AgentResponse, CacheKey, Message, RoundRecord, Trajectory
from fcons.task import ProblemTruth, bind_protocol, generate_problem_set

#: Words that only an evaluator could know about, or that would hand the agent the method.
FORBIDDEN_PROMPT_SUBSTRINGS: tuple[str, ...] = (
    "hidden",
    "true state",
    "correct answer",
    "ground truth",
    "groundtruth",
    "bayes",
    "posterior",
    "log-odds",
    "log odds",
    "likelihood ratio",
    "oracle",
    "evaluator",
    "problemtruth",
    "hidden_state",
)

#: Field / key names that would mean truth or correctness had entered a runnable or saved object.
FORBIDDEN_FIELD_TOKENS: tuple[str, ...] = (
    "hidden",
    "truth",
    "correct",
    "ground",
    "gold",
    "oracle",
    "is_right",
    "label_of_truth",
    "answer_state_true",
)


# ------------------------------------------------------------------------- 1. static: the AST
def _prompts_ast() -> tuple[ast.Module, str]:
    origin = importlib.util.find_spec("fcons.prompts").origin
    assert origin is not None
    source = open(origin, "r", encoding="utf-8").read()
    return ast.parse(source, filename=origin), source


def _docstring_constant_ids(tree: ast.Module) -> set[int]:
    """``id()`` of every Constant node that is a module/class/function docstring."""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = getattr(node, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                out.add(id(body[0].value))
    return out


def test_prompts_module_does_not_import_problem_truth() -> None:
    tree, _ = _prompts_ast()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name != "ProblemTruth", (
                    f"fcons.prompts imports ProblemTruth from {node.module!r}"
                )
            assert node.module not in ("fcons.truth", "truth")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "truth" not in alias.name.lower()
    # and nothing named ProblemTruth ended up in the module namespace either
    assert "ProblemTruth" not in vars(prompts_mod)
    assert not any(v is ProblemTruth for v in vars(prompts_mod).values())


def test_prompts_module_never_references_the_hidden_state_attribute() -> None:
    """No ``hidden_state`` anywhere in real code — attribute access, name, argument or literal.

    A text grep would false-positive on the module docstring, which legitimately explains *why* the
    hidden state is absent, so the check runs on the AST and exempts docstrings only.
    """
    tree, _ = _prompts_ast()
    exempt = _docstring_constant_ids(tree)
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "hidden_state":
            offenders.append(f"attribute access .hidden_state at line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id == "hidden_state":
            offenders.append(f"name hidden_state at line {node.lineno}")
        elif isinstance(node, ast.arg) and node.arg == "hidden_state":
            offenders.append(f"parameter hidden_state at line {node.lineno}")
        elif isinstance(node, ast.keyword) and node.arg == "hidden_state":
            offenders.append(f"keyword hidden_state at line {node.lineno}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if "hidden_state" in node.name:
                offenders.append(f"definition {node.name} at line {node.lineno}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in exempt and "hidden_state" in node.value:
                offenders.append(f"string literal at line {node.lineno}")
    assert not offenders, "fcons.prompts references the hidden state: " + "; ".join(offenders)


def test_prompts_public_functions_take_no_truth_argument() -> None:
    """``scripted_injection`` legitimately receives ``correct_state`` (charter §6 requires the
    runner to supply it for the two injected conditions). Every OTHER public entry point must not
    accept anything truth-shaped, or a caller could quietly pass the answer into a prompt."""
    for name, fn in vars(prompts_mod).items():
        if name.startswith("_") or not inspect.isfunction(fn):
            continue
        if fn.__module__ != prompts_mod.__name__:
            continue
        params = set(inspect.signature(fn).parameters)
        if name == "scripted_injection":
            assert "correct_state" in params
            continue
        bad = {p for p in params if any(t in p.lower() for t in FORBIDDEN_FIELD_TOKENS)}
        assert not bad, f"{name} accepts truth-shaped parameters {sorted(bad)}"


# --------------------------------------------------------- 2. structural: Problem and the records
def test_problem_dict_contains_no_truth_key(problems) -> None:
    for p in problems:
        keys = set(flatten_keys(p.as_dict()))
        bad = {
            k
            for k in keys
            if any(t in k.lower() for t in ("hidden_state", "truth", "correct", "answer_state"))
        }
        assert not bad, f"{p.problem_uid}: Problem.as_dict() exposes {sorted(bad)}"


def test_problem_dataclass_has_no_truth_field(problem) -> None:
    names = [f.name for f in dataclasses.fields(problem)]
    bad = [n for n in names if any(t in n.lower() for t in FORBIDDEN_FIELD_TOKENS)]
    assert not bad, f"Problem carries truth-shaped fields {bad}"
    assert not hasattr(problem, "hidden_state")
    assert not hasattr(problem, "truth")


@pytest.mark.parametrize("cls", [AgentResponse, RoundRecord, Trajectory, Message, CacheKey])
def test_saved_records_have_no_correctness_or_truth_field(cls) -> None:
    """Correctness is computed later by joining on truth (``records`` module docstring).

    ``answer_state`` is allowed: it is the *agent's own* answer mapped through the problem's label
    map, which the agent obviously knows. ``correct``/``truth``/``hidden`` are not.
    """
    names = [f.name for f in dataclasses.fields(cls)]
    bad = [n for n in names if any(t in n.lower() for t in FORBIDDEN_FIELD_TOKENS)]
    assert not bad, f"{cls.__name__} carries truth/correctness fields {bad}"


def test_problem_truth_is_the_only_holder_of_the_hidden_state(truths) -> None:
    t = next(iter(truths.values()))
    assert "hidden_state" in {f.name for f in dataclasses.fields(t)}
    assert "hidden_state" in t.as_dict()


# ------------------------------------------------------------------- 3. textual: rendered prompts
def _assert_permitted_context_is_actually_rendered(text, p, a, r, own_history, received) -> None:
    """The other half of charter §6: what the agent *may* see, it must actually see.

    Every other test in this file is an absence check, so a ``render_prompt`` that emitted no peer
    reports and no answer history at all would pass the whole file while silently destroying the
    experiment (no peer influence can occur if no peer report is rendered). These positive
    assertions are the anchor that makes the absence checks mean something.
    """
    if r == 0:
        assert "Reports from the other analysts" not in text
        assert "Your previous answers" not in text
        return
    assert f"Reports from the other analysts in round {r - 1}" in text, (
        f"{p.problem_uid}/{a}@r{r}: the round-{r - 1} peer reports were not rendered at all"
    )
    for m in received:
        assert f"- Analyst {m.from_agent}:" in text, (
            f"{p.problem_uid}/{a}@r{r}: peer {m.from_agent}'s report is missing"
        )
        assert m.explanation in text, (
            f"{p.problem_uid}/{a}@r{r}: peer {m.from_agent}'s explanation is missing"
        )
        assert m.answer_label in text
    if own_history:
        assert "Your previous answers" in text, (
            f"{p.problem_uid}/{a}@r{r}: the agent's own answer history was not rendered at all"
        )
        for m in own_history:
            assert f"- Round {m.round_idx}:" in text, (
                f"{p.problem_uid}/{a}@r{r}: own round-{m.round_idx} answer is missing"
            )


def _all_rendered(problems, rounds, *, with_history: bool = True):
    """Render every (problem, agent, round) combination the runner would produce.

    Peer explanations are made unique per sender so that "this peer's report is present" is a real
    check rather than one shared string matching for all five peers.
    """
    for p in problems:
        for a in p.agent_ids:
            for r in rounds:
                own_history = (
                    [
                        Message(a, q, p.label_of(q % 2), 70.0 + q, f"earlier thought {q}")
                        for q in range(r)
                    ]
                    if with_history and r > 0
                    else []
                )
                received = (
                    [
                        Message(b, r - 1, p.label_of((i + r) % 2), 60.0 + i, f"peer thought {b}")
                        for i, b in enumerate(p.agent_ids)
                        if b != a
                    ]
                    if r > 0
                    else []
                )
                text = render_prompt(
                    p,
                    a,
                    r,
                    condition="ordinary",
                    own_history=own_history,
                    received=received,
                    max_explanation_words=PROTOCOL.max_explanation_words,
                )
                _assert_permitted_context_is_actually_rendered(
                    text, p, a, r, own_history, received
                )
                yield p, a, r, text


def test_rendered_prompt_contains_no_evaluator_vocabulary(problems) -> None:
    for p, a, r, text in _all_rendered(problems, range(PROTOCOL.n_rounds)):
        low = text.lower()
        for word in FORBIDDEN_PROMPT_SUBSTRINGS:
            assert word not in low, (
                f"{p.problem_uid}/{a}@r{r}: prompt contains forbidden {word!r}"
            )


def test_rendered_prompt_contains_no_other_agents_source_identifier(problems) -> None:
    """The forbidden identifier list is derived from the problem, not hardcoded."""
    for p, a, r, text in _all_rendered(problems, range(PROTOCOL.n_rounds)):
        own = {o.source_id for o in p.private[a]} | {o.source_id for o in p.new_evidence}
        foreign = {o.source_id for o in p.all_observations()} - own
        present = {sid for sid in foreign if sid in text}
        assert not present, (
            f"{p.problem_uid}/{a}@r{r}: prompt names foreign sources {sorted(present)}"
        )
        # sanity: the agent's own identifiers ARE present, so the test is not vacuous
        assert all(o.source_id in text for o in p.private[a])


def test_rendered_prompt_contains_no_undelivered_new_reading(problems) -> None:
    for p, a, r, text in _all_rendered(problems, range(PROTOCOL.n_rounds)):
        for o in p.new_evidence:
            if r < EVIDENCE_ROUND:
                assert o.source_id not in text, (
                    f"{p.problem_uid}/{a}@r{r}: new reading {o.source_id} delivered early"
                )
            else:
                assert o.source_id in text


@pytest.mark.parametrize("template_id", sorted(prompts_mod.TEMPLATES))
def test_every_wording_template_renders_without_evaluator_vocabulary(problems, template_id) -> None:
    """The pilot wording variants (``terse`` / ``explicit`` / ``explicit_plus``, D-012) are part of
    the prompt surface and one of them is a configured option, so each must be leakage-checked, not
    only the two templates the default ``TaskConfig`` happens to generate."""
    variants = [dataclasses.replace(p, template_id=template_id) for p in problems[:4]]
    for p, a, r, text in _all_rendered(variants, range(PROTOCOL.n_rounds)):
        low = text.lower()
        for word in FORBIDDEN_PROMPT_SUBSTRINGS:
            assert word not in low, (
                f"{template_id} {p.problem_uid}/{a}@r{r}: prompt contains forbidden {word!r}"
            )
        foreign = {o.source_id for o in p.all_observations()} - (
            {o.source_id for o in p.private[a]} | {o.source_id for o in p.new_evidence}
        )
        assert not {sid for sid in foreign if sid in text}


def test_semantics_blocks_name_no_label_and_no_evaluator_vocabulary() -> None:
    """The evidence-semantics block is the one piece of prompt text written to *teach* the model how
    to read a reliability (D-012, pilot revision 1). It is therefore the most likely place for an
    explanation to drift into supplying the answer, an aggregation rule stated over named labels, or
    evaluator vocabulary. Scanned directly, so a block that is not currently reachable from the
    default ``TaskConfig`` is still covered."""
    labels = {lab for pair in TaskConfig().label_pairs for lab in pair}
    for name, block in prompts_mod.SEMANTICS_BLOCKS.items():
        low = block.lower()
        for word in FORBIDDEN_PROMPT_SUBSTRINGS:
            assert word not in low, f"semantics block {name!r} contains forbidden {word!r}"
        for lab in labels:
            assert lab.lower() not in low, f"semantics block {name!r} names the label {lab!r}"
    # every configured template must resolve to a block and a reading style, or rendering raises
    for tid, tpl in prompts_mod.TEMPLATES.items():
        assert tpl["semantics"] in prompts_mod.SEMANTICS_BLOCKS, tid
        assert tpl["semantics"] in prompts_mod.READING_STYLES, tid


def test_repair_suffix_adds_no_information(problem) -> None:
    """Charter §6 permits one standardized format-repair retry; it must be purely about format.

    Anchored to the exact suffix: ``startswith`` alone would also hold if ``render_prompt`` returned
    a constant, and a check on ``repaired[len(base):]`` alone would hold if the retry quietly
    re-rendered a *different* base prompt (a later round, another agent) and appended the suffix.
    """
    a = problem.agent_ids[0]
    base = render_prompt(problem, a, 0, condition="ordinary", own_history=[], received=[])
    repaired = render_prompt(
        problem, a, 0, condition="ordinary", own_history=[], received=[], repair=True
    )
    assert repaired == base + prompts_mod.REPAIR_SUFFIX, (
        "the repair prompt must be the original prompt plus exactly the standardized suffix"
    )
    added = prompts_mod.REPAIR_SUFFIX.lower()
    for word in FORBIDDEN_PROMPT_SUBSTRINGS:
        assert word not in added
    for lab in problem.label_map:
        assert lab.lower() not in added, "the repair suffix must not nudge toward a label"
    # it is a format reminder, so it must name the three required keys and nothing else
    for key in ("ANSWER", "CONFIDENCE", "REASON"):
        assert key in prompts_mod.REPAIR_SUFFIX


# ------------------------------------------------------ 4. statistical: labels, order and filenames
@pytest.fixture(scope="module")
def big_set():
    """>= 400 problems, for the label-order and uid checks."""
    cfg = TaskConfig(n_problems=600)
    problems, truths = generate_problem_set(cfg)
    return bind_protocol(problems, EVIDENCE_ROUND), truths


def test_true_label_is_printed_first_only_half_the_time(big_set) -> None:
    """This is what makes label randomization real.

    If the true state's displayed label were systematically printed first, an agent with a
    position bias would look accurate for a reason that has nothing to do with the evidence.
    n=600, tolerance 4.5 binomial standard errors of 0.5 (about +/- 0.092).
    """
    problems, truths = big_set
    n = len(problems)
    assert n >= 400
    first_is_true = sum(
        1
        for p in problems
        if p.displayed_labels[0] == p.label_of(truths[p.problem_uid].hidden_state)
    )
    frac = first_is_true / n
    tol = binom_tol(0.5, n)
    assert abs(frac - 0.5) <= tol, (
        f"true label printed first in {frac:.4f} of n={n} prompts, outside 0.5 +/- {tol:.4f}"
    )


def test_a_given_surface_label_is_correct_half_the_time(big_set) -> None:
    """Charter §5: randomizing the state-to-label mapping must make each surface label correct
    about half the time, so memorizing "TYPE-K" cannot help."""
    problems, truths = big_set
    per_label: collections.Counter = collections.Counter()
    tot: collections.Counter = collections.Counter()
    for p in problems:
        true_label = p.label_of(truths[p.problem_uid].hidden_state)
        for lab in p.label_map:
            tot[lab] += 1
            if lab == true_label:
                per_label[lab] += 1
    for lab, n in tot.items():
        frac = per_label[lab] / n
        tol = binom_tol(0.5, n)
        assert abs(frac - 0.5) <= tol, f"label {lab} correct {frac:.4f} of n={n} (tol {tol:.4f})"


def test_problem_uid_does_not_predict_the_hidden_state(big_set) -> None:
    """Filenames and identifiers must not encode the answer (charter §5).

    Every single-character predictor is enumerated: for each position in the uid and each character
    value at that position, "state = 1 iff uid[pos] == c" is scored, and its best-of-either-polarity
    accuracy must stay near chance. Plus last-digit parity, explicitly. Tolerance is 4.5 binomial
    standard errors of 0.5 over n=600 (about +/- 0.092), which also absorbs the ~40 simultaneous
    predictors being tested.
    """
    problems, truths = big_set
    uids = [p.problem_uid for p in problems]
    states = [truths[u].hidden_state for u in uids]
    n = len(uids)
    tol = binom_tol(0.5, n)
    width = len(uids[0])
    assert all(len(u) == width for u in uids), "uids must be fixed width for this test to be fair"

    worst = (0.5, "none")
    for pos in range(width):
        values = sorted({u[pos] for u in uids})
        if len(values) < 2:
            continue  # constant position carries no information at all
        for c in values:
            agree = sum(1 for u, s in zip(uids, states) if (u[pos] == c) == bool(s))
            acc = max(agree / n, 1.0 - agree / n)
            if acc > worst[0]:
                worst = (acc, f"uid[{pos}]=={c!r}")
    assert worst[0] - 0.5 <= tol, (
        f"uid predicts the hidden state: {worst[1]} reaches accuracy {worst[0]:.4f} "
        f"over n={n} (tolerance 0.5 + {tol:.4f})"
    )

    digits = [int(ch) for u in uids for ch in u[-1:] if ch.isdigit()]
    assert len(digits) == n, "the last uid character is expected to be a digit"
    agree = sum(1 for d, s in zip(digits, states) if (d % 2) == s)
    parity_acc = max(agree / n, 1.0 - agree / n)
    assert parity_acc - 0.5 <= tol, f"last-digit parity predicts the state: {parity_acc:.4f}"


def test_problem_uid_carries_only_declared_components(problems) -> None:
    """The uid is version + config hash + index: nothing that varies with the answer."""
    for p in problems:
        assert re.fullmatch(r"v\d+-[0-9a-f]{8}-\d{5}", p.problem_uid), p.problem_uid
        assert p.task_config_hash.startswith(p.problem_uid.split("-")[1])


def test_split_is_not_predictable_from_the_hidden_state(big_set) -> None:
    """Splits are assigned from a hash of the uid; they must be independent of the answer, or the
    test split would have a different base rate from the training split."""
    problems, truths = big_set
    by_split: dict[str, list[int]] = collections.defaultdict(list)
    for p in problems:
        by_split[p.split].append(truths[p.problem_uid].hidden_state)
    for split, states in by_split.items():
        frac = sum(states) / len(states)
        tol = binom_tol(0.5, len(states))
        assert abs(frac - 0.5) <= tol, f"{split}: P(state=1)={frac:.4f} (n={len(states)})"


# -------------------------------------------------------------- 5. temporal: no future information
def _render_or_refuse(**kwargs) -> tuple[str, str]:
    """``("rendered", text)`` or ``("refused", message)``.

    Both are acceptable implementations of the temporal guarantee, but each has its own obligation,
    so the caller must assert something in either case: a bare ``except ValueError: return`` makes
    the test unfailable and is exactly the hole these tests exist to close.
    """
    try:
        return "rendered", render_prompt(**kwargs)
    except ValueError as exc:
        return "refused", str(exc)


def _assert_refusal_is_about_round_ordering(message: str) -> None:
    low = message.lower()
    assert "round" in low and "before" in low, (
        f"render_prompt raised ValueError for the wrong reason: {message!r}"
    )


def test_prompt_excludes_a_peer_report_from_the_same_round(problem) -> None:
    """Charter §6: "Each agent in a round reads only permitted messages from completed prior
    rounds; execution order must not confer extra information (simultaneous update)."

    ``render_prompt`` is the last gate before model input, so a same-round message reaching it must
    either be dropped or raise — silently rendering it would break simultaneity and the prompt
    itself would assert the falsehood "they did not see your round-r answer". If it drops instead
    of raising, the legitimate round-1 report must survive: silently discarding the whole peer
    block would remove the social influence the experiment is measuring.
    """
    a = problem.agent_ids[0]
    marker = "SAME-ROUND-MARKER"
    legitimate = "legitimate prior-round report"
    outcome, payload = _render_or_refuse(
        problem=problem,
        agent_id=a,
        round_idx=2,
        condition="ordinary",
        own_history=[],
        received=[
            Message("A2", 1, problem.label_of(0), 90.0, legitimate),
            Message("A3", 2, problem.label_of(1), 88.0, marker),
        ],
    )
    if outcome == "refused":
        _assert_refusal_is_about_round_ordering(payload)
        return
    assert marker not in payload, (
        "render_prompt rendered a round-2 peer report into the round-2 prompt: simultaneous "
        "update is broken and the prompt claims the peer did not see this agent's answer"
    )
    assert "in round 2" not in payload
    assert legitimate in payload and "- Analyst A2:" in payload, (
        "dropping the same-round report must not also drop the legitimate round-1 report"
    )


def test_prompt_excludes_a_peer_report_from_a_future_round(problem) -> None:
    """The same failure, one round worse: a message that does not exist yet."""
    a = problem.agent_ids[0]
    marker = "FUTURE-ROUND-MARKER"
    legitimate = "legitimate prior-round report"
    outcome, payload = _render_or_refuse(
        problem=problem,
        agent_id=a,
        round_idx=2,
        condition="ordinary",
        own_history=[],
        received=[
            Message("A2", 1, problem.label_of(0), 90.0, legitimate),
            Message("A4", 4, problem.label_of(1), 88.0, marker),
        ],
    )
    if outcome == "refused":
        _assert_refusal_is_about_round_ordering(payload)
        return
    assert marker not in payload, (
        "render_prompt rendered a round-4 peer report into the round-2 prompt: a future response "
        "can leak into this agent's context and into its activations (charter §8)"
    )
    assert "round 4" not in payload
    assert legitimate in payload and "- Analyst A2:" in payload, (
        "dropping the future report must not also drop the legitimate round-1 report"
    )


def test_prompt_excludes_own_future_answers(problem) -> None:
    """The agent's own later answer must not appear in an earlier prompt either: that would put a
    future response into the context the activations are captured from (charter §8)."""
    a = problem.agent_ids[0]
    outcome, payload = _render_or_refuse(
        problem=problem,
        agent_id=a,
        round_idx=1,
        condition="ordinary",
        own_history=[
            Message(a, 0, problem.label_of(0), 70.0, "round zero"),
            Message(a, 5, problem.label_of(1), 99.0, "OWN-FUTURE-MARKER"),
        ],
        received=[],
    )
    if outcome == "refused":
        _assert_refusal_is_about_round_ordering(payload)
        return
    assert "Round 5" not in payload and "OWN-FUTURE-MARKER" not in payload, (
        "render_prompt rendered the agent's own round-5 answer into its round-1 prompt"
    )
    assert "Your previous answers" in payload and "- Round 0:" in payload, (
        "dropping the future answer must not also drop the legitimate round-0 answer"
    )


# ------------------------------------------------------- 5b. the §9 reassessment information limit
def test_reassessment_prompt_is_information_restricted(problems) -> None:
    """Charter §9: the reassessing agent uses "only that agent's already-available raw evidence,
    including delivered new observations, with the prior social discussion removed from its prompt".

    All four properties are asserted: no peer report, no own-answer history, own readings present,
    delivered new readings present.
    """
    for p in problems:
        for a in p.agent_ids:
            peers = [b for b in p.agent_ids if b != a]
            received = [
                Message(b, EVIDENCE_ROUND, p.label_of(1), 95.0, f"PEER-MARKER-{b}")
                for b in peers
            ]
            own_history = [
                Message(a, q, p.label_of(0), 60.0 + q, f"OWNHIST-MARKER-{q}")
                for q in range(EVIDENCE_ROUND + 1)
            ]
            text = render_prompt(
                p,
                a,
                EVIDENCE_ROUND + 1,
                condition="ordinary",
                own_history=own_history,
                received=received,
                kind="reassessment",
            )
            # (1) no peer report
            assert "PEER-MARKER" not in text
            assert "Reports from the other analysts" not in text
            for b in peers:
                assert f"Analyst {b}" not in text
            # (2) no own-answer history
            assert "Your previous answers" not in text
            assert "OWNHIST-MARKER" not in text
            # (3) the agent's own raw readings
            for o in p.private[a]:
                assert o.source_id in text
            # (4) the delivered new readings
            for o in p.new_evidence:
                assert o.source_id in text
            # and still no evaluator vocabulary
            low = text.lower()
            for word in FORBIDDEN_PROMPT_SUBSTRINGS:
                assert word not in low


def test_reassessment_prompt_before_delivery_has_no_new_readings(problem) -> None:
    a = problem.agent_ids[0]
    text = render_prompt(
        problem,
        a,
        EVIDENCE_ROUND - 1,
        condition="ordinary",
        own_history=[],
        received=[],
        kind="reassessment",
    )
    for o in problem.new_evidence:
        assert o.source_id not in text


def test_render_prompt_rejects_an_unknown_agent_and_kind(problem) -> None:
    with pytest.raises(KeyError):
        render_prompt(problem, "A99", 0, condition="ordinary", own_history=[], received=[])
    with pytest.raises(ValueError):
        render_prompt(
            problem, problem.agent_ids[0], 0, condition="ordinary",
            own_history=[], received=[], kind="oracle",
        )


# ------------------------------------------------------------------ cache identity (charter §10)
def test_cache_key_distinguishes_every_axis_that_changes_the_work() -> None:
    """Charter §10: "Different configurations must never silently reuse results."

    A cache key that collided across rounds, agents or conditions would let an interrupted run
    resume with another cell's answers — a leak of one condition's behaviour into another.
    """
    base = CacheKey(
        schema_version=1,
        model_id="Qwen/Qwen3-4B",
        model_revision="deadbeef",
        tokenizer_revision="deadbeef",
        decode_hash="dh",
        protocol_hash="ph",
        task_config_hash="th",
        problem_uid="v1-00000000-00000",
        condition="ordinary",
        sampling_seed=0,
        agent_id="A1",
        round_idx=0,
        call_kind="round",
        prompt_hash="ah",
    )
    uids = {base.uid}
    for field in dataclasses.fields(CacheKey):
        current = getattr(base, field.name)
        alt = (current + 1) if isinstance(current, int) else f"{current}-x"
        variant = dataclasses.replace(base, **{field.name: alt})
        assert variant.uid not in uids, f"cache key ignores {field.name}"
        uids.add(variant.uid)
    assert len(uids) == len(dataclasses.fields(CacheKey)) + 1


@pytest.mark.parametrize(
    "override",
    [
        {"response_format": "answer_first"},   # pilot revision 2 (D-012)
        {"peer_history_rounds": 2},            # how much discussion an agent re-reads
        {"max_explanation_words": 20},
        {"max_new_tokens": 64},
        {"n_post_evidence_rounds": 4},
    ],
)
def test_protocol_hash_changes_with_every_axis_that_changes_the_work(override) -> None:
    """``protocol_hash`` is a ``CacheKey`` field, so an axis it does not cover is an axis on which
    two different protocols silently share cached responses (charter §10). ``response_format`` and
    ``peer_history_rounds`` were added by D-012 and are the two newest such axes."""
    base = ProtocolConfig()
    changed = dataclasses.replace(base, **override)
    assert changed.hash != base.hash, f"ProtocolConfig.hash ignores {sorted(override)}"


def test_response_format_changes_the_prompt_and_its_hash(problem) -> None:
    """The adopted ``reason_first`` ordering was a pilot revision, not a cosmetic choice (D-012): a
    response rendered under the other ordering is different work and must not reuse its cache."""
    a = problem.agent_ids[0]
    texts = {
        fmt: render_prompt(
            problem,
            a,
            0,
            condition="ordinary",
            own_history=[],
            received=[],
            response_format=fmt,
        )
        for fmt in sorted(prompts_mod.RESPONSE_FORMATS)
    }
    assert len(set(texts.values())) == len(texts), "the response format did not reach the prompt"
    hashes = {prompts_mod.prompt_hash(t) for t in texts.values()}
    assert len(hashes) == len(texts)


def test_peer_history_rounds_changes_the_prompt_and_its_hash(problem) -> None:
    """How many prior rounds of discussion an agent re-reads is part of what it was shown, so it
    must change the rendered text (and therefore ``prompt_hash``) rather than being invisible."""
    a = problem.agent_ids[0]
    received = [
        Message("A2", 1, problem.label_of(0), 80.0, "ROUND1-REPORT"),
        Message("A3", 2, problem.label_of(1), 81.0, "ROUND2-REPORT"),
    ]
    kwargs = dict(condition="ordinary", own_history=[], received=received)
    one = render_prompt(problem, a, 3, peer_history_rounds=1, **kwargs)
    two = render_prompt(problem, a, 3, peer_history_rounds=2, **kwargs)
    assert "ROUND2-REPORT" in one and "ROUND1-REPORT" not in one
    assert "ROUND2-REPORT" in two and "ROUND1-REPORT" in two
    assert prompts_mod.prompt_hash(one) != prompts_mod.prompt_hash(two)


def test_prompt_hash_is_not_invertible_to_a_label(problem) -> None:
    """A hash in a filename must not be a 1-bit channel: equal-length prompts differing only in the
    label must not produce systematically related hashes. Weak by nature, so this only asserts the
    hash is full-width hex of fixed length and differs for differing prompts."""
    a = problem.agent_ids[0]
    t0 = render_prompt(problem, a, 0, condition="ordinary", own_history=[], received=[])
    swapped = dataclasses.replace(
        problem, label_map=(problem.label_map[1], problem.label_map[0])
    )
    t1 = render_prompt(swapped, a, 0, condition="ordinary", own_history=[], received=[])
    h0, h1 = prompts_mod.prompt_hash(t0), prompts_mod.prompt_hash(t1)
    assert h0 != h1
    assert len(h0) == len(h1) == 32
    assert re.fullmatch(r"[0-9a-f]+", h0)
    # a one-bit relationship would show up as a constant Hamming distance; assert it is not extreme
    dist = sum(1 for x, y in zip(h0, h1) if x != y)
    assert 8 <= dist <= 32, f"suspiciously structured hash difference: {dist}"


#: Names that would mean a path component was built out of the answer. Substring tokens catch
#: ``truth.hidden_state``/``ground_truth``; the exact names catch the short local that an
#: evaluator-side function naturally uses (``state = truth.hidden_state``).
_PATH_TRUTH_TOKENS = ("hidden_state", "ground_truth", "groundtruth", "truth", "gold", "oracle")
_PATH_TRUTH_EXACT = ("state", "hidden")

#: A bare f-string is matched by a weak "looks like a path" heuristic, so it uses the narrow token
#: set: evaluator-side code legitimately *reports* the hidden state in console lines and error
#: messages, and those routinely contain a "/" (``12/12``) or name a path they did not build.
_FSTRING_TRUTH_TOKENS = ("hidden_state", "ground_truth", "groundtruth")

#: Calls that build or open a filesystem path. ``join`` also matches ``"\n".join(...)``, which is
#: harmless: a string join over a truth-shaped variable would be scanned too, and there are none.
_PATH_CALL_ATTRS = ("join", "joinpath", "open", "write_text", "read_text", "with_suffix", "mkdir")
_PATH_CALL_NAMES = ("Path", "open")


def _truth_shaped_names_in(node: ast.AST, tokens=_PATH_TRUTH_TOKENS, exact=_PATH_TRUTH_EXACT) -> set[str]:
    names = {
        n.attr if isinstance(n, ast.Attribute) else n.id
        for n in ast.walk(node)
        if isinstance(n, (ast.Name, ast.Attribute))
    }
    return {x for x in names if any(t in x.lower() for t in tokens) or x.lower() in exact}


def _path_leak_offenders(source: str, filename: str) -> list[str]:
    """Every place ``source`` builds a path-shaped expression out of a truth-shaped name.

    Four construction forms are covered, because the narrow f-string-only scan this replaces missed
    ``os.path.join(base, str(truth.hidden_state), "response.json")`` and ``Path(base) / str(state)``
    entirely:

    * a call to ``join`` / ``joinpath`` / ``open`` / ``write_text`` / ``read_text`` / ``Path(...)``
    * a ``/`` binary operation (``Path(base) / component``)
    * an f-string that *looks* like a path or filename (the original check, kept)

    For the first two the construct is already a path, so no literal heuristic is applied. For a
    bare f-string one is still needed: evaluator-side code may legitimately print the hidden state
    in a console line or an error message, and those are not paths.
    """
    tree = ast.parse(source, filename=filename)
    offenders: list[str] = []
    for node in ast.walk(tree):
        is_path_expression = False
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in _PATH_CALL_ATTRS:
                is_path_expression = True
            elif isinstance(fn, ast.Name) and fn.id in _PATH_CALL_NAMES:
                is_path_expression = True
            elif isinstance(fn, ast.Attribute) and fn.attr in _PATH_CALL_NAMES:
                is_path_expression = True
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            is_path_expression = True

        if is_path_expression:
            bad = _truth_shaped_names_in(node)
            if bad:
                offenders.append(f"{filename}:{node.lineno} path expression uses {sorted(bad)}")
            continue

        if isinstance(node, ast.JoinedStr):
            bad = set()
            for v in node.values:
                if isinstance(v, ast.FormattedValue):
                    bad |= _truth_shaped_names_in(v, _FSTRING_TRUTH_TOKENS, ())
            if not bad:
                continue
            literal = "".join(v.value for v in node.values if isinstance(v, ast.Constant))
            if "/" in literal or ".json" in literal or ".npz" in literal:
                offenders.append(f"{filename}:{node.lineno} f-string path uses {sorted(bad)}")
    return offenders


def test_the_path_leak_scanner_detects_the_forms_it_claims_to() -> None:
    """Guard the guard. The scan below is only evidence if it actually fires, and the two forms it
    used to miss are exactly the ones a real leak would take."""
    sample = (
        "import os\n"
        "from pathlib import Path\n"
        "def a(base, truth):\n"
        "    return os.path.join(base, str(truth.hidden_state), 'response.json')\n"
        "def b(base, state):\n"
        "    return Path(base) / str(state)\n"
        "def c(base, hidden):\n"
        "    return Path(base).joinpath(f'{hidden}')\n"
        "def d(base, truth):\n"
        "    return f'{base}/{truth.hidden_state}.json'\n"
        "def ok(pooled, n):\n"
        "    return pooled.log_odds / n\n"
        "def ok2(state_counts):\n"
        "    return f'answers split {state_counts}'\n"
    )
    offenders = _path_leak_offenders(sample, "sample.py")
    lines = sorted(int(o.split(":")[1].split()[0]) for o in offenders)
    assert lines == [4, 6, 8, 10], offenders


def test_no_module_in_fcons_leaks_truth_into_a_path_name() -> None:
    """Charter §5 names output paths explicitly. Nothing may build a path component out of the
    hidden state, so no module may put a truth-shaped variable into a path expression."""
    pkg_dir = importlib.util.find_spec("fcons").submodule_search_locations[0]  # type: ignore[index]
    files = sorted(pathlib.Path(pkg_dir).glob("*.py"))
    assert len(files) >= 10, "the package shrank; this scan would be nearly vacuous"
    offenders: list[str] = []
    for path in files:
        offenders += _path_leak_offenders(path.read_text(encoding="utf-8"), path.name)
    assert not offenders, "truth-shaped values reach a path expression:\n" + "\n".join(offenders)


def test_binomial_tolerance_helper_is_sane() -> None:
    """Guard the guard: a tolerance helper that returned something huge would silently disable the
    statistical leakage tests above."""
    assert binom_tol(0.5, 600) == pytest.approx(4.5 * math.sqrt(0.25 / 600))
    assert binom_tol(0.5, 600) < 0.10
    assert binom_tol(0.5, 10_000) < 0.03
