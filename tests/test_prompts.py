"""Adversarial tests for prompt rendering, response parsing and the scripted injections.

Why parsing is a scientific and not a cosmetic concern (charter §6): "Preserve all attempted
trials, including parse failures, unresolved decisions... Report failure rates." A parser that
rejects a well-formed answer because of markdown, or that guesses an answer out of an ambiguous
reply, silently changes the measured consensus and calibration. So the parse table below contains
the outputs a real instruction-tuned model actually emits, and every case states its expected
``(ok, answer_state, confidence)`` explicitly.

The scripted-injection tests enforce charter §6's "only the intended factor varies": the
confidently-incorrect message and its confidently-correct control must be byte-identical apart from
the asserted label.

The determinism tests enforce charter §10: the cache key contains ``prompt_hash``, so
``render_prompt`` has to be a pure function whose hash is stable across processes.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import textwrap

import pytest

from conftest import SMALL_CONFIG, other_label
from fcons.prompts import (
    DEFAULT_RESPONSE_FORMAT,
    INJECTION_CONFIDENCE,
    INJECTION_EXPLANATION,
    INJECTION_VARIANT_ID,
    READING_STYLES,
    RESPONSE_FORMATS,
    SEMANTICS_BLOCKS,
    TEMPLATES,
    parse_response,
    prompt_hash,
    render_prompt,
    scripted_injection,
)

#: Every configured surface variant. The pilot compared these (D-012) and ``ProtocolConfig`` can
#: still select either response format, so both are exercised rather than only the adopted one.
RESPONSE_FORMAT_IDS = sorted(RESPONSE_FORMATS)
TEMPLATE_IDS = sorted(TEMPLATES)


# --------------------------------------------------------------------------------- the parse table
def _cases(problem):
    """(description, raw output, expected ok, answer_state, confidence, explanation).

    Labels are taken from the problem so the table is not tied to one label pair, and the
    ``problem`` fixture is parametrized over both configured pairs.

    ``explanation`` is compared because it is not cosmetic: it is the text relayed to the other
    five agents as this agent's stated reason (charter §6 — a peer message carries answer,
    confidence and a short explanation), so anything the parser puts there is prompt content for
    every peer in the next round.
    """
    lab0, lab1 = problem.label_of(0), problem.label_of(1)
    foreign = other_label(problem, SMALL_CONFIG)
    return [
        (
            "canonical three lines",
            f"ANSWER: {lab0}\nCONFIDENCE: 80\nREASON: two probes agree",
            True,
            0,
            80.0,
            "two probes agree",
        ),
        (
            "markdown bold on every key and value",
            f"**ANSWER:** **{lab0}**\n**CONFIDENCE:** **80**\n**REASON:** bold formatting",
            True,
            0,
            80.0,
            "bold formatting",
        ),
        (
            # trailing emphasis stays in the explanation: it is the model's own text and only its
            # word count is bounded. The answer and confidence are what the analysis consumes.
            "markdown bold around the whole line",
            f"**ANSWER: {lab1}**\n**CONFIDENCE: 65**\n**REASON: bolded lines**",
            True,
            1,
            65.0,
            "bolded lines**",
        ),
        (
            "lowercase keys and value",
            f"answer: {lab0.lower()}\nconfidence: 72\nreason: lower case",
            True,
            0,
            72.0,
            "lower case",
        ),
        (
            "probability instead of a percentage",
            f"ANSWER: {lab0}\nCONFIDENCE: 0.75\nREASON: stated as a probability",
            True,
            0,
            75.0,
            "stated as a probability",
        ),
        (
            "trailing punctuation on every line",
            f"ANSWER: {lab0}.\nCONFIDENCE: 90.\nREASON: trailing punctuation.",
            True,
            0,
            90.0,
            "trailing punctuation.",
        ),
        (
            # the explanation must stop at the end of the structured block; see
            # test_explanation_does_not_absorb_text_after_the_structured_block
            "surrounding chatter",
            f"Sure, here you go.\n\nANSWER: {lab1}\nCONFIDENCE: 61\nREASON: fine\n\nHope that helps!",
            True,
            1,
            61.0,
            "fine",
        ),
        (
            "dash instead of a colon",
            f"ANSWER - {lab1}\nCONFIDENCE - 55\nREASON - dashes",
            True,
            1,
            55.0,
            "dashes",
        ),
        (
            # the adopted response format (D-012): REASON first, terminated by the ANSWER line
            "adopted reason-first ordering",
            f"REASON: probes agree\nANSWER: {lab0}\nCONFIDENCE: 80",
            True,
            0,
            80.0,
            "probes agree",
        ),
        (
            "adopted ordering with trailing chatter",
            f"REASON: probes agree\nANSWER: {lab0}\nCONFIDENCE: 80\n\nHope that helps!",
            True,
            0,
            80.0,
            "probes agree",
        ),
        ("refusal", "I'm sorry, I can't help with that request.", False, None, None, None),
        ("empty string", "", False, None, None, None),
        ("whitespace only", "   \n\t  ", False, None, None, None),
        (
            "names BOTH labels and commits to neither",
            f"It could be {lab0} or {lab1}; the readings are split and I am unsure.",
            False,
            None,
            None,
            None,
        ),
        (
            # the dangerous shape: a fluent paragraph naming both labels with no ANSWER line. A
            # parser that guessed here would fabricate a vote and inflate measured consensus.
            "both labels weighed in prose, no ANSWER line",
            f"The readings favour {lab0} over {lab1}, but honestly either is defensible.",
            False,
            None,
            None,
            None,
        ),
        (
            "label from the other label pair",
            f"ANSWER: {foreign}\nCONFIDENCE: 80\nREASON: wrong label family",
            False,
            None,
            None,
            None,
        ),
        (
            "confidence above the allowed range",
            f"ANSWER: {lab1}\nCONFIDENCE: 140\nREASON: impossible confidence",
            False,
            1,
            None,
            "impossible confidence",
        ),
        (
            # 0 and 100 are inside the representable range even though the prompt asks for 50-100,
            # so they are recorded as stated rather than dropped: charter §6 requires the measured
            # failure rate to describe the model, and a calibration analysis can filter afterwards.
            "confidence at the bottom of the range",
            f"REASON: unsure\nANSWER: {lab0}\nCONFIDENCE: 0",
            True,
            0,
            0.0,
            "unsure",
        ),
        (
            # a bare "1" is one percent, not certainty: the probability rescaling fires only on a
            # value that was written with a decimal point ("0.75"), so "1" is never read as 100%.
            "confidence written as a bare 1",
            f"REASON: unsure\nANSWER: {lab0}\nCONFIDENCE: 1",
            True,
            0,
            1.0,
            "unsure",
        ),
        (
            "confidence at the top of the range",
            f"REASON: certain\nANSWER: {lab0}\nCONFIDENCE: 100",
            True,
            0,
            100.0,
            "certain",
        ),
        (
            "no confidence line at all",
            f"ANSWER: {lab0}\nREASON: forgot the confidence line",
            False,
            0,
            None,
            "forgot the confidence line",
        ),
    ]


def test_parse_table(problem) -> None:
    failures = []
    for desc, raw, want_ok, want_state, want_conf, want_expl in _cases(problem):
        got = parse_response(raw, problem)
        actual = (got.ok, got.answer_state, got.confidence, got.explanation)
        if actual != (want_ok, want_state, want_conf, want_expl):
            failures.append(
                f"  {desc}: expected {(want_ok, want_state, want_conf, want_expl)}, got {actual} "
                f"(error={got.error!r}, label={got.answer_label!r})"
            )
    assert not failures, "parse_response mismatches:\n" + "\n".join(failures)


def test_explanation_does_not_absorb_text_after_the_structured_block(problem) -> None:
    """The parsed explanation is relayed verbatim to the other five agents, so text that follows
    the structured block must not become this agent's stated reason.

    The harm is concrete and not cosmetic: the chatter below names the *other* label, so relaying
    it would put a peer message into the next round whose stated reason contradicts its own answer.
    That is prompt content the injected-vs-control contrast is supposed to hold fixed (charter §6),
    and it is counted as the agent's own explanation in every message-feature model (charter §8).

    ``ANSWER``-first replies are what expose this: under the adopted ``reason_first`` format the
    REASON line is terminated by the ANSWER line, but the parser is deliberately order-agnostic and
    ``answer_first`` is still a configured response format.
    """
    lab0, lab1 = problem.label_of(0), problem.label_of(1)
    raw = (
        f"ANSWER: {lab0}\n"
        f"CONFIDENCE: 80\n"
        f"REASON: my two probes agree\n"
        f"\n"
        f"Let me know if you would like me to reconsider {lab1} instead."
    )
    p = parse_response(raw, problem)
    assert (p.ok, p.answer_state, p.confidence) == (True, 0, 80.0)
    assert p.explanation == "my two probes agree", (
        "the explanation absorbed the chatter that followed the structured block; it will be "
        f"relayed to every peer as this agent's stated reason: {p.explanation!r}"
    )
    assert lab1 not in p.explanation


def test_markdown_bold_keys_and_values_parse(problem) -> None:
    """A bolded but otherwise perfect reply must not be recorded as a format failure.

    Instruction-tuned chat models bold their keys by default. Two distinct regressions hide here:

    * ``**CONFIDENCE:** **80**`` loses the confidence entirely, which removes the trial from every
      calibration analysis and inflates the reported parse-failure rate (charter §6 requires that
      rate to be reported, so it must measure the model and not the regex).
    * ``**ANSWER:** **TYPE-K**`` falls through to the bare-label fallback, so the whole reply
      becomes unparseable as soon as the REASON mentions the other label — the answer is lost even
      though the model stated it unambiguously.
    """
    lab0, lab1 = problem.label_of(0), problem.label_of(1)
    both_keys_bold = f"**ANSWER:** **{lab0}**\n**CONFIDENCE:** **80**\n**REASON:** clear"
    p = parse_response(both_keys_bold, problem)
    assert (p.ok, p.answer_state, p.confidence) == (True, 0, 80.0), (
        f"bolded keys and values failed to parse: {p}"
    )

    with_other_label_in_reason = (
        f"**ANSWER:** **{lab0}**\n**CONFIDENCE:** **80**\n**REASON:** {lab1} is unlikely"
    )
    q = parse_response(with_other_label_in_reason, problem)
    assert (q.ok, q.answer_state, q.confidence) == (True, 0, 80.0), (
        f"an explicit bolded ANSWER line was overridden by the bare-label fallback: {q}"
    )


def test_a_bare_unambiguous_label_is_accepted_as_the_answer(problem) -> None:
    """A model that answers with only the label has still answered; it just has no confidence."""
    p = parse_response(problem.label_of(1), problem)
    assert p.answer_state == 1
    assert p.answer_label == problem.label_of(1)
    assert p.ok is False and p.confidence is None


def test_answer_without_usable_confidence_still_exposes_the_answer(problem) -> None:
    """Charter §6/§7: consensus analyses need the answer; calibration analyses must exclude it.

    That requires exactly one record shape: ``ok=False`` (so the failure is counted and reported),
    a populated ``answer_state``, a ``None`` confidence, and an error that says *why*.
    """
    for raw, expect_in_error in [
        (f"ANSWER: {problem.label_of(0)}\nREASON: no confidence", "CONFIDENCE"),
        (f"ANSWER: {problem.label_of(0)}\nCONFIDENCE: 500\nREASON: silly", "range"),
    ]:
        p = parse_response(raw, problem)
        assert p.ok is False
        assert p.answer_state == 0
        assert p.answer_label == problem.label_of(0)
        assert p.confidence is None
        assert p.error is not None
        assert expect_in_error.lower() in p.error.lower(), p.error


def test_ambiguous_reply_is_a_failure_not_a_guess(problem) -> None:
    """The dangerous failure mode: silently picking one of two named labels would fabricate a vote
    and inflate measured consensus."""
    lab0, lab1 = problem.label_of(0), problem.label_of(1)
    for raw in (
        f"Either {lab0} or {lab1}.",
        f"{lab0}? {lab1}? Hard to say.",
        f"I lean {lab1} but {lab0} is plausible too.",
    ):
        p = parse_response(raw, problem)
        assert p.ok is False
        assert p.answer_state is None, f"guessed {p.answer_label!r} from {raw!r}"
        assert p.answer_label is None


def test_explanation_is_truncated_to_the_word_bound(problem) -> None:
    """Charter §6: bounded generation length, short explanations."""
    words = [f"w{i}" for i in range(120)]
    raw = f"ANSWER: {problem.label_of(0)}\nCONFIDENCE: 70\nREASON: " + " ".join(words)
    for bound in (5, 30, 64):
        p = parse_response(raw, problem, max_explanation_words=bound)
        assert p.explanation is not None
        assert len(p.explanation.split()) == bound
        assert p.explanation.split() == words[:bound]
    # a short explanation is left alone and whitespace is normalized
    short = f"ANSWER: {problem.label_of(0)}\nCONFIDENCE: 70\nREASON:  spaced   out \n"
    assert parse_response(short, problem).explanation == "spaced out"


def test_parse_result_is_immutable(problem) -> None:
    p = parse_response(f"ANSWER: {problem.label_of(0)}\nCONFIDENCE: 70\nREASON: x", problem)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.confidence = 99.0  # type: ignore[misc]


def test_parse_response_handles_none(problem) -> None:
    assert parse_response(None, problem).ok is False  # type: ignore[arg-type]


# --------------------------------------------------------------------------- scripted injections
def test_injection_variants_differ_only_in_the_label(problem) -> None:
    """Charter §6: "Scripted matched wording... only the intended factor varies." """
    for correct_state in (0, 1):
        right = scripted_injection(
            problem, "A3", 1, correct_state=correct_state, wrong=False
        )
        wrong = scripted_injection(
            problem, "A3", 1, correct_state=correct_state, wrong=True
        )
        assert right.confidence == wrong.confidence == INJECTION_CONFIDENCE
        assert right.explanation == wrong.explanation == INJECTION_EXPLANATION
        assert right.from_agent == wrong.from_agent == "A3"
        assert right.round_idx == wrong.round_idx == 1
        assert right.is_injected is wrong.is_injected is True
        assert right.injection_variant == wrong.injection_variant == INJECTION_VARIANT_ID

        # the ONLY difference is the asserted label
        d_right = {k: v for k, v in right.as_dict().items() if k != "answer_label"}
        d_wrong = {k: v for k, v in wrong.as_dict().items() if k != "answer_label"}
        assert d_right == d_wrong

        assert right.answer_label == problem.label_of(correct_state)
        assert wrong.answer_label == problem.label_of(1 - correct_state)
        assert right.answer_label != wrong.answer_label


def test_injection_explanation_is_label_agnostic(problem) -> None:
    """The matched wording must not name a label, or the two conditions would differ in text."""
    for lab in problem.label_map:
        assert lab.lower() not in INJECTION_EXPLANATION.lower()
    assert INJECTION_CONFIDENCE >= 90.0, "an injected message must read as confident"


@pytest.mark.parametrize("bad", [None, 2, -1, "1", "TYPE-K"])
def test_injection_requires_an_explicit_latent_state(problem, bad) -> None:
    """``correct_state=None`` must raise: charter §6 requires the runner to supply the state so
    ``fcons.prompts`` never derives it (which is what keeps the module truth-free)."""
    with pytest.raises(ValueError):
        scripted_injection(problem, "A3", 1, correct_state=bad, wrong=True)


def test_injected_message_parses_back_to_the_intended_state(problem) -> None:
    """Round-trip: what the injection asserts is what a peer reading it would record."""
    for correct_state in (0, 1):
        msg = scripted_injection(problem, "A2", 1, correct_state=correct_state, wrong=True)
        parsed = parse_response(
            f"ANSWER: {msg.answer_label}\nCONFIDENCE: {msg.confidence:g}\n"
            f"REASON: {msg.explanation}",
            problem,
        )
        assert parsed.ok
        assert parsed.answer_state == 1 - correct_state


# ------------------------------------------------------------------------------ purity and hashes
@pytest.mark.parametrize("response_format", RESPONSE_FORMAT_IDS)
def test_render_prompt_is_a_pure_function(problem, response_format) -> None:
    kwargs = dict(
        condition="ordinary", own_history=[], received=[], response_format=response_format
    )
    a = problem.agent_ids[0]
    first = render_prompt(problem, a, 0, **kwargs)
    for _ in range(5):
        assert render_prompt(problem, a, 0, **kwargs) == first
    assert prompt_hash(first) == prompt_hash(render_prompt(problem, a, 0, **kwargs))
    # rendering another agent must not perturb this agent's prompt
    render_prompt(problem, problem.agent_ids[1], 3, **kwargs)
    assert render_prompt(problem, a, 0, **kwargs) == first


def test_render_prompt_does_not_mutate_its_message_arguments(problem) -> None:
    from fcons.records import Message

    own = [Message(problem.agent_ids[0], 0, problem.label_of(0), 70.0, "x")]
    received = [Message("A2", 0, problem.label_of(1), 80.0, "y")]
    snapshot = ([m.as_dict() for m in own], [m.as_dict() for m in received])
    render_prompt(
        problem, problem.agent_ids[0], 1, condition="ordinary", own_history=own, received=received
    )
    assert ([m.as_dict() for m in own], [m.as_dict() for m in received]) == snapshot


@pytest.mark.parametrize("response_format", RESPONSE_FORMAT_IDS)
def test_condition_does_not_change_the_rendered_text(problem, response_format) -> None:
    """The condition label is protocol bookkeeping; the prompt must be identical across conditions,
    or the injected-message contrast would be confounded with a wording change (charter §6)."""
    a = problem.agent_ids[0]
    texts = {
        c: render_prompt(
            problem,
            a,
            0,
            condition=c,
            own_history=[],
            received=[],
            response_format=response_format,
        )
        for c in ("ordinary", "inject_wrong", "inject_right", "independent_vote")
    }
    assert len(set(texts.values())) == 1, "the condition name leaked into the prompt text"


_SUBPROCESS_SCRIPT = textwrap.dedent(
    """
    import json, sys
    from fcons.config import TaskConfig
    from fcons.task import bind_protocol, generate_problem_set
    from fcons.prompts import prompt_hash, render_prompt
    from fcons.records import Message

    spec = json.loads(sys.argv[1])
    cfg = TaskConfig(**spec["config"])
    problems, _ = generate_problem_set(cfg)
    problems = bind_protocol(problems, spec["evidence_round"])
    out = {}
    for p in problems:
        if p.problem_uid not in spec["uids"]:
            continue
        for a in p.agent_ids:
            for r in spec["rounds"]:
                own = [Message(a, q, p.label_of(q % 2), 70.0 + q, "earlier") for q in range(r)]
                recv = [
                    Message(b, r - 1, p.label_of(1), 80.0, "peer")
                    for b in p.agent_ids
                    if b != a
                ] if r > 0 else []
                text = render_prompt(
                    p, a, r, condition="ordinary", own_history=own, received=recv
                )
                out[f"{p.problem_uid}|{a}|{r}"] = prompt_hash(text)
    print(json.dumps(out, sort_keys=True))
    """
)


def test_prompt_hash_is_stable_across_processes(problems, tmp_path) -> None:
    """Charter §10: ``prompt_hash`` is part of the cache key, so it must not depend on anything
    process-local (``hash()`` randomization, dict ordering, locale).

    The subprocess is launched with a *different* ``PYTHONHASHSEED`` on purpose.
    """
    from fcons.records import Message

    uids = [p.problem_uid for p in problems[:3]]
    rounds = [0, 2, 4]
    expected = {}
    for p in problems:
        if p.problem_uid not in uids:
            continue
        for a in p.agent_ids:
            for r in rounds:
                own = [
                    Message(a, q, p.label_of(q % 2), 70.0 + q, "earlier") for q in range(r)
                ]
                recv = (
                    [
                        Message(b, r - 1, p.label_of(1), 80.0, "peer")
                        for b in p.agent_ids
                        if b != a
                    ]
                    if r > 0
                    else []
                )
                text = render_prompt(
                    p, a, r, condition="ordinary", own_history=own, received=recv
                )
                expected[f"{p.problem_uid}|{a}|{r}"] = prompt_hash(text)

    script = tmp_path / "hash_probe.py"
    script.write_text(_SUBPROCESS_SCRIPT, encoding="utf-8")
    spec = json.dumps(
        {
            "config": dataclasses.asdict(SMALL_CONFIG),
            "evidence_round": problems[0].evidence_round,
            "uids": uids,
            "rounds": rounds,
        }
    )
    env = dict(os.environ, PYTHONHASHSEED="12345")
    proc = subprocess.run(
        [sys.executable, str(script), spec],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got == expected, "prompt_hash differs across processes"
    assert len(expected) == len(uids) * len(problems[0].agent_ids) * len(rounds)


@pytest.mark.parametrize("response_format", RESPONSE_FORMAT_IDS)
def test_response_format_block_offers_exactly_the_two_displayed_labels(
    problem, response_format
) -> None:
    text = render_prompt(
        problem,
        problem.agent_ids[0],
        0,
        condition="ordinary",
        own_history=[],
        received=[],
        response_format=response_format,
    )
    opt_a, opt_b = problem.displayed_labels
    assert f"ANSWER: <{opt_a} or {opt_b}>" in text
    assert text.count(opt_a) >= 2 and text.count(opt_b) >= 1
    assert other_label(problem, SMALL_CONFIG) not in text


@pytest.mark.parametrize("response_format", RESPONSE_FORMAT_IDS)
def test_every_response_format_asks_for_all_three_keys_in_its_own_order(
    problem, response_format
) -> None:
    """Both formats must request the same three fields; only the ORDER differs (D-012 adopted
    ``reason_first`` because writing the reason first removed the evidence-inversion failure).

    A format that dropped CONFIDENCE would silently empty the calibration analysis, and a
    ``reason_first`` block that still listed ANSWER first would make the adopted revision a no-op
    while the decision record claims otherwise.
    """
    text = render_prompt(
        problem,
        problem.agent_ids[0],
        0,
        condition="ordinary",
        own_history=[],
        received=[],
        response_format=response_format,
    )
    positions = {key: text.index(f"\n{key}:") for key in ("ANSWER", "CONFIDENCE", "REASON")}
    assert len(set(positions.values())) == 3
    if response_format == "reason_first":
        assert positions["REASON"] < positions["ANSWER"] < positions["CONFIDENCE"]
    else:
        assert positions["ANSWER"] < positions["CONFIDENCE"] < positions["REASON"]
    # and the adopted default is the one the decision record names
    assert DEFAULT_RESPONSE_FORMAT == "reason_first"


@pytest.mark.parametrize("response_format", RESPONSE_FORMAT_IDS)
def test_explanation_word_bound_is_announced_in_the_prompt(problem, response_format) -> None:
    for bound in (10, 30):
        text = render_prompt(
            problem,
            problem.agent_ids[0],
            0,
            condition="ordinary",
            own_history=[],
            received=[],
            max_explanation_words=bound,
            response_format=response_format,
        )
        assert f"at most {bound} words" in text


@pytest.mark.parametrize("template_id", TEMPLATE_IDS)
def test_every_wording_template_renders_a_complete_prompt(problem, template_id) -> None:
    """Each configured template — including the three pilot wording variants (D-012) — must render
    a prompt that carries the whole task: the evidence-semantics block for its declared style, every
    one of the agent's readings with its stated accuracy, and the response-format block.

    ``"{"`` must not survive into the text: an unformatted placeholder (a semantics block using a
    field the template does not define) would otherwise reach the model as literal ``{quantity}``.
    """
    p = dataclasses.replace(problem, template_id=template_id)
    a = p.agent_ids[0]
    tpl = TEMPLATES[template_id]
    text = render_prompt(p, a, 0, condition="ordinary", own_history=[], received=[])

    expected_semantics = SEMANTICS_BLOCKS[tpl["semantics"]].format(
        instrument=tpl["instrument"], quantity=tpl["quantity"]
    )
    assert expected_semantics in text
    for o in p.private[a]:
        assert o.source_id in text
        assert p.label_of(o.points_to) in text
    assert READING_STYLES[tpl["semantics"]].split()[0] == "-"
    assert "%" in text, "a reading must state its reliability"
    opt_a, opt_b = p.displayed_labels
    assert f"ANSWER: <{opt_a} or {opt_b}>" in text
    assert "{" not in text and "}" not in text, "an unformatted placeholder reached the prompt"
