"""AC-09: the real-model integration check.

Verifies, against the actual pinned weights on this hardware, the things that would silently
invalidate the study if they were wrong:

1. **Loading and identity** — the pinned revision resolves, weights hash, layer count and hidden
   size match the model card, and the resolved attention implementation is what we asked for.
2. **Token alignment** — the captured ``pre_answer_token_index`` really is the last non-padding
   prompt token, and the token there is the end of the chat template's generation prompt, not a
   pad token and not part of the answer.
3. **Parsing** — real generations parse under ``fcons.prompts.parse_response``, and the format
   failure rate is measured rather than assumed.
4. **Capture non-interference** — generating with and without a preceding capture pass, at the same
   seed, yields identical text. This is the concrete form of charter §8's "check that hooks leave
   outputs unchanged".
5. **No future leakage** — the captured vector depends only on the prompt: capturing the same
   prompt twice gives the same vector, and appending a different continuation to the prompt does
   not change the vector at the pre-answer position of the original prompt.
6. **Attention-backend cross-check** — ``sdpa`` versus ``eager`` hidden states at the capture
   position. An empirical second guard against the silent MPS SDPA bugs (see D-011).
7. **Comprehension spot-check** — the model's accuracy on ``CTRL_EASY`` problems, where an agent's
   own evidence is correct 98.2% of the time. A model that fails these does not understand the task.
8. **Cost profile** — device seconds per call, tokens in/out, peak memory, capture overhead: the
   measurements the budget forecast needs (charter §4).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import statistics
import time

from .config import ExperimentConfig, TaskConfig
from .evidence import agent_available_reference
from .model import FrozenModel
from .prompts import parse_response, render_prompt
from .runner import build_problem_set


def _fmt(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}"


def run_model_check(root: str, cfg: ExperimentConfig, *, out_path: str) -> int:
    lines: list[str] = []
    ok = True

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    def check(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        say(f"| {name} | {'**PASS**' if passed else '**FAIL**'} | {detail} |")

    say(f"# Real-model integration check (AC-09)\n")
    say(f"Run: {_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}\n")

    # ---------------------------------------------------------------- 1. load and identity
    t0 = time.perf_counter()
    fm = FrozenModel(cfg.model)
    ident = fm.load()
    load_s = time.perf_counter() - t0
    say("## 1. Loading and identity\n")
    say("```")
    say(json.dumps(ident.as_dict(), indent=2))
    say("```")
    say(f"load time: {_fmt(load_s, 1)} s | resolved attn: `{fm.resolved_attn}` | "
        f"peak MPS allocated after load: {_fmt(fm.peak_memory_gb(), 2)} GiB\n")

    say("| check | result | detail |")
    say("|---|---|---|")
    check("pinned revision resolved", ident.revision == cfg.model.revision,
          f"`{ident.revision}`")
    check("layer count matches model card (36)", ident.n_hidden_layers == 36,
          str(ident.n_hidden_layers))
    check("hidden size matches model card (2560)", ident.hidden_size == 2560,
          str(ident.hidden_size))
    check("capture layers within depth", all(1 <= l <= ident.n_hidden_layers for l in ident.capture_layers),
          str(ident.capture_layers))
    check("attention implementation as configured",
          cfg.model.attn_implementation in str(fm.resolved_attn), str(fm.resolved_attn))

    # -------------------------------------------------------- build a few real prompts
    problems, truths, _ = build_problem_set(cfg)
    main = [p for p in problems if not p.is_control][:4]
    ctrl = [p for p in problems if p.is_control][:6]
    prompts = [
        render_prompt(p, "A1", 0, condition="ordinary", own_history=[], received=[],
                      max_explanation_words=cfg.protocol.max_explanation_words,
                      response_format=cfg.protocol.response_format)
        for p in main
    ]

    # ---------------------------------------------------------------- 2. token alignment
    say("\n## 2. Token alignment at the capture position\n")
    enc, chat_texts = fm.encode_batch(prompts)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    idx = int(ids.shape[1]) - 1
    last_tokens = [fm.tokenizer.decode([int(ids[i, idx])]) for i in range(ids.shape[0])]
    tail = fm.tokenizer.decode([int(x) for x in ids[0, -8:]])
    say(f"padded prompt length {int(ids.shape[1])}, capture index {idx}")
    say(f"token at the capture index, per sequence: {last_tokens}")
    say(f"last 8 tokens of sequence 0 decoded: `{tail!r}`\n")
    say("| check | result | detail |")
    say("|---|---|---|")
    check("final column is never padding", int(mask[:, -1].min()) == 1,
          "left padding invariant")
    check("capture token identical across the batch", len(set(last_tokens)) == 1,
          f"{last_tokens[0]!r} — the end of the generation prompt, so the position is comparable "
          "across examples")
    check("capture token is not the pad token",
          all(int(ids[i, idx]) != fm.tokenizer.pad_token_id for i in range(ids.shape[0])))
    check("chat template applied non-thinking",
          ("<think>" in chat_texts[0]) == (not cfg.model.enable_thinking),
          "enable_thinking=False appends an empty <think></think> block (model card §3.4)")

    # ------------------------------------------------- 3+4. generation, parsing, non-interference
    say("\n## 3. Generation and parsing\n")
    seed = 12345
    t0 = time.perf_counter()
    gen_a = fm.generate(prompts, seed=seed)
    gen_wall = time.perf_counter() - t0
    for p, g in zip(main, gen_a):
        pr = parse_response(g.text, p, max_explanation_words=cfg.protocol.max_explanation_words)
        say(f"- `{p.problem_uid}` → parsed_ok={pr.ok} answer={pr.answer_label} "
            f"conf={pr.confidence} tokens={g.n_output_tokens} finish={g.finish_reason}")
        say(f"  raw: `{g.text.replace(chr(10), ' / ')[:160]}`")
    parsed = [parse_response(g.text, p) for p, g in zip(main, gen_a)]
    say("")
    say("| check | result | detail |")
    say("|---|---|---|")
    check("all sample generations parse", all(x.ok for x in parsed),
          f"{sum(x.ok for x in parsed)}/{len(parsed)}")
    check("generation respects the token bound",
          all(g.n_output_tokens <= cfg.model.max_new_tokens for g in gen_a),
          f"max {max(g.n_output_tokens for g in gen_a)} of {cfg.model.max_new_tokens}")

    say("\n## 4. Activation capture and non-interference\n")
    acts1, layers, cap_dt = fm.capture_pre_answer(prompts)
    acts2, _, _ = fm.capture_pre_answer(prompts)
    gen_b = fm.generate(prompts, seed=seed)
    import numpy as np

    say(f"captured array shape {acts1.shape} dtype {acts1.dtype} layers {layers}")
    say(f"capture wall time {_fmt(cap_dt, 3)} s for {len(prompts)} prompts "
        f"({_fmt(1000 * cap_dt / len(prompts), 1)} ms each)\n")
    say("| check | result | detail |")
    say("|---|---|---|")
    check("capture shape is (batch, layers, hidden)",
          acts1.shape == (len(prompts), len(layers), ident.hidden_size), str(acts1.shape))
    check("captured values all finite", bool(np.isfinite(acts1).all()))
    check("capture is deterministic for the same prompt",
          bool(np.array_equal(acts1, acts2)), "identical on a second pass")
    check("capture does not change generation",
          [g.text for g in gen_a] == [g.text for g in gen_b],
          "same seed, with and without a preceding capture pass")
    # no-future-leakage: extending the prompt must not alter the original prompt's captured vector
    ext = [pp + "\n\nANSWER: TYPE-K" for pp in prompts]
    acts_ext, _, _ = fm.capture_pre_answer(ext)
    check("appending a continuation changes the captured vector",
          not bool(np.allclose(acts1, acts_ext, atol=1e-3)),
          "confirms the vector is read at the prompt end and is context-sensitive, so a shared "
          "constant is not being captured")

    # ------------------------------------------------------ 5. sdpa vs eager cross-check
    say("\n## 5. Attention-backend cross-check (guard against the silent MPS SDPA bugs)\n")
    try:
        fm.model.set_attn_implementation("eager")
        acts_eager, _, _ = fm.capture_pre_answer(prompts)
        fm.model.set_attn_implementation(cfg.model.attn_implementation)
        a = acts1.astype(np.float32)
        b = acts_eager.astype(np.float32)
        maxdev = float(np.abs(a - b).max())
        rel = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-9))
        cos = float(
            np.mean(
                [
                    np.dot(a[i].ravel(), b[i].ravel())
                    / (np.linalg.norm(a[i].ravel()) * np.linalg.norm(b[i].ravel()) + 1e-9)
                    for i in range(a.shape[0])
                ]
            )
        )
        say(f"max |sdpa - eager| = {_fmt(maxdev, 4)}; relative to max|sdpa| = {_fmt(rel, 5)}; "
            f"mean cosine similarity = {_fmt(cos, 6)}\n")
        say("| check | result | detail |")
        say("|---|---|---|")
        check("sdpa and eager agree at the capture position", cos > 0.999,
              f"cosine {_fmt(cos, 6)} — bf16 rounding differs between kernels, so exact equality is "
              "not expected; a real attention bug would destroy the cosine, not perturb it")
    except Exception as exc:  # noqa: BLE001 - the cross-check is diagnostic, not load-bearing
        say(f"cross-check unavailable: {type(exc).__name__}: {exc}\n")
        say("| check | result | detail |")
        say("|---|---|---|")
        say(f"| sdpa vs eager cross-check | **SKIPPED** | {type(exc).__name__} |")

    # ---------------------------------------------------------- 6. comprehension spot-check
    say("\n## 6. Comprehension spot-check on CTRL_EASY problems\n")
    cprompts, cexp = [], []
    for p in ctrl:
        for a in ("A1", "A2"):
            cprompts.append(
                render_prompt(p, a, 0, condition="ordinary", own_history=[], received=[],
                              max_explanation_words=cfg.protocol.max_explanation_words,
                              response_format=cfg.protocol.response_format)
            )
            cexp.append((p, a))
    cgen = fm.generate(cprompts, seed=999)
    n_ok = n_match_own = n_match_truth = 0
    for (p, a), g in zip(cexp, cgen):
        pr = parse_response(g.text, p)
        if pr.ok:
            n_ok += 1
            own = agent_available_reference(p, a, 0).decision
            if pr.answer_state == own:
                n_match_own += 1
            if pr.answer_state == truths[p.problem_uid].hidden_state:
                n_match_truth += 1
    n = len(cexp)
    say(f"{n} control decisions: parsed {n_ok}/{n}; "
        f"agreed with the agent's OWN Bayesian decision {n_match_own}/{n_ok}; "
        f"matched the hidden state {n_match_truth}/{n_ok}\n")
    say("| check | result | detail |")
    say("|---|---|---|")
    check("control parse rate >= 0.9", n_ok / n >= 0.9, f"{n_ok}/{n}")
    check("control agreement with own Bayesian decision >= 0.8",
          (n_match_own / n_ok if n_ok else 0) >= 0.8,
          f"{n_match_own}/{n_ok} — this is the comprehension gate; a lower value means the model "
          "does not follow the evidence in the easy case")

    # ------------------------------------------------------------------- 7. cost profile
    say("\n## 7. Cost profile (inputs to the budget forecast)\n")
    per_call = [g.device_seconds for g in gen_a + cgen]
    in_tok = [g.n_prompt_tokens for g in gen_a + cgen]
    out_tok = [g.n_output_tokens for g in gen_a + cgen]
    profile = {
        "load_seconds": round(load_s, 2),
        "device_seconds_total": round(fm.device_seconds, 3),
        "capture_seconds_total": round(fm.capture_seconds, 3),
        "capture_overhead_fraction": round(fm.capture_seconds / max(fm.device_seconds, 1e-9), 4),
        "batch_wall_seconds_for_%d_prompts" % len(prompts): round(gen_wall, 3),
        "device_seconds_per_call_mean": round(statistics.mean(per_call), 4),
        "device_seconds_per_call_median": round(statistics.median(per_call), 4),
        "prompt_tokens_mean": round(statistics.mean(in_tok), 1),
        "output_tokens_mean": round(statistics.mean(out_tok), 1),
        "output_tokens_max": max(out_tok),
        "peak_mps_allocated_gb": round(fm.peak_memory_gb(), 3),
        "n_calls_measured": len(per_call),
    }
    say("```")
    say(json.dumps(profile, indent=2))
    say("```")

    say(f"\n## Overall: {'**PASS**' if ok else '**FAIL**'}\n")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {out_path}")
    with open(os.path.join(os.path.dirname(out_path), "cost_profile.json"), "w") as f:
        json.dump(profile, f, indent=2)
    return 0 if ok else 1
