"""Synchronous rounds, message routing, and the three peer-message conditions.

Charter §6 in code:

* **Simultaneous updating.** Every agent answering round ``r`` is rendered messages from rounds
  strictly before ``r`` only. All six prompts for a round are built *before* any of them is
  answered, so execution order cannot give an agent extra information. ``render_prompt`` raises if
  a same-round message ever reaches it, so the invariant is enforced twice.
* **Fully connected.** An agent receives every other agent's message and never its own.
* **Injection.** In ``inject_wrong`` / ``inject_right`` the selected agent's *outgoing* message at
  ``injection_round`` is replaced by a scripted message. That agent makes no model call in that
  round, and the scripted message becomes its own recorded answer, so its later context is
  consistent with what its peers heard. From the next round it is an ordinary model agent again —
  it is never held permanently wrong (charter §6).
* **Counterbalanced source identity.** Which agent is replaced is a balanced function of the
  problem, so the manipulation is not confounded with an agent position.
* **One repair retry.** A parse failure gets at most one standardized reformat attempt, and its
  compute is counted. A second failure is recorded as an unparsed answer, never guessed.
* **Everything preserved.** Parse failures, unresolved rounds and trials that never reach false
  consensus are all written to the store.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, replace
from typing import Callable, Sequence

from .config import ModelConfig, ProtocolConfig
from .interventions import reassessment_report
from .prompts import Parsed, parse_response, prompt_hash, render_prompt, scripted_injection
from .activations import BATCH_KEY_FMT
from .records import AgentResponse, CacheKey, Message, RoundRecord, Trajectory
from .rng import derive_seed, rng
from .task import Problem, bind_protocol

#: Per-condition switches. ``inject`` is None, "wrong" or "right"; ``communicate`` controls whether
#: peer messages exist at all; ``deliver_new_evidence`` controls whether the broadcast readings ever
#: arrive. Keeping evidence access explicit is a charter §7 requirement.
CONDITION_SPECS: dict[str, dict] = {
    "ordinary": {"communicate": True, "deliver_new_evidence": True, "inject": None},
    "inject_wrong": {"communicate": True, "deliver_new_evidence": True, "inject": "wrong"},
    "inject_right": {"communicate": True, "deliver_new_evidence": True, "inject": "right"},
    "independent_vote": {"communicate": False, "deliver_new_evidence": False, "inject": None},
    "independent_update": {"communicate": False, "deliver_new_evidence": True, "inject": None},
}


def condition_spec(condition: str) -> dict:
    if condition not in CONDITION_SPECS:
        raise ValueError(f"unknown condition {condition!r}")
    return CONDITION_SPECS[condition]


def problem_for_condition(problem: Problem, condition: str, protocol: ProtocolConfig) -> Problem:
    """Bind the broadcast readings to this condition's delivery schedule.

    ``independent_vote`` never receives them, so they stay unbound and are invisible at every round.
    """
    spec = condition_spec(condition)
    if not spec["deliver_new_evidence"]:
        from .task import UNBOUND_ROUND

        return bind_protocol([problem], UNBOUND_ROUND)[0]
    return bind_protocol([problem], protocol.evidence_round)[0]


def injection_assignment(problems: Sequence[Problem], protocol: ProtocolConfig) -> dict[str, str]:
    """Which agent's outgoing message is replaced, for every problem in the set.

    Charter §6 requires the injected source identity to be **counterbalanced**. Drawing it
    independently per problem gives a multinomial with visible imbalance at n=200 (measured: 17 vs 3
    of 48 for six agents), which would confound the manipulation with agent position. So the
    assignment is a balanced block over the whole problem set, permuted deterministically: each
    agent is selected for ceil/floor(n/6) problems and no more.
    """
    from .task import Problem as _P  # local import keeps the type reference honest

    uids = sorted(p.problem_uid for p in problems)
    n_agents = len(problems[0].agent_ids) if problems else 0
    if n_agents == 0:
        return {}
    levels = [i % n_agents for i in range(len(uids))]
    g = rng("injection-source", protocol.hash, len(uids))
    g.shuffle(levels)
    agent_ids = problems[0].agent_ids
    return {u: agent_ids[int(levels[i])] for i, u in enumerate(uids)}


@dataclass(frozen=True)
class Cell:
    """One (problem, condition, sampling seed, branch) trajectory to execute."""

    problem: Problem
    condition: str
    sampling_seed: int
    correct_state: int | None = None
    branch_id: str = ""

    @property
    def key(self) -> tuple:
        return (self.problem.problem_uid, self.condition, self.sampling_seed, self.branch_id)


def wave_partition(problem_uids: Sequence[str], wave_size: int) -> list[list[str]]:
    """Partition the FULL problem set into fixed waves of ``wave_size``, in sorted uid order.

    Wave membership must be a pure function of the problem set and the wave size, never of which
    subset a particular invocation happens to run. Sampling over a padded batch draws from one RNG
    stream, so the batch composition affects each sequence's tokens; making the partition canonical
    is what keeps a resumed or re-invoked run reproducible (see ``fcons.model``).
    """
    if wave_size < 1:
        raise ValueError("wave_size must be >= 1")
    uids = sorted(problem_uids)
    return [uids[i : i + wave_size] for i in range(0, len(uids), wave_size)]


@dataclass
class _State:
    """Mutable per-trajectory state. Messages are keyed by the round they were produced in."""

    messages_by_round: dict[int, list[Message]]
    own_history: dict[str, list[Message]]
    answers_by_round: dict[int, dict[str, int | None]]
    confidences_by_round: dict[int, dict[str, float | None]]

    @staticmethod
    def empty(agent_ids: Sequence[str]) -> "_State":
        return _State({}, {a: [] for a in agent_ids}, {}, {})

    def received_by(self, agent_id: str, round_idx: int) -> list[Message]:
        out: list[Message] = []
        for r, msgs in self.messages_by_round.items():
            if r >= round_idx:
                continue
            out.extend(m for m in msgs if m.from_agent != agent_id)
        return out


def _utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class TrajectoryRunner:
    """Executes trajectories against the frozen model, a **wave** at a time.

    A wave is several trajectories advanced through the rounds in lockstep, so one model call
    answers ``len(wave) * n_agents`` separate agent contexts at once. Measured on this machine that
    is a 2.6x throughput gain over answering one six-agent round per call (docs/bench_batch.json),
    which is the difference between the full five-condition design costing 24.4 device-hours — the
    entire ceiling — and costing 9.3. Each agent still has its own separate context; batching is an
    implementation detail the charter explicitly permits ("batch or sequence the six contexts").

    Two rules keep the batching from costing reproducibility:

    * **Wave membership is canonical** (``wave_partition``), derived from the full problem set rather
      than from whatever subset an invocation runs.
    * **A wave-round is all-or-nothing.** The cache is consulted for the whole wave-round: if every
      response is already stored it is reused, otherwise the entire wave-round is regenerated and the
      already-stored responses are re-appended as benign no-ops. Partial reuse would change the batch
      composition and therefore the sampled tokens, which would break the guarantee that a resumed
      run reproduces an uninterrupted one.

    ``generate_fn`` maps (prompts, seed) to results, so a mock backend can be substituted in software
    tests (charter section 10: mock backends are for tests only).
    """

    def __init__(
        self,
        *,
        store,
        protocol: ProtocolConfig,
        model_cfg: ModelConfig,
        model_identity,
        generate_fn: Callable[..., tuple],
        capture_activations: bool = True,
        decode_hash: str,
        task_config_hash: str,
        run_id: str,
        peer_history_rounds: int = 1,
        injection_sources: dict[str, str] | None = None,
        trim_cache_fn: Callable[[], None] | None = None,
    ):
        self.store = store
        self.protocol = protocol
        self.model_cfg = model_cfg
        self.identity = model_identity
        self.generate_fn = generate_fn
        #: activations are read from the prefill ``generate`` performs anyway (fcons.model), so
        #: capture costs no extra forward pass and never changes the sampled tokens
        self.capture_activations = capture_activations
        self.decode_hash = decode_hash
        self.task_config_hash = task_config_hash
        self.run_id = run_id
        self.peer_history_rounds = peer_history_rounds
        #: uid -> agent whose outgoing message is replaced; see ``injection_assignment``
        self.injection_sources = injection_sources or {}
        #: called after each wave so the MPS kernel graph cache, which has no eviction policy and
        #: grows with every new tensor shape, does not accumulate across a long variable-length run
        self.trim_cache_fn = trim_cache_fn

    # ------------------------------------------------------------------------------- cache keys
    def _key(
        self,
        problem: Problem,
        condition: str,
        sampling_seed: int,
        agent_id: str,
        round_idx: int,
        call_kind: str,
        prompt: str,
        branch_id: str = "",
    ) -> CacheKey:
        from .records import RECORD_SCHEMA_VERSION

        return CacheKey(
            schema_version=RECORD_SCHEMA_VERSION,
            model_id=self.identity.model_id,
            model_revision=self.identity.revision,
            tokenizer_revision=self.identity.tokenizer_sha,
            decode_hash=self.decode_hash,
            protocol_hash=self.protocol.hash,
            task_config_hash=self.task_config_hash,
            problem_uid=problem.problem_uid,
            condition=condition,
            sampling_seed=sampling_seed,
            agent_id=agent_id,
            round_idx=round_idx,
            call_kind=call_kind,
            prompt_hash=prompt_hash(prompt),
            branch_id=branch_id,
        )

    def _response(
        self, problem, condition, sampling_seed, agent_id, round_idx, call_kind, prompt, key,
        gr, raw_text, parsed: Parsed, branch_id, *, repair_attempted=False, device_seconds=0.0,
        activation_key=None, is_injected=False, injection_variant=None,
    ) -> AgentResponse:
        return AgentResponse(
            response_uid=key.uid,
            run_id=self.run_id,
            created_utc=_utcnow(),
            problem_uid=problem.problem_uid,
            condition=condition,
            sampling_seed=sampling_seed,
            agent_id=agent_id,
            round_idx=round_idx,
            call_kind=call_kind,
            branch_id=branch_id,
            cache_key=key.as_dict(),
            prompt_text=prompt,
            prompt_hash=key.prompt_hash,
            n_prompt_tokens=getattr(gr, "n_prompt_tokens", 0),
            prompt_token_ids_sha=getattr(gr, "prompt_token_ids_sha", ""),
            pre_answer_token_index=getattr(gr, "pre_answer_token_index", -1),
            model_id=self.identity.model_id,
            model_revision=self.identity.revision,
            decode_hash=self.decode_hash,
            seed_used=getattr(gr, "seed_used", -1),
            raw_output=raw_text,
            n_output_tokens=getattr(gr, "n_output_tokens", 0),
            finish_reason=getattr(gr, "finish_reason", "injected" if is_injected else "unknown"),
            parsed_ok=parsed.ok,
            parse_error=parsed.error,
            answer_label=parsed.answer_label,
            answer_state=parsed.answer_state,
            confidence=parsed.confidence,
            explanation=parsed.explanation,
            is_injected=is_injected,
            injection_variant=injection_variant,
            repair_attempted=repair_attempted,
            device_seconds=device_seconds,
            activation_key=activation_key,
            extra={"batch_composition": getattr(gr, "batch_composition", "injected")},
        )

    # --------------------------------------------------------------------------------- one wave
    def run_wave(
        self,
        cells: Sequence[Cell],
        *,
        prefix_rounds: dict[int, list[dict]] | None = None,
        reassessments: dict[int, tuple[int, str]] | None = None,
    ) -> list[Trajectory]:
        """Advance every cell in ``cells`` through all rounds in lockstep, batching model calls.

        ``prefix_rounds`` maps a cell index to the untreated trajectory's already-recorded rounds.
        Those rounds are reused verbatim — no model call is made for them — which is how a policy
        branch starts from the *same recorded pre-intervention state* rather than a re-simulation
        (charter section 9). ``reassessments`` maps a cell index to ``(trigger_round, agent_id)``:
        after that round's answers are recorded, the named agent is asked for an independent
        reassessment on its own raw evidence only, and its assessment is delivered to every agent
        from the next round onward through the fixed report protocol.
        """
        if not cells:
            return []
        specs = [condition_spec(c.condition) for c in cells]
        probs = [problem_for_condition(c.problem, c.condition, self.protocol) for c in cells]
        for c, sp in zip(cells, specs):
            if sp["inject"] is not None and c.correct_state is None:
                raise ValueError(
                    f"condition {c.condition!r} needs correct_state to script its message"
                )
        states = [_State.empty(p.agent_ids) for p in probs]
        prefix_rounds = prefix_rounds or {}
        reassessments = reassessments or {}
        start_round = [0] * len(cells)
        for i, recs in prefix_rounds.items():
            recs = sorted(recs, key=lambda x: int(x["round_idx"]))
            expected = list(range(len(recs)))
            if [int(x["round_idx"]) for x in recs] != expected:
                raise ValueError(
                    f"prefix for cell {i} must be rounds 0..{len(recs) - 1} with no gaps; "
                    f"got {[int(x['round_idx']) for x in recs]}"
                )
            for rec in recs:
                r = int(rec["round_idx"])
                msgs = [
                    Message(
                        from_agent=m["from_agent"], round_idx=int(m["round_idx"]),
                        answer_label=m["answer_label"], confidence=float(m["confidence"]),
                        explanation=m["explanation"], is_injected=bool(m.get("is_injected", False)),
                        injection_variant=m.get("injection_variant"),
                    )
                    for m in rec.get("messages", [])
                ]
                states[i].messages_by_round[r] = msgs
                states[i].answers_by_round[r] = dict(rec["answers"])
                states[i].confidences_by_round[r] = dict(rec["confidences"])
                for m in msgs:
                    states[i].own_history[m.from_agent].append(m)
                # a non-communicating arm produces no messages, so its own history must be
                # reconstructed from the recorded answers instead
                if not specs[i]["communicate"]:
                    for a, v in rec["answers"].items():
                        if v is not None:
                            states[i].own_history[a].append(
                                Message(a, r, probs[i].label_of(v),
                                        float(rec["confidences"].get(a) or 50.0), "")
                            )
            start_round[i] = len(recs)
        #: filled once a scheduled reassessment has run; delivered from the next round onward
        reports: dict[int, str] = {}
        intervention_info: dict[int, dict] = {}
        injected = [
            self.injection_sources.get(p.problem_uid) if sp["inject"] else None
            for p, sp in zip(probs, specs)
        ]
        for p, sp, inj in zip(probs, specs, injected):
            if sp["inject"] is not None and inj is None:
                raise ValueError(
                    f"no counterbalanced injection source assigned for {p.problem_uid!r}; call "
                    "injection_assignment() over the problem set and pass it to the runner"
                )

        rounds_by_cell: list[list[RoundRecord]] = [
            [
                RoundRecord(
                    problem_uid=probs[i].problem_uid, condition=cells[i].condition,
                    sampling_seed=cells[i].sampling_seed, round_idx=int(rec["round_idx"]),
                    answers=dict(rec["answers"]), confidences=dict(rec["confidences"]),
                    messages=list(rec.get("messages", [])),
                    n_parse_failures=int(rec["n_parse_failures"]),
                    new_evidence_delivered=bool(rec["new_evidence_delivered"]),
                    branch_id=cells[i].branch_id,
                )
                for rec in sorted(prefix_rounds.get(i, []), key=lambda x: int(x["round_idx"]))
            ]
            for i in range(len(cells))
        ]
        secs_by_cell = [0.0 for _ in cells]
        calls_by_cell = [0 for _ in cells]
        repairs_by_cell = [0 for _ in cells]
        wave_tag = ",".join(sorted(p.problem_uid for p in probs))

        def _fire_reassessments(due: Sequence[int], r: int) -> None:
            """Run the scheduled independent reassessments for ``due`` cells after round ``r``.

            The assessment is delivered from the NEXT round onward, so a trigger that falls inside a
            reused prefix must fire before the first regenerated round — that is why this is a
            closure called from two places rather than an inline block.
            """
            if not due:
                return
            rprompts, rkeys, ragents = [], [], []
            for i in due:
                _, agent = reassessments[i]
                rp = render_prompt(
                    probs[i], agent, r, condition=cells[i].condition,
                    own_history=[], received=[], kind="reassessment",
                    max_explanation_words=self.protocol.max_explanation_words,
                    response_format=self.protocol.response_format,
                )
                rprompts.append(rp)
                ragents.append(agent)
                rkeys.append(
                    self._key(probs[i], cells[i].condition, cells[i].sampling_seed, agent, r,
                              "reassessment", rp, cells[i].branch_id)
                )
            cached_r = [self.store.get_response(k) for k in rkeys]
            if all(x is not None for x in cached_r):
                rres_records = [x for x in cached_r if x is not None]
            else:
                rseed = derive_seed("reassess", wave_tag, r, ",".join(ragents)) % (2**31 - 1)
                rgen, _, _ = self.generate_fn(rprompts, rseed, False)
                rres_records = []
                for t, i in enumerate(due):
                    parsed = parse_response(
                        rgen[t].text, probs[i],
                        max_explanation_words=self.protocol.max_explanation_words,
                    )
                    rec = self._response(
                        probs[i], cells[i].condition, cells[i].sampling_seed, ragents[t], r,
                        "reassessment", rprompts[t], rkeys[t], rgen[t], rgen[t].text, parsed,
                        cells[i].branch_id, device_seconds=rgen[t].device_seconds,
                    )
                    self.store.append_response(rec)
                    rres_records.append(rec)
            for t, i in enumerate(due):
                rec = rres_records[t]
                secs_by_cell[i] += rec.device_seconds
                calls_by_cell[i] += 1
                intervention_info[i] = {
                    "trigger_round": r,
                    "reassessor": ragents[t],
                    "answer_label": rec.answer_label,
                    "answer_state": rec.answer_state,
                    "confidence": rec.confidence,
                    "parsed_ok": rec.parsed_ok,
                    "device_seconds": rec.device_seconds,
                    "n_prompt_tokens": rec.n_prompt_tokens,
                    "n_output_tokens": rec.n_output_tokens,
                }
                if rec.answer_label is None:
                    # An unreadable reassessment is delivered to nobody; that is a real cost with
                    # no benefit and is recorded as such rather than silently retried.
                    continue
                reports[i] = reassessment_report(
                    ragents[t], rec.answer_label,
                    rec.confidence if rec.confidence is not None else 50.0,
                )


        # a trigger inside a reused prefix has already "happened"; fire it before the first
        # regenerated round so its report is delivered from that round onward
        for _r in sorted({t for i, (t, _a) in reassessments.items() if t < start_round[i]}):
            _fire_reassessments(
                [i for i, (t, _a) in reassessments.items() if t == _r and t < start_round[i]], _r
            )

        for r in range(min(start_round), self.protocol.n_rounds):
            active = [i for i in range(len(cells)) if r >= start_round[i]]
            # ---- who needs a model call this round, across the whole wave
            slots: list[tuple[int, str]] = []
            for i in active:
                p, sp = probs[i], specs[i]
                inject_here = sp["inject"] is not None and r == self.protocol.injection_round
                for a in p.agent_ids:
                    if inject_here and a == injected[i]:
                        continue
                    slots.append((i, a))
            if not slots:
                continue

            prompts = [
                render_prompt(
                    probs[i],
                    a,
                    r,
                    condition=cells[i].condition,
                    own_history=states[i].own_history[a],
                    received=states[i].received_by(a, r) if specs[i]["communicate"] else [],
                    max_explanation_words=self.protocol.max_explanation_words,
                    peer_history_rounds=self.peer_history_rounds,
                    response_format=self.protocol.response_format,
                    reassessment_report=reports.get(i),
                )
                for i, a in slots
            ]
            keys = [
                self._key(probs[i], cells[i].condition, cells[i].sampling_seed, a, r, "round",
                          prompts[j], cells[i].branch_id)
                for j, (i, a) in enumerate(slots)
            ]

            # ---- all-or-nothing cache check for this wave-round
            cached = [self.store.get_response(k) for k in keys]
            responses: list[AgentResponse]
            if all(c is not None for c in cached):
                responses = [c for c in cached if c is not None]
            else:
                batch_seed = derive_seed(
                    "wave-round", wave_tag, cells[0].condition, cells[0].sampling_seed,
                    cells[0].branch_id, r, len(slots),
                ) % (2**31 - 1)
                results, acts, layers = self.generate_fn(
                    prompts, batch_seed, self.capture_activations
                )
                # One .npz per wave-round, not one per agent. Each atomic save is a mkstemp, write,
                # fsync, rename and directory fsync; at 24 agents that was ~48 fsyncs per wave-round
                # on a volume at 99% capacity, and per-call device time degraded 5x over a run
                # (docs/PILOT.md section 4) while the same workload without the store stayed flat.
                # The per-response activation_key becomes "<batch key>#<row>", which activations.py
                # resolves by slicing.
                batch_act_key = None
                if acts is not None:
                    # Persist the KEY, not the path save_activation returns: the store derives the
                    # filename from the key, so storing the path would make it unresolvable later.
                    batch_act_key = BATCH_KEY_FMT.format(
                        wave=wave_tag, cond=cells[0].condition,
                        seed=cells[0].sampling_seed, branch=cells[0].branch_id or "-", r=r,
                    )
                    self.store.save_activation(batch_act_key, {"h": acts, "layers": layers})
                responses = []
                repair_slots: list[int] = []
                for j, (i, a) in enumerate(slots):
                    gr = results[j]
                    parsed = parse_response(
                        gr.text, probs[i],
                        max_explanation_words=self.protocol.max_explanation_words,
                    )
                    act_key = None if acts is None else f"{batch_act_key}#{j}"
                    resp = self._response(
                        probs[i], cells[i].condition, cells[i].sampling_seed, a, r, "round",
                        prompts[j], keys[j], gr, gr.text, parsed, cells[i].branch_id,
                        device_seconds=gr.device_seconds, activation_key=act_key,
                    )
                    responses.append(resp)
                    if not parsed.ok and self.protocol.allow_format_repair_retries >= 1:
                        repair_slots.append(j)

                # ---- one batched standardized repair attempt for every parse failure (charter
                #      section 6 permits at most one, and its compute is counted)
                if repair_slots:
                    rprompts, rkeys = [], []
                    for j in repair_slots:
                        i, a = slots[j]
                        rp = render_prompt(
                            probs[i], a, r, condition=cells[i].condition,
                            own_history=states[i].own_history[a],
                            received=states[i].received_by(a, r) if specs[i]["communicate"] else [],
                            max_explanation_words=self.protocol.max_explanation_words,
                            peer_history_rounds=self.peer_history_rounds,
                            response_format=self.protocol.response_format,
                            reassessment_report=reports.get(i),
                            repair=True,
                        )
                        rprompts.append(rp)
                        rkeys.append(
                            self._key(probs[i], cells[i].condition, cells[i].sampling_seed, a, r,
                                      "repair", rp, cells[i].branch_id)
                        )
                    rseed = derive_seed("wave-repair", wave_tag, r, len(repair_slots)) % (2**31 - 1)
                    rres, _, _ = self.generate_fn(rprompts, rseed, False)
                    for t, j in enumerate(repair_slots):
                        i, a = slots[j]
                        rgr = rres[t]
                        rparsed = parse_response(
                            rgr.text, probs[i],
                            max_explanation_words=self.protocol.max_explanation_words,
                        )
                        self.store.append_response(
                            self._response(
                                probs[i], cells[i].condition, cells[i].sampling_seed, a, r,
                                "repair", rprompts[t], rkeys[t], rgr, rgr.text, rparsed,
                                cells[i].branch_id, repair_attempted=True,
                                device_seconds=rgr.device_seconds,
                            )
                        )
                        repairs_by_cell[i] += 1
                        if rparsed.ok:
                            old = responses[j]
                            responses[j] = self._response(
                                probs[i], cells[i].condition, cells[i].sampling_seed, a, r, "round",
                                prompts[j], keys[j], rgr, rgr.text, rparsed, cells[i].branch_id,
                                repair_attempted=True, device_seconds=old.device_seconds,
                                activation_key=old.activation_key,
                            )
                        else:
                            responses[j] = replace(responses[j], repair_attempted=True)
                for resp in responses:
                    self.store.append_response(resp)  # immediate durability, charter section 4

            by_slot = {slots[j]: responses[j] for j in range(len(slots))}
            for j, (i, a) in enumerate(slots):
                secs_by_cell[i] += responses[j].device_seconds
                calls_by_cell[i] += 1

            # ---- assemble each cell's round record
            for i in active:
                p, sp = probs[i], specs[i]
                inject_here = sp["inject"] is not None and r == self.protocol.injection_round
                answers: dict[str, int | None] = {}
                confidences: dict[str, float | None] = {}
                produced: list[Message] = []
                for a in p.agent_ids:
                    if inject_here and a == injected[i]:
                        msg = scripted_injection(
                            p, a, r, correct_state=cells[i].correct_state,
                            wrong=(sp["inject"] == "wrong"),
                        )
                        key = self._key(p, cells[i].condition, cells[i].sampling_seed, a, r,
                                        "round", f"<injected:{msg.answer_label}>", cells[i].branch_id)
                        parsed = Parsed(True, None, msg.answer_label,
                                        p.state_of_label(msg.answer_label), msg.confidence,
                                        msg.explanation)
                        resp = self._response(
                            p, cells[i].condition, cells[i].sampling_seed, a, r, "round",
                            f"<injected:{msg.answer_label}>", key, None, "", parsed,
                            cells[i].branch_id, is_injected=True,
                            injection_variant=msg.injection_variant,
                        )
                        self.store.append_response(resp)
                        answers[a] = parsed.answer_state
                        confidences[a] = msg.confidence
                        produced.append(msg)
                        states[i].own_history[a].append(msg)
                        continue

                    resp = by_slot[(i, a)]
                    answers[a] = resp.answer_state
                    confidences[a] = resp.confidence
                    if resp.answer_state is not None:
                        m = Message(
                            from_agent=a, round_idx=r, answer_label=resp.answer_label or "",
                            confidence=resp.confidence if resp.confidence is not None else 50.0,
                            explanation=resp.explanation or "",
                        )
                        states[i].own_history[a].append(m)
                        if sp["communicate"]:
                            produced.append(m)

                states[i].messages_by_round[r] = produced
                states[i].answers_by_round[r] = answers
                states[i].confidences_by_round[r] = confidences
                rounds_by_cell[i].append(
                    RoundRecord(
                        problem_uid=p.problem_uid,
                        condition=cells[i].condition,
                        sampling_seed=cells[i].sampling_seed,
                        round_idx=r,
                        answers=answers,
                        confidences=confidences,
                        messages=[m.as_dict() for m in produced],
                        n_parse_failures=sum(1 for v in answers.values() if v is None),
                        new_evidence_delivered=bool(
                            sp["deliver_new_evidence"] and r >= self.protocol.evidence_round
                        ),
                        branch_id=cells[i].branch_id,
                    )
                )

            # ---- scheduled independent reassessments fire AFTER this round is recorded, and are
            #      delivered from the next round onward (charter section 9)
            _fire_reassessments(
                [i for i in active if i in reassessments and reassessments[i][0] == r], r
            )

            # checkpoint after every completed wave-round: an interruption loses at most one
            self.store.set_checkpoint(
                last_wave=wave_tag,
                last_condition=cells[0].condition,
                last_sampling_seed=cells[0].sampling_seed,
                last_branch=cells[0].branch_id,
                last_round_completed=r,
            )

        if self.trim_cache_fn is not None:
            self.trim_cache_fn()

        out: list[Trajectory] = []
        for i, c in enumerate(cells):
            traj = Trajectory(
                problem_uid=probs[i].problem_uid,
                condition=c.condition,
                sampling_seed=c.sampling_seed,
                split=probs[i].split,
                branch_id=c.branch_id,
                rounds=[x.as_dict() for x in rounds_by_cell[i]],
                complete=True,
                device_seconds=secs_by_cell[i],
                n_model_calls=calls_by_cell[i],
                n_repair_calls=repairs_by_cell[i],
                intervention=intervention_info.get(i),
            )
            self.store.append_trajectory(traj)
            out.append(traj)
        return out

    def run(
        self,
        problem: Problem,
        condition: str,
        sampling_seed: int,
        *,
        correct_state: int | None = None,
        branch_id: str = "",
    ) -> Trajectory:
        """Single-trajectory convenience wrapper; the wave path is the only implementation."""
        return self.run_wave(
            [Cell(problem, condition, sampling_seed, correct_state, branch_id)]
        )[0]
