"""Canonical records written by the experiment runner.

These dataclasses are the contract between the runner, the store, the metrics code and the analysis.
Charter §4 requires that every completed model response be saved immediately with its complete
prompt, tokenization metadata, sampled output, parsed response, seed and run metadata, so a session
interruption cannot erase nearly-completed work.

Nothing here contains the hidden state or any correctness field. Correctness is computed later by
joining on ``problem_uid`` against the separately-stored truth file. That join is the only place the
answer enters, which keeps the runner and its logs leakage-free by construction.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from .config import config_hash

#: Bump when a record's meaning changes in a way that invalidates cached responses.
RECORD_SCHEMA_VERSION = 1


def _d(obj: Any) -> dict:
    return dataclasses.asdict(obj)


@dataclass(frozen=True)
class CacheKey:
    """Everything that must differ for two responses to be different work (charter §10).

    Two calls with identical cache keys are the same work and must not be recomputed. Two calls that
    differ in *any* field below must never share a cached result.
    """

    schema_version: int
    model_id: str
    model_revision: str
    tokenizer_revision: str
    decode_hash: str          # hash of the decoding configuration
    protocol_hash: str
    task_config_hash: str
    problem_uid: str
    condition: str
    sampling_seed: int
    agent_id: str
    round_idx: int
    call_kind: str            # "round" | "reassessment" | "repair"
    prompt_hash: str          # hash of the exact rendered prompt text
    branch_id: str = ""       # policy branch, for intervention experiments

    @property
    def uid(self) -> str:
        return config_hash(self, length=24)

    def as_dict(self) -> dict:
        return _d(self)


@dataclass(frozen=True)
class Message:
    """A message visible to peers. Carries only answer, confidence and a short explanation (§6)."""

    from_agent: str
    round_idx: int
    answer_label: str
    confidence: float
    explanation: str
    is_injected: bool = False
    #: for injected messages: which scripted variant was used, for counterbalance accounting
    injection_variant: str | None = None

    def as_dict(self) -> dict:
        return _d(self)


@dataclass(frozen=True)
class AgentResponse:
    """One completed model call (or one scripted injected message), saved immediately."""

    response_uid: str
    run_id: str
    created_utc: str

    # ---- identity
    problem_uid: str
    condition: str
    sampling_seed: int
    agent_id: str
    round_idx: int
    call_kind: str
    branch_id: str
    cache_key: dict

    # ---- prompt and tokenization metadata
    prompt_text: str
    prompt_hash: str
    n_prompt_tokens: int
    prompt_token_ids_sha: str
    #: index of the token whose hidden state is captured: the last non-padding prompt token, i.e.
    #: the position immediately BEFORE any answer or explanation token is generated (charter §8)
    pre_answer_token_index: int

    # ---- model identity and decoding
    model_id: str
    model_revision: str
    decode_hash: str
    seed_used: int

    # ---- output
    raw_output: str
    n_output_tokens: int
    finish_reason: str

    # ---- parsed structured response
    parsed_ok: bool
    parse_error: str | None
    answer_label: str | None
    answer_state: int | None      # latent state implied by the label, via the problem's label map
    confidence: float | None
    explanation: str | None

    # ---- provenance and cost
    is_injected: bool = False
    injection_variant: str | None = None
    repair_attempted: bool = False
    device_seconds: float = 0.0
    activation_key: str | None = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return _d(self)

    @staticmethod
    def from_dict(d: dict) -> "AgentResponse":
        known = {f.name for f in dataclasses.fields(AgentResponse)}
        return AgentResponse(**{k: v for k, v in d.items() if k in known})


@dataclass(frozen=True)
class RoundRecord:
    """The completed state of one synchronous round for one trajectory."""

    problem_uid: str
    condition: str
    sampling_seed: int
    round_idx: int
    #: agent_id -> latent state answered (None if unparsed after the permitted repair)
    answers: dict[str, int | None]
    confidences: dict[str, float | None]
    #: messages produced in this round and visible to peers in later rounds
    messages: list[dict]
    n_parse_failures: int
    new_evidence_delivered: bool
    branch_id: str = ""

    def as_dict(self) -> dict:
        return _d(self)


@dataclass(frozen=True)
class Trajectory:
    """One problem under one condition and one sampling seed, across all rounds."""

    problem_uid: str
    condition: str
    sampling_seed: int
    split: str
    branch_id: str
    rounds: list[dict]
    complete: bool
    device_seconds: float
    n_model_calls: int
    n_repair_calls: int
    intervention: dict | None = None

    def as_dict(self) -> dict:
        return _d(self)
