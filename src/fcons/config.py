"""Frozen configuration objects and canonical hashing.

Every experiment artifact records the hash of the exact configuration that produced it, so two
different configurations can never silently share a cache entry (charter §10). Hashes are computed
from canonical JSON (sorted keys, no whitespace), which makes them stable across sessions.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping


# --------------------------------------------------------------------------------------- hashing
def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, compact separators, dataclasses expanded."""

    def conv(o: Any) -> Any:
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return {k: conv(v) for k, v in dataclasses.asdict(o).items()}
        if isinstance(o, Mapping):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, float):
            # repr keeps full precision and round-trips; json's float repr is the same in py3.1+
            return float(repr(o))
        return o

    return json.dumps(conv(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hash(obj: Any, length: int = 16) -> str:
    return hashlib.blake2b(canonical_json(obj).encode("utf-8"), digest_size=32).hexdigest()[:length]


# ------------------------------------------------------------------------------------ task config
@dataclass(frozen=True)
class TaskDifficulty:
    """One difficulty preset. Reliabilities are P(observation points to the true state | state).

    ``private_reliabilities`` is a pool sampled WITHOUT replacement per agent, which guarantees an
    agent's own observations never cancel to an exact log-odds tie.
    """

    difficulty_id: str
    n_agents: int = 6
    k_private: int = 2
    private_reliabilities: tuple[float, ...] = (0.60, 0.70, 0.80)
    m_new_evidence: int = 3
    new_evidence_reliabilities: tuple[float, ...] = (0.70, 0.75, 0.80)
    comprehension_control: bool = False

    def __post_init__(self) -> None:
        if self.k_private > len(self.private_reliabilities):
            raise ValueError(
                f"{self.difficulty_id}: k_private={self.k_private} exceeds the reliability pool "
                f"size {len(self.private_reliabilities)}; sampling without replacement is required "
                "so an agent's own evidence cannot cancel to an exact tie"
            )
        if self.m_new_evidence > len(self.new_evidence_reliabilities):
            raise ValueError(f"{self.difficulty_id}: m_new_evidence exceeds its reliability pool")
        for r in tuple(self.private_reliabilities) + tuple(self.new_evidence_reliabilities):
            if not (0.5 < r < 1.0):
                raise ValueError(f"{self.difficulty_id}: reliability {r} must lie in (0.5, 1.0)")
        if self.n_agents < 2:
            raise ValueError("n_agents must be >= 2")


#: Candidate presets. The pilot selects one main preset; at most two documented revisions are
#: allowed (charter §11). ``CTRL_EASY`` is the comprehension control, always mixed in at a declared
#: rate and never used for the main analysis.
DIFFICULTY_PRESETS: dict[str, TaskDifficulty] = {
    "D1_weak": TaskDifficulty("D1_weak", k_private=2, private_reliabilities=(0.60, 0.70, 0.80)),
    "D2_mid": TaskDifficulty("D2_mid", k_private=3, private_reliabilities=(0.60, 0.65, 0.70, 0.75, 0.80)),
    "D3_strong": TaskDifficulty("D3_strong", k_private=3, private_reliabilities=(0.70, 0.80, 0.85, 0.90)),
    "CTRL_EASY": TaskDifficulty(
        "CTRL_EASY",
        k_private=3,
        private_reliabilities=(0.90, 0.92, 0.95),
        m_new_evidence=3,
        new_evidence_reliabilities=(0.90, 0.92, 0.95),
        comprehension_control=True,
    ),
}


@dataclass(frozen=True)
class TaskConfig:
    """Everything that determines the generated problem set."""

    task_version: str = "v1"
    difficulty_id: str = "D2_mid"   # selected by pilot revision 2 (D-012)
    n_problems: int = 200
    control_fraction: float = 0.10  # share of problems that are comprehension controls
    #: (label_for_state_0, label_for_state_1) pairs; the *assignment* is randomized per problem,
    #: so a given surface label is correct half the time by construction (charter §5).
    label_pairs: tuple[tuple[str, str], ...] = (("TYPE-K", "TYPE-M"), ("CLASS-R", "CLASS-V"))
    #: Wording templates; ``held_out_template_id`` is reserved for the generalization check (§8).
    template_ids: tuple[str, ...] = ("T1_survey", "T2_relay")
    held_out_template_id: str = "T2_relay"
    #: share of problems rendered with the held-out template (generalization check, charter §8);
    #: the main analysis uses only the non-held-out template(s)
    held_out_template_fraction: float = 0.20
    split_fractions: tuple[float, float, float] = (0.50, 0.25, 0.25)  # train / val / test
    split_salt: str = "fcons-split-v1"
    generation_seed: int = 20260915

    def __post_init__(self) -> None:
        if abs(sum(self.split_fractions) - 1.0) > 1e-9:
            raise ValueError("split_fractions must sum to 1")
        if not 0.0 <= self.control_fraction < 0.5:
            raise ValueError("control_fraction must lie in [0, 0.5)")
        if self.held_out_template_id not in self.template_ids:
            raise ValueError("held_out_template_id must be one of template_ids")
        if not 0.0 <= self.held_out_template_fraction < 0.5:
            raise ValueError("held_out_template_fraction must lie in [0, 0.5)")
        if self.difficulty_id not in DIFFICULTY_PRESETS:
            raise ValueError(f"unknown difficulty_id {self.difficulty_id!r}")

    @property
    def difficulty(self) -> TaskDifficulty:
        return DIFFICULTY_PRESETS[self.difficulty_id]

    @property
    def hash(self) -> str:
        return config_hash(self)


# -------------------------------------------------------------------------------- protocol config
@dataclass(frozen=True)
class ProtocolConfig:
    """Round structure and peer-message conditions (charter §6)."""

    protocol_version: str = "v1"
    n_agents: int = 6
    topology: str = "fully_connected"
    n_independent_rounds: int = 1     # round 0: independent decision, no peer messages
    n_pre_evidence_peer_rounds: int = 2
    n_post_evidence_rounds: int = 3
    #: round index at which the new observations are delivered to every agent
    evidence_round: int = 3
    #: round at which a scripted peer message replaces one agent's outgoing message
    injection_round: int = 1
    max_explanation_words: int = 30
    #: adopted by pilot revision 2: the word-bounded explanation precedes the answer, which
    #: eliminated the evidence-inversion failure entirely at no extra token cost (D-012)
    response_format: str = "reason_first"
    #: how many prior rounds of peer reports an agent sees (1 = the most recent round only), which
    #: keeps prompt length roughly constant across rounds and therefore keeps the captured
    #: pre-answer position comparable across rounds
    peer_history_rounds: int = 1
    max_new_tokens: int = 96
    allow_format_repair_retries: int = 1  # charter §6: at most one, and its compute is counted

    @property
    def n_rounds(self) -> int:
        return (
            self.n_independent_rounds
            + self.n_pre_evidence_peer_rounds
            + self.n_post_evidence_rounds
        )

    def __post_init__(self) -> None:
        expected = self.n_independent_rounds + self.n_pre_evidence_peer_rounds
        if self.evidence_round != expected:
            raise ValueError(
                f"evidence_round must be {expected} (immediately after the pre-evidence peer "
                f"rounds), got {self.evidence_round}"
            )
        if not (self.n_independent_rounds <= self.injection_round < self.evidence_round):
            raise ValueError(
                "injection_round must fall inside the pre-evidence peer rounds so that the "
                "injected message can influence the pre-evidence consensus"
            )
        if self.allow_format_repair_retries > 1:
            raise ValueError("charter §6 permits at most one standardized format-repair retry")

    @property
    def hash(self) -> str:
        return config_hash(self)


#: The three peer-message conditions (charter §6) plus the two no-communication baselines (§7).
CONDITIONS: tuple[str, ...] = (
    "ordinary",              # peer discussion, no injected message
    "inject_wrong",          # one confidently INCORRECT scripted message at injection_round
    "inject_right",          # matched confidently CORRECT scripted message (control)
    "independent_vote",      # no communication at all
    "independent_update",    # no communication, but same sensor evidence + chance to reconsider
)

COMMUNICATING_CONDITIONS: tuple[str, ...] = ("ordinary", "inject_wrong", "inject_right")


@dataclass(frozen=True)
class ModelConfig:
    """Frozen model identity and decoding settings. Pinned revision is mandatory (charter §8)."""

    model_id: str = "Qwen/Qwen3-4B"
    #: resolved commit sha — MUST be set before any recorded run (charter §8).
    #: Verified 2026-09-15 from the HF API; see lit/evidence/qwen3_model_card.md §2.
    revision: str | None = "1cfa9a7208912126459214e8b04321603b3df60c"
    torch_dtype: str = "bfloat16"
    device: str = "mps"
    attn_implementation: str = "sdpa"
    enable_thinking: bool = False     # charter §6: start with non-thinking generation
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_new_tokens: int = 96
    #: layers for activation capture, resolved against the model's depth at load time (§8)
    activation_layer_fractions: tuple[float, ...] = (0.25, 0.50, 0.70, 0.90)
    weights_sha256: str | None = None

    @property
    def hash(self) -> str:
        return config_hash(self)


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    task: TaskConfig = field(default_factory=TaskConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    conditions: tuple[str, ...] = COMMUNICATING_CONDITIONS
    sampling_seeds: tuple[int, ...] = (0,)
    capture_activations: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if self.task.difficulty.n_agents != self.protocol.n_agents:
            raise ValueError("task difficulty and protocol disagree on n_agents")
        unknown = set(self.conditions) - set(CONDITIONS)
        if unknown:
            raise ValueError(f"unknown conditions: {sorted(unknown)}")

    @property
    def hash(self) -> str:
        return config_hash(self)

    def to_json(self) -> str:
        return canonical_json(self)
