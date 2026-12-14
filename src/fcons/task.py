"""Task generation: hidden binary state, conditionally independent private observations.

Design commitments (charter §5):

* The hidden state is **balanced by construction**, not just in expectation.
* Private observations are **conditionally independent given the state**, each with an explicitly
  specified reliability, a source identifier, a value and a delivery time.
* The mapping from latent state to the *displayed* answer label is randomized (in fact exactly
  counterbalanced), as are the display order, wording template and label pair. A surface label is
  therefore correct exactly half the time by construction.
* ``Problem`` — the object the runner and the prompt builder see — **does not contain the hidden
  state**. The hidden state lives only in ``ProblemTruth``, which is stored in a separate file that
  ``fcons.prompts`` never imports. ``tests/test_leakage.py`` enforces this.
* Observation values are stored in *latent* space (which state the reading points to). They are
  rendered to the agent only through the problem's label mapping, so the stored value is meaningless
  to anyone who does not already know the mapping.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import numpy as np

from .config import DIFFICULTY_PRESETS, TaskConfig, config_hash
from .rng import rng, stable_unit_interval

#: Source-identifier alphabet. Codes are drawn from a per-problem shuffled pool so that an agent
#: cannot infer how many observations exist elsewhere from the shape of its own identifiers.
_SOURCE_LETTERS = "BCDFGHJKLMNPQRSTVWXZ"

SPLITS: tuple[str, ...] = ("train", "val", "test")

#: Sentinel delivery round meaning "generated but not yet bound to a protocol". Any round index is
#: below it, so an unbound observation is never visible to an agent (see ``bind_protocol``).
UNBOUND_ROUND: int = 2**31 - 1


@dataclass(frozen=True)
class Observation:
    """One sensor reading.

    ``points_to`` is in LATENT state space (0 or 1) — never rendered directly.
    ``reliability`` is P(points_to == hidden_state), strictly between 0.5 and 1.
    ``delivery_round`` is the first round in which the owner may use it.
    ``owner`` is an agent id, or ``"broadcast"`` for evidence delivered to everyone.
    """

    source_id: str
    points_to: int
    reliability: float
    delivery_round: int
    owner: str
    kind: str  # "private" | "new_evidence"

    def __post_init__(self) -> None:
        if self.points_to not in (0, 1):
            raise ValueError(f"points_to must be 0 or 1, got {self.points_to!r}")
        if not (0.5 < float(self.reliability) < 1.0):
            raise ValueError(f"reliability must lie in (0.5, 1.0), got {self.reliability!r}")
        if self.delivery_round < 0:
            raise ValueError("delivery_round must be >= 0")
        if self.kind not in ("private", "new_evidence"):
            raise ValueError(f"unknown observation kind {self.kind!r}")

    def as_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "points_to": int(self.points_to),
            "reliability": float(self.reliability),
            "delivery_round": int(self.delivery_round),
            "owner": self.owner,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class Problem:
    """Everything needed to RUN a problem. Contains no hidden state and no correctness information."""

    problem_uid: str
    task_config_hash: str
    difficulty_id: str
    is_control: bool
    split: str
    template_id: str
    #: label_map[latent_state] -> displayed label. Randomized/counterbalanced per problem.
    label_map: tuple[str, str]
    #: order in which the two labels are presented to the agent, as latent-state indices
    display_order: tuple[int, int]
    agent_ids: tuple[str, ...]
    private: dict[str, tuple[Observation, ...]]
    new_evidence: tuple[Observation, ...]
    evidence_round: int

    def label_of(self, latent_state: int) -> str:
        return self.label_map[latent_state]

    def state_of_label(self, label: str) -> int | None:
        for s, lab in enumerate(self.label_map):
            if lab == label:
                return s
        return None

    @property
    def displayed_labels(self) -> tuple[str, ...]:
        return tuple(self.label_map[s] for s in self.display_order)

    def observations_for(self, agent_id: str, up_to_round: int) -> tuple[Observation, ...]:
        """Raw observations this agent is permitted to have used by ``up_to_round`` (inclusive).

        This is the *only* sanctioned way to ask what evidence an agent holds. It never returns
        another agent's private observations.
        """
        if agent_id not in self.private:
            raise KeyError(f"unknown agent {agent_id!r}")
        out = [o for o in self.private[agent_id] if o.delivery_round <= up_to_round]
        out += [o for o in self.new_evidence if o.delivery_round <= up_to_round]
        return tuple(out)

    def all_observations(self) -> tuple[Observation, ...]:
        """Every generated observation. Evaluator-side only (information-rich comparator, §5)."""
        out: list[Observation] = []
        for a in self.agent_ids:
            out.extend(self.private[a])
        out.extend(self.new_evidence)
        return tuple(out)

    def as_dict(self) -> dict:
        return {
            "problem_uid": self.problem_uid,
            "task_config_hash": self.task_config_hash,
            "difficulty_id": self.difficulty_id,
            "is_control": self.is_control,
            "split": self.split,
            "template_id": self.template_id,
            "label_map": list(self.label_map),
            "display_order": list(self.display_order),
            "agent_ids": list(self.agent_ids),
            "private": {a: [o.as_dict() for o in obs] for a, obs in self.private.items()},
            "new_evidence": [o.as_dict() for o in self.new_evidence],
            "evidence_round": self.evidence_round,
        }

    @staticmethod
    def from_dict(d: dict) -> "Problem":
        return Problem(
            problem_uid=d["problem_uid"],
            task_config_hash=d["task_config_hash"],
            difficulty_id=d["difficulty_id"],
            is_control=bool(d["is_control"]),
            split=d["split"],
            template_id=d["template_id"],
            label_map=tuple(d["label_map"]),  # type: ignore[arg-type]
            display_order=tuple(d["display_order"]),  # type: ignore[arg-type]
            agent_ids=tuple(d["agent_ids"]),
            private={a: tuple(Observation(**o) for o in obs) for a, obs in d["private"].items()},
            new_evidence=tuple(Observation(**o) for o in d["new_evidence"]),
            evidence_round=int(d["evidence_round"]),
        )


@dataclass(frozen=True)
class ProblemTruth:
    """Evaluator-only record. Stored separately from ``Problem``; never reaches a prompt."""

    problem_uid: str
    hidden_state: int
    #: descriptive strata computed from the generator's own variables, for analysis and for
    #: reporting how often each evidence configuration occurred. NOT used to select problems.
    strata: dict[str, bool | float | int | str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "problem_uid": self.problem_uid,
            "hidden_state": int(self.hidden_state),
            "strata": dict(self.strata),
        }

    @staticmethod
    def from_dict(d: dict) -> "ProblemTruth":
        return ProblemTruth(d["problem_uid"], int(d["hidden_state"]), dict(d.get("strata", {})))


# ------------------------------------------------------------------------------------- generation
def _source_codes(n: int, gen: np.random.Generator) -> list[str]:
    """``n`` distinct readable codes drawn from a shuffled pool (no ordering information)."""
    pool = [f"{a}-{d:02d}" for a in _SOURCE_LETTERS for d in range(10, 100)]
    if n > len(pool):
        raise ValueError("source-code pool exhausted")
    idx = gen.choice(len(pool), size=n, replace=False)
    return [pool[i] for i in idx]


def _draw_points_to(hidden_state: int, reliability: float, gen: np.random.Generator) -> int:
    """A reading that equals the hidden state with probability ``reliability``."""
    return int(hidden_state) if gen.random() < reliability else int(1 - hidden_state)


def _assign_splits(uids: Sequence[str], cfg: TaskConfig) -> dict[str, str]:
    """Exact-size split assignment, deterministic in the uid and the salt.

    Ranking by a stable hash gives both determinism and exactly the declared split sizes. The
    assignment is written into each ``Problem`` at generation time and is never recomputed, so the
    test split cannot silently move when the problem count changes (charter §7).
    """
    ranked = sorted(uids, key=lambda u: stable_unit_interval(cfg.split_salt, u))
    n = len(ranked)
    n_train = int(round(cfg.split_fractions[0] * n))
    n_val = int(round(cfg.split_fractions[1] * n))
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    out: dict[str, str] = {}
    for i, u in enumerate(ranked):
        out[u] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


def _balanced_levels(m: int, n_levels: int, gen: np.random.Generator) -> list[int]:
    """``m`` level indices, exactly balanced up to a remainder of one, in random order."""
    base = [i % n_levels for i in range(m)]
    gen.shuffle(base)
    return [int(x) for x in base]


def _balanced_flags(m: int, n_true: int, gen: np.random.Generator) -> list[bool]:
    """``m`` booleans with exactly ``n_true`` true values, in random order."""
    base = [i < n_true for i in range(m)]
    gen.shuffle(base)
    return [bool(x) for x in base]


def generate_problem_set(cfg: TaskConfig) -> tuple[list[Problem], dict[str, ProblemTruth]]:
    """Generate the full problem set with balanced state and counterbalanced surface factors.

    Every surface factor (hidden state, label mapping, display order, wording template, label pair)
    is assigned by an independently permuted balanced block *within each (split, is_control) cell*,
    so each factor's marginal counts differ by at most one inside every cell. Exact joint balance
    across all five factors would require cell sizes divisible by 32 and is not attempted; the
    factors are assigned independently instead, which is what removes the confound we care about.
    """
    cfg_hash = cfg.hash
    n = cfg.n_problems
    uids = [f"{cfg.task_version}-{cfg_hash[:8]}-{i:05d}" for i in range(n)]

    # ---- comprehension controls: a deterministic subset of exactly the declared size
    n_ctrl = int(round(cfg.control_fraction * n))
    ctrl_flags = _balanced_flags(n, n_ctrl, rng("control-assign", cfg_hash, n, n_ctrl))
    ctrl_idx = {i for i, f in enumerate(ctrl_flags) if f}

    split_of = _assign_splits(uids, cfg)

    cells: dict[tuple[str, bool], list[int]] = {}
    for i, u in enumerate(uids):
        cells.setdefault((split_of[u], i in ctrl_idx), []).append(i)

    main_templates = tuple(t for t in cfg.template_ids if t != cfg.held_out_template_id)
    if not main_templates:
        raise ValueError("at least one wording template must not be held out")

    problems: list[Problem] = []
    truths: dict[str, ProblemTruth] = {}

    for (split, is_control), idxs in sorted(cells.items()):
        m = len(idxs)
        key = (cfg_hash, split, is_control)
        states = _balanced_levels(m, 2, rng("cb-state", *key))
        flips = _balanced_levels(m, 2, rng("cb-flip", *key))
        firsts = _balanced_levels(m, 2, rng("cb-first", *key))
        pairs = _balanced_levels(m, len(cfg.label_pairs), rng("cb-pair", *key))
        n_heldout = int(round(cfg.held_out_template_fraction * m))
        heldout = _balanced_flags(m, n_heldout, rng("cb-heldout", *key))
        main_tpl = _balanced_levels(m, len(main_templates), rng("cb-tpl", *key))

        diff = DIFFICULTY_PRESETS["CTRL_EASY"] if is_control else cfg.difficulty

        for pos, i in enumerate(idxs):
            uid = uids[i]
            hidden_state = states[pos]
            pair = cfg.label_pairs[pairs[pos]]
            label_map = (pair[0], pair[1]) if flips[pos] == 0 else (pair[1], pair[0])
            display_order = (0, 1) if firsts[pos] == 0 else (1, 0)
            template_id = (
                cfg.held_out_template_id if heldout[pos] else main_templates[main_tpl[pos]]
            )

            gen = rng("problem", cfg_hash, uid, cfg.generation_seed)
            agent_ids = tuple(f"A{k + 1}" for k in range(diff.n_agents))
            codes = _source_codes(diff.n_agents * diff.k_private + diff.m_new_evidence, gen)

            private: dict[str, tuple[Observation, ...]] = {}
            c = 0
            for a in agent_ids:
                rels = gen.choice(
                    np.asarray(diff.private_reliabilities, dtype=float),
                    size=diff.k_private,
                    replace=False,
                )
                obs = []
                for r in rels:
                    obs.append(
                        Observation(
                            source_id=codes[c],
                            points_to=_draw_points_to(hidden_state, float(r), gen),
                            reliability=float(r),
                            delivery_round=0,
                            owner=a,
                            kind="private",
                        )
                    )
                    c += 1
                private[a] = tuple(obs)

            new_rels = gen.choice(
                np.asarray(diff.new_evidence_reliabilities, dtype=float),
                size=diff.m_new_evidence,
                replace=False,
            )
            new_evidence = tuple(
                Observation(
                    source_id=codes[c + t],
                    points_to=_draw_points_to(hidden_state, float(r), gen),
                    reliability=float(r),
                    delivery_round=UNBOUND_ROUND,  # bound by ``bind_protocol``
                    owner="broadcast",
                    kind="new_evidence",
                )
                for t, r in enumerate(new_rels)
            )

            problems.append(
                Problem(
                    problem_uid=uid,
                    task_config_hash=cfg_hash,
                    difficulty_id=diff.difficulty_id,
                    is_control=is_control,
                    split=split,
                    template_id=template_id,
                    label_map=label_map,
                    display_order=display_order,
                    agent_ids=agent_ids,
                    private=private,
                    new_evidence=new_evidence,
                    evidence_round=UNBOUND_ROUND,
                )
            )
            truths[uid] = ProblemTruth(uid, hidden_state, {})

    problems.sort(key=lambda p: p.problem_uid)
    return problems, truths


def bind_protocol(problems: Iterable[Problem], evidence_round: int) -> list[Problem]:
    """Stamp the protocol's evidence-delivery round onto the generated problems.

    Task generation is protocol-agnostic; this is the single place where the delivery time is set,
    so a protocol change cannot silently alter which observations an agent held at a given round.
    """
    out = []
    for p in problems:
        ne = tuple(replace(o, delivery_round=evidence_round) for o in p.new_evidence)
        out.append(replace(p, new_evidence=ne, evidence_round=evidence_round))
    return out


def problem_set_hash(problems: Sequence[Problem]) -> str:
    return config_hash([p.as_dict() for p in problems])
