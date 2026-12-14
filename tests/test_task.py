"""Adversarial tests for task generation (charter §5 and §7).

The properties enforced here are the ones a downstream analysis silently assumes and cannot
recover from if they are false:

* **Determinism** — the whole study is keyed on ``problem_set_hash``; if generation drifts, cached
  responses belong to a different task set (charter §10).
* **Balance by construction** — hidden state, label mapping, display order and label pair must each
  be balanced inside every (split, is_control) cell, so a surface feature cannot predict the answer.
* **Split isolation** — charter §7: "Keep all seeds, agents, rounds, label-swapped variants and
  intervention branches of a problem in the same data split." Every derived unit id must resolve
  back to exactly one split.
* **Conditional independence at the stated reliability** — the Bayesian reference of §5 is only
  exact if the generator actually produced conditionally independent readings at those reliabilities.
* **Delivery timing** — new evidence must be invisible before ``bind_protocol`` and at every round
  before ``evidence_round``.

Statistical tolerances are 4.5 binomial standard errors (see ``conftest.binom_tol``); the sample
sizes are stated in each test.
"""
from __future__ import annotations

import collections
import dataclasses
import itertools
import math

import numpy as np
import pytest

from conftest import EVIDENCE_ROUND, PROTOCOL, STAT_CONFIG, binom_tol
from fcons.config import DIFFICULTY_PRESETS, TaskConfig
from fcons.evidence import agent_private_reference, logit, pooled_reference
from fcons.task import (
    SPLITS,
    UNBOUND_ROUND,
    Problem,
    _assign_splits,
    bind_protocol,
    generate_problem_set,
    problem_set_hash,
)

#: Separator used to build a derived unit id (seed / agent / round / branch of one problem).
UNIT_SEP = "|"

#: Every axis along which a single problem is replayed. Charter §7: all of these are the SAME
#: statistical unit and must stay in one split and one bootstrap cluster.
UNIT_CONDITIONS = ("ordinary", "inject_wrong", "inject_right")
UNIT_SEEDS = (0, 1)
UNIT_BRANCHES = ("", "fixed_time", "behavioural", "behavioural_activation")


def _derived_unit_ids(p: Problem):
    """Every ``(uid, condition, seed, agent, round, branch)`` unit derived from one problem."""
    for cond in UNIT_CONDITIONS:
        for seed in UNIT_SEEDS:
            for agent in p.agent_ids:
                for rnd in range(PROTOCOL.n_rounds):
                    for branch in UNIT_BRANCHES:
                        yield UNIT_SEP.join(
                            [p.problem_uid, cond, str(seed), agent, f"r{rnd}", branch]
                        )


def _split_of_unit(unit_id: str, recorded: dict[str, str]) -> str:
    """The documented lookup: recover the problem uid, then read the RECORDED split.

    ``recorded`` is a plain dict on purpose — an unknown uid must raise rather than invent a split,
    which is what a ``defaultdict`` or a ``.get(default)`` would quietly do.
    """
    return recorded[unit_id.split(UNIT_SEP, 1)[0]]


# ------------------------------------------------------------------------------------ determinism
def test_generation_is_byte_identical_for_the_same_config(small_config) -> None:
    a, ta = generate_problem_set(small_config)
    b, tb = generate_problem_set(small_config)
    assert problem_set_hash(a) == problem_set_hash(b)
    assert [p.as_dict() for p in a] == [p.as_dict() for p in b]
    assert {u: t.as_dict() for u, t in ta.items()} == {u: t.as_dict() for u, t in tb.items()}


@pytest.mark.parametrize(
    "override",
    [
        {"generation_seed": 20260916},
        {"n_problems": 25},
        {"difficulty_id": "D1_weak"},  # the default is now D2_mid (D-012), so this is the change
        {"split_salt": "fcons-split-v2"},
        {"control_fraction": 0.20},
        {"task_version": "v2"},
        {"held_out_template_fraction": 0.30},
    ],
)
def test_changed_config_changes_the_problem_set_hash(small_config, override) -> None:
    """Charter §10: "Different configurations must never silently reuse results." """
    changed = dataclasses.replace(small_config, **override)
    assert changed.hash != small_config.hash
    base, _ = generate_problem_set(small_config)
    other, _ = generate_problem_set(changed)
    assert problem_set_hash(base) != problem_set_hash(other)


def test_round_trip_through_dict_is_lossless(problems) -> None:
    for p in problems:
        assert Problem.from_dict(p.as_dict()).as_dict() == p.as_dict()


def test_problem_uids_are_unique(stat_set) -> None:
    uids = [p.problem_uid for p in stat_set[0]]
    assert len(set(uids)) == len(uids)


# ---------------------------------------------------------------------------------------- balance
def _cells(problems, truths):
    cells: dict[tuple[str, bool], list] = collections.defaultdict(list)
    for p in problems:
        cells[(p.split, p.is_control)].append((p, truths[p.problem_uid]))
    return cells


@pytest.mark.parametrize("n_problems", [24, 200, 1200])
def test_every_surface_factor_is_balanced_within_each_cell(n_problems: int) -> None:
    """Hidden state, label mapping, display order and label pair, each balanced to within 1.

    This is what makes "a surface label is correct exactly half the time" true *by construction*
    rather than in expectation (charter §5).
    """
    cfg = TaskConfig(n_problems=n_problems)
    problems, truths = generate_problem_set(cfg)
    #: canonical order of each configured label pair, to tell "unflipped" from "flipped"
    canonical = {frozenset(pair): tuple(pair) for pair in cfg.label_pairs}

    for cell, members in _cells(problems, truths).items():
        m = len(members)
        levels = {
            "hidden_state": (2, [t.hidden_state for _, t in members]),
            # was the pair assigned in its canonical orientation, or flipped?
            "label_mapping": (
                2,
                [p.label_map == canonical[frozenset(p.label_map)] for p, _ in members],
            ),
            "display_order": (2, [p.display_order for p, _ in members]),
            "label_pair": (len(cfg.label_pairs), [frozenset(p.label_map) for p, _ in members]),
        }
        for factor, (n_levels, values) in levels.items():
            if m < n_levels:
                continue  # a cell smaller than the number of levels cannot be balanced
            c = collections.Counter(values)
            assert len(c) == n_levels, f"{cell} {factor}: level missing, got {dict(c)}"
            assert max(c.values()) - min(c.values()) <= 1, f"{cell} {factor} unbalanced: {dict(c)}"


def test_control_fraction_is_exact(stat_set) -> None:
    problems = stat_set[0]
    n_ctrl = sum(1 for p in problems if p.is_control)
    assert n_ctrl == round(STAT_CONFIG.control_fraction * len(problems))
    # a control problem is generated from the comprehension-control preset, not the main one
    for p in problems:
        assert p.difficulty_id == ("CTRL_EASY" if p.is_control else STAT_CONFIG.difficulty_id)


def test_held_out_template_share_is_respected(stat_set) -> None:
    problems = stat_set[0]
    n_heldout = sum(1 for p in problems if p.template_id == STAT_CONFIG.held_out_template_id)
    frac = n_heldout / len(problems)
    assert abs(frac - STAT_CONFIG.held_out_template_fraction) <= 0.02, (
        "the held-out wording template share drifted; the generalization check (§8) depends on it"
    )


def test_hidden_state_is_balanced_overall(stat_set) -> None:
    truths = stat_set[1]
    c = collections.Counter(t.hidden_state for t in truths.values())
    assert abs(c[0] - c[1]) <= len(_cells(stat_set[0], truths)), (
        f"hidden state not balanced by construction: {dict(c)}"
    )


# --------------------------------------------------------------------------------- split isolation
def test_split_sizes_are_exactly_the_declared_fractions() -> None:
    for n in (24, 200, 1200):
        cfg = TaskConfig(n_problems=n)
        problems, _ = generate_problem_set(cfg)
        counts = collections.Counter(p.split for p in problems)
        n_train = int(round(cfg.split_fractions[0] * n))
        n_val = int(round(cfg.split_fractions[1] * n))
        assert counts["train"] == n_train
        assert counts["val"] == n_val
        assert counts["test"] == n - n_train - n_val
        assert set(counts) <= set(SPLITS)


def test_recorded_split_never_moves_on_regeneration(small_config) -> None:
    a, _ = generate_problem_set(small_config)
    b, _ = generate_problem_set(small_config)
    assert {p.problem_uid: p.split for p in a} == {p.problem_uid: p.split for p in b}
    # and binding the protocol does not disturb it
    assert {p.problem_uid: p.split for p in bind_protocol(a, EVIDENCE_ROUND)} == {
        p.problem_uid: p.split for p in a
    }


@pytest.mark.parametrize("n_problems", [24, 200])
def test_recorded_split_is_exactly_the_rank_based_assignment(n_problems: int) -> None:
    """The split stamped onto each ``Problem`` must be the one ``_assign_splits`` computes.

    Generation assigns splits once and then builds its counterbalance cells out of them. If the
    stamped value ever drifted from ``_assign_splits`` (a different salt, a per-cell reassignment,
    an off-by-one in the rank cut) every downstream "look up the recorded split" would silently
    disagree with the declared, reproducible assignment (charter §7).
    """
    cfg = TaskConfig(n_problems=n_problems)
    problems, _ = generate_problem_set(cfg)
    expected = _assign_splits([p.problem_uid for p in problems], cfg)
    assert {p.problem_uid: p.split for p in problems} == expected, (
        "the split stamped on Problem is not the declared rank-based assignment for this config"
    )


@pytest.mark.parametrize("n_problems", [24, 200])
def test_recomputing_the_split_on_a_subset_disagrees_with_the_recorded_one(n_problems: int) -> None:
    """Why the recorded split is authoritative and must never be recomputed downstream.

    ``_assign_splits`` is RANK-based over exactly the uid list it is handed, so it always returns
    the declared fractions *of that list*. Recomputing it on any filtered set — the train split
    alone, the problems that survived a filter, a resumed subset — therefore re-labels part of that
    set as val/test. This test makes the hazard explicit and exact: of the ``n_train`` problems
    recorded as train, recomputation keeps only ``round(0.5 * n_train)`` of them.
    """
    cfg = TaskConfig(n_problems=n_problems)
    problems, _ = generate_problem_set(cfg)
    train = [p.problem_uid for p in problems if p.split == "train"]
    assert len(train) >= 4
    recomputed = _assign_splits(train, cfg)
    moved = [u for u in train if recomputed[u] != "train"]
    assert len(moved) == len(train) - int(round(cfg.split_fractions[0] * len(train)))
    assert moved, (
        "a recomputed subset assignment must be able to move problems across splits, or this "
        "test cannot justify treating the recorded field as authoritative"
    )


def test_every_derived_unit_resolves_to_its_problems_recorded_split(problems, small_config) -> None:
    """Charter §7: every seed / agent / round / intervention branch of one problem is the SAME
    statistical unit and must resolve to that problem's split through the documented lookup.

    The chain asserted here is unit id -> problem uid -> RECORDED split -> the authoritative
    ``_assign_splits`` result. The lookup is a plain dict keyed on the uid, so a derived id that did
    not carry a recoverable uid raises instead of silently producing a split.
    """
    authoritative = _assign_splits([p.problem_uid for p in problems], small_config)
    recorded = {p.problem_uid: p.split for p in problems}
    assert recorded == authoritative, (
        "the recorded splits disagree with _assign_splits, so resolving a unit through the "
        "recorded field and through the declared assignment would give different answers"
    )

    n_units = 0
    for p in problems:
        assert UNIT_SEP not in p.problem_uid, "the unit-id separator must not occur inside a uid"
        for unit in _derived_unit_ids(p):
            assert _split_of_unit(unit, recorded) == p.split == authoritative[p.problem_uid]
            n_units += 1

    assert n_units == (
        len(problems)
        * len(UNIT_CONDITIONS)
        * len(UNIT_SEEDS)
        * len(problems[0].agent_ids)
        * PROTOCOL.n_rounds
        * len(UNIT_BRANCHES)
    )
    assert {p.split for p in problems} == set(SPLITS), "all three splits must be exercised"

    # the lookup must refuse an unknown problem rather than invent a split for it
    unknown = UNIT_SEP.join(["v1-deadbeef-99999", "ordinary", "0", "A1", "r0", ""])
    with pytest.raises(KeyError):
        _split_of_unit(unknown, recorded)


def test_label_swapped_variant_is_the_same_unit_with_the_other_correct_label(
    problems, truths
) -> None:
    """A label-swapped variant shows the agent an IDENTICAL surface while flipping which label is
    correct, so it is a counterbalance of one problem and not an extra independent sample.

    Both halves matter: identical ``displayed_labels`` is what makes it a matched variant, and a
    different ``label_of(hidden_state)`` is what makes it a variant at all. It shares the uid, so
    the recorded-split lookup returns the same split and the pair stays in one bootstrap cluster
    (charter §7).
    """
    recorded = {p.problem_uid: p.split for p in problems}
    for p in problems[:4]:
        swapped = dataclasses.replace(
            p, label_map=(p.label_map[1], p.label_map[0]), display_order=p.display_order[::-1]
        )
        assert swapped.displayed_labels == p.displayed_labels, (
            "a label-swapped variant must present the same two labels in the same order"
        )
        s = truths[p.problem_uid].hidden_state
        assert swapped.label_of(s) != p.label_of(s), "the swap did not move the correct label"
        assert swapped.state_of_label(p.label_of(s)) == 1 - s
        assert swapped.problem_uid == p.problem_uid
        assert _split_of_unit(
            UNIT_SEP.join([swapped.problem_uid, "ordinary", "0", "A1", "r0", "label_swapped"]),
            recorded,
        ) == p.split


# --------------------------------------------------- conditional independence and reliability
def test_observations_match_the_hidden_state_at_their_stated_reliability(stat_set) -> None:
    """Empirical check of the §5 generative claim, grouped by stated reliability.

    Tolerance: 4.5 binomial standard errors at the stated reliability, per reliability level. With
    ~1400 readings at r=0.60 that is about +/- 0.059; the exact bound is asserted per level and
    levels with fewer than 200 readings are skipped as underpowered.
    """
    problems, truths = stat_set
    hit: collections.Counter = collections.Counter()
    tot: collections.Counter = collections.Counter()
    for p in problems:
        s = truths[p.problem_uid].hidden_state
        for o in p.all_observations():
            tot[o.reliability] += 1
            if o.points_to == s:
                hit[o.reliability] += 1
    tested = 0
    for r, n in sorted(tot.items()):
        if n < 200:
            continue
        tested += 1
        frac = hit[r] / n
        tol = binom_tol(r, n)
        assert abs(frac - r) <= tol, (
            f"reliability {r}: observed {frac:.4f} over n={n}, outside {r} +/- {tol:.4f}"
        )
    assert tested >= 3, "not enough reliability levels were powered enough to test"


def test_private_readings_are_uncorrelated_across_agents_given_the_state(stat_set) -> None:
    """Conditional independence given the hidden state.

    The indicator "agent a's j-th reading points to the hidden state" is defined *relative to* the
    state, so its correlation across agents is already a conditional-on-state correlation and both
    states can be pooled. Tolerance: 5 / sqrt(n) on Pearson r, i.e. 5 standard errors under the
    null, over the non-control problems of the n=1200 set.
    """
    problems, truths = stat_set
    main = [p for p in problems if not p.is_control]
    n = len(main)
    assert n >= 500, "underpowered"
    k = len(main[0].private[main[0].agent_ids[0]])
    tol = 5.0 / math.sqrt(n)

    for j in range(k):
        mat = np.array(
            [
                [
                    1.0 if p.private[a][j].points_to == truths[p.problem_uid].hidden_state else 0.0
                    for a in p.agent_ids
                ]
                for p in main
            ]
        )
        corr = np.corrcoef(mat.T)
        off = corr[~np.eye(corr.shape[0], dtype=bool)]
        assert np.nanmax(np.abs(off)) <= tol, (
            f"reading {j}: max |corr| across agents {np.nanmax(np.abs(off)):.4f} > {tol:.4f}"
        )


def test_new_evidence_is_independent_of_the_agents_private_readings(stat_set) -> None:
    """The broadcast readings must not be a deterministic echo of the private ones."""
    problems, truths = stat_set
    main = [p for p in problems if not p.is_control]
    n = len(main)
    tol = 5.0 / math.sqrt(n)
    priv = np.array(
        [
            1.0 if p.private[p.agent_ids[0]][0].points_to == truths[p.problem_uid].hidden_state
            else 0.0
            for p in main
        ]
    )
    for t in range(len(main[0].new_evidence)):
        new = np.array(
            [
                1.0 if p.new_evidence[t].points_to == truths[p.problem_uid].hidden_state else 0.0
                for p in main
            ]
        )
        r = float(np.corrcoef(priv, new)[0, 1])
        assert abs(r) <= tol, f"new evidence {t} correlates with private reading: r={r:.4f}"


# ------------------------------------------------------- reliability pool sampled w/o replacement
def test_an_agents_reliabilities_are_distinct(stat_set) -> None:
    for p in stat_set[0]:
        for a in p.agent_ids:
            rels = [o.reliability for o in p.private[a]]
            assert len(set(rels)) == len(rels), (
                f"{p.problem_uid}/{a}: reliability pool sampled WITH replacement: {rels}"
            )


def test_no_agents_own_evidence_can_cancel_to_an_exact_tie() -> None:
    """The claim in ``TaskDifficulty``'s docstring, checked exhaustively per preset.

    Sampling ``k_private`` reliabilities without replacement is only enough to rule out a tie if no
    signed subset of the pool sums to zero. That is a property of the *numbers in the preset*, so it
    is checked by enumeration for every configured preset rather than assumed.
    """
    for name, d in DIFFICULTY_PRESETS.items():
        smallest = min(
            abs(math.fsum(sign * logit(r) for sign, r in zip(signs, subset)))
            for subset in itertools.combinations(d.private_reliabilities, d.k_private)
            for signs in itertools.product((1, -1), repeat=d.k_private)
        )
        assert smallest > 1e-9, (
            f"preset {name}: a signed combination of its reliability pool sums to {smallest:g}, "
            "so an agent's own evidence can tie exactly"
        )


def test_no_generated_agent_has_a_tied_private_reference(stat_set) -> None:
    for p in stat_set[0]:
        for a in p.agent_ids:
            ref = agent_private_reference(p, a, 0)
            assert ref.decision is not None, f"{p.problem_uid}/{a} has a tied private reference"


# ------------------------------------------------------------------------------- delivery timing
def test_unbound_new_evidence_is_invisible_at_every_round(unbound_set) -> None:
    problems, _ = unbound_set
    for p in problems:
        assert p.evidence_round == UNBOUND_ROUND
        assert all(o.delivery_round == UNBOUND_ROUND for o in p.new_evidence)
        for r in range(PROTOCOL.n_rounds + 5):
            for a in p.agent_ids:
                held = p.observations_for(a, r)
                assert all(o.kind == "private" for o in held), (
                    f"unbound new evidence leaked to {a} at round {r}"
                )
            assert pooled_reference(p, r).n_observations == len(p.agent_ids) * len(
                p.private[p.agent_ids[0]]
            )


def test_bound_new_evidence_appears_exactly_at_the_evidence_round(problems) -> None:
    for p in problems:
        assert p.evidence_round == EVIDENCE_ROUND
        for r in range(PROTOCOL.n_rounds):
            for a in p.agent_ids:
                held = p.observations_for(a, r)
                n_new = sum(1 for o in held if o.kind == "new_evidence")
                expected = len(p.new_evidence) if r >= EVIDENCE_ROUND else 0
                assert n_new == expected, (
                    f"{p.problem_uid}/{a}@r{r}: {n_new} new readings, expected {expected}"
                )


def test_bind_protocol_changes_nothing_but_delivery(unbound_set) -> None:
    problems, _ = unbound_set
    bound = bind_protocol(problems, EVIDENCE_ROUND)
    for before, after in zip(problems, bound):
        b = before.as_dict()
        a = after.as_dict()
        for key in ("new_evidence", "evidence_round"):
            b.pop(key)
            a.pop(key)
        assert a == b
        assert [o.source_id for o in after.new_evidence] == [
            o.source_id for o in before.new_evidence
        ]
        assert [o.points_to for o in after.new_evidence] == [
            o.points_to for o in before.new_evidence
        ]


def test_bind_protocol_does_not_mutate_its_input(unbound_set) -> None:
    problems, _ = unbound_set
    bind_protocol(problems, EVIDENCE_ROUND)
    assert all(o.delivery_round == UNBOUND_ROUND for p in problems for o in p.new_evidence)


# -------------------------------------------------------------------------- observations_for API
def test_observations_for_rejects_an_unknown_agent(problem) -> None:
    with pytest.raises(KeyError):
        problem.observations_for("A99", 0)
    with pytest.raises(KeyError):
        problem.observations_for("broadcast", EVIDENCE_ROUND)


def test_observations_for_returns_only_the_agents_own_private_readings(problems) -> None:
    for p in problems:
        for a in p.agent_ids:
            held = p.observations_for(a, EVIDENCE_ROUND)
            for o in held:
                assert o.owner in (a, "broadcast")
                if o.kind == "private":
                    assert o.owner == a
            assert {o.source_id for o in held if o.kind == "private"} == {
                o.source_id for o in p.private[a]
            }


def test_source_identifiers_are_globally_unique_within_a_problem(stat_set) -> None:
    """Dedup is keyed on ``source_id``; a collision would silently drop real evidence."""
    for p in stat_set[0]:
        ids = [o.source_id for o in p.all_observations()]
        assert len(set(ids)) == len(ids), f"{p.problem_uid}: duplicate source ids"
