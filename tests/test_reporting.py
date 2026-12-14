"""Figures must refuse to draw an experiment that did not run (charter §12).

The risk this guards is specific: a figure function that quietly draws an empty panel, or that fills
a missing arm with zero, produces a picture indistinguishable from a real null result. So the tests
here check the *refusals* and the honest-zero distinction, not that matplotlib can draw.
"""
from __future__ import annotations

import json

import pytest

from fcons import reporting


def test_results_figures_return_none_when_the_experiment_did_not_run(tmp_path):
    missing = str(tmp_path / "does_not_exist.json")
    out = str(tmp_path / "out.png")
    assert reporting.fig_rounds(missing, out) is None
    assert reporting.fig_rates(missing, out) is None
    assert reporting.fig_probes(missing, out) is None
    assert reporting.fig_policies(missing, out) is None
    assert not (tmp_path / "out.png").exists(), "a skipped figure must not leave a file behind"


def test_an_empty_results_file_is_also_a_refusal(tmp_path):
    p = tmp_path / "behavioural.json"
    p.write_text(json.dumps({"n_problems": 0, "n_trajectories": 0, "accuracy_by_round": [],
                             "rates_by_condition": []}))
    out = str(tmp_path / "out.png")
    assert reporting.fig_rounds(str(p), out) is None
    assert reporting.fig_rates(str(p), out) is None


def test_the_schematic_draws_without_any_experimental_data(tmp_path):
    """Figure 1 is a method illustration, so it is the one figure that needs no run."""
    out = str(tmp_path / "fig1.png")
    assert reporting.fig_protocol(out) == out
    assert (tmp_path / "fig1.png").stat().st_size > 5000


def test_build_all_reports_which_figures_were_skipped(tmp_path):
    (tmp_path / "results" / "nonexistent_run").mkdir(parents=True)
    out = reporting.build_all(str(tmp_path), "nonexistent_run")
    assert out["fig1_protocol"] is not None          # schematic always available
    assert out["fig2_rounds"] is None
    assert out["fig3_rates"] is None
    assert out["fig4_probes"] is None
    assert out["fig5_policies"] is None


def test_a_zero_rate_and_an_undefined_rate_are_drawn_differently(tmp_path):
    """0/20 is a measured zero; 0/0 is not a rate at all. The figure must not render them alike."""
    payload = {
        "n_problems": 20, "n_trajectories": 20,
        "rates_by_condition": [
            {"condition": "ordinary", "outcome": "false_consensus_pre_evidence", "point": 0.0,
             "ci_low": 0.0, "ci_high": 0.0, "n_successes": 0, "n_trials": 20, "n_problems": 20},
            {"condition": "ordinary", "outcome": "recovered_given_false_consensus",
             "point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
             "n_successes": 0, "n_trials": 0, "n_problems": 0},
        ],
        "accuracy_by_round": [],
    }
    p = tmp_path / "behavioural.json"
    p.write_text(json.dumps(payload))
    out = str(tmp_path / "rates.png")
    assert reporting.fig_rates(str(p), out,
                               outcomes=["false_consensus_pre_evidence",
                                         "recovered_given_false_consensus"]) == out
    # the undefined panel must not be able to claim a point estimate
    assert reporting._finite(0.0) is True
    assert reporting._finite(float("nan")) is False
    assert reporting._finite(None) is False


def test_every_condition_has_a_fixed_colour_and_marker():
    """Colour follows the entity, never its rank, so dropping an arm cannot repaint the others."""
    assert set(reporting.SERIES_COLORS) == set(reporting.CONDITION_ORDER)
    assert set(reporting.SERIES_MARKERS) == set(reporting.CONDITION_ORDER)
    assert len(set(reporting.SERIES_COLORS.values())) == len(reporting.CONDITION_ORDER)
    assert len(set(reporting.SERIES_MARKERS.values())) == len(reporting.CONDITION_ORDER)


@pytest.mark.parametrize("n_rounds,evidence_round", [(6, 3), (4, 2), (8, 4)])
def test_the_schematic_survives_other_protocol_shapes(tmp_path, n_rounds, evidence_round):
    out = str(tmp_path / f"p{n_rounds}.png")
    assert reporting.fig_protocol(out, n_rounds=n_rounds, evidence_round=evidence_round) == out
