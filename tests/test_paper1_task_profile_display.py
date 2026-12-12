"""Scientific regression checks for the manuscript's task-depth display."""

import numpy as np
import pandas as pd
import pytest

from scripts.generate_paper1_figure_panels_v3_first_principles import (
    TASK_PROFILE_METRIC,
    primary_task_profiles,
)


def task_frame():
    rows = []
    for model in range(15):
        for anchor, free, search in zip(
            range(1, 5), [0.0, 3.0, 2.0, 1.0], [0.0, 1.0, 2.0, 3.0]
        ):
            rows.append({
                "model_id": f"model{model}",
                "representation_id": f"p1.model{model}.canonical.a{anchor}",
                "preprocessing_profile": "canonical_letterbox_14x14",
                "layer": f"layer{anchor}",
                "horizon": "full",
                "target_status": "target_present",
                "freeview_raw_information_gain": free + model,
                "search_raw_information_gain": search + model,
            })
    return pd.DataFrame(rows)


def test_rank_profile_recovers_known_depth_order_without_human_reference():
    rows, summary = primary_task_profiles(task_frame())
    unit = 1.0 / np.sqrt(5.0)
    np.testing.assert_allclose(
        summary.freeview_centered_rank_z, np.array([-3, 3, 1, -1]) * unit
    )
    np.testing.assert_allclose(
        summary.search_centered_rank_z, np.array([-3, -1, 1, 3]) * unit
    )
    assert summary.display_metric.eq(TASK_PROFILE_METRIC).all()
    assert summary.display_units.eq("dimensionless_rank_z_score").all()
    # Keep information magnitudes distinct from the rank display.
    assert summary.freeview_raw_information_gain.iloc[0] == 7.0
    assert summary.freeview_raw_centered.iloc[0] == -1.5
    assert len(rows) == 60


def test_task_scales_and_model_offsets_do_not_change_relative_profile():
    frame = task_frame()
    _, original = primary_task_profiles(frame)
    offsets = np.repeat(np.arange(15) * 8.0, 4)
    frame["freeview_raw_information_gain"] *= 2.0
    frame["search_raw_information_gain"] *= 4.0
    frame["freeview_raw_information_gain"] += offsets
    frame["search_raw_information_gain"] -= offsets
    # Invalid legacy fractions must have no influence on the display.
    frame["freeview_fraction_explainable_information_gain"] = np.nan
    frame["search_fraction_explainable_information_gain"] = -1000.0
    _, rescaled = primary_task_profiles(frame.sample(frac=1.0, random_state=4))
    for column in ["freeview_centered_rank_z", "search_centered_rank_z"]:
        np.testing.assert_allclose(original[column], rescaled[column])


def test_missing_anchor_is_rejected_even_when_total_coverage_is_sixty():
    frame = task_frame()
    frame.loc[0, "representation_id"] = "p1.model0.canonical.a2"
    with pytest.raises(RuntimeError, match="Primary task profile slice changed"):
        primary_task_profiles(frame)


def test_nonfinite_raw_ig_is_rejected():
    frame = task_frame()
    frame.loc[0, "search_raw_information_gain"] = np.nan
    with pytest.raises(ValueError, match="finite raw IG"):
        primary_task_profiles(frame)
