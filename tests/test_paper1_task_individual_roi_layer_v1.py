from __future__ import annotations

import numpy as np

from scripts.analyze_paper1_task_individual_roi_layer_v1 import (
    center_roi_anchors,
    correlation_rank_equivalence,
    exact_two_sided_p,
)


def test_center_roi_anchors_removes_each_model_roi_mean() -> None:
    values = np.arange(3 * 4 * 2, dtype=np.float64).reshape(12, 2)
    centered = center_roi_anchors(values, models=3, anchors=4)
    assert centered.shape == values.shape
    assert np.allclose(centered.reshape(3, 4, 2).mean(axis=1), 0.0)


def test_center_roi_anchors_refuses_wrong_representation_count() -> None:
    values = np.zeros((11, 2), dtype=np.float64)
    try:
        center_roi_anchors(values, models=3, anchors=4)
    except ValueError as error:
        assert "representation-by-ROI" in str(error)
    else:
        raise AssertionError("Expected the malformed ROI matrix to be rejected")


def test_exact_two_sided_p_uses_complete_enumerated_support() -> None:
    null = np.asarray(
        [
            [-2.0, -1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [2.0, 1.0],
        ]
    )
    observed = np.asarray([2.0, 0.5])
    assert np.array_equal(exact_two_sided_p(null, observed), [0.5, 0.5])


def test_positive_per_replicate_human_scaling_preserves_rank_results() -> None:
    rng = np.random.default_rng(20260808)
    raw_free = rng.normal(size=(7, 60))
    raw_search = rng.normal(size=(7, 60))
    free_denominator = rng.uniform(0.3, 2.0, size=(7, 1))
    search_denominator = rng.uniform(0.3, 2.0, size=(7, 1))
    neural = rng.normal(size=(7, 60, 3))
    differences = correlation_rank_equivalence(
        raw_free,
        raw_search,
        raw_free / free_denominator,
        raw_search / search_denominator,
        neural,
    )
    assert differences == {
        "freeview_max_abs_difference": 0.0,
        "search_max_abs_difference": 0.0,
        "change_max_abs_difference": 0.0,
    }
