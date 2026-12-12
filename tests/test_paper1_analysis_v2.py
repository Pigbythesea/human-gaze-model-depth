from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.normalize_paper1_neural_v2 import normalize_neural_tables, summarize_target_group
from scripts.analyze_paper1_cross_axis_v2 import (
    benjamini_hochberg,
    center_anchors,
    exact_family_permutation_indices,
    spearman,
)
from scripts.reduce_paper1_behavioral_v2 import bootstrap_matrix, safe_ratio
from scripts.analyze_paper1_task_v2 import regime_interaction_null, swap_masks


def test_safe_ratio_matches_fixation_weighted_estimand() -> None:
    values = np.asarray([1.0 * 1.0 + 3.0 * 3.0])
    weights = np.asarray([1.0 + 3.0])
    assert safe_ratio(values, weights)[0] == 2.5
    assert np.mean([1.0, 3.0]) == 2.0


def test_bootstrap_matrix_is_deterministic_and_tracks_both_estimands() -> None:
    values = np.asarray([[1.0], [3.0]], dtype=np.float64)
    weights = np.asarray([[1.0], [3.0]], dtype=np.float64)
    gold = np.asarray([[2.0], [4.0]], dtype=np.float64)
    strata = np.asarray(["all", "all"], dtype=object)
    first = bootstrap_matrix(
        values,
        weights,
        gold,
        strata,
        replicates=100,
        seed=17,
        batch_size=19,
        equal_target_primary=False,
        stratified=False,
    )
    second = bootstrap_matrix(
        values,
        weights,
        gold,
        strata,
        replicates=100,
        seed=17,
        batch_size=19,
        equal_target_primary=False,
        stratified=False,
    )
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert first["fixation_weighted"].shape == (100, 1)
    assert set(np.unique(first["equal_image"])) <= {1.0, 2.0, 3.0}
    assert np.isfinite(first["fraction_explainable"]).all()


def test_equal_target_bootstrap_does_not_weight_large_target_category() -> None:
    values = np.asarray([[0.0], [0.0], [10.0]], dtype=np.float64)
    weights = np.ones_like(values)
    gold = np.full_like(values, 10.0)
    strata = np.asarray(["large", "large", "small"], dtype=object)
    result = bootstrap_matrix(
        values,
        weights,
        gold,
        strata,
        replicates=25,
        seed=5,
        batch_size=7,
        equal_target_primary=True,
        stratified=True,
    )
    np.testing.assert_allclose(result["fixation_weighted"], 5.0)
    np.testing.assert_allclose(result["equal_image"], 10.0 / 3.0)


def test_fraction_explainable_bootstrap_requires_positive_gold() -> None:
    values = np.asarray([[1.0], [1.0]], dtype=np.float64)
    weights = np.ones_like(values)
    gold = np.asarray([[-2.0], [-1.0]], dtype=np.float64)
    result = bootstrap_matrix(
        values,
        weights,
        gold,
        np.asarray(["all", "all"], dtype=object),
        replicates=10,
        seed=11,
        batch_size=4,
        equal_target_primary=False,
        stratified=False,
    )
    assert np.isnan(result["fraction_explainable"]).all()


def test_frozen_dependence_blocks_have_exact_4608_support() -> None:
    with open("configs/paper1_analysis_v2.yaml", "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    support = math.prod(math.factorial(len(models)) for models in config["dependence_blocks"].values())
    assert support == config["inference"]["exact_within_block_permutations"] == 4608


def test_target_calibration_summary_reaggregates_raw_targets() -> None:
    group = pd.DataFrame(
        {
            "pearson_r": [0.0, 0.2, 0.4],
            "noise_normalized_score": [0.0, 0.1, 0.2],
            "valid_noise_ceiling": [True, True, False],
            "valid_prediction_variance": [True, True, True],
            "valid_target_variance": [True, True, True],
            "target_index": [0, 1, 2],
        }
    )
    result = summarize_target_group(group)
    assert result["mean_raw_pearson_r_recomputed"] == pytest.approx(0.2)
    assert result["median_raw_pearson_r_recomputed"] == pytest.approx(0.2)
    assert result["target_index_unique"] == result["target_rows"] == 3
    assert result["valid_noise_ceiling_targets_recomputed"] == 2
    assert "not_human_sample" in result["target_interval_role"]


def test_exact_family_permutations_never_cross_blocks() -> None:
    blocks = {"a": ["m1", "m2"], "b": ["m3", "m4", "m5"]}
    models = ["m1", "m2", "m3", "m4", "m5"]
    permutations = exact_family_permutation_indices(models, blocks)
    assert len(permutations) == math.factorial(2) * math.factorial(3)
    assert set(permutations[:, :2].ravel()) == {0, 1}
    assert set(permutations[:, 2:].ravel()) == {2, 3, 4}


def test_spearman_is_not_silently_replaced_by_pearson() -> None:
    x = np.asarray([1.0, 2.0, 3.0, 4.0])
    y = np.asarray([1.0, 4.0, 9.0, 16.0])
    assert spearman(x, y) == pytest.approx(1.0)
    assert np.corrcoef(x, y)[0, 1] < 0.99


def test_anchor_centering_and_bh_regressions() -> None:
    values = np.asarray([[1.0, 2.0, 4.0, 5.0], [8.0, 7.0, 6.0, 5.0]])
    centered = center_anchors(values)
    np.testing.assert_allclose(centered.sum(axis=1), 0.0)
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.04, 0.04])


def test_task_delta_algebra_and_rank_sign_flip_support() -> None:
    search = np.asarray([0.8, 0.3, 0.6])
    free = np.asarray([0.2, 0.4, 0.1])
    delta = search - free
    np.testing.assert_allclose(delta, [0.6, -0.1, 0.5])
    masks = swap_masks(3)
    assert masks.shape == (8, 3)
    assert {tuple(row) for row in masks} == {
        (False, False, False), (True, False, False),
        (False, True, False), (True, True, False),
        (False, False, True), (True, False, True),
        (False, True, True), (True, True, True),
    }


def test_regime_interaction_null_detects_stream_specific_change() -> None:
    free = np.asarray([1.0, 2.0, 3.0, 4.0])
    search = np.asarray([4.0, 3.0, 2.0, 1.0])
    neural = np.column_stack([free, search])
    masks = swap_masks(4)
    result = regime_interaction_null(
        free, search, neural, masks,
        {"difference": np.asarray([1.0, -1.0])},
        anchors_per_model=1,
    )
    np.testing.assert_allclose(result["change"], [-2.0, 2.0])
    assert result["omnibus"] > 0
    assert result["contrasts"]["difference"] == pytest.approx(-4.0)


def test_regime_interaction_rank_null_is_invariant_to_positive_regime_scaling() -> None:
    free = np.asarray([0.2, 0.8, 0.4, 0.1, 0.6])
    search = np.asarray([3.0, 1.0, 2.0, 5.0, 4.0])
    neural = np.column_stack(
        [np.asarray([1.0, 3.0, 2.0, 5.0, 4.0]), np.asarray([5.0, 4.0, 3.0, 2.0, 1.0])]
    )
    masks = swap_masks(5)
    original = regime_interaction_null(
        free, search, neural, masks, {}, anchors_per_model=1
    )
    rescaled = regime_interaction_null(
        free * 1000.0, search * 0.001, neural, masks, {}, anchors_per_model=1
    )
    np.testing.assert_allclose(original["change"], rescaled["change"])
    np.testing.assert_allclose(original["null_change"], rescaled["null_change"])
