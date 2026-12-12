from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve

from hma.behavioral.linear_fixation import (
    FixationSample,
    PriorModel,
    assert_exact_prior_nesting,
    evaluate_readout,
    fit_readout,
    points_to_count_map,
    resize_and_blur_numpy,
    seeded_normalized_positions,
    transform_features_to_pca_cache,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = PROJECT_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_fixed_gabor_fft_convolution_matches_original_reflect_boundary():
    exporter = load_script("export_paper1_fixed_spatial_baseline.py")
    rng = np.random.default_rng(123)
    image = rng.normal(size=(31, 37)).astype(np.float32)
    for wavelength, theta in ((8.0, 0.0), (16.0, np.pi / 4), (32.0, 3 * np.pi / 4)):
        kernels = exporter.gabor_kernels(
            wavelength=wavelength,
            sigma=wavelength * 0.5,
            theta=theta,
        )
        for kernel in kernels:
            expected = convolve(image, kernel, mode="reflect")
            actual = exporter.reflect_fft_convolve(image, kernel)
            np.testing.assert_allclose(actual, expected, rtol=2.0e-5, atol=2.0e-6)


def uniform_prior(shape=(8, 8)) -> PriorModel:
    density = np.ones((1, *shape), dtype=np.float64)
    density /= density.sum(axis=(1, 2), keepdims=True)
    return PriorModel(
        groups=("freeview",),
        densities=density,
        sigma=1.0,
        uniform_floor=1.0e-5,
        fit_roles=("train",),
        validation_bits_per_fixation=0.0,
    )


def sample(image_id: str, role: str, x: float, y: float) -> FixationSample:
    counts = points_to_count_map(np.asarray([[x, y]], dtype=np.float32), (8, 8))
    return FixationSample(
        image_id=image_id,
        image_path=f"{image_id}.jpg",
        outer_role=role,
        group="freeview",
        target_category="",
        target_status="freeview",
        counts=counts,
        observer_counts={"observer": counts.copy()},
    )


def test_zero_weight_returns_prior_exactly():
    assert_exact_prior_nesting(uniform_prior(), channels=3, atol=1.0e-12)


def test_prior_only_information_gain_is_zero_per_image():
    prior = uniform_prior()
    features = np.zeros((2, 1, 4, 4), dtype=np.float32)
    samples = [sample("a", "test", 1, 1), sample("b", "test", 6, 6)]
    from hma.behavioral.linear_fixation import exact_prior_readout

    aggregate, rows = evaluate_readout(
        features,
        ["a", "b"],
        samples,
        prior,
        exact_prior_readout(groups=1, channels=1),
        roles=("test",),
    )
    assert abs(aggregate["information_gain_bits_per_fixation"]) < 1.0e-12
    assert all(abs(row["information_gain_bits_per_fixation"]) < 1.0e-12 for row in rows)


def test_spatial_channel_is_learned_with_positive_heldout_ig():
    ids = [f"image_{index}" for index in range(12)]
    features = np.zeros((12, 1, 4, 4), dtype=np.float32)
    samples = []
    for index, image_id in enumerate(ids):
        low_x = index % 4
        low_y = (index * 3) % 4
        features[index, 0, low_y, low_x] = 6.0
        target_x = low_x * 2 + 1
        target_y = low_y * 2 + 1
        role = "train" if index < 8 else "test"
        samples.append(sample(image_id, role, target_x, target_y))
    fit = fit_readout(
        features,
        ids,
        samples,
        uniform_prior(),
        fit_roles=("train",),
        alpha=1.0e-4,
        blur_sigma=0.0,
        device="cpu",
        batch_size=4,
        max_iter=40,
    )
    aggregate, _ = evaluate_readout(
        features, ids, samples, uniform_prior(), fit, roles=("test",)
    )
    assert fit.weights[0, 0] > 0
    assert aggregate["information_gain_bits_per_fixation"] > 0


def test_anti_fixation_channel_gets_negative_weight():
    ids = [f"image_{index}" for index in range(10)]
    features = np.zeros((10, 1, 4, 4), dtype=np.float32)
    samples = []
    for index, image_id in enumerate(ids):
        low_x = index % 4
        low_y = (index * 2) % 4
        features[index, 0] = 1.0
        features[index, 0, low_y, low_x] = -5.0
        samples.append(
            sample(
                image_id,
                "train" if index < 8 else "test",
                low_x * 2 + 1,
                low_y * 2 + 1,
            )
        )
    fit = fit_readout(
        features,
        ids,
        samples,
        uniform_prior(),
        fit_roles=("train",),
        alpha=1.0e-4,
        blur_sigma=0.0,
        device="cpu",
        batch_size=4,
        max_iter=40,
    )
    assert fit.weights[0, 0] < 0


def test_bilinear_resize_preserves_xy_orientation():
    low = np.zeros((2, 3), dtype=np.float64)
    low[0, 2] = 1.0
    high = resize_and_blur_numpy(low, target_size=(8, 12), sigma=0.0)
    y, x = np.unravel_index(np.argmax(high), high.shape)
    assert x > high.shape[1] // 2
    assert y < high.shape[0] // 2


def test_count_map_equals_repeated_point_counts():
    repeated = np.asarray([[2.1, 3.2], [2.1, 3.2], [5.4, 1.0]])
    count_map = points_to_count_map(repeated, (8, 8))
    assert count_map[3, 2] == 2
    assert count_map[1, 5] == 1
    assert count_map.sum() == len(repeated)


def test_pca_projection_preserves_spatial_positions(tmp_path):
    from hma.behavioral.linear_fixation import SpatialPCA

    features = np.zeros((1, 2, 2, 2), dtype=np.float32)
    features[0, 0, 0, 1] = 3.0
    pca = SpatialPCA(
        mean=np.zeros(2, dtype=np.float32),
        scale=np.ones(2, dtype=np.float32),
        components=np.asarray([[1.0, 0.0]], dtype=np.float32),
        explained_variance=np.ones(1, dtype=np.float32),
        sampled_image_ids=("a",),
        sampled_flat_locations=(0, 1, 2, 3),
        fit_roles=("train",),
        seed=123,
        backend="test",
    )
    projected = transform_features_to_pca_cache(
        features, pca, output_path=tmp_path / "projected.npy"
    )
    assert projected.shape == (1, 1, 2, 2)
    assert projected[0, 0, 0, 1] == 3.0
    assert np.count_nonzero(projected) == 1


def test_seeded_location_sampling_is_deterministic_and_bounded():
    left = seeded_normalized_positions(height=14, width=14, count=32, seed=123)
    right = seeded_normalized_positions(height=14, width=14, count=32, seed=123)
    assert left == right
    assert len(left) == len(set(left)) == 32
    assert min(left) >= 0 and max(left) < 196


def test_shared_outer_split_is_image_deterministic():
    preparer = load_script("prepare_paper1_behavioral_v1_data.py")
    assert (
        preparer.outer_role(
            source_split="train",
            image_id_value="000000123456",
            validation_fraction=0.2,
            seed=123,
        )
        == preparer.outer_role(
            source_split="train",
            image_id_value="000000123456",
            validation_fraction=0.2,
            seed=123,
        )
    )
    assert (
        preparer.outer_role(
            source_split="valid",
            image_id_value="000000123456",
            validation_fraction=0.2,
            seed=123,
        )
        == "test"
    )
    assert (
        preparer.outer_role(
            source_split={"train", "valid"},
            image_id_value="000000123456",
            validation_fraction=0.2,
            seed=123,
        )
        == "test"
    )
    assert preparer.join_source_splits({"valid", "train"}) == "train|valid"


def test_search_primary_partition_does_not_pool_alternative_split():
    preparer = load_script("prepare_paper1_behavioral_v1_data.py")
    primary = {
        path.name
        for path in preparer.official_search_primary_files(Path("search"))
    }
    alternative = {
        path.name
        for path in preparer.official_search_alternative_files(Path("search"))
    }
    assert primary.isdisjoint(alternative)
    assert {
        "coco_search18_fixations_TP_train_split1.json",
        "coco_search18_fixations_TP_validation_split1.json",
        "coco_search18_fixations_TA_trainval.json",
    } == primary
    assert all("split2" in name for name in alternative)


def test_config_freezes_full_rank_and_control_matrix():
    import yaml

    config = yaml.safe_load(
        (PROJECT_ROOT / "configs/paper1_behavioral_linear_fixation_v1.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert config["probe"]["primary_rank"] == 128
    assert config["probe"]["rank_sensitivities"] == [32, 64, 128, 256, "full"]
    assert config["controls"]["image_label_shuffle"] is True
    assert config["controls"]["spatial_shuffle"] is True
    assert config["controls"]["low_level_fixed_baseline"] == "paper1_fixed_gabor"


def test_behavioral_v1_cross_axis_maps_completed_neural_components_to_composites():
    cross_axis = load_script("assemble_paper1_behavioral_v1_cross_axis.py")
    component_rows = (
        ("early_retinotopic", "V1", 1.0),
        ("lateral_object", "lateral", 2.0),
        ("dorsal_parietal_spatial_selection", "parietal", 4.0),
        ("ventral_semantic", "ventral", 5.0),
        ("floc_category", "face", 6.0),
    )
    behavior = []
    neural = []
    for model_index in range(15):
        for anchor in range(4):
            representation_id = f"p1.model_{model_index}.canonical.a{anchor + 1}"
            behavior.append(
                {
                    "dataset": "coco",
                    "condition": "coco_freeview__full",
                    "requested_rank": "128",
                    "preprocessing_profile": "canonical_letterbox_14x14",
                    "control_role": "confirmatory",
                    "representation_id": representation_id,
                    "model_id": f"model_{model_index}",
                    "layer": f"layer_{anchor}",
                    "information_gain_bits_per_fixation": str(model_index + anchor / 10),
                    "fraction_explainable_information_gain": "0.5",
                    "bootstrap_ci_low": "-0.1",
                    "bootstrap_ci_high": "0.1",
                }
            )
            for component, roi, score in component_rows:
                neural.append(
                    {
                        "stratum": "confirmatory",
                        "preprocessing_profile": "canonical_letterbox_14x14",
                        "representation_id": representation_id,
                        "stream": component,
                        "roi": roi,
                        "family": "test_family",
                        "anchor": f"a{anchor + 1}",
                        "mean_raw_pearson_r": str(score),
                        "mean_noise_normalized_score": str(score / 10),
                    }
                )

    joined = cross_axis.build_representation_axis(behavior, neural)

    assert len(joined) == 240
    first_representation = [
        row
        for row in joined
        if row["representation_id"] == "p1.model_0.canonical.a1"
    ]
    assert {row["stream"] for row in first_representation} == set(cross_axis.STREAMS)
    dorsal = next(
        row for row in first_representation if row["stream"] == "dorsal_lateral_parietal"
    )
    assert dorsal["neural_raw_pearson_r"] == 3.0
    assert dorsal["neural_subject_roi_rows"] == 2
    assert dorsal["neural_component_streams"] == (
        "dorsal_parietal_spatial_selection|lateral_object"
    )


def test_completed_neural_core_has_full_four_composite_coverage_when_available():
    cross_axis = load_script("assemble_paper1_behavioral_v1_cross_axis.py")
    neural_path = (
        PROJECT_ROOT
        / "outputs"
        / "paper1_completed_run_import"
        / "1945602"
        / "outputs"
        / "paper1_publication_v0"
        / "neural_encoding"
        / "encoding_scores.csv"
    )
    if not neural_path.is_file():
        return
    rows = cross_axis.read_csv(neural_path)
    coverage = {
        (row["representation_id"], cross_axis.canonical_neural_stream(row))
        for row in rows
        if row.get("stratum") == "confirmatory"
        and row.get("preprocessing_profile") == "canonical_letterbox_14x14"
        and cross_axis.canonical_neural_stream(row) in cross_axis.STREAMS
    }
    assert len({representation_id for representation_id, _ in coverage}) == 60
    assert len(coverage) == 240


def test_generated_campaign_uses_manual_bounded_wave_submission():
    root = (
        PROJECT_ROOT
        / "outputs"
        / "paper1_publication_v1"
        / "preflight"
        / "behavioral_v1_jobs"
    )
    wave_manifest = root / "operational_model_waves.json"
    if not wave_manifest.is_file():
        return
    payload = json.loads(wave_manifest.read_text(encoding="utf-8"))
    assert payload["schema_version"] == (
        "hma.paper1.behavioral_v1.operational_waves.v2"
    )
    assert payload["submission_mode"] == "manual_bounded_model_waves"
    assert payload["bulk_submission_disabled"] is True
    assert payload["queue_overlap_user_controlled"] is True
    assert payload["cross_wave_scheduler_dependency"] is False
    assert payload["maximum_job_ids_created_per_wave"] == 4
    waves = payload["waves"]
    assert len(waves) == 18

    bulk_guard = (root / "submit_all.sh").read_text(encoding="utf-8")
    assert "All-at-once behavioral v1 submission is disabled" in bulk_guard
    assert "sbatch" not in bulk_guard
    for wave in waves:
        script = (
            root
            / "waves"
            / f"submit_behavioral_v1_wave_{int(wave['wave']):02d}.sh"
        ).read_text(encoding="utf-8")
        expected_ids = 4 if wave["nonlinear_control_indexes"] else 3
        assert script.count("sbatch --parsable") == expected_ids
        assert f'TOTAL_WAVE_JOB_IDS={expected_ids}' in script
        assert "submission_lock" in script
        assert "03_cleanup.sbatch" in script
        assert "PREVIOUS_CLEANUP" not in script


def test_generated_campaign_uses_completed_v1_calibrated_time_limits():
    root = (
        PROJECT_ROOT
        / "outputs"
        / "paper1_publication_v1"
        / "preflight"
        / "behavioral_v1_jobs"
    )
    expected = {
        "01_export.sbatch": "#SBATCH --time=01:00:00",
        "01_fixed_gabor_export.sbatch": "#SBATCH --time=01:30:00",
        "02_analysis.sbatch": "#SBATCH --time=03:30:00",
        "02_nonlinear_controls.sbatch": "#SBATCH --time=00:10:00",
        "03_cleanup.sbatch": "#SBATCH --time=00:10:00",
        "03_materialize.sbatch": "#SBATCH --time=04:00:00",
    }
    if not root.is_dir():
        return
    for filename, time_directive in expected.items():
        text = (root / filename).read_text(encoding="utf-8")
        assert time_directive in text
    assert "#SBATCH --exclude=l04,l06" in (
        root / "01_export.sbatch"
    ).read_text(encoding="utf-8")
    fixed_export = (root / "01_fixed_gabor_export.sbatch").read_text(
        encoding="utf-8"
    )
    assert "#SBATCH --partition=cpu" in fixed_export
    assert "#SBATCH --gres=" not in fixed_export
    fixed_wave = (
        root / "waves" / "submit_behavioral_v1_wave_09.sh"
    ).read_text(encoding="utf-8")
    assert "01_fixed_gabor_export.sbatch" in fixed_wave
    assert "sbatch --parsable --time=02:00:00 --dependency=" in fixed_wave


def test_real_manifest_contract_when_prepared():
    root = PROJECT_ROOT / "data/manifests/paper1_behavioral_v1"
    inventory = root / "dataset_inventory.json"
    if not inventory.is_file():
        return
    payload = json.loads(inventory.read_text(encoding="utf-8"))
    assert payload["split_contract"]["shared_across_freeview_and_search"] is True
    assert payload["split_contract"]["source_observation_split_preserved"] is True
    assert (
        payload["counts"]["official_valid_union_images"]
        == payload["counts"]["outer_roles"]["test"]
    )
    assert payload["behavioral_contract"]["initial_center_fixation_excluded_during_analysis"] is True
