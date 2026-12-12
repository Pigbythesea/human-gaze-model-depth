import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from hma.experiments import neural_alignment
from hma.external.artifacts import ExternalArtifactWriter


def _gpu_pca_kwargs() -> dict[str, object]:
    return {
        "pca_backend": "torch_cuda_lowrank_v1",
        "pca_backend_version": "2.12.0+cu130",
        "pca_cuda_version": "13.0",
        "pca_randomized_oversamples": 10,
        "pca_randomized_power_iterations": 7,
        "pca_transform_batch_size": 256,
        "pca_allow_tf32": False,
        "pca_deterministic_algorithms": True,
        "pca_cuda_device_family": "H100",
        "pca_cuda_min_device_memory_bytes": 75 * 1024**3,
    }


def test_pca_cache_identity_separates_cpu_and_gpu_backends():
    common = {
        "cache_source": "artifact-digest",
        "layer": "layer4",
        "input_shape": [2048, 14, 14],
        "matrix_shape": (12, 401408),
        "matrix_dtype": np.dtype("float32"),
        "train_idx": np.asarray([0, 1, 3, 5, 8, 11], dtype=np.int64),
        "pca_components": 4,
        "pca_solver": "randomized",
        "pca_whiten": False,
        "random_seed": 123,
    }
    cpu_key = neural_alignment._pca_cache_key(**common)
    gpu_key = neural_alignment._pca_cache_key(**common, **_gpu_pca_kwargs())
    gpu_batch_variant = neural_alignment._pca_cache_key(
        **common,
        **{
            **_gpu_pca_kwargs(),
            "pca_transform_batch_size": 512,
        },
    )

    assert cpu_key != gpu_key
    assert gpu_key != gpu_batch_variant


def test_cuda_pca_cache_hit_is_loadable_without_cuda(tmp_path, monkeypatch):
    features = np.arange(48, dtype=np.float32).reshape(6, 8)
    train_idx = np.asarray([0, 1, 2, 3], dtype=np.int64)
    kwargs = {
        "cache_source": "artifact-digest",
        "layer": "embedding",
        "input_shape": [8],
        "matrix_shape": features.shape,
        "matrix_dtype": features.dtype,
        "train_idx": train_idx,
        "pca_components": 2,
        "pca_solver": "randomized",
        "pca_whiten": False,
        "random_seed": 123,
        **_gpu_pca_kwargs(),
    }
    cache_key = neural_alignment._pca_cache_key(**kwargs)
    reduced = np.arange(12, dtype=np.float32).reshape(6, 2)
    np.save(tmp_path / f"{cache_key}.npy", reduced, allow_pickle=False)
    (tmp_path / f"{cache_key}.json").write_text(
        json.dumps(
            {
                "effective_components": 2,
                "pca_backend": "torch_cuda_lowrank_v1",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "torch", None)

    loaded, metadata = neural_alignment._fit_transform_flatten_pca(
        features,
        layer="embedding",
        input_shape=[8],
        train_idx=train_idx,
        pca_components=2,
        pca_solver="randomized",
        pca_whiten=False,
        random_seed=123,
        cache_dir=tmp_path,
        cache_source="artifact-digest",
        **_gpu_pca_kwargs(),
    )

    assert np.array_equal(loaded, reduced)
    assert metadata["cache_hit"] is True
    assert metadata["pca_backend"] == "torch_cuda_lowrank_v1"


def test_cuda_pca_cache_miss_rejects_non_gpu_execution(monkeypatch):
    fake_torch = types.SimpleNamespace(
        __version__="2.12.0+cu130",
        version=types.SimpleNamespace(cuda="13.0"),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(RuntimeError, match="scheduled CUDA GPU"):
        neural_alignment._fit_transform_flatten_pca(
            np.arange(48, dtype=np.float32).reshape(6, 8),
            layer="embedding",
            input_shape=[8],
            train_idx=np.asarray([0, 1, 2, 3], dtype=np.int64),
            pca_components=2,
            pca_solver="randomized",
            pca_whiten=False,
            random_seed=123,
            **_gpu_pca_kwargs(),
        )


def test_cuda_pca_full_feasible_rank_keeps_randomized_solver(monkeypatch):
    features = np.arange(36, dtype=np.float32).reshape(9, 4)
    train_idx = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
    captured: dict[str, object] = {}

    def fake_cuda_pca(matrix, **kwargs):
        captured.update(kwargs)
        return (
            np.asarray(matrix, dtype=np.float32),
            1.0,
            {
                "pca_backend_runtime_version": "2.12.0+cu130",
                "pca_backend_runtime_cuda_version": "13.0",
                "pca_backend_device": "NVIDIA H100 80GB HBM3",
                "pca_backend_peak_device_memory_bytes": 0,
            },
        )

    monkeypatch.setattr(
        neural_alignment,
        "_fit_transform_flatten_pca_torch_cuda",
        fake_cuda_pca,
    )

    reduced, metadata = neural_alignment._fit_transform_flatten_pca(
        features,
        layer="decoder_query",
        input_shape=[4],
        train_idx=train_idx,
        pca_components=512,
        pca_solver="randomized",
        pca_whiten=False,
        random_seed=123,
        **_gpu_pca_kwargs(),
    )

    assert reduced.shape == (9, 4)
    assert captured["pca_components"] == 4
    assert metadata["requested_components"] == 512
    assert metadata["effective_components"] == 4
    assert metadata["pca_solver"] == "randomized"
    assert metadata["pca_backend"] == "torch_cuda_lowrank_v1"


def test_fixed_pca_rank_grid_realizes_full_available_low_dimensional_prefix():
    realized, mapping = neural_alignment._realized_fixed_pca_ranks(
        [32, 64, 128, 256, 512],
        effective_components=384,
    )

    assert realized == [32, 64, 128, 256, 384]
    assert mapping == [
        {"requested_pca_rank": 32, "effective_pca_rank": 32},
        {"requested_pca_rank": 64, "effective_pca_rank": 64},
        {"requested_pca_rank": 128, "effective_pca_rank": 128},
        {"requested_pca_rank": 256, "effective_pca_rank": 256},
        {"requested_pca_rank": 512, "effective_pca_rank": 384},
    ]


def _representation(index: int, layer: str) -> dict[str, str]:
    return {
        "representation_id": f"p1.test_model.canonical.a{index}",
        "canonical_representation_id": f"p1.test_model.canonical.a{index}",
        "model_id": "test_model",
        "runtime_model_id": "test_model",
        "family": "TestFamily",
        "model_role": "test visual representation",
        "stratum": "confirmatory",
        "anchor": f"a{index}",
        "feature_key": layer,
        "extraction_boundary": "post_block_pre_final_norm",
        "tensor_topology": "nchw",
        "special_token_policy": "none",
        "adaptive_spatialization": "none",
        "condition": "image_only",
        "preprocessing_profile": "canonical_letterbox_14x14",
        "source": "https://example.test/source",
        "source_revision": "revision",
        "source_digest": "a" * 64,
        "checkpoint": "test-checkpoint",
        "checkpoint_digest": "b" * 64,
        "representation_contract_digest": "c" * 64,
    }


def test_geometry_writer_accepts_fixed_representation_identity_fields(tmp_path):
    representation = _representation(1, "blocks.2")
    row = {
        "dataset": "nsd_algonauts",
        "model": "test_model",
        **{
            field: representation.get(field, "")
            for field in neural_alignment._FIXED_REPRESENTATION_IDENTITY_FIELDS
        },
        "subject_id": "subj01",
        "roi": "V1",
        "layer": "p1.test_model.canonical.a1",
        "geometry_method": "debiased_linear_cka",
        "score": 0.5,
    }
    path = tmp_path / "geometry_scores.csv"

    neural_alignment._write_geometry_rows(path, [row])

    with path.open("r", encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert written[0]["representation_id"] == "p1.test_model.canonical.a1"
    assert written[0]["representation_contract_digest"] == "c" * 64


def test_external_union_artifact_is_indexed_to_exact_roi_consumer_subset(tmp_path):
    artifact = tmp_path / "artifact"
    writer = ExternalArtifactWriter(
        artifact,
        model_id="test_model",
        provenance={
            "model_id": "test_model",
            "repository": "test",
            "repository_commit": "a" * 40,
            "environment_hash": "b" * 64,
            "checkpoint_hash": "c" * 64,
            "seed": 123,
            "hardware": {"device": "cpu"},
            "preprocessing": {"profile": "test"},
        },
    )
    image_ids = ["image-a", "image-b", "image-c", "image-d", "image-e"]
    features = np.arange(5 * 2 * 2, dtype=np.float32).reshape(5, 2, 2)
    writer.write_batch(image_ids=image_ids, features={"layer": features})
    writer.finalize()
    consumer_ids = ["image-d", "image-b", "image-e"]
    dataset = [
        {
            "image_id": image_id,
            "metadata": {
                "roi_responses": np.asarray([index, index + 1], dtype=np.float32),
                "noise_ceiling": np.ones(2, dtype=np.float32),
            },
        }
        for index, image_id in enumerate(consumer_ids)
    ]

    collection, _manifest = neural_alignment._collect_external_features_and_responses(
        dataset=dataset,
        artifact_path=artifact,
        layers=["layer"],
        response_key="roi_responses",
        noise_ceiling_key="noise_ceiling",
        feature_reduction="selection_raw",
        verify_hashes=True,
        feature_storage_dir=tmp_path / "shared_cache",
    )

    collected_ids, _responses, collected, _shapes, _metadata, _ceilings = collection
    expected_indices = [image_ids.index(image_id) for image_id in consumer_ids]
    assert collected_ids == consumer_ids
    assert np.array_equal(collected["layer"], features[expected_indices])
    assert (tmp_path / "shared_cache" / "memmap_index.json").is_file()


def test_grouped_fixed_split_is_order_independent_and_keeps_duplicates_together():
    image_ids = ["image-c", "image-a", "image-b", "image-a", "image-d", "image-e"]
    split = neural_alignment._fixed_grouped_split_indices(
        image_ids,
        train_fraction=0.8,
        validation_fraction=0.25,
        seed=123,
    )
    reversed_split = neural_alignment._fixed_grouped_split_indices(
        list(reversed(image_ids)),
        train_fraction=0.8,
        validation_fraction=0.25,
        seed=123,
    )

    assert split["split_digest"] == reversed_split["split_digest"]
    role_sets = [
        set(split["train_groups"]),
        set(split["validation_groups"]),
        set(split["test_groups"]),
    ]
    assert all(left.isdisjoint(right) for i, left in enumerate(role_sets) for right in role_sets[i + 1 :])
    image_a_roles = [
        role
        for role, indices in (
            ("train", split["train_idx"]),
            ("validation", split["validation_idx"]),
            ("test", split["test_idx"]),
        )
        if any(image_ids[int(index)] == "image-a" for index in indices)
    ]
    assert len(image_a_roles) == 1


def test_fixed_representation_config_rejects_legacy_selection_and_bad_digests():
    representation = _representation(1, "blocks.2")
    representation["selected_layer"] = "blocks.2"
    with pytest.raises(ValueError, match="legacy layer-selection"):
        neural_alignment._fixed_representation_configs(
            {
                "representation_mode": "fixed_representations",
                "fixed_representations": [representation],
            }
        )

    representation.pop("selected_layer")
    representation["source_digest"] = "not-a-digest"
    with pytest.raises(ValueError, match="invalid SHA-256"):
        neural_alignment._fixed_representation_configs(
            {
                "representation_mode": "fixed_representations",
                "fixed_representations": [representation],
            }
        )


def test_fixed_publication_config_freezes_pca_and_ridge_grids():
    neural_config = {
        "representation_mode": "fixed_representations",
        "fixed_representations": [_representation(1, "blocks.2")],
        "encoding_method": "ridge",
        "feature_reduction": "flatten_pca",
        "metric": "correlation",
        "pca_max_components": 512,
        "pca_rank_candidates": [32, 64, 128, 256, 512],
        "ridge_alphas": [10.0**exponent for exponent in range(-3, 7)],
    }
    neural_alignment._validate_fixed_representation_neural_config(
        neural_config,
        encoding_method="ridge",
        feature_reduction="flatten_pca",
        metric="correlation",
        selection_enabled=False,
    )
    neural_config["pca_rank_candidates"] = [64, 128, 256, 512]
    with pytest.raises(ValueError, match="PCA prefixes"):
        neural_alignment._validate_fixed_representation_neural_config(
            neural_config,
            encoding_method="ridge",
            feature_reduction="flatten_pca",
            metric="correlation",
            selection_enabled=False,
        )


def test_fixed_representation_requires_canonical_nchw_14x14():
    with pytest.raises(ValueError, match="NCHW"):
        neural_alignment._validate_fixed_feature_topology(
            np.zeros((8, 32), dtype=np.float32),
            representation_id="p1.test.canonical.a1",
        )
    with pytest.raises(ValueError, match="14x14"):
        neural_alignment._validate_fixed_feature_topology(
            np.zeros((8, 32, 7, 7), dtype=np.float32),
            representation_id="p1.test.canonical.a1",
        )


def test_fixed_representation_helper_scores_each_tensor_without_layer_selection():
    rng = np.random.default_rng(5)
    num_items = 24
    latent = rng.normal(size=(num_items, 5)).astype(np.float32)
    responses = np.stack(
        [
            latent[:, 0] + 0.1 * latent[:, 1],
            latent[:, 2] - 0.2 * latent[:, 3],
        ],
        axis=1,
    ).astype(np.float32)
    spatial = np.ones((1, 1, 14, 14), dtype=np.float32)
    features = {
        "blocks.2": latent[:, :, None, None] * spatial,
        "blocks.5": (
            np.concatenate([latent[:, ::-1], latent[:, :1]], axis=1)[:, :, None, None]
            * spatial
        ),
    }
    representations = [
        neural_alignment._fixed_representation_configs(
            {
                "representation_mode": "fixed_representations",
                "fixed_representations": [_representation(1, "blocks.2")],
            }
        )[0],
        neural_alignment._fixed_representation_configs(
            {
                "representation_mode": "fixed_representations",
                "fixed_representations": [_representation(2, "blocks.5")],
            }
        )[0],
    ]

    rows, target_rows, reduced, metadata, artifact = (
        neural_alignment._fit_and_score_fixed_representations(
            features,
            responses,
            image_ids=[f"image-{index:03d}" for index in range(num_items)],
            representations=representations,
            feature_shapes={"blocks.2": [5, 14, 14], "blocks.5": [6, 14, 14]},
            train_fraction=0.8,
            validation_fraction=0.25,
            ridge_alphas=[0.1, 1.0],
            pca_rank_candidates=[2, 4],
            pca_max_components=4,
            pca_solver="full",
            pca_whiten=False,
            seed=123,
            row_context={
                "dataset": "synthetic",
                "model": "test_model",
                "subject_id": "subj01",
                "roi": "V1",
                **neural_alignment._unmasked_target_metadata(2),
            },
            noise_ceiling=np.asarray([0.5, 1.0], dtype=np.float32),
            target_indices=np.asarray([3, 8], dtype=np.int64),
        )
    )

    expected_ids = {
        "p1.test_model.canonical.a1",
        "p1.test_model.canonical.a2",
    }
    assert {row["representation_id"] for row in rows} == expected_ids
    assert set(reduced) == expected_ids
    assert all("selected_layer" not in row for row in rows + target_rows)
    assert all(row["primary_neural_score"] == "raw_pearson_r" for row in rows)
    assert all("raw_pearson_r" in row for row in rows + target_rows)
    assert all("noise_normalized_score" in row for row in rows + target_rows)
    assert all(row["pca_rank_requested"] == row["pca_rank"] for row in rows)
    assert all(row["pca_rank_was_clipped"] is False for row in rows)
    assert metadata["pca_rank_realization_policy"] == (
        "clip_each_requested_rank_to_available_components_then_deduplicate"
    )
    assert {row["target_index"] for row in target_rows} == {3, 8}
    assert len({row["split_id"] for row in rows}) == 1
    assert metadata["selection_scope"] == "within_fixed_representation_only"
    assert artifact["independent_layer_selection"] is False
    assert set(artifact["outer_train_image_ids"]).isdisjoint(artifact["test_image_ids"])
    for representation in artifact["representations"]:
        assert representation["inner_pca"]["train_only_fit"] is True
        assert representation["final_pca"]["train_only_fit"] is True
        assert representation["inner_pca"]["n_train_fit"] == len(
            artifact["inner_train_image_ids"]
        )
        assert representation["final_pca"]["n_train_fit"] == len(
            artifact["outer_train_image_ids"]
        )


def test_fixed_representation_helper_scores_realized_low_dimensional_grid():
    rng = np.random.default_rng(17)
    num_items = 30
    features = rng.normal(size=(num_items, 4)).astype(np.float32)
    responses = np.stack(
        [features[:, 0] + features[:, 1], features[:, 2] - features[:, 3]],
        axis=1,
    ).astype(np.float32)
    representation = _representation(1, "decoder_query.step_0")
    representation["stratum"] = "positive_control_mechanistic"
    representation["source_tensor_topology"] = "bnc"
    representation["native_boundary_topology"] = "bnc"
    representation["tensor_topology"] = "bnc"

    rows, _, _, metadata, artifact = (
        neural_alignment._fit_and_score_fixed_representations(
            {"decoder_query.step_0": features},
            responses,
            image_ids=[f"image-{index:03d}" for index in range(num_items)],
            representations=[representation],
            feature_shapes={"decoder_query.step_0": [4]},
            train_fraction=0.8,
            validation_fraction=0.25,
            ridge_alphas=[0.1, 1.0],
            pca_rank_candidates=[2, 6],
            pca_max_components=6,
            pca_solver="full",
            pca_whiten=False,
            seed=123,
            row_context={
                "dataset": "synthetic",
                "model": "test_model",
                "subject_id": "subj01",
                "roi": "V1",
                **neural_alignment._unmasked_target_metadata(2),
            },
            noise_ceiling=np.asarray([0.5, 1.0], dtype=np.float32),
            target_indices=np.asarray([0, 1], dtype=np.int64),
        )
    )

    representation_artifact = artifact["representations"][0]
    assert representation_artifact["pca_rank_candidates_requested"] == [2, 6]
    assert representation_artifact["pca_rank_candidates_effective"] == [2, 4]
    assert representation_artifact["pca_rank_candidate_mapping"] == [
        {"requested_pca_rank": 2, "effective_pca_rank": 2},
        {"requested_pca_rank": 6, "effective_pca_rank": 4},
    ]
    assert {
        candidate["pca_rank"]
        for candidate in representation_artifact["candidate_rows"]
    } == {2, 4}
    assert metadata["pca_rank_realization_policy"] == (
        "clip_each_requested_rank_to_available_components_then_deduplicate"
    )
    assert rows[0]["pca_rank"] in {2, 4}
    assert rows[0]["pca_rank_requested"] in {2, 6}
    assert rows[0]["pca_rank_was_clipped"] == (
        rows[0]["pca_rank_requested"] != rows[0]["pca_rank"]
    )


def test_run_fixed_representation_mode_omits_selected_layer_from_public_outputs(
    tmp_path,
    monkeypatch,
):
    num_items = 60

    class SyntheticDataset:
        def __len__(self):
            return num_items

        def __iter__(self):
            for index in range(num_items):
                value = float(index) / 10.0
                yield {
                    "image_id": f"image-{index:03d}",
                    "image": value,
                    "roi_responses": np.asarray(
                        [np.sin(value), np.cos(value)],
                        dtype=np.float32,
                    ),
                    "noise_ceiling": np.asarray([0.5, 1.0], dtype=np.float32),
                    "metadata": {"subject_id": "subj01", "roi": "V1"},
                }

    class SyntheticModel:
        def get_features(self, value, layers):
            scalar = float(value)
            base = np.asarray(
                [
                    np.sin((feature + 1.0) * scalar)
                    + np.cos((feature + 0.5) * scalar)
                    + scalar / (feature + 1.0)
                    for feature in range(40)
                ],
                dtype=np.float32,
            )
            spatial = np.ones((1, 14, 14), dtype=np.float32)
            return {
                layer: (base[:, None, None] + float(index) * 0.01) * spatial
                for index, layer in enumerate(layers)
            }

    output_dir = tmp_path / "fixed-neural"
    config = {
        "seed": 123,
        "device": "cpu",
        "dataset": {"name": "synthetic", "label": "synthetic"},
        "model": {"name": "test_model"},
        "output": {"dir": str(output_dir)},
        "neural": {
            "representation_mode": "fixed_representations",
            "fixed_representations": [
                _representation(1, "blocks.2"),
                _representation(2, "blocks.5"),
            ],
            "response_key": "roi_responses",
            "noise_ceiling_key": "noise_ceiling",
            "encoding_method": "ridge",
            "feature_reduction": "flatten_pca",
            "metric": "correlation",
            "train_fraction": 0.8,
            "validation_fraction": 0.2,
            "pca_max_components": 4,
            "pca_rank_candidates": [2, 4],
            "pca_solver": "randomized",
            "pca_whiten": False,
            "ridge_alphas": [10.0**exponent for exponent in range(-3, 7)],
            "require_noise_ceiling": True,
            "mask_nonpositive_noise_ceiling_targets": True,
            "noise_ceiling_min_valid_targets": 1,
            "noise_ceiling_min_valid_fraction": 1.0,
            "rsa": {"enabled": False},
            "geometry": {"enabled": False},
        },
    }
    monkeypatch.setattr(neural_alignment, "load_experiment_config", lambda _path: config)
    monkeypatch.setattr(
        neural_alignment,
        "_validate_fixed_representation_neural_config",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(neural_alignment, "build_dataset", lambda _config: SyntheticDataset())
    monkeypatch.setattr(neural_alignment, "build_model", lambda _config: SyntheticModel())
    monkeypatch.setattr(
        neural_alignment,
        "preprocess_image_for_model",
        lambda image, *, config, device: image,
    )

    result = neural_alignment.run_neural_alignment(tmp_path / "unused.yaml")

    assert result["representation_mode"] == "fixed_representations"
    assert "selected_layer" not in result
    assert all("selected_layer" not in row for row in result["score_rows"])
    with (output_dir / "encoding_scores.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        score_rows = list(csv.DictReader(handle))
    assert {row["representation_id"] for row in score_rows} == {
        "p1.test_model.canonical.a1",
        "p1.test_model.canonical.a2",
    }
    assert {
        row["ridge_path_solver"] for row in score_rows
    } == {"shared_sufficient_statistics_exact_solve"}
    assert "selected_layer" not in score_rows[0]
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "selected_layer" not in metadata
    artifact = json.loads(
        (output_dir / "fixed_representation_artifact.json").read_text(encoding="utf-8")
    )
    assert artifact["independent_layer_selection"] is False
