"""Small neural encoding experiment runner."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from hma.datasets import build_dataset
from hma.external.artifacts import (
    load_external_features,
    load_external_features_to_memmaps,
)
from hma.models import build_model
from hma.neural import (
    SpatialReadoutConfig,
    benchmark_encoding_target_scores,
    bootstrap_geometry_interval,
    compare_rdms,
    compute_rdm,
    debiased_linear_cka,
    deterministic_subset_indices,
    evaluate_encoding,
    fit_ridge_encoding,
    fit_ridge_encoding_from_statistics,
    prepare_ridge_encoding_statistics,
    fit_spatial_readout,
    fuse_spatial_feature_layers,
    linear_cka,
    predict_ridge_encoding,
    predict_spatial_readout,
    save_activations,
    subset_rsa,
)
from hma.preprocessing import preprocess_image_for_model
from hma.utils.config import load_experiment_config
from hma.utils.device import resolve_device
from hma.utils.paths import ensure_dir, resolve_path


_FIXED_REPRESENTATION_MODE = "fixed_representations"
_PCA_BACKEND_SKLEARN_CPU = "sklearn_cpu_randomized_v1"
_PCA_BACKEND_TORCH_CUDA = "torch_cuda_lowrank_v1"
_PCA_BACKENDS = {
    _PCA_BACKEND_SKLEARN_CPU,
    _PCA_BACKEND_TORCH_CUDA,
}
_FIXED_PCA_RANK_REALIZATION_POLICY = (
    "clip_each_requested_rank_to_available_components_then_deduplicate"
)
_FIXED_REPRESENTATION_IDENTITY_FIELDS = (
    "representation_id",
    "canonical_representation_id",
    "model_id",
    "runtime_model_id",
    "family",
    "model_role",
    "stratum",
    "anchor",
    "extraction_boundary",
    "source_tensor_topology",
    "native_boundary_topology",
    "tensor_topology",
    "special_token_policy",
    "adaptive_spatialization",
    "condition",
    "representation_construction",
    "preprocessing_profile",
    "source",
    "source_revision",
    "implementation_source",
    "implementation_revision",
    "source_digest",
    "checkpoint",
    "checkpoint_digest",
    "representation_contract_digest",
)


def run_neural_alignment(config_path: str | Path) -> dict[str, Any]:
    """Run legacy neural alignment or fixed-representation publication encoding."""
    config = load_experiment_config(config_path)
    output_dir = ensure_dir(resolve_path(config["output"]["dir"]))
    run_started = time.perf_counter()
    neural_config = dict(config.get("neural", {}))
    fixed_representation_mode = _fixed_representation_mode_enabled(neural_config)
    fixed_representations = _fixed_representation_configs(neural_config)
    layers = (
        _unique_preserving(
            [str(representation["feature_key"]) for representation in fixed_representations]
        )
        if fixed_representation_mode
        else [str(layer) for layer in neural_config.get("layers", ["embedding"])]
    )
    response_key = str(neural_config.get("response_key", "roi_responses"))
    noise_ceiling_key = str(neural_config.get("noise_ceiling_key", "noise_ceiling"))
    alpha = float(neural_config.get("ridge_alpha", 1.0))
    ridge_alphas = _optional_float_list(neural_config.get("ridge_alphas"))
    validation_fraction = float(
        neural_config.get(
            "validation_fraction",
            neural_config.get("validation_fraction_of_train", 0.2),
        )
    )
    train_fraction = float(neural_config.get("train_fraction", 0.8))
    metric = str(neural_config.get("metric", "correlation"))
    seed = int(neural_config.get("seed", config.get("seed", 0)))
    encoding_method = str(neural_config.get("encoding_method", "ridge"))
    feature_reduction = str(neural_config.get("feature_reduction", "flatten"))
    layer_fusion = str(neural_config.get("layer_fusion", ""))
    selection_config = dict(neural_config.get("selection", {}))
    selection_enabled = bool(selection_config.get("enabled", False))
    if fixed_representation_mode:
        _validate_fixed_representation_neural_config(
            neural_config,
            encoding_method=encoding_method,
            feature_reduction=feature_reduction,
            metric=metric,
            selection_enabled=selection_enabled,
        )
    selection_primary_score = str(
        selection_config.get("primary_score", "mean_noise_normalized_score")
    )
    if selection_enabled:
        _validate_selection_primary_score(selection_primary_score)
    if encoding_method not in {"ridge", "learned_spatial_readout"}:
        raise ValueError("neural.encoding_method must be 'ridge' or 'learned_spatial_readout'")
    selection_candidates = (
        _selection_candidate_configs(
            neural_config,
            layers=layers,
            feature_reduction=(
                "learned_spatial_readout"
                if encoding_method == "learned_spatial_readout"
                else feature_reduction
            ),
            default_seed=seed,
        )
        if selection_enabled
        else []
    )
    if selection_enabled:
        layers = _unique_preserving([str(candidate["layer"]) for candidate in selection_candidates])
    feature_reduction_config = (
        {}
        if fixed_representation_mode or selection_enabled
        else _feature_reduction_config(
            neural_config,
            feature_reduction=feature_reduction,
            default_seed=seed,
        )
    )
    rsa_config = dict(neural_config.get("rsa", {}))
    if (
        encoding_method == "learned_spatial_readout"
        and layer_fusion
        and bool(rsa_config.get("enabled", False))
    ):
        raise ValueError("Multi-layer learned_spatial_readout smoke runs must keep RSA disabled")
    _print_progress(
        "neural_alignment start "
        f"config={config_path} output={output_dir} "
        f"model={config.get('model', {}).get('name')} "
        f"dataset={config.get('dataset', {}).get('label') or config.get('dataset', {}).get('name')} "
        f"layers={len(layers)} encoding_method={encoding_method} selection={selection_enabled}"
    )

    dataset = build_dataset(config)
    external_artifact_config = dict(config.get("external_artifact", {}))
    external_artifact_path = external_artifact_config.get("path")
    external_artifact_manifest: dict[str, Any] | None = None
    collection_feature_reduction = (
        "selection_raw"
        if fixed_representation_mode
        or selection_enabled
        or encoding_method == "learned_spatial_readout"
        else feature_reduction
    )
    if external_artifact_path:
        device = "external_artifact"
        configured_feature_cache = external_artifact_config.get("feature_cache_dir")
        collection, external_artifact_manifest = _collect_external_features_and_responses(
            dataset=dataset,
            artifact_path=resolve_path(external_artifact_path),
            layers=layers,
            response_key=response_key,
            noise_ceiling_key=noise_ceiling_key,
            feature_reduction=collection_feature_reduction,
            verify_hashes=bool(external_artifact_config.get("verify_hashes", True)),
            feature_storage_dir=(
                resolve_path(configured_feature_cache)
                if configured_feature_cache
                else output_dir / "feature_cache"
                if collection_feature_reduction == "selection_raw"
                else None
            ),
        )
    else:
        model = build_model(config)
        device = resolve_device(config.get("device", "auto"))
        _move_model_to_device(model, device)
        collection = _collect_features_and_responses(
            dataset=dataset,
            model=model,
            config=config,
            layers=layers,
            response_key=response_key,
            noise_ceiling_key=noise_ceiling_key,
            device=device,
            feature_reduction=collection_feature_reduction,
            feature_storage_dir=(
                output_dir / "feature_cache"
                if fixed_representation_mode
                or selection_enabled
                or encoding_method == "learned_spatial_readout"
                else None
            ),
        )
    image_ids, responses, features_by_layer, feature_shapes, item_metadata, noise_ceiling = collection
    _print_progress(
        "neural_alignment collected "
        f"items={len(image_ids)} response_shape={responses.shape} "
        f"layers={len(features_by_layer)} elapsed_seconds={time.perf_counter() - run_started:.3f}"
    )
    if len(image_ids) < 2:
        raise ValueError("Neural alignment requires at least two response-bearing items")
    require_noise_ceiling = bool(
        neural_config.get(
            "require_noise_ceiling",
            fixed_representation_mode or selection_enabled,
        )
    )
    if require_noise_ceiling:
        _require_complete_noise_ceiling(
            noise_ceiling,
            num_targets=responses.shape[1],
            key=noise_ceiling_key,
        )
    target_indices = np.arange(responses.shape[1], dtype=np.int64)
    target_mask_metadata: dict[str, Any] = _unmasked_target_metadata(responses.shape[1])
    if bool(neural_config.get("mask_nonpositive_noise_ceiling_targets", require_noise_ceiling)):
        (
            responses,
            noise_ceiling,
            target_indices,
            target_mask_metadata,
        ) = _apply_noise_ceiling_target_mask(
            responses,
            noise_ceiling,
            key=noise_ceiling_key,
            min_valid_targets=int(neural_config.get("noise_ceiling_min_valid_targets", 1)),
            min_valid_fraction=float(
                neural_config.get("noise_ceiling_min_valid_fraction", 0.0)
            ),
        )
        _print_progress(
            "neural_alignment noise_ceiling_target_mask "
            f"original={target_mask_metadata['original_num_targets']} "
            f"retained={target_mask_metadata['valid_noise_ceiling_targets']} "
            f"zero_excluded={target_mask_metadata['zero_noise_ceiling_targets']} "
            f"invalid={target_mask_metadata['invalid_noise_ceiling_targets']}"
        )
    if external_artifact_manifest is not None:
        _configure_pca_cache(
            selection_candidates,
            feature_reduction_config,
            neural_config=neural_config,
            artifact_manifest=external_artifact_manifest,
            image_ids=image_ids,
        )

    selection_result: dict[str, Any] | None = None
    learned_readout_result: dict[str, Any] | None = None
    fixed_representation_result: dict[str, Any] | None = None
    row_context = {
        **_score_row_context(config, item_metadata),
        **target_mask_metadata,
    }
    _print_progress(
        "neural_alignment scoring start "
        f"encoding_method={encoding_method} selection={selection_enabled}"
    )
    if fixed_representation_mode:
        (
            score_rows,
            target_score_rows,
            reduced_features_by_layer,
            feature_reduction_metadata,
            fixed_representation_result,
        ) = _fit_and_score_fixed_representations(
            features_by_layer,
            responses,
            image_ids=image_ids,
            representations=fixed_representations,
            feature_shapes=feature_shapes,
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
            ridge_alphas=(ridge_alphas or [alpha]),
            pca_rank_candidates=_fixed_pca_rank_candidates(neural_config),
            pca_max_components=int(neural_config.get("pca_max_components", 512)),
            pca_solver=str(neural_config.get("pca_solver", "randomized")),
            pca_whiten=bool(neural_config.get("pca_whiten", False)),
            seed=seed,
            row_context=row_context,
            noise_ceiling=noise_ceiling,
            target_indices=target_indices,
            pca_cache_dir=neural_config.get("pca_cache_dir"),
            pca_cache_source=neural_config.get("pca_cache_source"),
            pca_backend=str(
                neural_config.get("pca_backend", _PCA_BACKEND_SKLEARN_CPU)
            ),
            pca_backend_version=str(neural_config.get("pca_backend_version", "")),
            pca_cuda_version=str(neural_config.get("pca_cuda_version", "")),
            pca_randomized_oversamples=int(
                neural_config.get("pca_randomized_oversamples", 10)
            ),
            pca_randomized_power_iterations=int(
                neural_config.get("pca_randomized_power_iterations", 7)
            ),
            pca_transform_batch_size=int(
                neural_config.get("pca_transform_batch_size", 64)
            ),
            pca_allow_tf32=bool(neural_config.get("pca_allow_tf32", False)),
            pca_deterministic_algorithms=bool(
                neural_config.get("pca_deterministic_algorithms", True)
            ),
            pca_cuda_device_family=str(
                neural_config.get("pca_cuda_device_family", "")
            ),
            pca_cuda_min_device_memory_bytes=int(
                neural_config.get("pca_cuda_min_device_memory_bytes", 0)
            ),
        )
    elif encoding_method == "learned_spatial_readout" and selection_enabled:
        (
            score_rows,
            target_score_rows,
            reduced_features_by_layer,
            feature_reduction_metadata,
            learned_readout_result,
            selection_result,
        ) = _select_learned_readout_candidate_and_score_final(
            features_by_layer,
            responses,
            image_ids=image_ids,
            candidates=selection_candidates,
            feature_shapes=feature_shapes,
            train_fraction=train_fraction,
            metric=metric,
            seed=seed,
            device=device,
            selection_config=selection_config,
            learned_config=dict(neural_config.get("learned_readout", {})),
            row_context=row_context,
            noise_ceiling=noise_ceiling,
            target_indices=target_indices,
        )
    elif encoding_method == "learned_spatial_readout":
        (
            score_rows,
            target_score_rows,
            reduced_features_by_layer,
            feature_reduction_metadata,
            learned_readout_result,
        ) = _fit_and_score_learned_spatial_readout(
            features_by_layer,
            responses,
            layers=layers,
            feature_shapes=feature_shapes,
            train_fraction=train_fraction,
            metric=metric,
            seed=seed,
            device=device,
            learned_config=dict(neural_config.get("learned_readout", {})),
            layer_fusion=layer_fusion,
            row_context=row_context,
            noise_ceiling=noise_ceiling,
            image_ids=image_ids,
            target_indices=target_indices,
        )
    elif selection_enabled:
        (
            score_rows,
            target_score_rows,
            reduced_features_by_layer,
            feature_reduction_metadata,
            selection_result,
        ) = _select_candidate_and_score_final(
            features_by_layer,
            responses,
            image_ids=image_ids,
            candidates=selection_candidates,
            feature_shapes=feature_shapes,
            train_fraction=train_fraction,
            alpha=alpha,
            ridge_alphas=ridge_alphas,
            metric=metric,
            seed=seed,
            selection_config=selection_config,
            row_context=row_context,
            noise_ceiling=noise_ceiling,
            target_indices=target_indices,
        )
    else:
        (
            score_rows,
            target_score_rows,
            reduced_features_by_layer,
            feature_reduction_metadata,
        ) = _fit_and_score_layers(
            features_by_layer,
            responses,
            layers=layers,
            feature_shapes=feature_shapes,
            train_fraction=train_fraction,
            alpha=alpha,
            ridge_alphas=ridge_alphas,
            validation_fraction=validation_fraction,
            metric=metric,
            seed=seed,
            feature_reduction=feature_reduction,
            feature_reduction_config=feature_reduction_config,
            row_context=row_context,
            noise_ceiling=noise_ceiling,
            target_indices=target_indices,
        )
    activation_payload = (
        {"image_ids": np.asarray(image_ids, dtype=object)}
        if encoding_method == "learned_spatial_readout"
        else {"image_ids": np.asarray(image_ids, dtype=object), **reduced_features_by_layer}
    )
    activation_path = save_activations(activation_payload, output_dir / "activations.npz")
    _print_progress(f"neural_alignment wrote activations={activation_path}")
    feature_reduction_metadata_path = output_dir / "feature_reduction_metadata.json"
    feature_reduction_metadata_path.write_text(
        json.dumps(feature_reduction_metadata, indent=2),
        encoding="utf-8",
    )
    scores_path = output_dir / "encoding_scores.csv"
    _write_score_rows(scores_path, score_rows)
    target_scores_path = output_dir / "encoding_target_scores.csv"
    _write_target_score_rows(target_scores_path, target_score_rows)
    _print_progress(
        "neural_alignment wrote encoding "
        f"scores={scores_path} target_scores={target_scores_path}"
    )
    rsa_rows: list[dict[str, Any]] = []
    rsa_path: Path | None = None
    if bool(rsa_config.get("enabled", False)):
        _print_progress("neural_alignment rsa start")
        rsa_feature_source = (
            reduced_features_by_layer
            if fixed_representation_mode or selection_enabled
            else features_by_layer
        )
        rsa_layers = (
            list(reduced_features_by_layer)
            if fixed_representation_mode
            else [str(selection_result["selected_candidate"]["layer"])]
            if selection_result
            else layers
        )
        rsa_rows = _compute_rsa_rows(
            rsa_feature_source,
            responses,
            layers=rsa_layers,
            feature_rdm_metric=str(rsa_config.get("rdm_metric", "correlation")),
            response_rdm_metric=str(rsa_config.get("response_rdm_metric", "correlation")),
            compare_method=str(rsa_config.get("compare_method", "spearman")),
            row_context=row_context,
        )
        if fixed_representation_mode:
            rsa_rows = _attach_fixed_representation_rows(
                rsa_rows,
                fixed_representations,
            )
        rsa_path = output_dir / "rsa_scores.csv"
        _write_rsa_rows(rsa_path, rsa_rows)
        _print_progress(f"neural_alignment rsa done rows={len(rsa_rows)} output={rsa_path}")

    geometry_config = dict(neural_config.get("geometry", {}))
    geometry_rows: list[dict[str, Any]] = []
    geometry_path: Path | None = None
    geometry_protocol = {
        "protocol": str(geometry_config.get("protocol", "legacy_geometry_protocol")),
        "methods": [str(method) for method in geometry_config.get("methods", ["linear_cka"])],
        "subset_sizes": [int(size) for size in geometry_config.get("subset_sizes", [])],
        "subset_seeds": [
            int(value)
            for value in geometry_config.get(
                "subset_seeds",
                [geometry_config.get("subset_seed", seed)],
            )
        ],
        "null_control_seeds": [
            int(value)
            for value in geometry_config.get(
                "null_control_seeds",
                geometry_config.get(
                    "subset_seeds",
                    [geometry_config.get("subset_seed", seed)],
                ),
            )
        ],
        "bootstrap_resamples": int(geometry_config.get("bootstrap_resamples", 0)),
        "bootstrap_confidence": float(geometry_config.get("bootstrap_confidence", 0.95)),
        "uncertainty_scope": str(geometry_config.get("uncertainty_scope", "")),
        "aggregate_uncertainty_outputs": [
            str(value)
            for value in geometry_config.get("aggregate_uncertainty_outputs", [])
        ],
    }
    if bool(geometry_config.get("enabled", False)):
        geometry_layers = (
            list(reduced_features_by_layer)
            if fixed_representation_mode
            else [str(selection_result["selected_candidate"]["layer"])]
            if selection_result
            else list(reduced_features_by_layer)
        )
        print(
            "geometry_stage=start "
            f"model={config.get('model', {}).get('name')} "
            f"dataset={config.get('dataset', {}).get('label')} "
            f"layers={len(geometry_layers)} "
            f"methods={','.join(geometry_protocol['methods'])} "
            f"subset_sizes={','.join(str(value) for value in geometry_protocol['subset_sizes']) or 'none'} "
            f"subset_seeds={','.join(str(value) for value in geometry_protocol['subset_seeds']) or 'none'} "
            f"bootstrap_resamples={geometry_protocol['bootstrap_resamples']}",
            flush=True,
        )
        geometry_started = time.perf_counter()
        geometry_rows = _compute_geometry_rows(
            reduced_features_by_layer,
            responses,
            layers=geometry_layers,
            methods=geometry_protocol["methods"],
            subset_sizes=geometry_protocol["subset_sizes"],
            subset_seeds=geometry_protocol["subset_seeds"],
            null_control_seeds=geometry_protocol["null_control_seeds"],
            bootstrap_resamples=geometry_protocol["bootstrap_resamples"],
            bootstrap_seed=int(geometry_config.get("bootstrap_seed", seed)),
            bootstrap_confidence=geometry_protocol["bootstrap_confidence"],
            row_context=row_context,
            model_feature_reduction=feature_reduction_metadata.get(
                "feature_reduction",
                feature_reduction,
            ),
        )
        if fixed_representation_mode:
            geometry_rows = _attach_fixed_representation_rows(
                geometry_rows,
                fixed_representations,
            )
        geometry_path = output_dir / "geometry_scores.csv"
        _write_geometry_rows(geometry_path, geometry_rows)
        print(
            "geometry_stage=done "
            f"model={config.get('model', {}).get('name')} "
            f"dataset={config.get('dataset', {}).get('label')} "
            f"rows={len(geometry_rows)} "
            f"elapsed_seconds={time.perf_counter() - geometry_started:.3f}",
            flush=True,
        )

    metadata = {
        "config_path": str(config_path),
        "dataset": config.get("dataset", {}).get("label") or config.get("dataset", {}).get("name"),
        "model": config.get("model", {}).get("name"),
        "model_name": config.get("model", {}).get("name"),
        "model_backend": config.get("model", {}).get("backend", "timm"),
        "model_pretrained": bool(config.get("model", {}).get("pretrained", False)),
        "external_artifact": (
            str(resolve_path(external_artifact_path)) if external_artifact_path else None
        ),
        "external_artifact_schema": (
            external_artifact_manifest.get("schema_version")
            if external_artifact_manifest
            else None
        ),
        "external_artifact_provenance": (
            external_artifact_manifest.get("provenance")
            if external_artifact_manifest
            else None
        ),
        "num_items": len(image_ids),
        "layers": layers,
        "response_key": response_key,
        "noise_ceiling_key": noise_ceiling_key,
        "noise_ceiling_available": noise_ceiling is not None,
        "noise_ceiling_source": _single_or_mixed(
            _unique_metadata_values(item_metadata, "noise_ceiling_source")
        ),
        "noise_ceiling_target_mask": target_mask_metadata,
        "encoding_method": encoding_method,
        "feature_reduction": (
            feature_reduction_metadata.get("feature_reduction", feature_reduction)
            if fixed_representation_mode
            else feature_reduction_metadata.get(
                "feature_reduction", "learned_spatial_readout"
            )
            if encoding_method == "learned_spatial_readout"
            else feature_reduction
        ),
        "feature_reduction_metadata": str(feature_reduction_metadata_path),
        "ridge_alpha": alpha,
        "ridge_alphas": ridge_alphas,
        "validation_fraction": validation_fraction,
        "train_fraction": train_fraction,
        "metric": metric,
        "metric_scope": _metric_scope_from_target_rows(target_score_rows),
        "alpha_selection_modes": sorted(
            {"within_representation_inner_validation"}
            if fixed_representation_mode
            else {str(row.get("alpha_selection_mode", "")) for row in score_rows}
        ),
        "selected_ridge_alphas": (
            {}
            if fixed_representation_mode
            else _selected_ridge_alpha_metadata(score_rows)
        ),
        "fixed_pca_ranks": (
            {
                str(row["representation_id"]): int(row["pca_rank"])
                for row in score_rows
            }
            if fixed_representation_mode
            else {}
        ),
        "fixed_pca_requested_ranks": (
            {
                str(row["representation_id"]): int(row["pca_rank_requested"])
                for row in score_rows
            }
            if fixed_representation_mode
            else {}
        ),
        "fixed_pca_rank_realization_policy": (
            _FIXED_PCA_RANK_REALIZATION_POLICY
            if fixed_representation_mode
            else ""
        ),
        "fixed_ridge_alphas": (
            {
                str(row["representation_id"]): float(row["alpha"])
                for row in score_rows
            }
            if fixed_representation_mode
            else {}
        ),
        "subjects": sorted(_unique_metadata_values(item_metadata, "subject_id")),
        "rois": sorted(_unique_metadata_values(item_metadata, "roi")),
        "activations": str(activation_path),
        "encoding_scores": str(scores_path),
        "encoding_target_scores": str(target_scores_path),
        "rsa_scores": str(rsa_path) if rsa_path is not None else None,
        "geometry_scores": str(geometry_path) if geometry_path is not None else None,
        "geometry_protocol": geometry_protocol,
        "selection_enabled": bool(selection_enabled),
        "selection_artifact": "",
        "selection_candidates": "",
        "selection_score": "",
        "learned_readout_metadata": "",
        "representation_mode": (
            _FIXED_REPRESENTATION_MODE if fixed_representation_mode else "legacy"
        ),
        "fixed_representation_artifact": "",
    }
    if not fixed_representation_mode:
        metadata.update(
            {
                "selected_layer": "",
                "selected_feature_reduction": "",
                "selected_ridge_alpha": "",
            }
        )
    if fixed_representation_result is not None:
        fixed_artifact_path = output_dir / "fixed_representation_artifact.json"
        fixed_artifact_path.write_text(
            json.dumps(fixed_representation_result, indent=2),
            encoding="utf-8",
        )
        metadata["fixed_representation_artifact"] = str(fixed_artifact_path)
    if learned_readout_result is not None:
        learned_metadata_path = output_dir / "learned_readout_metadata.json"
        learned_metadata_path.write_text(
            json.dumps(learned_readout_result["metadata"], indent=2),
            encoding="utf-8",
        )
        metadata["learned_readout_metadata"] = str(learned_metadata_path)
    if selection_result is not None:
        selection_candidates_path = output_dir / "selection_candidates.csv"
        _write_selection_candidate_rows(
            selection_candidates_path,
            selection_result["candidate_rows"],
        )
        selection_artifact_path = output_dir / "selection_artifact.json"
        selection_artifact_path.write_text(
            json.dumps(selection_result["artifact"], indent=2),
            encoding="utf-8",
        )
        selected_candidate = selection_result["selected_candidate"]
        selected_alpha = selection_result.get("selected_alpha", "")
        metadata.update(
            {
                "selection_artifact": str(selection_artifact_path),
                "selection_candidates": str(selection_candidates_path),
                "selected_layer": str(selected_candidate["layer"]),
                "selected_feature_reduction": str(selected_candidate["feature_reduction"]),
                "selected_ridge_alpha": (
                    "" if selected_alpha == "" else float(selected_alpha)
                ),
                "selection_score": float(selection_result["selection_score"]),
            }
        )
        del collection
        del features_by_layer
        gc.collect()
        _cleanup_feature_cache(output_dir / "feature_cache")
    if learned_readout_result is not None and selection_result is None:
        del collection
        del features_by_layer
        gc.collect()
        _cleanup_feature_cache(output_dir / "feature_cache")
    if fixed_representation_result is not None:
        del collection
        del features_by_layer
        gc.collect()
        _cleanup_feature_cache(output_dir / "feature_cache")
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _print_progress(
        "neural_alignment done "
        f"metadata={metadata_path} elapsed_seconds={time.perf_counter() - run_started:.3f}"
    )
    return {
        **metadata,
        "metadata": str(metadata_path),
        "score_rows": score_rows,
        "target_score_rows": target_score_rows,
        "rsa_rows": rsa_rows,
        "geometry_rows": geometry_rows,
    }


def _move_model_to_device(model: Any, device: str) -> None:
    torch_model = getattr(model, "model", model)
    to = getattr(torch_model, "to", None)
    if callable(to):
        to(device)


def _collect_features_and_responses(
    *,
    dataset: Any,
    model: Any,
    config: dict[str, Any],
    layers: list[str],
    response_key: str,
    noise_ceiling_key: str,
    device: str,
    feature_reduction: str,
    feature_storage_dir: Path | None = None,
) -> tuple[
    list[str],
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, list[int]],
    list[dict[str, Any]],
    np.ndarray | None,
]:
    image_ids: list[str] = []
    responses: list[np.ndarray] = []
    noise_ceilings: list[np.ndarray | None] = []
    item_metadata: list[dict[str, Any]] = []
    collected: dict[str, list[np.ndarray]] = {layer: [] for layer in layers}
    feature_memmaps: dict[str, np.ndarray] = {}
    feature_shapes: dict[str, list[int]] = {}
    total_items = _dataset_len(dataset)
    expected_items = total_items if feature_reduction == "selection_raw" else None
    progress_interval = _progress_interval(total_items)
    _print_progress(
        "neural_collect_model start "
        f"items={total_items if total_items is not None else 'unknown'} "
        f"layers={len(layers)} feature_reduction={feature_reduction} device={device}"
    )
    if feature_reduction == "selection_raw" and feature_storage_dir is not None:
        feature_storage_dir.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(dataset):
        response = _response_for_item(item, response_key)
        if response is None:
            raise ValueError(
                f"Dataset item {item.get('image_id', index)} is missing neural response '{response_key}'"
            )
        tensor = preprocess_image_for_model(item["image"], config=config, device=device)
        features = model.get_features(tensor, layers=layers)
        feature_dict = _normalize_feature_output(features, layers)
        image_ids.append(str(item.get("image_id", f"item_{index:04d}")))
        response_array = np.asarray(response, dtype=np.float32).ravel()
        responses.append(response_array)
        metadata = item.get("metadata", {})
        item_metadata.append(metadata if isinstance(metadata, dict) else {})
        noise_ceiling = _response_for_item(item, noise_ceiling_key)
        noise_ceilings.append(
            None
            if noise_ceiling is None
            else np.asarray(noise_ceiling, dtype=np.float32).ravel()
        )
        for layer in layers:
            feature_array = _feature_array(feature_dict[layer])
            feature_shapes.setdefault(layer, [int(dim) for dim in feature_array.shape])
            if feature_reduction == "selection_raw":
                if expected_items is not None and feature_storage_dir is not None:
                    if layer not in feature_memmaps:
                        feature_memmaps[layer] = _create_feature_memmap(
                            feature_storage_dir,
                            layer=layer,
                            shape=(expected_items, *feature_array.shape),
                        )
                    feature_memmaps[layer][index] = feature_array
                else:
                    collected[layer].append(feature_array)
            elif feature_reduction == "flatten_pca":
                collected[layer].append(feature_array.reshape(-1))
            else:
                collected[layer].append(
                    _reduce_feature_array(feature_array, method=feature_reduction)
                )
        completed = index + 1
        if completed % progress_interval == 0 or (
            total_items is not None and completed == total_items
        ):
            _print_progress(
                "neural_collect_model progress "
                f"completed={completed}/"
                f"{total_items if total_items is not None else 'unknown'}"
            )

    response_matrix = _stack_consistent(responses, "ROI responses")
    if feature_reduction == "selection_raw" and feature_memmaps:
        feature_matrix = {
            layer: feature_memmaps[layer][: len(image_ids)]
            for layer in layers
        }
    else:
        feature_matrix = {
            layer: _stack_consistent(values, f"features for layer {layer}")
            for layer, values in collected.items()
        }
    noise_ceiling_array = _validate_noise_ceiling(
        noise_ceilings,
        num_targets=response_matrix.shape[1],
        key=noise_ceiling_key,
    )
    _print_progress(
        "neural_collect_model done "
        f"items={len(image_ids)} response_shape={response_matrix.shape} "
        f"layers={len(feature_matrix)}"
    )
    return (
        image_ids,
        response_matrix,
        feature_matrix,
        feature_shapes,
        item_metadata,
        noise_ceiling_array,
    )


def _collect_external_features_and_responses(
    *,
    dataset: Any,
    artifact_path: Path,
    layers: list[str],
    response_key: str,
    noise_ceiling_key: str,
    feature_reduction: str,
    verify_hashes: bool,
    feature_storage_dir: Path | None,
) -> tuple[
    tuple[
        list[str],
        np.ndarray,
        dict[str, np.ndarray],
        dict[str, list[int]],
        list[dict[str, Any]],
        np.ndarray | None,
    ],
    dict[str, Any],
]:
    _print_progress(
        "neural_collect_external dataset start "
        f"artifact={artifact_path} layers={len(layers)}"
    )
    dataset_image_ids: list[str] = []
    responses: list[np.ndarray] = []
    noise_ceilings: list[np.ndarray | None] = []
    item_metadata: list[dict[str, Any]] = []
    total_items = _dataset_len(dataset)
    progress_interval = _progress_interval(total_items)
    for index, item in enumerate(dataset):
        response = _response_for_item(item, response_key)
        if response is None:
            raise ValueError(
                f"Dataset item {item.get('image_id', index)} is missing neural response "
                f"'{response_key}'"
            )
        dataset_image_ids.append(str(item.get("image_id", f"item_{index:04d}")))
        responses.append(np.asarray(response, dtype=np.float32).ravel())
        metadata = item.get("metadata", {})
        item_metadata.append(metadata if isinstance(metadata, dict) else {})
        noise_ceiling = _response_for_item(item, noise_ceiling_key)
        noise_ceilings.append(
            None
            if noise_ceiling is None
            else np.asarray(noise_ceiling, dtype=np.float32).ravel()
        )
        completed = index + 1
        if completed % progress_interval == 0 or (
            total_items is not None and completed == total_items
        ):
            _print_progress(
                "neural_collect_external dataset progress "
                f"completed={completed}/"
                f"{total_items if total_items is not None else 'unknown'}"
            )
    if len(set(dataset_image_ids)) != len(dataset_image_ids):
        raise ValueError(
            "Neural consumer image IDs must be unique before shared-artifact indexing"
        )

    _print_progress(
        "neural_collect_external load start "
        f"artifact={artifact_path} layers={len(layers)} "
        f"feature_reduction={feature_reduction} verify_hashes={verify_hashes}"
    )
    if feature_reduction == "selection_raw":
        if feature_storage_dir is None:
            raise ValueError("External selection_raw import requires feature storage")
        artifact_image_ids, raw_features, manifest = load_external_features_to_memmaps(
            artifact_path,
            layers=layers,
            storage_dir=feature_storage_dir,
            verify_hashes=verify_hashes,
        )
    else:
        artifact_image_ids, raw_features, manifest = load_external_features(
            artifact_path,
            layers=layers,
            verify_hashes=verify_hashes,
        )
    artifact_index = {image_id: index for index, image_id in enumerate(artifact_image_ids)}
    if len(artifact_index) != len(artifact_image_ids):
        raise ValueError("External artifact image IDs must be unique for indexed consumers")
    missing_ids = [image_id for image_id in dataset_image_ids if image_id not in artifact_index]
    if missing_ids:
        raise ValueError(
            "External artifact does not cover the neural consumer image IDs; "
            f"missing_count={len(missing_ids)} examples={missing_ids[:5]}"
        )
    artifact_indices = np.asarray(
        [artifact_index[image_id] for image_id in dataset_image_ids],
        dtype=np.int64,
    )
    raw_features = {
        layer: np.asarray(values[artifact_indices])
        for layer, values in raw_features.items()
    }
    _print_progress(
        "neural_collect_external load done "
        f"artifact={artifact_path} artifact_images={len(artifact_image_ids)} "
        f"consumer_images={len(dataset_image_ids)} layers={len(raw_features)} "
        "alignment=immutable_image_id_subset"
    )
    response_matrix = _stack_consistent(responses, "ROI responses")
    feature_shapes = {
        layer: [int(value) for value in np.asarray(values).shape[1:]]
        for layer, values in raw_features.items()
    }
    if feature_reduction == "selection_raw":
        features_by_layer = raw_features
    elif feature_reduction == "flatten_pca":
        _print_progress(
            "neural_collect_external flatten start "
            f"layers={len(raw_features)} images={len(dataset_image_ids)}"
        )
        features_by_layer = {
            layer: np.asarray(values).reshape(len(dataset_image_ids), -1)
            for layer, values in raw_features.items()
        }
        _print_progress("neural_collect_external flatten done")
    else:
        features_by_layer = {}
        for layer, values in raw_features.items():
            _print_progress(
                "neural_collect_external reduce start "
                f"layer={layer} input_shape={np.asarray(values).shape} "
                f"method={feature_reduction}"
            )
            features_by_layer[layer] = _stack_consistent(
                [
                    _reduce_feature_array(item, method=feature_reduction)
                    for item in np.asarray(values)
                ],
                f"features for layer {layer}",
            )
            _print_progress(
                "neural_collect_external reduce done "
                f"layer={layer} output_shape={features_by_layer[layer].shape}"
            )
    noise_ceiling_array = _validate_noise_ceiling(
        noise_ceilings,
        num_targets=response_matrix.shape[1],
        key=noise_ceiling_key,
    )
    _print_progress(
        "neural_collect_external done "
        f"items={len(dataset_image_ids)} response_shape={response_matrix.shape} "
        f"layers={len(features_by_layer)}"
    )
    return (
        (
            dataset_image_ids,
            response_matrix,
            features_by_layer,
            feature_shapes,
            item_metadata,
            noise_ceiling_array,
        ),
        manifest,
    )


def _fixed_representation_mode_enabled(neural_config: dict[str, Any]) -> bool:
    mode = str(neural_config.get("representation_mode", "legacy")).strip().lower()
    if mode not in {"", "legacy", _FIXED_REPRESENTATION_MODE}:
        raise ValueError(
            "neural.representation_mode must be 'legacy' or 'fixed_representations'"
        )
    configured = neural_config.get("fixed_representations")
    configured_enabled = bool(configured) and isinstance(configured, (list, dict))
    if mode == _FIXED_REPRESENTATION_MODE:
        return True
    if configured_enabled:
        raise ValueError(
            "neural.fixed_representations requires "
            "neural.representation_mode='fixed_representations'"
        )
    return False


def _fixed_representation_configs(neural_config: dict[str, Any]) -> list[dict[str, Any]]:
    if not _fixed_representation_mode_enabled(neural_config):
        return []
    raw_value = neural_config.get("fixed_representations")
    if isinstance(raw_value, dict):
        raw_items = raw_value.get("representations", raw_value.get("items", []))
    else:
        raw_items = raw_value
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(
            "neural.fixed_representations must declare at least one representation"
        )

    required = {
        "representation_id",
        "model_id",
        "anchor",
        "stratum",
        "preprocessing_profile",
        "condition",
        "source_digest",
        "checkpoint_digest",
        "representation_contract_digest",
    }
    result: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, dict):
            raise ValueError(
                f"neural.fixed_representations[{index}] must be a mapping"
            )
        if "selected_layer" in raw_item or "best_layer" in raw_item:
            raise ValueError(
                "Fixed representations cannot contain legacy layer-selection fields"
            )
        missing = sorted(key for key in required if not str(raw_item.get(key, "")))
        if missing:
            raise ValueError(
                f"neural.fixed_representations[{index}] is missing fields: {missing}"
            )
        feature_key = str(
            raw_item.get("feature_key")
            or raw_item.get("layer")
            or raw_item.get("extraction")
            or ""
        )
        if not feature_key:
            raise ValueError(
                f"neural.fixed_representations[{index}] is missing feature_key"
            )
        representation_id = str(raw_item["representation_id"])
        if representation_id in seen_ids:
            raise ValueError(f"Duplicate fixed representation_id: {representation_id}")
        seen_ids.add(representation_id)
        for digest_field in (
            "source_digest",
            "checkpoint_digest",
            "representation_contract_digest",
        ):
            digest = str(raw_item[digest_field]).lower()
            if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                raise ValueError(
                    f"{representation_id} has invalid SHA-256 field {digest_field}"
                )
        item = {
            field: str(raw_item.get(field, ""))
            for field in _FIXED_REPRESENTATION_IDENTITY_FIELDS
        }
        item["feature_key"] = feature_key
        result.append(item)
    return result


def _fixed_pca_rank_candidates(neural_config: dict[str, Any]) -> list[int]:
    raw_values = neural_config.get(
        "pca_rank_candidates",
        [32, 64, 128, 256, 512],
    )
    if not isinstance(raw_values, list) or not raw_values:
        raise ValueError("neural.pca_rank_candidates must be a non-empty list")
    values = [int(value) for value in raw_values]
    if any(value <= 0 for value in values):
        raise ValueError("neural.pca_rank_candidates must contain positive integers")
    if values != sorted(set(values)):
        raise ValueError("neural.pca_rank_candidates must be strictly increasing")
    return values


def _validate_fixed_representation_neural_config(
    neural_config: dict[str, Any],
    *,
    encoding_method: str,
    feature_reduction: str,
    metric: str,
    selection_enabled: bool,
) -> None:
    if selection_enabled:
        raise ValueError(
            "Fixed-representation neural encoding forbids independent layer selection"
        )
    stale_selection = dict(neural_config.get("selection", {}))
    stale_selection.pop("enabled", None)
    if stale_selection:
        raise ValueError(
            "Fixed-representation neural encoding forbids legacy neural.selection fields"
        )
    if "layers" in neural_config:
        raise ValueError(
            "Fixed-representation neural encoding derives feature keys from "
            "neural.fixed_representations; remove neural.layers"
        )
    if encoding_method != "ridge":
        raise ValueError("Fixed-representation confirmatory encoding requires ridge")
    if feature_reduction != "flatten_pca":
        raise ValueError(
            "Fixed-representation confirmatory encoding requires feature_reduction='flatten_pca'"
        )
    if metric != "correlation":
        raise ValueError(
            "Fixed-representation confirmatory encoding requires metric='correlation'"
        )
    if int(neural_config.get("pca_max_components", 512)) != 512:
        raise ValueError("Fixed-representation confirmatory encoding requires PCA max 512")
    if str(neural_config.get("pca_solver", "randomized")) != "randomized":
        raise ValueError(
            "Fixed-representation confirmatory encoding requires randomized PCA"
        )
    pca_backend = str(
        neural_config.get("pca_backend", _PCA_BACKEND_SKLEARN_CPU)
    )
    if pca_backend not in _PCA_BACKENDS:
        raise ValueError(
            "Fixed-representation PCA backend must be one of "
            f"{sorted(_PCA_BACKENDS)}"
        )
    if int(neural_config.get("pca_randomized_oversamples", 10)) < 1:
        raise ValueError("Randomized PCA oversampling must be positive")
    if int(neural_config.get("pca_randomized_power_iterations", 7)) < 0:
        raise ValueError("Randomized PCA power iterations cannot be negative")
    if int(neural_config.get("pca_transform_batch_size", 64)) < 1:
        raise ValueError("PCA transform batch size must be positive")
    if pca_backend == _PCA_BACKEND_TORCH_CUDA:
        required_gpu_fields = {
            "pca_backend_version": str(neural_config.get("pca_backend_version", "")),
            "pca_cuda_version": str(neural_config.get("pca_cuda_version", "")),
            "pca_cuda_device_family": str(
                neural_config.get("pca_cuda_device_family", "")
            ),
        }
        missing_gpu_fields = sorted(
            field for field, value in required_gpu_fields.items() if not value
        )
        if missing_gpu_fields:
            raise ValueError(
                "CUDA PCA requires pinned runtime fields: "
                f"{missing_gpu_fields}"
            )
        if int(neural_config.get("pca_cuda_min_device_memory_bytes", 0)) <= 0:
            raise ValueError(
                "CUDA PCA requires a positive minimum device-memory contract"
            )
    if bool(neural_config.get("pca_whiten", False)):
        raise ValueError(
            "Fixed-representation confirmatory encoding requires unwhitened PCA"
        )
    if _fixed_pca_rank_candidates(neural_config) != [32, 64, 128, 256, 512]:
        raise ValueError(
            "Fixed-representation confirmatory encoding requires PCA prefixes "
            "[32, 64, 128, 256, 512]"
        )
    expected_alphas = [10.0**exponent for exponent in range(-3, 7)]
    configured_alphas = _optional_float_list(neural_config.get("ridge_alphas"))
    if (
        configured_alphas is None
        or len(configured_alphas) != len(expected_alphas)
        or not np.allclose(
            np.asarray(configured_alphas, dtype=np.float64),
            np.asarray(expected_alphas, dtype=np.float64),
            rtol=0.0,
            atol=0.0,
        )
    ):
        raise ValueError(
            "Fixed-representation confirmatory encoding requires ridge_alphas "
            "10^-3 through 10^6"
        )
    if not bool(neural_config.get("require_noise_ceiling", True)):
        raise ValueError(
            "Fixed-representation publication encoding requires noise ceilings"
        )
    if not bool(neural_config.get("mask_nonpositive_noise_ceiling_targets", True)):
        raise ValueError(
            "Fixed-representation publication encoding requires the finite positive "
            "noise-ceiling target mask"
        )
    train_fraction = float(neural_config.get("train_fraction", 0.8))
    validation_fraction = float(
        neural_config.get(
            "validation_fraction",
            neural_config.get("validation_fraction_of_train", 0.2),
        )
    )
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("neural.train_fraction must be strictly between zero and one")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            "neural.validation_fraction must be strictly between zero and one"
        )


def _fit_and_score_fixed_representations(
    features_by_layer: dict[str, np.ndarray],
    responses: np.ndarray,
    *,
    image_ids: list[str],
    representations: list[dict[str, Any]],
    feature_shapes: dict[str, list[int]],
    train_fraction: float,
    validation_fraction: float,
    ridge_alphas: list[float],
    pca_rank_candidates: list[int],
    pca_max_components: int,
    pca_solver: str,
    pca_whiten: bool,
    seed: int,
    row_context: dict[str, Any],
    noise_ceiling: np.ndarray | None,
    target_indices: np.ndarray | None = None,
    pca_cache_dir: str | Path | None = None,
    pca_cache_source: str | None = None,
    pca_backend: str = _PCA_BACKEND_SKLEARN_CPU,
    pca_backend_version: str = "",
    pca_cuda_version: str = "",
    pca_randomized_oversamples: int = 10,
    pca_randomized_power_iterations: int = 7,
    pca_transform_batch_size: int = 64,
    pca_allow_tf32: bool = False,
    pca_deterministic_algorithms: bool = True,
    pca_cuda_device_family: str = "",
    pca_cuda_min_device_memory_bytes: int = 0,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
    dict[str, Any],
]:
    if not representations:
        raise ValueError("Fixed-representation encoding has no representations")
    if responses.shape[0] != len(image_ids):
        raise ValueError("Fixed-representation image IDs and responses disagree")
    if not ridge_alphas:
        raise ValueError("Fixed-representation encoding requires ridge alpha candidates")
    if pca_max_components <= 0:
        raise ValueError("Fixed-representation PCA max must be positive")

    split = _fixed_grouped_split_indices(
        image_ids,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    inner_train_idx = split["train_idx"]
    validation_idx = split["validation_idx"]
    outer_train_idx = split["outer_train_idx"]
    test_idx = split["test_idx"]
    split_id = str(split["split_id"])
    split_digest = str(split["split_digest"])

    rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    reduced_by_representation: dict[str, np.ndarray] = {}
    reduction_rows: list[dict[str, Any]] = []
    representation_artifacts: list[dict[str, Any]] = []
    for representation_index, representation in enumerate(representations, start=1):
        representation_id = str(representation["representation_id"])
        feature_key = str(representation["feature_key"])
        if feature_key not in features_by_layer:
            raise KeyError(
                f"Fixed representation {representation_id} is missing feature {feature_key}"
            )
        raw_features = features_by_layer[feature_key]
        _validate_fixed_feature_topology(
            raw_features,
            representation_id=representation_id,
            stratum=str(representation.get("stratum", "")),
        )
        input_shape = feature_shapes.get(
            feature_key,
            [int(value) for value in np.asarray(raw_features).shape[1:]],
        )
        _print_progress(
            "neural_fixed_representation start "
            f"representation_id={representation_id} "
            f"index={representation_index}/{len(representations)}"
        )
        inner_reduced, inner_pca_metadata = _fit_transform_flatten_pca(
            raw_features,
            layer=feature_key,
            input_shape=input_shape,
            train_idx=inner_train_idx,
            pca_components=pca_max_components,
            pca_solver=pca_solver,
            pca_whiten=pca_whiten,
            random_seed=seed,
            cache_dir=pca_cache_dir,
            cache_source=(
                f"{pca_cache_source or 'fixed_representation'}::inner::{representation_id}"
            ),
            pca_backend=pca_backend,
            pca_backend_version=pca_backend_version,
            pca_cuda_version=pca_cuda_version,
            pca_randomized_oversamples=pca_randomized_oversamples,
            pca_randomized_power_iterations=pca_randomized_power_iterations,
            pca_transform_batch_size=pca_transform_batch_size,
            pca_allow_tf32=pca_allow_tf32,
            pca_deterministic_algorithms=pca_deterministic_algorithms,
            pca_cuda_device_family=pca_cuda_device_family,
            pca_cuda_min_device_memory_bytes=pca_cuda_min_device_memory_bytes,
        )
        feasible_ranks, rank_mapping = _realized_fixed_pca_ranks(
            pca_rank_candidates,
            effective_components=int(inner_reduced.shape[1]),
        )
        requested_by_effective_rank: dict[int, list[int]] = {}
        for mapping_row in rank_mapping:
            requested_by_effective_rank.setdefault(
                int(mapping_row["effective_pca_rank"]), []
            ).append(int(mapping_row["requested_pca_rank"]))
        inner_ridge_statistics = prepare_ridge_encoding_statistics(
            inner_reduced[inner_train_idx],
            responses[inner_train_idx],
        )
        candidate_rows: list[dict[str, Any]] = []
        for pca_rank in feasible_ranks:
            for ridge_alpha in ridge_alphas:
                model = fit_ridge_encoding_from_statistics(
                    inner_ridge_statistics,
                    alpha=float(ridge_alpha),
                    feature_rank=pca_rank,
                )
                predictions = predict_ridge_encoding(
                    model,
                    inner_reduced[validation_idx, :pca_rank],
                )
                validation_scores = evaluate_encoding(
                    predictions,
                    responses[validation_idx],
                    metric="correlation",
                )
                candidate_rows.append(
                    {
                        "pca_rank": int(pca_rank),
                        "requested_pca_ranks": requested_by_effective_rank[pca_rank],
                        "pca_rank_was_clipped": any(
                            requested_rank != pca_rank
                            for requested_rank in requested_by_effective_rank[pca_rank]
                        ),
                        "alpha": float(ridge_alpha),
                        "validation_mean_raw_pearson_r": float(
                            np.mean(validation_scores)
                        ),
                        "n_train": int(inner_train_idx.size),
                        "n_validation": int(validation_idx.size),
                    }
                )
        selected = _select_fixed_hyperparameters(candidate_rows)
        pca_rank = int(selected["pca_rank"])
        requested_pca_ranks = [
            int(value) for value in selected["requested_pca_ranks"]
        ]
        requested_pca_rank = max(requested_pca_ranks)
        ridge_alpha = float(selected["alpha"])

        final_reduced, final_pca_metadata = _fit_transform_flatten_pca(
            raw_features,
            layer=feature_key,
            input_shape=input_shape,
            train_idx=outer_train_idx,
            pca_components=pca_max_components,
            pca_solver=pca_solver,
            pca_whiten=pca_whiten,
            random_seed=seed,
            cache_dir=pca_cache_dir,
            cache_source=(
                f"{pca_cache_source or 'fixed_representation'}::outer::{representation_id}"
            ),
            pca_backend=pca_backend,
            pca_backend_version=pca_backend_version,
            pca_cuda_version=pca_cuda_version,
            pca_randomized_oversamples=pca_randomized_oversamples,
            pca_randomized_power_iterations=pca_randomized_power_iterations,
            pca_transform_batch_size=pca_transform_batch_size,
            pca_allow_tf32=pca_allow_tf32,
            pca_deterministic_algorithms=pca_deterministic_algorithms,
            pca_cuda_device_family=pca_cuda_device_family,
            pca_cuda_min_device_memory_bytes=pca_cuda_min_device_memory_bytes,
        )
        if final_reduced.shape[1] < pca_rank:
            raise ValueError(
                f"Final PCA for {representation_id} cannot realize selected rank {pca_rank}"
            )
        reduced_by_representation[representation_id] = np.asarray(
            final_reduced[:, :pca_rank],
            dtype=np.float32,
        )
        model = fit_ridge_encoding(
            final_reduced[outer_train_idx, :pca_rank],
            responses[outer_train_idx],
            alpha=ridge_alpha,
        )
        predictions = predict_ridge_encoding(
            model,
            final_reduced[test_idx, :pca_rank],
        )
        raw_scores = evaluate_encoding(
            predictions,
            responses[test_idx],
            metric="correlation",
        )
        identity = _fixed_representation_identity(representation)
        context = {
            **row_context,
            **identity,
            "layer": feature_key,
            "metric": "correlation",
            "n_train": int(outer_train_idx.size),
            "n_validation": int(validation_idx.size),
            "n_test": int(test_idx.size),
            "split_seed": int(seed),
            "split_id": split_id,
            "split_digest": split_digest,
            "feature_reduction": "flatten_pca_nested_prefix",
            "readout_method": "flatten_pca",
            "pca_rank": pca_rank,
            "pca_rank_requested": requested_pca_rank,
            "pca_rank_was_clipped": requested_pca_rank != pca_rank,
            "pca_rank_realization_policy": _FIXED_PCA_RANK_REALIZATION_POLICY,
            "alpha": ridge_alpha,
            "ridge_alpha": ridge_alpha,
            "hyperparameter_selection": "within_representation_inner_validation",
            "ridge_path_solver": "shared_sufficient_statistics_exact_solve",
            "pca_fit_scope": "outer_train_and_validation_only",
        }
        representation_target_rows = [
            {
                **context,
                **_target_mask_output_fields(row_context),
                **target_row,
                "raw_pearson_r": float(target_row["pearson_r"]),
            }
            for target_row in benchmark_encoding_target_scores(
                predictions,
                responses[test_idx],
                noise_ceiling=noise_ceiling,
                target_indices=target_indices,
            )
        ]
        target_rows.extend(representation_target_rows)
        noise_summary = _noise_normalized_layer_summary(representation_target_rows)
        mean_raw = float(np.mean(raw_scores))
        median_raw = float(np.median(raw_scores))
        rows.append(
            {
                **context,
                "metric_scope": _metric_scope_from_target_rows(
                    representation_target_rows
                ),
                "num_targets": int(raw_scores.size),
                "mean_score": mean_raw,
                "median_score": median_raw,
                "std_score": (
                    float(np.std(raw_scores, ddof=1)) if raw_scores.size > 1 else 0.0
                ),
                "mean_raw_pearson_r": mean_raw,
                "median_raw_pearson_r": median_raw,
                "raw_pearson_r": mean_raw,
                "mean_r2_score_from_r": float(
                    np.mean(
                        [
                            float(target_row["r2_score_from_r"])
                            for target_row in representation_target_rows
                        ]
                    )
                ),
                **noise_summary,
                "noise_normalized_score": noise_summary.get(
                    "mean_noise_normalized_score",
                    "",
                ),
                **_target_mask_output_fields(row_context),
                "primary_neural_score": "raw_pearson_r",
            }
        )
        reduction_rows.append(
            {
                **identity,
                "layer": feature_key,
                "split_id": split_id,
                "pca_rank": pca_rank,
                "pca_rank_requested": requested_pca_rank,
                "pca_rank_was_clipped": requested_pca_rank != pca_rank,
                "pca_rank_candidates_requested": [
                    int(value) for value in pca_rank_candidates
                ],
                "pca_rank_candidates_effective": feasible_ranks,
                "pca_rank_candidate_mapping": rank_mapping,
                "pca_rank_realization_policy": _FIXED_PCA_RANK_REALIZATION_POLICY,
                "alpha": ridge_alpha,
                "inner_pca": inner_pca_metadata,
                "final_pca": final_pca_metadata,
            }
        )
        representation_artifacts.append(
            {
                **identity,
                "layer": feature_key,
                "selection_scope": "within_fixed_representation_only",
                "selection_metric": "validation_mean_raw_pearson_r",
                "selected_pca_rank": pca_rank,
                "selected_requested_pca_rank": requested_pca_rank,
                "selected_pca_rank_was_clipped": requested_pca_rank != pca_rank,
                "pca_rank_candidates_requested": [
                    int(value) for value in pca_rank_candidates
                ],
                "pca_rank_candidates_effective": feasible_ranks,
                "pca_rank_candidate_mapping": rank_mapping,
                "pca_rank_realization_policy": _FIXED_PCA_RANK_REALIZATION_POLICY,
                "selected_alpha": ridge_alpha,
                "selection_value": float(
                    selected["validation_mean_raw_pearson_r"]
                ),
                "candidate_rows": candidate_rows,
                "inner_pca": inner_pca_metadata,
                "final_pca": final_pca_metadata,
            }
        )
        _print_progress(
            "neural_fixed_representation done "
            f"representation_id={representation_id} pca_rank={pca_rank} "
            f"alpha={ridge_alpha} mean_raw_pearson_r={mean_raw}"
        )

    feature_reduction_metadata = {
        "feature_reduction": "flatten_pca_nested_prefix",
        "selection_scope": "within_fixed_representation_only",
        "pca_max_components": int(pca_max_components),
        "pca_rank_candidates": [int(value) for value in pca_rank_candidates],
        "pca_rank_realization_policy": _FIXED_PCA_RANK_REALIZATION_POLICY,
        "ridge_alphas": [float(value) for value in ridge_alphas],
        "ridge_path_solver": "shared_sufficient_statistics_exact_solve",
        "pca_backend": pca_backend,
        "pca_backend_version": pca_backend_version,
        "pca_cuda_version": pca_cuda_version,
        "pca_randomized_oversamples": int(pca_randomized_oversamples),
        "pca_randomized_power_iterations": int(
            pca_randomized_power_iterations
        ),
        "pca_transform_batch_size": int(pca_transform_batch_size),
        "pca_allow_tf32": bool(pca_allow_tf32),
        "pca_deterministic_algorithms": bool(pca_deterministic_algorithms),
        "representations": reduction_rows,
    }
    artifact = {
        "schema_version": "hma.neural.fixed_representation_encoding.v1",
        "representation_mode": _FIXED_REPRESENTATION_MODE,
        "independent_layer_selection": False,
        "split_id": split_id,
        "split_digest": split_digest,
        "split_seed": int(seed),
        "outer_train_image_ids": _ids_for_indices(image_ids, outer_train_idx),
        "inner_train_image_ids": _ids_for_indices(image_ids, inner_train_idx),
        "validation_image_ids": _ids_for_indices(image_ids, validation_idx),
        "test_image_ids": _ids_for_indices(image_ids, test_idx),
        "representations": representation_artifacts,
    }
    return (
        rows,
        target_rows,
        reduced_by_representation,
        feature_reduction_metadata,
        artifact,
    )


def _realized_fixed_pca_ranks(
    requested_ranks: list[int],
    *,
    effective_components: int,
) -> tuple[list[int], list[dict[str, int]]]:
    if effective_components <= 0:
        raise ValueError("Fixed-representation PCA produced no components")
    if not requested_ranks or any(int(rank) <= 0 for rank in requested_ranks):
        raise ValueError("Fixed-representation PCA ranks must be positive")
    mapping = [
        {
            "requested_pca_rank": int(rank),
            "effective_pca_rank": min(int(rank), int(effective_components)),
        }
        for rank in requested_ranks
    ]
    realized = sorted(
        {int(row["effective_pca_rank"]) for row in mapping}
    )
    return realized, mapping


def _validate_fixed_feature_topology(
    features: np.ndarray,
    *,
    representation_id: str,
    stratum: str = "confirmatory",
) -> None:
    shape = tuple(int(value) for value in np.asarray(features).shape)
    if str(stratum) != "confirmatory":
        if len(shape) < 2:
            raise ValueError(
                f"Mechanistic representation {representation_id} must retain a batch axis; "
                f"received shape={shape}"
            )
        return
    if len(shape) != 4:
        raise ValueError(
            f"Fixed representation {representation_id} must be exported as NCHW; "
            f"received shape={shape}"
        )
    if shape[-2:] != (14, 14):
        raise ValueError(
            f"Fixed representation {representation_id} must use the canonical 14x14 "
            f"spatial grid; received shape={shape}"
        )


def _select_fixed_hyperparameters(
    candidate_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not candidate_rows:
        raise ValueError("Fixed representation has no PCA/ridge candidates")
    return min(
        candidate_rows,
        key=lambda row: (
            -float(row["validation_mean_raw_pearson_r"]),
            int(row["pca_rank"]),
            float(row["alpha"]),
        ),
    )


def _fixed_grouped_split_indices(
    image_ids: list[str],
    *,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> dict[str, Any]:
    groups = sorted({str(value) for value in image_ids})
    if len(groups) < 3:
        raise ValueError(
            "Fixed-representation nested encoding requires at least three stimulus groups"
        )

    def ordered(label: str, values: list[str]) -> list[str]:
        return sorted(
            values,
            key=lambda value: hashlib.sha256(
                f"{seed}:{label}:{value}".encode("utf-8")
            ).hexdigest(),
        )

    outer_order = ordered("outer", groups)
    n_outer_train = min(
        max(2, int(round(len(groups) * float(train_fraction)))),
        len(groups) - 1,
    )
    outer_train_groups = outer_order[:n_outer_train]
    test_groups = outer_order[n_outer_train:]
    inner_order = ordered("inner", outer_train_groups)
    n_validation = min(
        max(1, int(round(len(outer_train_groups) * float(validation_fraction)))),
        len(outer_train_groups) - 1,
    )
    validation_groups = inner_order[:n_validation]
    train_groups = inner_order[n_validation:]

    def indices(values: list[str]) -> np.ndarray:
        selected = set(values)
        return np.asarray(
            [index for index, value in enumerate(image_ids) if str(value) in selected],
            dtype=np.int64,
        )

    train_idx = indices(train_groups)
    validation_idx = indices(validation_groups)
    test_idx = indices(test_groups)
    outer_train_idx = np.sort(np.concatenate([train_idx, validation_idx])).astype(
        np.int64,
        copy=False,
    )
    if min(train_idx.size, validation_idx.size, test_idx.size) < 1:
        raise ValueError("Fixed-representation grouped split produced an empty role")
    if set(train_groups) & set(validation_groups) or set(train_groups) & set(test_groups):
        raise AssertionError("Fixed-representation stimulus groups crossed split roles")
    if set(validation_groups) & set(test_groups):
        raise AssertionError("Fixed-representation stimulus groups crossed split roles")

    split_payload = {
        "schema_version": "hma.neural.shared_stimulus_split.v1",
        "seed": int(seed),
        "train_fraction": float(train_fraction),
        "validation_fraction": float(validation_fraction),
        "train_groups": sorted(train_groups),
        "validation_groups": sorted(validation_groups),
        "test_groups": sorted(test_groups),
    }
    split_digest = hashlib.sha256(
        json.dumps(
            split_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "train_idx": train_idx,
        "validation_idx": validation_idx,
        "outer_train_idx": outer_train_idx,
        "test_idx": test_idx,
        "split_id": f"shared_stimulus_{split_digest[:16]}",
        "split_digest": split_digest,
        **split_payload,
    }


def _fixed_representation_identity(
    representation: dict[str, Any],
) -> dict[str, str]:
    return {
        field: str(representation.get(field, ""))
        for field in _FIXED_REPRESENTATION_IDENTITY_FIELDS
    }


def _attach_fixed_representation_rows(
    rows: list[dict[str, Any]],
    representations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {
        str(representation["representation_id"]): representation
        for representation in representations
    }
    output: list[dict[str, Any]] = []
    for row in rows:
        representation_id = str(row.get("layer", ""))
        if representation_id not in by_id:
            raise ValueError(
                f"Geometry/RSA row has unknown fixed representation {representation_id}"
            )
        representation = by_id[representation_id]
        output.append(
            {
                **row,
                **_fixed_representation_identity(representation),
                "layer": str(representation["feature_key"]),
            }
        )
    return output


def _fit_and_score_layers(
    features_by_layer: dict[str, np.ndarray],
    responses: np.ndarray,
    *,
    layers: list[str],
    feature_shapes: dict[str, list[int]],
    train_fraction: float,
    alpha: float,
    ridge_alphas: list[float] | None,
    validation_fraction: float,
    metric: str,
    seed: int,
    feature_reduction: str,
    feature_reduction_config: dict[str, Any],
    row_context: dict[str, Any],
    noise_ceiling: np.ndarray | None,
    target_indices: np.ndarray | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    n_items = responses.shape[0]
    n_train = min(max(1, int(round(n_items * train_fraction))), n_items - 1)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_items)
    train_idx = order[:n_train]
    test_idx = order[n_train:]

    rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    reduced_features_by_layer: dict[str, np.ndarray] = {}
    feature_metadata_rows: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(layers, start=1):
        layer_started = time.perf_counter()
        raw_features = features_by_layer[layer]
        _print_progress(
            "neural_score_layer start "
            f"layer={layer} index={layer_index}/{len(layers)} "
            f"raw_shape={np.asarray(raw_features).shape} feature_reduction={feature_reduction}"
        )
        features, feature_metadata = _prepare_layer_features(
            raw_features,
            layer=layer,
            input_shape=feature_shapes.get(layer, list(raw_features.shape[1:])),
            train_idx=train_idx,
            feature_reduction=feature_reduction,
            feature_reduction_config=feature_reduction_config,
        )
        reduced_features_by_layer[layer] = features
        feature_metadata_rows.append(feature_metadata)
        _print_progress(
            "neural_score_layer prepared "
            f"layer={layer} prepared_shape={features.shape}"
        )
        alpha_result = _select_ridge_alpha(
            features,
            responses,
            train_idx=train_idx,
            alpha=alpha,
            ridge_alphas=ridge_alphas,
            validation_fraction=validation_fraction,
            rng=rng,
        )
        selected_alpha = alpha_result["selected_alpha"]
        model = fit_ridge_encoding(
            features[train_idx],
            responses[train_idx],
            alpha=selected_alpha,
        )
        predictions = predict_ridge_encoding(model, features[test_idx])
        scores = evaluate_encoding(predictions, responses[test_idx], metric=metric)
        layer_context = {
            **row_context,
            "layer": layer,
            "metric": metric,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "split_seed": int(seed),
            "feature_reduction": feature_reduction,
            "selected_ridge_alpha": float(selected_alpha),
            "alpha_selection_mode": alpha_result["mode"],
        }
        layer_target_rows = [
            {
                **layer_context,
                **target_row,
            }
            for target_row in benchmark_encoding_target_scores(
                predictions,
                responses[test_idx],
                noise_ceiling=noise_ceiling,
                target_indices=target_indices,
            )
        ]
        target_rows.extend(layer_target_rows)
        metric_scope = _metric_scope_from_target_rows(layer_target_rows)
        noise_summary = _noise_normalized_layer_summary(layer_target_rows)
        rows.append(
            {
                **layer_context,
                "num_targets": int(scores.size),
                "mean_score": float(np.mean(scores)),
                "median_score": float(np.median(scores)),
                "std_score": float(np.std(scores, ddof=1)) if scores.size > 1 else 0.0,
                "mean_r2_score_from_r": float(
                    np.mean([float(row["r2_score_from_r"]) for row in layer_target_rows])
                ),
                **noise_summary,
                **_target_mask_output_fields(row_context),
                "metric_scope": metric_scope,
            }
        )
        _print_progress(
            "neural_score_layer done "
            f"layer={layer} mean_score={rows[-1]['mean_score']} "
            f"targets={scores.size} elapsed_seconds={time.perf_counter() - layer_started:.3f}"
        )
    return rows, target_rows, reduced_features_by_layer, {
        "feature_reduction": feature_reduction,
        "layers": feature_metadata_rows,
    }


def _fit_and_score_learned_spatial_readout(
    features_by_layer: dict[str, np.ndarray],
    responses: np.ndarray,
    *,
    layers: list[str],
    feature_shapes: dict[str, list[int]],
    train_fraction: float,
    metric: str,
    seed: int,
    device: str,
    learned_config: dict[str, Any],
    layer_fusion: str = "",
    row_context: dict[str, Any],
    noise_ceiling: np.ndarray | None,
    image_ids: list[str],
    target_indices: np.ndarray | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
    dict[str, Any],
]:
    layer, raw_features, fusion_metadata = _learned_readout_features(
        features_by_layer,
        layers=layers,
        layer_fusion=layer_fusion,
    )
    n_items = responses.shape[0]
    rng = np.random.default_rng(seed)
    train_idx, test_idx = _outer_train_test_indices(n_items, train_fraction, rng)
    readout_config = _learned_readout_config(
        learned_config,
        seed=seed,
        device=device,
    )
    feature_reduction_label = _learned_readout_feature_reduction(readout_config)
    inner_train_idx, validation_idx = _inner_train_validation_indices(
        train_idx,
        readout_config.validation_fraction,
        rng,
    )
    model_bundle = fit_spatial_readout(
        raw_features,
        responses,
        train_idx=inner_train_idx,
        validation_idx=validation_idx,
        config=readout_config,
    )
    predictions = predict_spatial_readout(model_bundle, raw_features, indices=test_idx)
    scores = evaluate_encoding(predictions, responses[test_idx], metric=metric)
    layer_context = {
        **row_context,
        "layer": layer,
        "metric": metric,
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "split_seed": int(seed),
        "feature_reduction": feature_reduction_label,
        "selected_ridge_alpha": "",
        "alpha_selection_mode": "early_stopping_validation",
    }
    target_rows = [
        {
            **layer_context,
            **target_row,
        }
        for target_row in benchmark_encoding_target_scores(
            predictions,
            responses[test_idx],
            noise_ceiling=noise_ceiling,
            target_indices=target_indices,
        )
    ]
    rows = [
        {
            **layer_context,
            "num_targets": int(scores.size),
            "mean_score": float(np.mean(scores)),
            "median_score": float(np.median(scores)),
            "std_score": float(np.std(scores, ddof=1)) if scores.size > 1 else 0.0,
            "mean_r2_score_from_r": float(
                np.mean([float(target_row["r2_score_from_r"]) for target_row in target_rows])
            ),
            **_noise_normalized_layer_summary(target_rows),
            **_target_mask_output_fields(row_context),
            "metric_scope": _metric_scope_from_target_rows(target_rows),
        }
    ]
    readout_metadata = dict(model_bundle["metadata"])
    readout_metadata.update(
        {
            "layer": layer,
            "layers": list(layers),
            "feature_reduction": feature_reduction_label,
            "n_outer_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "outer_train_image_ids": _ids_for_indices(image_ids, train_idx),
            "outer_test_image_ids": _ids_for_indices(image_ids, test_idx),
            "selection_train_image_ids": _ids_for_indices(image_ids, inner_train_idx),
            "selection_validation_image_ids": _ids_for_indices(image_ids, validation_idx),
            **fusion_metadata,
        }
    )
    feature_metadata = {
        "feature_reduction": feature_reduction_label,
        "layers": [
            {
                "layer": layer,
                "method": feature_reduction_label,
                "readout_variant": readout_config.variant,
                "spatial_rank": int(readout_config.spatial_rank),
                "input_feature_shape": [
                    int(dim)
                    for dim in _learned_readout_input_shape(
                        layer=layer,
                        layers=layers,
                        feature_shapes=feature_shapes,
                        raw_features=raw_features,
                    )
                ],
                "output_feature_shape": [int(responses.shape[1])],
                "requested_components": "",
                "effective_components": int(responses.shape[1]),
                "explained_variance_ratio_sum": "",
                "train_only_fit": True,
                "n_train_fit": int(inner_train_idx.size),
                "random_seed": int(readout_config.seed),
                "pca_solver": "",
                "pca_whiten": "",
                **fusion_metadata,
            }
        ],
    }
    return (
        rows,
        target_rows,
        {},
        feature_metadata,
        {
            "metadata": readout_metadata,
        },
    )


def _learned_readout_features(
    features_by_layer: dict[str, np.ndarray],
    *,
    layers: list[str],
    layer_fusion: str,
) -> tuple[str, np.ndarray, dict[str, Any]]:
    if len(layers) == 1:
        if layer_fusion and layer_fusion != "channel_concat":
            raise ValueError("learned_spatial_readout layer_fusion must be 'channel_concat'")
        layer = layers[0]
        return layer, features_by_layer[layer], {}
    if layer_fusion != "channel_concat":
        raise ValueError(
            "learned_spatial_readout requires neural.layer_fusion='channel_concat' "
            "when multiple layers are configured"
        )
    fused, metadata = fuse_spatial_feature_layers(
        features_by_layer,
        layers=layers,
        fusion_method=layer_fusion,
    )
    return _fused_layer_label(layers), fused, metadata


def _fused_layer_label(layers: list[str]) -> str:
    return "+".join(str(layer) for layer in layers)


def _learned_readout_input_shape(
    *,
    layer: str,
    layers: list[str],
    feature_shapes: dict[str, list[int]],
    raw_features: np.ndarray,
) -> list[int]:
    if len(layers) == 1:
        return [int(dim) for dim in feature_shapes.get(layer, list(raw_features.shape[1:]))]
    return [int(dim) for dim in raw_features.shape[1:]]


def _learned_readout_config(
    learned_config: dict[str, Any],
    *,
    seed: int,
    device: str,
) -> SpatialReadoutConfig:
    validation_fraction = float(learned_config.get("validation_fraction", 0.2))
    variant = str(learned_config.get("variant", "separable"))
    spatial_rank = int(learned_config.get("spatial_rank", 1 if variant == "separable" else 4))
    return SpatialReadoutConfig(
        variant=variant,
        spatial_rank=spatial_rank,
        max_epochs=int(learned_config.get("max_epochs", 100)),
        batch_size=int(learned_config.get("batch_size", 32)),
        target_batch_size=int(learned_config.get("target_batch_size", 256)),
        lr=float(learned_config.get("lr", 1e-3)),
        weight_decay=float(learned_config.get("weight_decay", 1e-4)),
        patience=int(learned_config.get("patience", 10)),
        min_delta=float(learned_config.get("min_delta", 1e-6)),
        validation_fraction=validation_fraction,
        objective=str(learned_config.get("objective", "pearson")),
        seed=int(learned_config.get("seed", seed)),
        device=str(learned_config.get("device", device)),
        progress=bool(learned_config.get("progress", False)),
        progress_every=int(learned_config.get("progress_every", 1)),
    )


def _learned_readout_feature_reduction(config: SpatialReadoutConfig) -> str:
    if config.variant == "voxel_specific_lowrank":
        return "voxel_specific_spatial_readout"
    return "learned_spatial_readout"


def _dataset_len(dataset: Any) -> int | None:
    try:
        length = len(dataset)
    except TypeError:
        return None
    return int(length) if length > 0 else None


def _create_feature_memmap(
    directory: Path,
    *,
    layer: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    path = directory / f"{_safe_name(layer)}.npy"
    return np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=shape,
    )


def _cleanup_feature_cache(directory: Path) -> None:
    if directory.is_dir():
        shutil.rmtree(directory)


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)


def _select_candidate_and_score_final(
    features_by_layer: dict[str, np.ndarray],
    responses: np.ndarray,
    *,
    image_ids: list[str],
    candidates: list[dict[str, Any]],
    feature_shapes: dict[str, list[int]],
    train_fraction: float,
    alpha: float,
    ridge_alphas: list[float] | None,
    metric: str,
    seed: int,
    selection_config: dict[str, Any],
    row_context: dict[str, Any],
    noise_ceiling: np.ndarray | None,
    target_indices: np.ndarray | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
    dict[str, Any],
]:
    n_items = responses.shape[0]
    rng = np.random.default_rng(seed)
    train_idx, test_idx = _outer_train_test_indices(n_items, train_fraction, rng)
    selection_fraction = float(selection_config.get("validation_fraction", 0.2))
    selection_train_idx, validation_idx = _inner_train_validation_indices(
        train_idx,
        selection_fraction,
        rng,
    )
    primary_score = str(selection_config.get("primary_score", "mean_noise_normalized_score"))

    candidate_rows: list[dict[str, Any]] = []
    candidate_artifacts: list[dict[str, Any]] = []
    _print_progress(
        "neural_selection start "
        f"candidates={len(candidates)} train={train_idx.size} test={test_idx.size} "
        f"validation={validation_idx.size}"
    )
    for candidate_index, candidate in enumerate(candidates):
        candidate_started = time.perf_counter()
        layer = str(candidate["layer"])
        candidate_feature_reduction = str(candidate["feature_reduction"])
        candidate_config = _candidate_feature_reduction_config(candidate)
        _print_progress(
            "neural_selection candidate start "
            f"index={candidate_index + 1}/{len(candidates)} layer={layer} "
            f"feature_reduction={candidate_feature_reduction}"
        )
        features, feature_metadata = _prepare_layer_features(
            features_by_layer[layer],
            layer=layer,
            input_shape=feature_shapes.get(layer, list(features_by_layer[layer].shape[1:])),
            train_idx=selection_train_idx,
            feature_reduction=candidate_feature_reduction,
            feature_reduction_config=candidate_config,
        )
        alpha_result = _select_ridge_alpha_on_validation(
            features,
            responses,
            train_idx=selection_train_idx,
            validation_idx=validation_idx,
            alpha=alpha,
            ridge_alphas=ridge_alphas,
            metric=metric,
            noise_ceiling=noise_ceiling,
            primary_score=primary_score,
        )
        row = {
            **row_context,
            "candidate_index": int(candidate_index),
            "layer": layer,
            "feature_reduction": candidate_feature_reduction,
            "pca_components": candidate.get("pca_components", ""),
            "pca_solver": candidate.get("pca_solver", ""),
            "pca_whiten": candidate.get("pca_whiten", ""),
            "selected_ridge_alpha": float(alpha_result["selected_alpha"]),
            "alpha_selection_mode": alpha_result["mode"],
            "validation_score": float(alpha_result["score"]),
            "validation_score_type": alpha_result["score_type"],
            "primary_score": primary_score,
            "selection_n_train": int(selection_train_idx.size),
            "selection_n_validation": int(validation_idx.size),
            "outer_n_train": int(train_idx.size),
            "outer_n_test": int(test_idx.size),
            "selected": "false",
            "pca_n_train_fit": feature_metadata.get("n_train_fit", ""),
            "pca_effective_components": feature_metadata.get("effective_components", ""),
            "pca_explained_variance_ratio_sum": feature_metadata.get(
                "explained_variance_ratio_sum",
                "",
            ),
        }
        candidate_rows.append(row)
        candidate_artifacts.append(
            {
                "candidate": dict(candidate),
                "validation": dict(row),
                "feature_reduction_metadata": feature_metadata,
            }
        )
        _print_progress(
            "neural_selection candidate done "
            f"index={candidate_index + 1}/{len(candidates)} layer={layer} "
            f"score={row['validation_score']} elapsed_seconds="
            f"{time.perf_counter() - candidate_started:.3f}"
        )

    if not candidate_rows:
        raise ValueError("neural.selection requires at least one candidate")
    selected_index = _selected_candidate_index(candidate_rows)
    candidate_rows[selected_index]["selected"] = "true"
    candidate_artifacts[selected_index]["validation"]["selected"] = "true"
    selected_candidate = candidates[selected_index]
    selected_alpha = float(candidate_rows[selected_index]["selected_ridge_alpha"])
    selected_layer = str(selected_candidate["layer"])
    selected_feature_reduction = str(selected_candidate["feature_reduction"])
    _print_progress(
        "neural_selection selected "
        f"index={selected_index + 1}/{len(candidates)} layer={selected_layer} "
        f"feature_reduction={selected_feature_reduction} score="
        f"{candidate_rows[selected_index]['validation_score']} "
        f"alpha={selected_alpha}"
    )
    selected_features, selected_feature_metadata = _prepare_layer_features(
        features_by_layer[selected_layer],
        layer=selected_layer,
        input_shape=feature_shapes.get(
            selected_layer,
            list(features_by_layer[selected_layer].shape[1:]),
        ),
        train_idx=train_idx,
        feature_reduction=selected_feature_reduction,
        feature_reduction_config=_candidate_feature_reduction_config(selected_candidate),
    )
    _print_progress(
        "neural_selection final_score start "
        f"layer={selected_layer} features_shape={selected_features.shape}"
    )
    final_rows, final_target_rows = _score_prepared_layer(
        selected_features,
        responses,
        train_idx=train_idx,
        test_idx=test_idx,
        layer=selected_layer,
        metric=metric,
        selected_alpha=selected_alpha,
        alpha_selection_mode="selection_validation",
        split_seed=seed,
        feature_reduction=selected_feature_reduction,
        row_context=row_context,
        noise_ceiling=noise_ceiling,
        target_indices=target_indices,
    )
    _print_progress(
        "neural_selection final_score done "
        f"layer={selected_layer} rows={len(final_rows)} target_rows={len(final_target_rows)}"
    )
    reduced_features_by_layer = {selected_layer: selected_features}
    feature_reduction_metadata = {
        "feature_reduction": selected_feature_reduction,
        "layers": [selected_feature_metadata],
        "selection_enabled": True,
    }
    artifact = {
        "selection_enabled": True,
        "primary_score": primary_score,
        "split_seed": int(seed),
        "outer_train_image_ids": _ids_for_indices(image_ids, train_idx),
        "outer_test_image_ids": _ids_for_indices(image_ids, test_idx),
        "selection_train_image_ids": _ids_for_indices(image_ids, selection_train_idx),
        "selection_validation_image_ids": _ids_for_indices(image_ids, validation_idx),
        "candidates": candidate_artifacts,
        "selected_candidate_index": int(selected_index),
        "selected_candidate": dict(selected_candidate),
        "selected_alpha": selected_alpha,
        "selection_score": float(candidate_rows[selected_index]["validation_score"]),
        "selection_score_type": candidate_rows[selected_index]["validation_score_type"],
        "final_test_config": {
            "layer": selected_layer,
            "feature_reduction": selected_feature_reduction,
            "selected_ridge_alpha": selected_alpha,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "feature_reduction_metadata": selected_feature_metadata,
        },
    }
    selection_result = {
        "candidate_rows": candidate_rows,
        "artifact": artifact,
        "selected_candidate": dict(selected_candidate),
        "selected_alpha": selected_alpha,
        "selection_score": float(candidate_rows[selected_index]["validation_score"]),
    }
    return (
        final_rows,
        final_target_rows,
        reduced_features_by_layer,
        feature_reduction_metadata,
        selection_result,
    )


def _select_learned_readout_candidate_and_score_final(
    features_by_layer: dict[str, np.ndarray],
    responses: np.ndarray,
    *,
    image_ids: list[str],
    candidates: list[dict[str, Any]],
    feature_shapes: dict[str, list[int]],
    train_fraction: float,
    metric: str,
    seed: int,
    device: str,
    selection_config: dict[str, Any],
    learned_config: dict[str, Any],
    row_context: dict[str, Any],
    noise_ceiling: np.ndarray | None,
    target_indices: np.ndarray | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    n_items = responses.shape[0]
    rng = np.random.default_rng(seed)
    train_idx, test_idx = _outer_train_test_indices(n_items, train_fraction, rng)
    selection_fraction = float(selection_config.get("validation_fraction", 0.2))
    selection_train_idx, validation_idx = _inner_train_validation_indices(
        train_idx,
        selection_fraction,
        rng,
    )
    primary_score = str(selection_config.get("primary_score", "mean_noise_normalized_score"))
    readout_config = _learned_readout_config(
        learned_config,
        seed=seed,
        device=device,
    )

    candidate_rows: list[dict[str, Any]] = []
    candidate_artifacts: list[dict[str, Any]] = []
    for candidate_index, candidate in enumerate(candidates):
        layer = str(candidate["layer"])
        if str(candidate.get("feature_reduction", "")) != "learned_spatial_readout":
            raise ValueError(
                "learned_spatial_readout selection candidates must use "
                "feature_reduction='learned_spatial_readout'"
            )
        raw_features = features_by_layer[layer]
        validation_result = _score_learned_readout_on_validation(
            raw_features,
            responses,
            train_idx=selection_train_idx,
            validation_idx=validation_idx,
            metric=metric,
            readout_config=readout_config,
            noise_ceiling=noise_ceiling,
            primary_score=primary_score,
        )
        row = {
            **row_context,
            "candidate_index": int(candidate_index),
            "layer": layer,
            "feature_reduction": "learned_spatial_readout",
            "pca_components": "",
            "pca_solver": "",
            "pca_whiten": "",
            "selected_ridge_alpha": "",
            "alpha_selection_mode": "learned_readout_selection_validation",
            "validation_score": float(validation_result["score"]),
            "validation_score_type": validation_result["score_type"],
            "primary_score": primary_score,
            "selection_n_train": int(selection_train_idx.size),
            "selection_n_validation": int(validation_idx.size),
            "outer_n_train": int(train_idx.size),
            "outer_n_test": int(test_idx.size),
            "selected": "false",
            "pca_n_train_fit": "",
            "pca_effective_components": "",
            "pca_explained_variance_ratio_sum": "",
            "selection_best_epoch": validation_result["metadata"].get("best_epoch", ""),
            "selection_epochs_ran": validation_result["metadata"].get("epochs_ran", ""),
        }
        candidate_rows.append(row)
        candidate_artifacts.append(
            {
                "candidate": dict(candidate),
                "validation": dict(row),
                "learned_readout_metadata": validation_result["metadata"],
            }
        )

    if not candidate_rows:
        raise ValueError("neural.selection requires at least one candidate")
    selected_index = _selected_candidate_index(candidate_rows)
    candidate_rows[selected_index]["selected"] = "true"
    candidate_artifacts[selected_index]["validation"]["selected"] = "true"
    selected_candidate = candidates[selected_index]
    selected_layer = str(selected_candidate["layer"])

    (
        final_rows,
        final_target_rows,
        reduced_features_by_layer,
        feature_reduction_metadata,
        learned_readout_result,
    ) = _fit_and_score_learned_spatial_readout(
        features_by_layer,
        responses,
        layers=[selected_layer],
        feature_shapes=feature_shapes,
        train_fraction=train_fraction,
        metric=metric,
        seed=seed,
        device=device,
        learned_config=learned_config,
        row_context=row_context,
        noise_ceiling=noise_ceiling,
        image_ids=image_ids,
        target_indices=target_indices,
    )
    for row in final_rows:
        row["alpha_selection_mode"] = "learned_readout_selection_validation"
    for row in final_target_rows:
        row["alpha_selection_mode"] = "learned_readout_selection_validation"
    feature_reduction_metadata["selection_enabled"] = True

    artifact = {
        "selection_enabled": True,
        "primary_score": primary_score,
        "split_seed": int(seed),
        "outer_train_image_ids": _ids_for_indices(image_ids, train_idx),
        "outer_test_image_ids": _ids_for_indices(image_ids, test_idx),
        "selection_train_image_ids": _ids_for_indices(image_ids, selection_train_idx),
        "selection_validation_image_ids": _ids_for_indices(image_ids, validation_idx),
        "candidates": candidate_artifacts,
        "selected_candidate_index": int(selected_index),
        "selected_candidate": dict(selected_candidate),
        "selected_alpha": "",
        "selection_score": float(candidate_rows[selected_index]["validation_score"]),
        "selection_score_type": candidate_rows[selected_index]["validation_score_type"],
        "final_test_config": {
            "layer": selected_layer,
            "feature_reduction": "learned_spatial_readout",
            "selected_ridge_alpha": "",
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "feature_reduction_metadata": feature_reduction_metadata["layers"][0],
        },
    }
    selection_result = {
        "candidate_rows": candidate_rows,
        "artifact": artifact,
        "selected_candidate": {
            "layer": selected_layer,
            "feature_reduction": "learned_spatial_readout",
            "candidate_index": int(selected_index),
        },
        "selected_alpha": "",
        "selection_score": float(candidate_rows[selected_index]["validation_score"]),
    }
    return (
        final_rows,
        final_target_rows,
        reduced_features_by_layer,
        feature_reduction_metadata,
        learned_readout_result,
        selection_result,
    )


def _score_learned_readout_on_validation(
    features: np.ndarray,
    responses: np.ndarray,
    *,
    train_idx: np.ndarray,
    validation_idx: np.ndarray,
    metric: str,
    readout_config: SpatialReadoutConfig,
    noise_ceiling: np.ndarray | None,
    primary_score: str,
) -> dict[str, Any]:
    model_bundle = fit_spatial_readout(
        features,
        responses,
        train_idx=train_idx,
        validation_idx=validation_idx,
        config=readout_config,
    )
    predictions = predict_spatial_readout(model_bundle, features, indices=validation_idx)
    scores = evaluate_encoding(predictions, responses[validation_idx], metric=metric)
    target_rows = benchmark_encoding_target_scores(
        predictions,
        responses[validation_idx],
        noise_ceiling=noise_ceiling,
    )
    row = {
        "mean_score": float(np.mean(scores)),
        **_noise_normalized_layer_summary(target_rows),
    }
    score, score_type = _selection_primary_score(row, primary_score)
    return {
        "score": score,
        "score_type": score_type,
        "mean_score": row["mean_score"],
        "metadata": dict(model_bundle["metadata"]),
    }


def _score_prepared_layer(
    features: np.ndarray,
    responses: np.ndarray,
    *,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    layer: str,
    metric: str,
    selected_alpha: float,
    alpha_selection_mode: str,
    split_seed: int,
    feature_reduction: str,
    row_context: dict[str, Any],
    noise_ceiling: np.ndarray | None,
    target_indices: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    model = fit_ridge_encoding(
        features[train_idx],
        responses[train_idx],
        alpha=selected_alpha,
    )
    predictions = predict_ridge_encoding(model, features[test_idx])
    scores = evaluate_encoding(predictions, responses[test_idx], metric=metric)
    layer_context = {
        **row_context,
        "layer": layer,
        "metric": metric,
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "split_seed": int(split_seed),
        "feature_reduction": feature_reduction,
        "selected_ridge_alpha": float(selected_alpha),
        "alpha_selection_mode": alpha_selection_mode,
    }
    target_rows = [
        {
            **layer_context,
            **target_row,
        }
        for target_row in benchmark_encoding_target_scores(
            predictions,
            responses[test_idx],
            noise_ceiling=noise_ceiling,
            target_indices=target_indices,
        )
    ]
    row = {
        **layer_context,
        "num_targets": int(scores.size),
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "std_score": float(np.std(scores, ddof=1)) if scores.size > 1 else 0.0,
        "mean_r2_score_from_r": float(
            np.mean([float(target_row["r2_score_from_r"]) for target_row in target_rows])
        ),
        **_noise_normalized_layer_summary(target_rows),
        **_target_mask_output_fields(row_context),
        "metric_scope": _metric_scope_from_target_rows(target_rows),
    }
    return [row], target_rows


def _feature_reduction_config(
    neural_config: dict[str, Any],
    *,
    feature_reduction: str,
    default_seed: int,
) -> dict[str, Any]:
    if feature_reduction != "flatten_pca":
        return {}
    if "pca_components" not in neural_config:
        raise ValueError(
            "neural.pca_components is required when feature_reduction is 'flatten_pca'"
        )
    components = int(neural_config["pca_components"])
    if components <= 0:
        raise ValueError("neural.pca_components must be a positive integer")
    return {
        "pca_components": components,
        "pca_solver": str(neural_config.get("pca_solver", "randomized")),
        "pca_whiten": bool(neural_config.get("pca_whiten", False)),
        "feature_reduction_seed": int(
            neural_config.get("feature_reduction_seed", default_seed)
        ),
    }


def _configure_pca_cache(
    selection_candidates: list[dict[str, Any]],
    feature_reduction_config: dict[str, Any],
    *,
    neural_config: dict[str, Any],
    artifact_manifest: dict[str, Any],
    image_ids: list[str],
) -> None:
    cache_dir = neural_config.get("pca_cache_dir")
    if not cache_dir:
        return
    source_payload = {
        "schema_version": artifact_manifest.get("schema_version"),
        "model_id": artifact_manifest.get("model_id"),
        "num_images": artifact_manifest.get("num_images"),
        "features": artifact_manifest.get("features"),
        "provenance": artifact_manifest.get("provenance"),
        "image_ids": image_ids,
    }
    source = hashlib.sha256(
        json.dumps(
            source_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    resolved_cache = str(resolve_path(cache_dir))
    neural_config["pca_cache_dir"] = resolved_cache
    neural_config["pca_cache_source"] = source
    feature_reduction_config.update(
        {
            "pca_cache_dir": resolved_cache,
            "pca_cache_source": source,
        }
    )
    for candidate in selection_candidates:
        if str(candidate.get("feature_reduction")) == "flatten_pca":
            candidate["pca_cache_dir"] = resolved_cache
            candidate["pca_cache_source"] = source


def _selection_candidate_configs(
    neural_config: dict[str, Any],
    *,
    layers: list[str],
    feature_reduction: str,
    default_seed: int,
) -> list[dict[str, Any]]:
    selection_config = dict(neural_config.get("selection", {}))
    raw_candidates = selection_config.get("candidates")
    if raw_candidates is None:
        raw_candidates = [{"layer": layer} for layer in layers]
    if not isinstance(raw_candidates, list):
        raise ValueError("neural.selection.candidates must be a list")

    candidates: list[dict[str, Any]] = []
    for index, raw_candidate in enumerate(raw_candidates):
        if not isinstance(raw_candidate, dict):
            raise ValueError("Each neural.selection candidate must be a mapping")
        layer = raw_candidate.get("layer")
        if layer is None:
            raise ValueError("Each neural.selection candidate requires a layer")
        candidate_feature_reduction = str(
            raw_candidate.get("feature_reduction", feature_reduction)
        )
        candidate: dict[str, Any] = {
            "layer": str(layer),
            "feature_reduction": candidate_feature_reduction,
            "candidate_index": int(index),
        }
        if candidate_feature_reduction == "flatten_pca":
            if "pca_components" in raw_candidate:
                pca_components = raw_candidate["pca_components"]
            elif "pca_components" in neural_config:
                pca_components = neural_config["pca_components"]
            else:
                raise ValueError(
                    "neural.selection flatten_pca candidates require pca_components"
                )
            candidate.update(
                {
                    "pca_components": int(pca_components),
                    "pca_solver": str(
                        raw_candidate.get(
                            "pca_solver",
                            neural_config.get("pca_solver", "randomized"),
                        )
                    ),
                    "pca_whiten": bool(
                        raw_candidate.get(
                            "pca_whiten",
                            neural_config.get("pca_whiten", False),
                        )
                    ),
                    "feature_reduction_seed": int(
                        raw_candidate.get(
                            "feature_reduction_seed",
                            neural_config.get("feature_reduction_seed", default_seed),
                        )
                    ),
                }
            )
        elif candidate_feature_reduction not in {
            "flatten",
            "spatial_mean",
            "learned_spatial_readout",
        }:
            raise ValueError(
                "feature_reduction must be 'flatten', 'spatial_mean', "
                "'flatten_pca', or 'learned_spatial_readout'"
            )
        candidates.append(candidate)
    return candidates


def _candidate_feature_reduction_config(candidate: dict[str, Any]) -> dict[str, Any]:
    if str(candidate.get("feature_reduction")) != "flatten_pca":
        return {}
    return {
        "pca_components": int(candidate["pca_components"]),
        "pca_solver": str(candidate.get("pca_solver", "randomized")),
        "pca_whiten": bool(candidate.get("pca_whiten", False)),
        "feature_reduction_seed": int(candidate.get("feature_reduction_seed", 0)),
        "pca_cache_dir": candidate.get("pca_cache_dir"),
        "pca_cache_source": candidate.get("pca_cache_source"),
    }


def _prepare_layer_features(
    features: np.ndarray,
    *,
    layer: str,
    input_shape: list[int],
    train_idx: np.ndarray,
    feature_reduction: str,
    feature_reduction_config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    if feature_reduction == "flatten_pca":
        return _fit_transform_flatten_pca(
            features,
            layer=layer,
            input_shape=input_shape,
            train_idx=train_idx,
            pca_components=int(feature_reduction_config["pca_components"]),
            pca_solver=str(feature_reduction_config["pca_solver"]),
            pca_whiten=bool(feature_reduction_config["pca_whiten"]),
            random_seed=int(feature_reduction_config["feature_reduction_seed"]),
            cache_dir=feature_reduction_config.get("pca_cache_dir"),
            cache_source=feature_reduction_config.get("pca_cache_source"),
        )

    reduced = _reduce_feature_matrix(features, method=feature_reduction)
    metadata = {
        "layer": layer,
        "method": feature_reduction,
        "input_feature_shape": [int(dim) for dim in input_shape],
        "output_feature_shape": [int(dim) for dim in reduced.shape[1:]],
        "requested_components": "",
        "effective_components": int(reduced.shape[1]) if reduced.ndim == 2 else "",
        "explained_variance_ratio_sum": "",
        "train_only_fit": False,
        "n_train_fit": 0,
        "random_seed": "",
        "pca_solver": "",
        "pca_whiten": "",
    }
    return reduced, metadata


def _fit_transform_flatten_pca(
    features: np.ndarray,
    *,
    layer: str,
    input_shape: list[int],
    train_idx: np.ndarray,
    pca_components: int,
    pca_solver: str,
    pca_whiten: bool,
    random_seed: int,
    cache_dir: str | Path | None = None,
    cache_source: str | None = None,
    pca_backend: str = _PCA_BACKEND_SKLEARN_CPU,
    pca_backend_version: str = "",
    pca_cuda_version: str = "",
    pca_randomized_oversamples: int = 10,
    pca_randomized_power_iterations: int = 7,
    pca_transform_batch_size: int = 64,
    pca_allow_tf32: bool = False,
    pca_deterministic_algorithms: bool = True,
    pca_cuda_device_family: str = "",
    pca_cuda_min_device_memory_bytes: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim < 2:
        raise ValueError("flatten_pca expects a batched feature matrix")
    if matrix.ndim > 2:
        matrix = matrix.reshape(matrix.shape[0], -1)
    requested_components = int(pca_components)
    max_components = min(int(train_idx.size), int(matrix.shape[1]))
    if max_components <= 0:
        raise ValueError("neural.pca_components has no feasible components")
    pca_components = min(requested_components, max_components)
    # sklearn's randomized PCA does not admit the full feasible rank, so the
    # CPU backend must use its exact solver in that case.  torch.pca_lowrank
    # does admit q == min(matrix.shape), and keeping the configured randomized
    # solver is required for low-dimensional representations (for example,
    # HAT decoder queries with 384 features and a requested rank of 512).
    effective_solver = (
        "full"
        if (
            pca_backend == _PCA_BACKEND_SKLEARN_CPU
            and pca_solver == "randomized"
            and pca_components >= max_components
        )
        else pca_solver
    )
    if pca_backend not in _PCA_BACKENDS:
        raise ValueError(f"Unsupported PCA backend: {pca_backend}")
    if pca_randomized_oversamples < 1:
        raise ValueError("Randomized PCA oversampling must be positive")
    if pca_randomized_power_iterations < 0:
        raise ValueError("Randomized PCA power iterations cannot be negative")
    if pca_transform_batch_size < 1:
        raise ValueError("PCA transform batch size must be positive")
    if pca_backend == _PCA_BACKEND_TORCH_CUDA and effective_solver != "randomized":
        raise ValueError("torch_cuda_lowrank_v1 supports randomized PCA only")
    pca_started = time.perf_counter()
    _print_progress(
        "neural_pca start "
        f"layer={layer} matrix_shape={matrix.shape} train={train_idx.size} "
        f"requested_components={requested_components} "
        f"effective_components={pca_components} solver={effective_solver} "
        f"backend={pca_backend}"
    )
    cache_key = _pca_cache_key(
        cache_source=cache_source,
        layer=layer,
        input_shape=input_shape,
        matrix_shape=matrix.shape,
        matrix_dtype=matrix.dtype,
        train_idx=train_idx,
        pca_components=pca_components,
        pca_solver=effective_solver,
        pca_whiten=pca_whiten,
        random_seed=random_seed,
        pca_backend=pca_backend,
        pca_backend_version=pca_backend_version,
        pca_cuda_version=pca_cuda_version,
        pca_randomized_oversamples=pca_randomized_oversamples,
        pca_randomized_power_iterations=pca_randomized_power_iterations,
        pca_transform_batch_size=pca_transform_batch_size,
        pca_allow_tf32=pca_allow_tf32,
        pca_deterministic_algorithms=pca_deterministic_algorithms,
        pca_cuda_device_family=pca_cuda_device_family,
        pca_cuda_min_device_memory_bytes=pca_cuda_min_device_memory_bytes,
    )
    cached = _load_pca_cache(cache_dir, cache_key, expected_rows=matrix.shape[0])
    if cached is not None:
        reduced, metadata = cached
        _print_progress(
            "neural_pca cache_hit "
            f"layer={layer} reduced_shape={reduced.shape} "
            f"elapsed_seconds={time.perf_counter() - pca_started:.3f}"
        )
        return reduced, {
            **metadata,
            "cache_hit": True,
            "cache_key": cache_key,
        }

    _print_progress(
        "neural_pca fit start "
        f"layer={layer} train_matrix_shape=({train_idx.size}, {matrix.shape[1]}) "
        f"backend={pca_backend}"
    )
    backend_metadata: dict[str, Any]
    if pca_backend == _PCA_BACKEND_SKLEARN_CPU:
        try:
            import sklearn
            from sklearn.decomposition import PCA
        except ImportError as exc:  # pragma: no cover - optional install
            raise ImportError(
                "feature_reduction='flatten_pca' requires scikit-learn; "
                "install the project with the neural extra"
            ) from exc
        if pca_backend_version and str(sklearn.__version__) != pca_backend_version:
            raise RuntimeError(
                "Pinned scikit-learn PCA version disagrees with runtime: "
                f"expected={pca_backend_version} actual={sklearn.__version__}"
            )
        train_matrix = np.asarray(matrix[train_idx], dtype=np.float32, order="C")
        pca_kwargs: dict[str, Any] = {}
        if effective_solver == "randomized":
            pca_kwargs.update(
                {
                    "n_oversamples": int(pca_randomized_oversamples),
                    "iterated_power": int(pca_randomized_power_iterations),
                    "power_iteration_normalizer": "auto",
                }
            )
        pca = PCA(
            n_components=pca_components,
            svd_solver=effective_solver,
            whiten=pca_whiten,
            random_state=random_seed,
            copy=False,
            **pca_kwargs,
        )
        pca.fit(train_matrix)
        _print_progress(f"neural_pca transform start layer={layer}")
        reduced = _transform_pca_in_batches(
            matrix,
            pca,
            layer=layer,
            batch_size=pca_transform_batch_size,
        ).astype(np.float32, copy=False)
        explained_variance_ratio_sum = float(
            np.sum(pca.explained_variance_ratio_)
        )
        backend_metadata = {
            "pca_backend_runtime_version": str(sklearn.__version__),
            "pca_backend_device": "cpu",
            "pca_backend_peak_device_memory_bytes": 0,
        }
    else:
        (
            reduced,
            explained_variance_ratio_sum,
            backend_metadata,
        ) = _fit_transform_flatten_pca_torch_cuda(
            matrix,
            layer=layer,
            train_idx=train_idx,
            pca_components=pca_components,
            pca_whiten=pca_whiten,
            random_seed=random_seed,
            oversamples=pca_randomized_oversamples,
            power_iterations=pca_randomized_power_iterations,
            transform_batch_size=pca_transform_batch_size,
            allow_tf32=pca_allow_tf32,
            deterministic_algorithms=pca_deterministic_algorithms,
            expected_torch_version=pca_backend_version,
            expected_cuda_version=pca_cuda_version,
            expected_device_family=pca_cuda_device_family,
            min_device_memory_bytes=pca_cuda_min_device_memory_bytes,
        )
    elapsed_seconds = time.perf_counter() - pca_started
    metadata = {
        "layer": layer,
        "method": "flatten_pca",
        "input_feature_shape": [int(dim) for dim in input_shape],
        "output_feature_shape": [int(reduced.shape[1])],
        "requested_components": int(requested_components),
        "effective_components": int(reduced.shape[1]),
        "explained_variance_ratio_sum": explained_variance_ratio_sum,
        "train_only_fit": True,
        "n_train_fit": int(train_idx.size),
        "random_seed": int(random_seed),
        "pca_solver": effective_solver,
        "pca_whiten": bool(pca_whiten),
        "pca_backend": pca_backend,
        "pca_backend_version": pca_backend_version,
        "pca_cuda_version": pca_cuda_version,
        "pca_randomized_oversamples": int(pca_randomized_oversamples),
        "pca_randomized_power_iterations": int(
            pca_randomized_power_iterations
        ),
        "pca_transform_batch_size": int(pca_transform_batch_size),
        "pca_allow_tf32": bool(pca_allow_tf32),
        "pca_deterministic_algorithms": bool(pca_deterministic_algorithms),
        "pca_cuda_device_family": pca_cuda_device_family,
        "pca_cuda_min_device_memory_bytes": int(
            pca_cuda_min_device_memory_bytes
        ),
        "elapsed_seconds": float(elapsed_seconds),
        **backend_metadata,
        "cache_hit": False,
        "cache_key": cache_key,
    }
    _write_pca_cache(cache_dir, cache_key, reduced, metadata)
    _print_progress(
        "neural_pca done "
        f"layer={layer} reduced_shape={reduced.shape} "
        f"elapsed_seconds={elapsed_seconds:.3f} backend={pca_backend}"
    )
    return reduced, metadata


def _fit_transform_flatten_pca_torch_cuda(
    matrix: np.ndarray,
    *,
    layer: str,
    train_idx: np.ndarray,
    pca_components: int,
    pca_whiten: bool,
    random_seed: int,
    oversamples: int,
    power_iterations: int,
    transform_batch_size: int,
    allow_tf32: bool,
    deterministic_algorithms: bool,
    expected_torch_version: str,
    expected_cuda_version: str,
    expected_device_family: str,
    min_device_memory_bytes: int,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Fit train-only randomized PCA on one allocated CUDA device.

    This backend intentionally uses the already-pinned PyTorch runtime rather
    than installing a second CUDA numerical stack.  The full matrix remains on
    host storage; only the train matrix and bounded transform batches enter
    device memory.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError("torch_cuda_lowrank_v1 requires PyTorch") from exc

    actual_torch_version = str(torch.__version__)
    actual_cuda_version = str(torch.version.cuda or "")
    if expected_torch_version and actual_torch_version != expected_torch_version:
        raise RuntimeError(
            "Pinned PyTorch PCA version disagrees with runtime: "
            f"expected={expected_torch_version} actual={actual_torch_version}"
        )
    if expected_cuda_version and actual_cuda_version != expected_cuda_version:
        raise RuntimeError(
            "Pinned CUDA PCA version disagrees with runtime: "
            f"expected={expected_cuda_version} actual={actual_cuda_version}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "torch_cuda_lowrank_v1 requires a scheduled CUDA GPU; "
            "it must not execute on the login node or a CPU partition"
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "torch_cuda_lowrank_v1 requires exactly one Slurm-visible GPU; "
            f"received {torch.cuda.device_count()}"
        )

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    device_name = str(properties.name)
    total_device_memory = int(properties.total_memory)
    if expected_device_family and expected_device_family.lower() not in device_name.lower():
        raise RuntimeError(
            "CUDA PCA device family disagrees with the frozen contract: "
            f"expected={expected_device_family} actual={device_name}"
        )
    if total_device_memory < int(min_device_memory_bytes):
        raise RuntimeError(
            "CUDA PCA device memory is below the frozen minimum: "
            f"required={min_device_memory_bytes} actual={total_device_memory}"
        )
    if deterministic_algorithms and not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise RuntimeError(
            "Deterministic CUDA PCA requires CUBLAS_WORKSPACE_CONFIG before "
            "CUDA initialization"
        )

    torch.manual_seed(int(random_seed))
    torch.cuda.manual_seed_all(int(random_seed))
    torch.use_deterministic_algorithms(bool(deterministic_algorithms))
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    train_matrix = np.asarray(matrix[train_idx], dtype=np.float32, order="C")
    train_tensor = torch.from_numpy(train_matrix).to(device=device, non_blocking=False)
    mean = train_tensor.mean(dim=0, keepdim=True)
    centered = train_tensor - mean
    del train_tensor, train_matrix

    min_dimension = min(int(centered.shape[0]), int(centered.shape[1]))
    lowrank_q = min(
        int(pca_components) + int(oversamples),
        min_dimension,
    )
    if lowrank_q < int(pca_components):
        raise ValueError(
            "CUDA PCA randomized subspace cannot realize the requested components"
        )
    _print_progress(
        "neural_pca torch_cuda lowrank start "
        f"layer={layer} q={lowrank_q} power_iterations={power_iterations} "
        f"device={device_name}"
    )
    left_vectors, singular_values, right_vectors = torch.pca_lowrank(
        centered,
        q=lowrank_q,
        center=False,
        niter=int(power_iterations),
    )
    components = right_vectors[:, :pca_components].T.contiguous()
    peak_columns = torch.argmax(torch.abs(components), dim=1)
    row_indices = torch.arange(pca_components, device=device)
    signs = torch.sign(components[row_indices, peak_columns])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    components.mul_(signs[:, None])

    denominator = max(int(centered.shape[0]) - 1, 1)
    explained_variance = singular_values[:pca_components].square() / denominator
    total_variance = torch.linalg.vector_norm(centered).square() / denominator
    explained_variance_ratio_sum = float(
        (explained_variance.sum() / torch.clamp(total_variance, min=1e-30))
        .detach()
        .cpu()
        .item()
    )
    del left_vectors, singular_values, right_vectors, centered
    torch.cuda.empty_cache()

    n_items = int(matrix.shape[0])
    reduced = np.empty((n_items, pca_components), dtype=np.float32)
    interval = _progress_interval(n_items)
    last_progress = 0
    whitening_scale = torch.sqrt(explained_variance)
    whitening_scale = torch.where(
        whitening_scale == 0,
        torch.ones_like(whitening_scale),
        whitening_scale,
    )
    _print_progress(
        "neural_pca transform start "
        f"layer={layer} backend={_PCA_BACKEND_TORCH_CUDA} "
        f"batch_size={transform_batch_size}"
    )
    with torch.no_grad():
        for start in range(0, n_items, int(transform_batch_size)):
            end = min(start + int(transform_batch_size), n_items)
            batch_array = np.asarray(
                matrix[start:end], dtype=np.float32, order="C"
            ).reshape(end - start, -1)
            batch = torch.from_numpy(batch_array).to(device=device, non_blocking=False)
            transformed = (batch - mean) @ components.T
            if pca_whiten:
                transformed = transformed / whitening_scale
            reduced[start:end] = transformed.detach().cpu().numpy().astype(
                np.float32,
                copy=False,
            )
            del batch, transformed, batch_array
            if end == n_items or end - last_progress >= interval:
                last_progress = end
                _print_progress(
                    "neural_pca transform progress "
                    f"layer={layer} completed={end}/{n_items} "
                    f"backend={_PCA_BACKEND_TORCH_CUDA}"
                )
    torch.cuda.synchronize(device)
    peak_device_memory = int(torch.cuda.max_memory_allocated(device))
    del components, mean, explained_variance, whitening_scale
    torch.cuda.empty_cache()
    return (
        reduced,
        explained_variance_ratio_sum,
        {
            "pca_backend_runtime_version": actual_torch_version,
            "pca_backend_runtime_cuda_version": actual_cuda_version,
            "pca_backend_device": device_name,
            "pca_backend_device_compute_capability": [
                int(properties.major),
                int(properties.minor),
            ],
            "pca_backend_total_device_memory_bytes": total_device_memory,
            "pca_backend_peak_device_memory_bytes": peak_device_memory,
            "pca_backend_lowrank_q": int(lowrank_q),
        },
    )


def _transform_pca_in_batches(
    matrix: np.ndarray,
    pca: Any,
    *,
    batch_size: int = 64,
    layer: str = "",
) -> np.ndarray:
    components = np.asarray(pca.components_)
    mean = np.asarray(pca.mean_)
    n_items = int(matrix.shape[0])
    n_components = int(components.shape[0])
    reduced = np.empty((n_items, n_components), dtype=np.float32)
    interval = _progress_interval(n_items)
    last_progress = 0
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        batch = np.asarray(matrix[start:end], dtype=np.float32).reshape(end - start, -1)
        centered = batch - mean
        transformed = centered @ components.T
        if bool(getattr(pca, "whiten", False)):
            scale = np.sqrt(np.asarray(pca.explained_variance_))
            scale[scale == 0.0] = 1.0
            transformed = transformed / scale
        reduced[start:end] = transformed.astype(np.float32, copy=False)
        if end == n_items or end - last_progress >= interval:
            last_progress = end
            _print_progress(
                "neural_pca transform progress "
                f"layer={layer} completed={end}/{n_items}"
            )
    return reduced


def _pca_cache_key(
    *,
    cache_source: str | None,
    layer: str,
    input_shape: list[int],
    matrix_shape: tuple[int, ...],
    matrix_dtype: np.dtype,
    train_idx: np.ndarray,
    pca_components: int,
    pca_solver: str,
    pca_whiten: bool,
    random_seed: int,
    pca_backend: str = _PCA_BACKEND_SKLEARN_CPU,
    pca_backend_version: str = "",
    pca_cuda_version: str = "",
    pca_randomized_oversamples: int = 10,
    pca_randomized_power_iterations: int = 7,
    pca_transform_batch_size: int = 64,
    pca_allow_tf32: bool = False,
    pca_deterministic_algorithms: bool = True,
    pca_cuda_device_family: str = "",
    pca_cuda_min_device_memory_bytes: int = 0,
) -> str:
    payload = {
        "schema_version": "hma.neural.flatten_pca_cache.v2",
        "source": cache_source or "uncached",
        "layer": layer,
        "input_shape": [int(value) for value in input_shape],
        "matrix_shape": [int(value) for value in matrix_shape],
        "matrix_dtype": str(matrix_dtype),
        "train_indices_sha256": hashlib.sha256(
            np.asarray(train_idx, dtype=np.int64).tobytes()
        ).hexdigest(),
        "pca_components": int(pca_components),
        "pca_solver": pca_solver,
        "pca_whiten": bool(pca_whiten),
        "random_seed": int(random_seed),
        "pca_backend": pca_backend,
        "pca_backend_version": pca_backend_version,
        "pca_cuda_version": pca_cuda_version,
        "pca_randomized_oversamples": int(pca_randomized_oversamples),
        "pca_randomized_power_iterations": int(
            pca_randomized_power_iterations
        ),
        "pca_transform_batch_size": int(pca_transform_batch_size),
        "pca_allow_tf32": bool(pca_allow_tf32),
        "pca_deterministic_algorithms": bool(pca_deterministic_algorithms),
        "pca_cuda_device_family": pca_cuda_device_family,
        "pca_cuda_min_device_memory_bytes": int(
            pca_cuda_min_device_memory_bytes
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _load_pca_cache(
    cache_dir: str | Path | None,
    cache_key: str,
    *,
    expected_rows: int,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    if not cache_dir:
        return None
    root = Path(cache_dir).expanduser().resolve()
    array_path = root / f"{cache_key}.npy"
    metadata_path = root / f"{cache_key}.json"
    if not array_path.is_file() or not metadata_path.is_file():
        return None
    try:
        reduced = np.load(array_path, mmap_mode="r", allow_pickle=False)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if (
        reduced.ndim != 2
        or reduced.shape[0] != expected_rows
        or int(metadata.get("effective_components", -1)) != reduced.shape[1]
    ):
        return None
    return reduced, metadata


def _write_pca_cache(
    cache_dir: str | Path | None,
    cache_key: str,
    reduced: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    if not cache_dir:
        return
    root = Path(cache_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    array_path = root / f"{cache_key}.npy"
    metadata_path = root / f"{cache_key}.json"
    array_tmp = root / f"{cache_key}.npy.tmp"
    metadata_tmp = root / f"{cache_key}.json.tmp"
    with array_tmp.open("wb") as handle:
        np.save(handle, np.asarray(reduced, dtype=np.float32), allow_pickle=False)
    metadata_tmp.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    array_tmp.replace(array_path)
    metadata_tmp.replace(metadata_path)


def _reduce_feature_matrix(features: np.ndarray, method: str = "flatten") -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim < 2:
        raise ValueError("Expected a batched feature matrix")
    reduced = [_reduce_feature_array(item, method=method) for item in matrix]
    return _stack_consistent(reduced, f"reduced {method} features")


def _noise_normalized_layer_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_scores: list[float] = []
    zero_count = 0
    invalid_count = 0
    for row in rows:
        ceiling = _optional_float(row.get("noise_ceiling"))
        if ceiling is None or not np.isfinite(ceiling) or ceiling < 0.0:
            invalid_count += 1
            continue
        if ceiling == 0.0:
            zero_count += 1
            continue
        score = _optional_float(row.get("noise_normalized_score"))
        if score is None or not np.isfinite(score):
            invalid_count += 1
            continue
        valid_scores.append(score)
    return {
        "mean_noise_normalized_score": float(np.mean(valid_scores)) if valid_scores else "",
        "median_noise_normalized_score": float(np.median(valid_scores)) if valid_scores else "",
        "valid_noise_ceiling_targets": len(valid_scores),
        "zero_noise_ceiling_targets": zero_count,
        "invalid_noise_ceiling_targets": invalid_count,
    }


def _select_ridge_alpha(
    features: np.ndarray,
    responses: np.ndarray,
    *,
    train_idx: np.ndarray,
    alpha: float,
    ridge_alphas: list[float] | None,
    validation_fraction: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if not ridge_alphas:
        return {"selected_alpha": float(alpha), "mode": "fixed"}
    if train_idx.size < 3:
        return {"selected_alpha": float(alpha), "mode": "fixed_insufficient_train"}

    n_val = int(round(train_idx.size * validation_fraction))
    n_val = min(max(1, n_val), train_idx.size - 1)
    if n_val < 1 or train_idx.size - n_val < 1:
        return {"selected_alpha": float(alpha), "mode": "fixed_insufficient_train"}

    inner_order = train_idx[rng.permutation(train_idx.size)]
    val_idx = inner_order[:n_val]
    inner_train_idx = inner_order[n_val:]
    best_alpha = float(ridge_alphas[0])
    best_score = -np.inf
    for candidate_alpha in ridge_alphas:
        model = fit_ridge_encoding(
            features[inner_train_idx],
            responses[inner_train_idx],
            alpha=float(candidate_alpha),
        )
        predictions = predict_ridge_encoding(model, features[val_idx])
        scores = evaluate_encoding(predictions, responses[val_idx], metric="correlation")
        score = float(np.mean(scores))
        if score > best_score + 1e-6 or (
            abs(score - best_score) <= 1e-6 and float(candidate_alpha) < best_alpha
        ):
            best_score = score
            best_alpha = float(candidate_alpha)
    return {"selected_alpha": best_alpha, "mode": "cv_inner_validation"}


def _select_ridge_alpha_on_validation(
    features: np.ndarray,
    responses: np.ndarray,
    *,
    train_idx: np.ndarray,
    validation_idx: np.ndarray,
    alpha: float,
    ridge_alphas: list[float] | None,
    metric: str,
    noise_ceiling: np.ndarray | None,
    primary_score: str,
) -> dict[str, Any]:
    candidate_alphas = ridge_alphas or [float(alpha)]
    mode = "selection_validation" if ridge_alphas else "fixed"
    best_alpha = float(candidate_alphas[0])
    best_score = -np.inf
    best_score_type = "raw"
    for candidate_alpha in candidate_alphas:
        model = fit_ridge_encoding(
            features[train_idx],
            responses[train_idx],
            alpha=float(candidate_alpha),
        )
        predictions = predict_ridge_encoding(model, features[validation_idx])
        scores = evaluate_encoding(predictions, responses[validation_idx], metric=metric)
        target_rows = benchmark_encoding_target_scores(
            predictions,
            responses[validation_idx],
            noise_ceiling=noise_ceiling,
        )
        row = {
            "mean_score": float(np.mean(scores)),
            **_noise_normalized_layer_summary(target_rows),
        }
        score, score_type = _selection_primary_score(row, primary_score)
        if score > best_score + 1e-6 or (
            abs(score - best_score) <= 1e-6 and float(candidate_alpha) < best_alpha
        ):
            best_score = score
            best_alpha = float(candidate_alpha)
            best_score_type = score_type
    return {
        "selected_alpha": best_alpha,
        "mode": mode,
        "score": best_score,
        "score_type": best_score_type,
    }


def _selection_primary_score(row: dict[str, Any], primary_score: str) -> tuple[float, str]:
    if primary_score == "mean_noise_normalized_score":
        normalized = _optional_float(row.get("mean_noise_normalized_score"))
        if normalized is not None:
            return normalized, "noise_normalized"
        valid_targets = row.get("valid_noise_ceiling_targets", "")
        invalid_targets = row.get("invalid_noise_ceiling_targets", "")
        zero_targets = row.get("zero_noise_ceiling_targets", "")
        raise ValueError(
            "neural.selection.primary_score='mean_noise_normalized_score' requires "
            "at least one retained target with a finite positive noise ceiling; "
            f"valid={valid_targets} zero={zero_targets} invalid={invalid_targets}"
        )
    raise ValueError(
        "neural.selection.primary_score must be 'mean_noise_normalized_score'"
    )


def _validate_selection_primary_score(primary_score: str) -> None:
    if primary_score != "mean_noise_normalized_score":
        raise ValueError(
            "Publication neural selection requires "
            "neural.selection.primary_score='mean_noise_normalized_score'"
        )


def _unmasked_target_metadata(num_targets: int) -> dict[str, Any]:
    return {
        "original_num_targets": int(num_targets),
        "valid_noise_ceiling_targets": int(num_targets),
        "zero_noise_ceiling_targets": 0,
        "invalid_noise_ceiling_targets": 0,
        "valid_noise_ceiling_fraction": 1.0,
        "noise_ceiling_mask_rule": "none",
    }


def _apply_noise_ceiling_target_mask(
    responses: np.ndarray,
    noise_ceiling: np.ndarray | None,
    *,
    key: str,
    min_valid_targets: int,
    min_valid_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if noise_ceiling is None:
        raise ValueError(
            f"Noise ceiling metadata '{key}' is required for positive-ceiling target masking"
        )
    ceiling = np.asarray(noise_ceiling, dtype=np.float32).ravel()
    if ceiling.size != responses.shape[1]:
        raise ValueError(
            f"Noise ceiling metadata '{key}' must have one value per target: "
            f"{ceiling.size} values for {responses.shape[1]} targets"
        )
    finite = np.isfinite(ceiling)
    positive = finite & (ceiling > 0.0)
    zero_count = int(np.sum(finite & (ceiling == 0.0)))
    invalid_count = int(np.sum((~finite) | (ceiling < 0.0)))
    retained = int(np.sum(positive))
    original = int(ceiling.size)
    fraction = float(retained / original) if original else 0.0
    if retained < int(min_valid_targets):
        raise ValueError(
            "Noise-ceiling target mask retained too few targets: "
            f"retained={retained} required={int(min_valid_targets)}"
        )
    if fraction + 1e-12 < float(min_valid_fraction):
        raise ValueError(
            "Noise-ceiling target mask retained too small a fraction: "
            f"retained_fraction={fraction:.6g} required={float(min_valid_fraction):.6g}"
        )
    target_indices = np.flatnonzero(positive).astype(np.int64)
    metadata = {
        "original_num_targets": original,
        "valid_noise_ceiling_targets": retained,
        "zero_noise_ceiling_targets": zero_count,
        "invalid_noise_ceiling_targets": invalid_count,
        "valid_noise_ceiling_fraction": fraction,
        "noise_ceiling_mask_rule": "finite_positive_noise_ceiling",
    }
    return (
        responses[:, positive].astype(np.float32, copy=False),
        ceiling[positive].astype(np.float32, copy=False),
        target_indices,
        metadata,
    )


def _target_mask_output_fields(row_context: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "original_num_targets",
        "valid_noise_ceiling_fraction",
        "noise_ceiling_mask_rule",
    ]
    if row_context.get("noise_ceiling_mask_rule") != "none":
        keys.extend(
            [
                "valid_noise_ceiling_targets",
                "zero_noise_ceiling_targets",
                "invalid_noise_ceiling_targets",
            ]
        )
    return {
        key: row_context[key]
        for key in keys
        if key in row_context
    }


def _require_complete_noise_ceiling(
    noise_ceiling: np.ndarray | None,
    *,
    num_targets: int,
    key: str,
) -> None:
    if noise_ceiling is None:
        raise ValueError(
            f"Noise ceiling metadata '{key}' is required for publication neural scoring"
        )
    ceiling = np.asarray(noise_ceiling, dtype=np.float32).ravel()
    if ceiling.size != int(num_targets):
        raise ValueError(
            f"Noise ceiling metadata '{key}' must have one value per target: "
            f"{ceiling.size} values for {num_targets} targets"
        )
    if not np.all(np.isfinite(ceiling)):
        raise ValueError(f"Noise ceiling metadata '{key}' contains non-finite values")
    if np.any(ceiling < 0.0):
        count = int(np.sum(ceiling < 0.0))
        raise ValueError(
            f"Noise ceiling metadata '{key}' contains {count} negative target values"
        )


def _selected_candidate_index(rows: list[dict[str, Any]]) -> int:
    best_index = 0
    best_score = -np.inf
    for index, row in enumerate(rows):
        score = float(row["validation_score"])
        if score > best_score + 1e-6:
            best_score = score
            best_index = index
    return best_index


def _outer_train_test_indices(
    n_items: int,
    train_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n_train = min(max(1, int(round(n_items * train_fraction))), n_items - 1)
    order = rng.permutation(n_items)
    return order[:n_train], order[n_train:]


def _inner_train_validation_indices(
    train_idx: np.ndarray,
    validation_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if train_idx.size < 3:
        raise ValueError("neural.selection requires at least three outer-train items")
    n_val = int(round(train_idx.size * validation_fraction))
    n_val = min(max(1, n_val), train_idx.size - 1)
    inner_order = train_idx[rng.permutation(train_idx.size)]
    return inner_order[n_val:], inner_order[:n_val]


def _ids_for_indices(image_ids: list[str], indices: np.ndarray) -> list[str]:
    return [str(image_ids[int(index)]) for index in indices]


def _unique_preserving(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _compute_rsa_rows(
    features_by_layer: dict[str, np.ndarray],
    responses: np.ndarray,
    *,
    layers: list[str],
    feature_rdm_metric: str,
    response_rdm_metric: str,
    compare_method: str,
    row_context: dict[str, Any],
) -> list[dict[str, Any]]:
    response_rdm = compute_rdm(responses, metric=response_rdm_metric)
    rows: list[dict[str, Any]] = []
    for layer in layers:
        model_rdm = compute_rdm(features_by_layer[layer], metric=feature_rdm_metric)
        score = compare_rdms(model_rdm, response_rdm, method=compare_method)
        rows.append(
            {
                **row_context,
                "layer": layer,
                "model_rdm_metric": feature_rdm_metric,
                "response_rdm_metric": response_rdm_metric,
                "compare_method": compare_method,
                "n_items": int(responses.shape[0]),
                "score": float(score),
            }
        )
    return rows


def _compute_geometry_rows(
    features_by_layer: dict[str, np.ndarray],
    responses: np.ndarray,
    *,
    layers: list[str],
    methods: list[str],
    subset_sizes: list[int],
    subset_seeds: list[int],
    null_control_seeds: list[int],
    bootstrap_resamples: int,
    bootstrap_seed: int,
    bootstrap_confidence: float,
    row_context: dict[str, Any],
    model_feature_reduction: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    _print_progress(
        "geometry_rows start "
        f"layers={len(layers)} methods={','.join(methods)} "
        f"bootstrap_resamples={bootstrap_resamples}"
    )
    for layer_index, layer in enumerate(layers, start=1):
        features = features_by_layer[layer]
        _print_progress(
            "geometry_rows layer start "
            f"layer={layer} index={layer_index}/{len(layers)} "
            f"feature_shape={np.asarray(features).shape} response_shape={responses.shape}"
        )
        for method in methods:
            if method in {"debiased_linear_cka", "linear_cka"}:
                method_started = time.perf_counter()
                _print_progress(
                    "geometry_rows method start "
                    f"layer={layer} method={method} controls={len(null_control_seeds)}"
                )
                metric = (
                    debiased_linear_cka
                    if method == "debiased_linear_cka"
                    else linear_cka
                )
                result = metric(features, responses)
                observed = _geometry_row(
                    result.as_row(),
                    row_context=row_context,
                    layer=layer,
                    model_feature_reduction=model_feature_reduction,
                )
                observed = _add_geometry_interval(
                    observed,
                    features,
                    responses,
                    method=method,
                    resamples=bootstrap_resamples,
                    seed=bootstrap_seed,
                    confidence=bootstrap_confidence,
                )
                rows.append(_observed_geometry_row(observed))
                for control_index, control_seed in enumerate(null_control_seeds, start=1):
                    _print_progress(
                        "geometry_rows null start "
                        f"layer={layer} method={method} "
                        f"index={control_index}/{len(null_control_seeds)} seed={control_seed}"
                    )
                    null_result = metric(
                        features,
                        _permuted_responses(responses, control_seed),
                    )
                    rows.append(
                        _null_geometry_row(
                            _geometry_row(
                                null_result.as_row(),
                                row_context=row_context,
                                layer=layer,
                                model_feature_reduction=model_feature_reduction,
                            ),
                            observed,
                            control_seed,
                        )
                    )
                _print_progress(
                    "geometry_rows method done "
                    f"layer={layer} method={method} rows={len(rows)} "
                    f"elapsed_seconds={time.perf_counter() - method_started:.3f}"
                )
            elif method == "subset_rsa":
                for subset_size in subset_sizes:
                    for subset_seed in subset_seeds:
                        subset_started = time.perf_counter()
                        _print_progress(
                            "geometry_rows subset start "
                            f"layer={layer} size={subset_size} seed={subset_seed}"
                        )
                        result = subset_rsa(
                            features,
                            responses,
                            subset_size=subset_size,
                            seed=subset_seed,
                        )
                        observed = _geometry_row(
                            result.as_row(),
                            row_context=row_context,
                            layer=layer,
                            model_feature_reduction=model_feature_reduction,
                        )
                        subset_indices = deterministic_subset_indices(
                            len(features),
                            subset_size=subset_size,
                            seed=subset_seed,
                        )
                        observed = _add_geometry_interval(
                            observed,
                            features[subset_indices],
                            responses[subset_indices],
                            method="rsa",
                            resamples=bootstrap_resamples,
                            seed=bootstrap_seed + subset_seed,
                            confidence=bootstrap_confidence,
                        )
                        rows.append(_observed_geometry_row(observed))
                        null_result = subset_rsa(
                            features,
                            _permuted_responses(responses, subset_seed),
                            subset_size=subset_size,
                            seed=subset_seed,
                        )
                        rows.append(
                            _null_geometry_row(
                                _geometry_row(
                                    null_result.as_row(),
                                    row_context=row_context,
                                    layer=layer,
                                    model_feature_reduction=model_feature_reduction,
                                ),
                                observed,
                                subset_seed,
                            )
                        )
                        _print_progress(
                            "geometry_rows subset done "
                            f"layer={layer} size={subset_size} seed={subset_seed} "
                            f"rows={len(rows)} elapsed_seconds="
                            f"{time.perf_counter() - subset_started:.3f}"
                        )
            else:
                raise ValueError(
                    "neural.geometry.methods must contain 'debiased_linear_cka', "
                    "'linear_cka', or 'subset_rsa'"
                )
        _print_progress(
            "geometry_rows layer done "
            f"layer={layer} rows={len(rows)}"
        )
    _print_progress(f"geometry_rows done rows={len(rows)}")
    return rows


def _add_geometry_interval(
    row: dict[str, Any],
    features: np.ndarray,
    responses: np.ndarray,
    *,
    method: str,
    resamples: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    if resamples <= 0 or row.get("score", "") == "":
        return row
    try:
        _print_progress(
            "geometry_interval start "
            f"method={method} resamples={resamples} seed={seed}"
        )
        started = time.perf_counter()
        interval = bootstrap_geometry_interval(
            features,
            responses,
            method=method,
            resamples=resamples,
            seed=seed,
            confidence=confidence,
        )
        _print_progress(
            "geometry_interval done "
            f"method={method} elapsed_seconds={time.perf_counter() - started:.3f}"
        )
    except ValueError as exc:
        _print_progress(f"geometry_interval invalid method={method} error={exc}")
        return {
            **row,
            "interval_status": f"invalid: {exc}",
        }
    return {
        **row,
        **interval.as_row(),
        "interval_status": "ok",
    }


def _permuted_responses(responses: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 1_000_000)
    return np.asarray(responses)[rng.permutation(len(responses))]


def _observed_geometry_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "control_type": "observed",
        "control_seed": "",
        "paired_observed_score": "",
        "observed_minus_null": "",
    }


def _null_geometry_row(
    row: dict[str, Any],
    observed: dict[str, Any],
    control_seed: int,
) -> dict[str, Any]:
    observed_score = observed.get("score", "")
    null_score = row.get("score", "")
    delta: float | str = ""
    if observed_score != "" and null_score != "":
        delta = float(observed_score) - float(null_score)
    return {
        **row,
        "control_type": "response_permutation",
        "control_seed": int(control_seed),
        "paired_observed_score": observed_score,
        "observed_minus_null": delta,
    }


def _geometry_row(
    result_row: dict[str, Any],
    *,
    row_context: dict[str, Any],
    layer: str,
    model_feature_reduction: str,
) -> dict[str, Any]:
    return {
        **row_context,
        "layer": layer,
        **result_row,
        "model_feature_source": "activations.npz",
        "neural_response_source": "dataset_roi_responses",
        "centering": "image_centered_columns",
        "model_feature_reduction": model_feature_reduction,
        "response_metric": "raw_roi_responses",
    }


def _print_progress(message: str) -> None:
    print(f"[progress] {message}", flush=True)


def _progress_interval(total: int | None, configured: int | None = None) -> int:
    if configured is not None and int(configured) > 0:
        return int(configured)
    if total is None or int(total) <= 0:
        return 100
    return max(1, int(total) // 20)


def _optional_float_list(values: Any) -> list[float] | None:
    if values is None:
        return None
    if not isinstance(values, (list, tuple)):
        raise ValueError("neural.ridge_alphas must be a list of numbers")
    parsed = [float(value) for value in values]
    return parsed or None


def _optional_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _selected_ridge_alpha_metadata(rows: list[dict[str, Any]]) -> dict[str, float | str]:
    values: dict[str, float | str] = {}
    for row in rows:
        raw = row.get("selected_ridge_alpha", "")
        parsed = _optional_float(raw)
        values[str(row["layer"])] = "" if parsed is None else parsed
    return values


def _metric_scope_from_target_rows(rows: list[dict[str, Any]]) -> str:
    if rows and all(row.get("metric_scope") == "benchmark_style_noise_normalized" for row in rows):
        return "benchmark_style_noise_normalized"
    return "benchmark_style_non_noise_normalized"


def _validate_noise_ceiling(
    values: list[np.ndarray | None],
    *,
    num_targets: int,
    key: str,
) -> np.ndarray | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    if len(present) != len(values):
        raise ValueError(
            f"Noise ceiling metadata '{key}' is partially missing across dataset items"
        )

    first = present[0]
    if first.size != num_targets:
        raise ValueError(
            f"Noise ceiling metadata '{key}' must have one value per target: "
            f"{first.size} values for {num_targets} targets"
        )
    for value in present[1:]:
        if value.size != num_targets:
            raise ValueError(
                f"Noise ceiling metadata '{key}' must have one value per target: "
                f"{value.size} values for {num_targets} targets"
            )
        if not np.allclose(value, first, equal_nan=True):
            raise ValueError(
                f"Noise ceiling metadata '{key}' must be consistent across dataset items"
            )
    return first.astype(np.float32, copy=False)


def _response_for_item(item: dict[str, Any], response_key: str) -> Any:
    if response_key in item and item[response_key] is not None:
        return item[response_key]
    metadata = item.get("metadata", {})
    if isinstance(metadata, dict):
        return metadata.get(response_key)
    return None


def _normalize_feature_output(features: Any, layers: list[str]) -> dict[str, Any]:
    if isinstance(features, dict):
        return features
    if len(layers) == 1:
        return {layers[0]: features}
    if isinstance(features, (list, tuple)) and len(features) == len(layers):
        return dict(zip(layers, features))
    raise ValueError("Model features must be a dict or match requested layers")


def _reduce_feature(values: Any, method: str = "flatten") -> np.ndarray:
    return _reduce_feature_array(_feature_array(values), method=method)


def _feature_array(values: Any) -> np.ndarray:
    detach = getattr(values, "detach", None)
    if callable(detach):
        values = values.detach().cpu().numpy()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 0:
        return array.reshape(1)
    if array.shape[0] == 1 and array.ndim > 1:
        array = array[0]
    return array


def _reduce_feature_array(array: np.ndarray, method: str = "flatten") -> np.ndarray:
    if method == "flatten":
        return array.reshape(-1)
    if method == "spatial_mean":
        if array.ndim == 1:
            return array
        if array.ndim == 2:
            return array.mean(axis=0)
        return array.mean(axis=tuple(range(1, array.ndim)))
    raise ValueError("feature_reduction must be 'flatten', 'spatial_mean', or 'flatten_pca'")


def _score_row_context(
    config: dict[str, Any],
    item_metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    dataset_config = config.get("dataset", {})
    return {
        "dataset": dataset_config.get("label") or dataset_config.get("name"),
        "model": config.get("model", {}).get("name"),
        "subject_id": _single_or_mixed(_unique_metadata_values(item_metadata, "subject_id")),
        "roi": _single_or_mixed(_unique_metadata_values(item_metadata, "roi")),
    }


def _unique_metadata_values(
    item_metadata: list[dict[str, Any]],
    key: str,
) -> set[str]:
    values = set()
    for metadata in item_metadata:
        value = metadata.get(key)
        if value is not None:
            values.add(str(value))
    return values


def _single_or_mixed(values: set[str]) -> str:
    if not values:
        return ""
    if len(values) == 1:
        return next(iter(values))
    return "mixed"


def _stack_consistent(values: list[np.ndarray], label: str) -> np.ndarray:
    if not values:
        raise ValueError(f"No {label} were collected")
    first_shape = values[0].shape
    if any(value.shape != first_shape for value in values):
        raise ValueError(f"All {label} must have matching shapes")
    return np.stack(values, axis=0).astype(np.float32, copy=False)


def _write_score_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model",
        *_FIXED_REPRESENTATION_IDENTITY_FIELDS,
        "subject_id",
        "roi",
        "layer",
        "metric",
        "metric_scope",
        "n_train",
        "n_validation",
        "n_test",
        "split_id",
        "split_digest",
        "original_num_targets",
        "num_targets",
        "mean_score",
        "median_score",
        "std_score",
        "mean_raw_pearson_r",
        "median_raw_pearson_r",
        "raw_pearson_r",
        "mean_r2_score_from_r",
        "mean_noise_normalized_score",
        "median_noise_normalized_score",
        "noise_normalized_score",
        "valid_noise_ceiling_targets",
        "zero_noise_ceiling_targets",
        "invalid_noise_ceiling_targets",
        "valid_noise_ceiling_fraction",
        "noise_ceiling_mask_rule",
        "pca_rank",
        "pca_rank_requested",
        "pca_rank_was_clipped",
        "pca_rank_realization_policy",
        "alpha",
        "ridge_alpha",
        "hyperparameter_selection",
        "ridge_path_solver",
        "pca_fit_scope",
        "primary_neural_score",
        "selected_ridge_alpha",
        "alpha_selection_mode",
        "split_seed",
        "feature_reduction",
        "readout_method",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_target_score_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model",
        *_FIXED_REPRESENTATION_IDENTITY_FIELDS,
        "subject_id",
        "roi",
        "layer",
        "metric",
        "metric_scope",
        "target_index",
        "original_num_targets",
        "num_targets",
        "valid_noise_ceiling_targets",
        "zero_noise_ceiling_targets",
        "invalid_noise_ceiling_targets",
        "valid_noise_ceiling_fraction",
        "noise_ceiling_mask_rule",
        "pearson_r",
        "r2_score_from_r",
        "prediction_r2",
        "noise_ceiling",
        "noise_normalized_score",
        "valid_noise_ceiling",
        "valid_prediction_variance",
        "valid_target_variance",
        "n_train",
        "n_validation",
        "n_test",
        "split_id",
        "split_digest",
        "pca_rank",
        "pca_rank_requested",
        "pca_rank_was_clipped",
        "pca_rank_realization_policy",
        "alpha",
        "ridge_alpha",
        "hyperparameter_selection",
        "ridge_path_solver",
        "pca_fit_scope",
        "raw_pearson_r",
        "selected_ridge_alpha",
        "alpha_selection_mode",
        "split_seed",
        "feature_reduction",
        "readout_method",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_selection_candidate_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model",
        *_FIXED_REPRESENTATION_IDENTITY_FIELDS,
        "subject_id",
        "roi",
        "candidate_index",
        "layer",
        "feature_reduction",
        "pca_components",
        "pca_solver",
        "pca_whiten",
        "selected_ridge_alpha",
        "alpha_selection_mode",
        "validation_score",
        "validation_score_type",
        "primary_score",
        "original_num_targets",
        "valid_noise_ceiling_targets",
        "zero_noise_ceiling_targets",
        "invalid_noise_ceiling_targets",
        "valid_noise_ceiling_fraction",
        "noise_ceiling_mask_rule",
        "selection_n_train",
        "selection_n_validation",
        "outer_n_train",
        "outer_n_test",
        "selected",
        "pca_n_train_fit",
        "pca_effective_components",
        "pca_explained_variance_ratio_sum",
        "selection_best_epoch",
        "selection_epochs_ran",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_rsa_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model",
        *_FIXED_REPRESENTATION_IDENTITY_FIELDS,
        "subject_id",
        "roi",
        "layer",
        "model_rdm_metric",
        "response_rdm_metric",
        "compare_method",
        "original_num_targets",
        "valid_noise_ceiling_targets",
        "zero_noise_ceiling_targets",
        "invalid_noise_ceiling_targets",
        "valid_noise_ceiling_fraction",
        "noise_ceiling_mask_rule",
        "n_items",
        "score",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_geometry_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "dataset",
        "model",
        *_FIXED_REPRESENTATION_IDENTITY_FIELDS,
        "subject_id",
        "roi",
        "layer",
        "original_num_targets",
        "valid_noise_ceiling_targets",
        "zero_noise_ceiling_targets",
        "invalid_noise_ceiling_targets",
        "valid_noise_ceiling_fraction",
        "noise_ceiling_mask_rule",
        "geometry_method",
        "score",
        "valid",
        "status",
        "num_images_total",
        "num_images_used",
        "subset_seed",
        "subset_size",
        "model_feature_source",
        "neural_response_source",
        "centering",
        "model_feature_reduction",
        "response_metric",
        "feature_rdm_metric",
        "response_rdm_metric",
        "rdm_compare_method",
        "subset_index_policy",
        "interval_method",
        "ci_low",
        "ci_high",
        "confidence",
        "bootstrap_resamples",
        "bootstrap_valid_resamples",
        "bootstrap_seed",
        "uncertainty_unit",
        "interval_status",
        "control_type",
        "control_seed",
        "paired_observed_score",
        "observed_minus_null",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
