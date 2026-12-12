"""Run or materialize one final Paper 1 v1 spatial linear-fixation cell."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hma.behavioral.linear_fixation import (  # noqa: E402
    FixationSample,
    PriorModel,
    assert_exact_prior_nesting,
    bootstrap_image_interval,
    evaluate_readout,
    exact_prior_readout,
    fit_readout,
    fit_spatial_channel_pca,
    fit_spatial_prior,
    load_observations_csv,
    prepare_fixation_samples,
    select_readout_hyperparameters,
    standardized_full_feature_cache,
    transform_features_to_pca_cache,
)
from hma.external.artifacts import load_external_features_to_memmaps  # noqa: E402
from hma.representations import (  # noqa: E402
    load_representation_contract,
    model_image_geometry,
)


SCHEMA = "hma.paper1.behavioral_linear_fixation.cell.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/paper1_behavioral_linear_fixation_v1.yaml"
    )
    parser.add_argument("--cell-table")
    parser.add_argument("--cell-index", type=int)
    parser.add_argument("--from-cells", action="store_true")
    parser.add_argument("--cell-root")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-verify-hashes", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml(resolve(args.config))
    if args.from_cells:
        return materialize(config, resolve(args.cell_root or "outputs/paper1_publication_v1/behavioral_linear_fixation/cells"))
    if args.cell_table is None or args.cell_index is None:
        raise ValueError("--cell-table and --cell-index are required unless --from-cells is used")
    row = read_csv(resolve(args.cell_table))[int(args.cell_index)]
    if args.dry_run:
        validate_cell(config, row)
        print("PAPER1_BEHAVIORAL_V1_CELL_DRY_RUN_PASS")
        print(json.dumps(row, indent=2, sort_keys=True))
        return 0
    return run_cell(config, row, verify_hashes=not args.no_verify_hashes)


def run_cell(config: dict[str, Any], row: dict[str, str], *, verify_hashes: bool) -> int:
    started = time.perf_counter()
    validate_cell(config, row)
    dataset = row["dataset"]
    model_id = row["model_id"]
    profile = row["preprocessing_profile"]
    layer = row["layer"]
    fold = int(row["fold"]) if row.get("fold") else None
    output_dir = resolve(row["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    transient = output_dir / "_transient"
    transient.mkdir(parents=True, exist_ok=True)

    contract = load_representation_contract(config["representation_contract"])
    geometry = (
        {
            "profile": "canonical_letterbox_14x14",
            "mode": "isotropic_mean_colour_letterbox",
            "canvas": [224, 224],
        }
        if model_id == "paper1_fixed_gabor"
        else model_image_geometry(contract, model_id, profile=profile)
    )
    samples_by_condition = load_condition_samples(
        config,
        dataset=dataset,
        fold=fold,
        geometry=geometry,
    )
    all_samples = [sample for samples in samples_by_condition.values() for sample in samples]
    pca_reference_samples = (
        samples_by_condition["coco_freeview__full"]
        if dataset == "coco"
        else all_samples
    )
    train_ids = {
        sample.image_id
        for sample in pca_reference_samples
        if sample.outer_role == "train"
    }
    final_train_ids = {
        sample.image_id
        for sample in pca_reference_samples
        if sample.outer_role in {"train", "validation"}
    }

    image_ids, feature_map, artifact_manifest = load_external_features_to_memmaps(
        resolve(row["artifact_dir"]),
        layers=[layer],
        storage_dir=transient / "raw_feature_memmap",
        verify_hashes=verify_hashes,
    )
    features = feature_map[layer]
    control_transform = row.get("control_transform", "")
    analysis_image_ids = (
        shuffled_feature_image_ids(
            image_ids,
            all_samples,
            seed=int(config["seed"]),
        )
        if control_transform == "image_label_shuffle"
        else image_ids
    )
    probe = config["probe"]
    print(
        "[progress] pca selection-fit "
        f"dataset={dataset} model={model_id} profile={profile} layer={layer}"
    )
    selection_pca = fit_spatial_channel_pca(
        features,
        analysis_image_ids,
        train_image_ids=train_ids,
        max_components=int(probe["pca_max_components"]),
        max_samples=int(probe["pca_max_samples"]),
        locations_per_image=int(probe["pca_locations_per_image"]),
        seed=int(config["seed"]),
        device=str(probe["device"]),
    )
    selection_cache = transform_features_to_pca_cache(
        features,
        selection_pca,
        output_path=transient / "selection_pca.npy",
        batch_size=int(probe["pca_batch_size"]),
    )
    if control_transform == "spatial_shuffle":
        selection_cache = spatial_shuffle_cache(
            selection_cache,
            image_ids=analysis_image_ids,
            output_path=transient / "selection_pca_spatial_shuffle.npy",
            seed=int(config["seed"]),
        )
    primary_rank = min(int(probe["primary_rank"]), selection_pca.component_count)

    selected_by_condition: dict[str, dict[str, Any]] = {}
    selection_rows: list[dict[str, Any]] = []
    for condition, samples in samples_by_condition.items():
        print(
            "[progress] inner selection "
            f"condition={condition} rank={primary_rank} layer={layer}"
        )
        prior = fit_spatial_prior(
            samples,
            fit_roles=("train",),
            validation_role="validation",
            sigma_grid=probe["prior_sigma_grid"],
            uniform_floor_grid=probe["prior_uniform_floor_grid"],
        )
        assert_exact_prior_nesting(prior, channels=primary_rank)
        selected, candidates = select_readout_hyperparameters(
            selection_cache[:, :primary_rank],
            analysis_image_ids,
            samples,
            prior,
            alpha_grid=probe["readout_alpha_grid"],
            blur_grid=probe["readout_blur_grid"],
            device=str(probe["device"]),
            batch_size=int(probe["analysis_batch_size"]),
            max_iter=int(probe["optimizer_max_iter"]),
            tolerance=float(probe["optimizer_tolerance"]),
        )
        selected_by_condition[condition] = {
            "alpha": selected.alpha,
            "blur_sigma": selected.blur_sigma,
            "prior_only": selected.prior_only,
            "prior_sigma": prior.sigma,
            "prior_uniform_floor": prior.uniform_floor,
        }
        for candidate in candidates:
            selection_rows.append(
                {
                    "dataset": dataset,
                    "fold": "" if fold is None else fold,
                    "model_id": model_id,
                    "preprocessing_profile": profile,
                    "layer": layer,
                    "condition": condition,
                    "selection_rank": primary_rank,
                    **candidate,
                }
            )

    print(
        "[progress] pca final-refit "
        f"dataset={dataset} model={model_id} profile={profile} layer={layer}"
    )
    final_pca = fit_spatial_channel_pca(
        features,
        analysis_image_ids,
        train_image_ids=final_train_ids,
        max_components=int(probe["pca_max_components"]),
        max_samples=int(probe["pca_max_samples"]),
        locations_per_image=int(probe["pca_locations_per_image"]),
        seed=int(config["seed"]),
        device=str(probe["device"]),
        fit_roles=("train", "validation"),
    )
    pca_cache = transform_features_to_pca_cache(
        features,
        final_pca,
        output_path=transient / "final_pca.npy",
        batch_size=int(probe["pca_batch_size"]),
    )
    if control_transform == "spatial_shuffle":
        pca_cache = spatial_shuffle_cache(
            pca_cache,
            image_ids=analysis_image_ids,
            output_path=transient / "final_pca_spatial_shuffle.npy",
            seed=int(config["seed"]),
        )
    full_cache: np.ndarray | None = None
    aggregate_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    weight_payload: dict[str, np.ndarray] = {}

    for condition, samples in samples_by_condition.items():
        chosen = selected_by_condition[condition]
        final_prior = fit_spatial_prior(
            samples,
            fit_roles=("train", "validation"),
            validation_role=None,
            sigma_grid=[float(chosen["prior_sigma"])],
            uniform_floor_grid=[float(chosen["prior_uniform_floor"])],
        )
        for requested_rank in probe["rank_sensitivities"]:
            if str(requested_rank) == "full":
                if full_cache is None:
                    full_cache = standardized_full_feature_cache(
                        features,
                        final_pca,
                        output_path=transient / "final_full.npy",
                        batch_size=int(probe["pca_batch_size"]),
                    )
                    if control_transform == "spatial_shuffle":
                        full_cache = spatial_shuffle_cache(
                            full_cache,
                            image_ids=analysis_image_ids,
                            output_path=transient / "final_full_spatial_shuffle.npy",
                            seed=int(config["seed"]),
                        )
                rank_features = full_cache
                realized_rank = int(full_cache.shape[1])
                rank_label = "full"
            else:
                realized_rank = min(int(requested_rank), final_pca.component_count)
                rank_features = pca_cache[:, :realized_rank]
                rank_label = str(requested_rank)
            print(
                "[progress] final fit "
                f"condition={condition} requested_rank={rank_label} "
                f"realized_rank={realized_rank} layer={layer}"
            )
            if chosen["prior_only"]:
                fit = exact_prior_readout(
                    groups=len(final_prior.groups), channels=realized_rank
                )
            else:
                fit = fit_readout(
                    rank_features,
                    analysis_image_ids,
                    samples,
                    final_prior,
                    fit_roles=("train", "validation"),
                    alpha=float(chosen["alpha"]),
                    blur_sigma=float(chosen["blur_sigma"]),
                    device=str(probe["device"]),
                    batch_size=int(probe["analysis_batch_size"]),
                    max_iter=int(probe["optimizer_max_iter"]),
                    tolerance=float(probe["optimizer_tolerance"]),
                )
            assert_exact_prior_nesting(final_prior, channels=realized_rank)
            _, test_rows = evaluate_readout(
                rank_features,
                analysis_image_ids,
                samples,
                final_prior,
                fit,
                roles=("test",),
            )
            for result_group, subset in result_subgroups(condition, test_rows):
                aggregate = aggregate_image_rows(
                    subset,
                    bootstrap_replicates=int(probe["bootstrap_replicates"]),
                    seed=int(config["seed"]),
                    equalize_targets=result_group.startswith("target_"),
                    stratify_categories=dataset == "cat2000",
                )
                aggregate_rows.append(
                    result_identity(
                        row,
                        condition=condition,
                        result_group=result_group,
                        requested_rank=rank_label,
                        realized_rank=realized_rank,
                        fit=fit,
                        prior=final_prior,
                        pca=final_pca,
                        metrics=aggregate,
                    )
                )
            for item in test_rows:
                item.update(
                    result_identity(
                        row,
                        condition=condition,
                        result_group=item["target_status"] or condition,
                        requested_rank=rank_label,
                        realized_rank=realized_rank,
                        fit=fit,
                        prior=final_prior,
                        pca=final_pca,
                        metrics={},
                    )
                )
                image_rows.append(item)
            safe_key = safe_name(f"{condition}__{rank_label}")
            weight_payload[f"{safe_key}__weights"] = fit.weights.astype(np.float32)
            weight_payload[f"{safe_key}__prior"] = final_prior.densities.astype(np.float32)
            weight_payload[f"{safe_key}__groups"] = np.asarray(final_prior.groups)

    write_csv(output_dir / "aggregate.csv", aggregate_rows)
    write_csv(output_dir / "per_image.csv", image_rows)
    if dataset == "coco":
        write_csv(
            output_dir / "matched_task_effects.csv",
            build_matched_task_rows(image_rows),
        )
    write_csv(output_dir / "selection.csv", selection_rows)
    np.savez_compressed(output_dir / "readout_parameters.npz", **weight_payload)
    metadata = {
        "schema_version": SCHEMA,
        "cell": row,
        "artifact_manifest_provenance": artifact_manifest.get("provenance", {}),
        "control_transform": control_transform,
        "selection_pca": pca_metadata(selection_pca),
        "final_pca": pca_metadata(final_pca),
        "selected_hyperparameters": selected_by_condition,
        "test_was_not_used_for_selection": True,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    validate_cell_outputs(output_dir)
    shutil.rmtree(transient)
    print("PAPER1_BEHAVIORAL_V1_CELL_PASS")
    print(output_dir.relative_to(PROJECT_ROOT))
    return 0


def load_condition_samples(
    config: dict[str, Any],
    *,
    dataset: str,
    fold: int | None,
    geometry: dict[str, Any],
) -> dict[str, list[FixationSample]]:
    dataset_config = config["datasets"][dataset]
    target_size = tuple(int(value) for value in config["probe"]["target_size"])
    conditions: dict[str, list[FixationSample]] = {}
    if dataset == "coco":
        manifests = {
            "coco_freeview": resolve(dataset_config["freeview_observations"]),
            "coco_search": resolve(dataset_config["search_observations"]),
        }
    elif dataset == "cat2000":
        if fold is None:
            raise ValueError("CAT2000 cells require a fold")
        manifests = {
            "cat2000": resolve(dataset_config["observation_pattern"].format(fold=fold))
        }
    elif dataset == "salicon":
        manifests = {"salicon": resolve(dataset_config["observations"])}
    else:
        raise ValueError(f"Unsupported behavioral v1 dataset: {dataset}")
    for base_condition, manifest in manifests.items():
        observations = load_observations_csv(manifest)
        for horizon in dataset_config["horizons"]:
            condition = f"{base_condition}__{horizon}"
            conditions[condition] = prepare_fixation_samples(
                observations,
                geometry_spec=geometry,
                target_size=target_size,
                horizon=str(horizon),
                correct_only=bool(dataset_config["correct_only"]),
                exclude_initial_center=bool(dataset_config["exclude_initial_center"]),
            )
    return conditions


def result_subgroups(
    condition: str, rows: list[dict[str, Any]]
) -> list[tuple[str, list[dict[str, Any]]]]:
    if not condition.startswith("coco_search"):
        return [(condition, rows)]
    output = []
    for status in ("target_present", "target_absent"):
        subset = [row for row in rows if row["target_status"] == status]
        if not subset:
            raise ValueError(f"No held-out rows for {condition} {status}")
        output.append((status, subset))
    return output


def aggregate_image_rows(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_replicates: int,
    seed: int,
    equalize_targets: bool,
    stratify_categories: bool,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot aggregate an empty image-result set")
    fixation_total = sum(float(row["fixation_count"]) for row in rows)
    if equalize_targets:
        target_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            target_rows[str(row["target_category"])].append(row)
        if len(target_rows) != 18:
            raise ValueError(
                f"Search aggregation expected 18 target categories, found {len(target_rows)}"
            )
        ig = float(
            np.mean(
                [
                    weighted_row_mean(members, "information_gain_bits_per_fixation")
                    for members in target_rows.values()
                ]
            )
        )
    else:
        ig = weighted_row_mean(rows, "information_gain_bits_per_fixation")
    gold_values = [
        (
            float(row["gold_information_gain_bits_per_fixation"]),
            float(row["fixation_count"]),
        )
        for row in rows
        if math.isfinite(float(row["gold_information_gain_bits_per_fixation"]))
    ]
    if equalize_targets:
        target_gold = []
        for members in target_rows.values():
            finite_members = [
                row
                for row in members
                if math.isfinite(float(row["gold_information_gain_bits_per_fixation"]))
            ]
            if finite_members:
                target_gold.append(
                    weighted_row_mean(
                        finite_members, "gold_information_gain_bits_per_fixation"
                    )
                )
        gold = float(np.mean(target_gold)) if target_gold else math.nan
    else:
        gold = (
            sum(value * weight for value, weight in gold_values)
            / sum(weight for _, weight in gold_values)
            if gold_values
            else math.nan
        )
    result = {
        "images": len(rows),
        "fixations": int(fixation_total),
        "information_gain_bits_per_fixation": ig,
        "equal_image_information_gain_bits": float(
            np.mean([float(row["information_gain_bits_per_fixation"]) for row in rows])
        ),
        "gold_information_gain_bits_per_fixation": gold,
        "fraction_explainable_information_gain": ig / gold if gold > 0 else math.nan,
        "nss": float(np.nanmean([float(row["nss"]) for row in rows])),
        "cc": float(np.nanmean([float(row["cc"]) for row in rows])),
        "sim": float(np.nanmean([float(row["sim"]) for row in rows])),
        "kl": float(np.nanmean([float(row["kl"]) for row in rows])),
    }
    result.update(
        bootstrap_equal_target_weighted(
            rows,
            replicates=bootstrap_replicates,
            seed=seed,
        )
        if equalize_targets
        else bootstrap_image_interval(
            rows,
            value_key="information_gain_bits_per_fixation",
            replicates=bootstrap_replicates,
            seed=seed,
            stratify_key="target_category" if stratify_categories else None,
        )
    )
    return result


def weighted_row_mean(rows: Sequence[dict[str, Any]], value_key: str) -> float:
    weights = np.asarray([float(row["fixation_count"]) for row in rows], dtype=np.float64)
    values = np.asarray([float(row[value_key]) for row in rows], dtype=np.float64)
    return float(np.sum(values * weights) / np.sum(weights))


def bootstrap_equal_target_weighted(
    rows: Sequence[dict[str, Any]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[str(row["target_category"])].append(row)
    rng = np.random.default_rng(int(seed))
    values = []
    for _ in range(int(replicates)):
        target_values = []
        for members in strata.values():
            indices = rng.integers(0, len(members), len(members))
            selected = [members[index] for index in indices]
            target_values.append(
                weighted_row_mean(selected, "information_gain_bits_per_fixation")
            )
        values.append(float(np.mean(target_values)))
    return {
        "bootstrap_ci_low": float(np.quantile(values, 0.025)),
        "bootstrap_ci_high": float(np.quantile(values, 0.975)),
        "bootstrap_replicates": int(replicates),
    }


def result_identity(
    row: dict[str, str],
    *,
    condition: str,
    result_group: str,
    requested_rank: str,
    realized_rank: int,
    fit: Any,
    prior: PriorModel,
    pca: Any,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "dataset": row["dataset"],
        "fold": row.get("fold", ""),
        "model_id": row["model_id"],
        "runtime_model_id": row.get("runtime_model_id", ""),
        "preprocessing_profile": row["preprocessing_profile"],
        "representation_id": row.get("representation_id", ""),
        "control_role": row.get("control_role", ""),
        "control_transform": row.get("control_transform", ""),
        "layer": row["layer"],
        "condition": condition,
        "result_group": result_group,
        "requested_rank": requested_rank,
        "realized_rank": realized_rank,
        "channel_count": pca.channel_count,
        "alpha": fit.alpha,
        "blur_sigma": fit.blur_sigma,
        "prior_only_selected": fit.prior_only,
        "prior_sigma": prior.sigma,
        "prior_uniform_floor": prior.uniform_floor,
        "readout_converged": fit.converged,
        "readout_iterations": fit.iterations,
        "pca_backend": pca.backend,
        **metrics,
    }


def pca_metadata(pca: Any) -> dict[str, Any]:
    variance = np.asarray(pca.explained_variance, dtype=np.float64)
    probability = variance / max(float(variance.sum()), 1.0e-12)
    effective_rank = float(np.exp(-(probability * np.log(np.clip(probability, 1e-12, None))).sum()))
    return {
        "channel_count": pca.channel_count,
        "component_count": pca.component_count,
        "explained_variance": variance.tolist(),
        "effective_rank": effective_rank,
        "fit_image_count": len(pca.sampled_image_ids),
        "sampled_locations_per_image": len(pca.sampled_flat_locations),
        "fit_roles": list(pca.fit_roles),
        "seed": pca.seed,
        "backend": pca.backend,
    }


def validate_cell(config: dict[str, Any], row: dict[str, str]) -> None:
    required = {
        "dataset",
        "model_id",
        "preprocessing_profile",
        "layer",
        "artifact_dir",
        "output_dir",
    }
    missing = required - set(row)
    if missing or any(not row.get(key) for key in required):
        raise ValueError(f"Behavior v1 cell missing values: {sorted(missing)}")
    if config.get("schema_version") != "hma.paper1.behavioral_linear_fixation.v1":
        raise ValueError("Behavior v1 config schema mismatch")
    if row.get("control_transform", "") not in {
        "",
        "image_label_shuffle",
        "spatial_shuffle",
    }:
        raise ValueError(f"Unknown negative control transform: {row['control_transform']}")
    output = resolve(row["output_dir"])
    publication_root = resolve(config["publication_root"])
    try:
        output.relative_to(publication_root)
    except ValueError as exc:
        raise ValueError(f"Cell output is outside v1 publication root: {output}") from exc


def validate_cell_outputs(output_dir: Path) -> None:
    required = [
        "aggregate.csv",
        "per_image.csv",
        "selection.csv",
        "readout_parameters.npz",
        "metadata.json",
    ]
    for filename in required:
        path = output_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Behavior v1 cell output missing or empty: {path}")
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA:
        raise ValueError("Behavior v1 cell metadata schema mismatch")


def materialize(config: dict[str, Any], cell_root: Path) -> int:
    metadata_paths = sorted(cell_root.rglob("metadata.json"))
    if not metadata_paths:
        raise FileNotFoundError(f"No completed v1 cells found under {cell_root}")
    for metadata_path in metadata_paths:
        output_dir = metadata_path.parent
        validate_cell_outputs(output_dir)
    output_root = resolve(config["publication_root"]) / "behavioral_linear_fixation"
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate_rows = stream_concat_csv(
        [path.parent / "aggregate.csv" for path in metadata_paths],
        output_root / "aggregate.csv",
    )
    per_image_rows = stream_concat_csv(
        [path.parent / "per_image.csv" for path in metadata_paths],
        output_root / "per_image.csv",
    )
    selection_rows = stream_concat_csv(
        [path.parent / "selection.csv" for path in metadata_paths],
        output_root / "selection.csv",
    )
    matched_paths = [
        path.parent / "matched_task_effects.csv"
        for path in metadata_paths
        if (path.parent / "matched_task_effects.csv").is_file()
    ]
    if not matched_paths:
        raise FileNotFoundError("No completed COCO matched-task cell artifacts were found")
    matched_task_rows = stream_concat_csv(
        matched_paths,
        output_root / "matched_task_effects.csv",
    )
    manifest = {
        "schema_version": "hma.paper1.behavioral_linear_fixation.aggregate.v1",
        "completed_cells": len(metadata_paths),
        "aggregate_rows": aggregate_rows,
        "per_image_rows": per_image_rows,
        "selection_rows": selection_rows,
        "matched_task_effect_rows": matched_task_rows,
        "cell_metadata_sha256": {
            str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256(path)
            for path in metadata_paths
        },
    }
    (output_root / "aggregate_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("PAPER1_BEHAVIORAL_V1_MATERIALIZE_PASS")
    print(output_root.relative_to(PROJECT_ROOT))
    return 0


def build_matched_task_rows(
    image_rows: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    identity_fields = (
        "model_id",
        "preprocessing_profile",
        "representation_id",
        "layer",
        "requested_rank",
        "realized_rank",
        "control_role",
        "control_transform",
    )
    freeview: dict[tuple[str, ...], dict[str, str]] = {}
    for row in image_rows:
        if row.get("condition") != "coco_freeview__full":
            continue
        key = tuple(row.get(field, "") for field in identity_fields) + (row["image_id"],)
        if key in freeview:
            raise ValueError(f"Duplicate freeview matched-task key: {key}")
        freeview[key] = row
    output = []
    for row in image_rows:
        if row.get("condition") != "coco_search__full":
            continue
        key = tuple(row.get(field, "") for field in identity_fields) + (row["image_id"],)
        reference = freeview.get(key)
        if reference is None:
            continue
        output.append(
            {
                **{
                    field: row.get(field, "")
                    for field in identity_fields
                },
                "image_id": row["image_id"],
                "target_category": row["target_category"],
                "target_status": row["target_status"],
                "search_fixations": row["fixation_count"],
                "freeview_fixations": reference["fixation_count"],
                "search_information_gain": row["information_gain_bits_per_fixation"],
                "freeview_information_gain": reference[
                    "information_gain_bits_per_fixation"
                ],
                "matched_task_delta_information_gain": float(
                    row["information_gain_bits_per_fixation"]
                )
                - float(reference["information_gain_bits_per_fixation"]),
            }
        )
    if any(row.get("condition") == "coco_search__full" for row in image_rows) and not output:
        raise ValueError(
            "No image-matched COCO-FreeView/COCO-Search18 task effects were found"
        )
    return output


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stream_concat_csv(paths: Sequence[Path], destination: Path) -> int:
    """Concatenate same-schema cell CSVs without materializing fine-grained rows."""
    if not paths:
        raise ValueError(f"No source CSVs were supplied for {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_header: list[str] | None = None
    rows_written = 0
    with destination.open("w", encoding="utf-8", newline="") as output_handle:
        writer: csv.DictWriter | None = None
        for path in paths:
            with path.open("r", encoding="utf-8", newline="") as input_handle:
                reader = csv.DictReader(input_handle)
                header = list(reader.fieldnames or [])
                if not header:
                    raise ValueError(f"Cell CSV has no header: {path}")
                if expected_header is None:
                    expected_header = header
                    writer = csv.DictWriter(output_handle, fieldnames=expected_header)
                    writer.writeheader()
                elif header != expected_header:
                    raise ValueError(
                        f"Cell CSV schema mismatch for {path}: {header} != {expected_header}"
                    )
                assert writer is not None
                for row in reader:
                    writer.writerow(row)
                    rows_written += 1
    if rows_written == 0:
        raise ValueError(f"Materialized CSV would be empty: {destination}")
    return rows_written


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected YAML mapping: {path}")
    return payload


def resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in value)


def shuffled_feature_image_ids(
    image_ids: Sequence[str],
    samples: Sequence[FixationSample],
    *,
    seed: int,
) -> list[str]:
    """Assign each feature tensor another image label within the same outer role."""
    role_by_image: dict[str, str] = {}
    for sample in samples:
        previous = role_by_image.setdefault(sample.image_id, sample.outer_role)
        if previous != sample.outer_role:
            raise ValueError(f"Image {sample.image_id} crosses roles")
    output = [str(value) for value in image_ids]
    rng = np.random.default_rng(int(seed))
    for role in ("train", "validation", "test"):
        positions = [
            index
            for index, image_id in enumerate(output)
            if role_by_image.get(image_id) == role
        ]
        if len(positions) < 2:
            continue
        labels = [output[index] for index in positions]
        shift = int(rng.integers(1, len(labels)))
        permuted = labels[shift:] + labels[:shift]
        for position, label in zip(positions, permuted):
            output[position] = label
    if len(set(output)) != len(output):
        raise ValueError("Image-label shuffle did not preserve unique artifact IDs")
    return output


def spatial_shuffle_cache(
    features: np.ndarray,
    *,
    image_ids: Sequence[str],
    output_path: Path,
    seed: int,
) -> np.memmap:
    """Destroy spatial correspondence independently per image, preserving channels."""
    source = np.asarray(features) if not isinstance(features, np.memmap) else features
    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=source.shape,
    )
    spatial_size = int(source.shape[2] * source.shape[3])
    for index, image_id in enumerate(image_ids):
        token = hashlib.sha256(f"{seed}:{image_id}:spatial".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(token[:8], "big"))
        permutation = rng.permutation(spatial_size)
        output[index] = np.asarray(source[index]).reshape(source.shape[1], -1)[
            :, permutation
        ].reshape(source.shape[1:])
    output.flush()
    return np.load(output_path, mmap_mode="r+")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
