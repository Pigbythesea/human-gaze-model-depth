#!/usr/bin/env python3
"""Score and compare source-native and historical DeepGaze IIE controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hma.behavioral.linear_fixation import (
    fit_spatial_prior,
    leave_one_observer_out_gold_ig,
    load_observations_csv,
    normalized_exp,
    per_image_metrics,
    prepare_fixation_samples,
)
from scripts.reduce_paper1_behavioral_v2 import bootstrap_matrix, finite_quantiles, stable_seed


SCHEMA_VERSION = "hma.paper1.deepgaze_native_v2.reduction.v2"
METHODS = [
    "official_native_density_transfer",
    "native_residual_matched_prior",
    "historical_224_letterbox_matched_prior",
]


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, path)


def normalize_image_id(dataset: str, value: Any) -> str:
    text = str(value)
    if dataset == "coco":
        if text.endswith(".0"):
            text = text[:-2]
        return text.zfill(12)
    return text


def fit_prior(samples: Sequence[Any], behavior: Mapping[str, Any]) -> Any:
    inner = fit_spatial_prior(
        samples,
        fit_roles=("train",),
        validation_role="validation",
        sigma_grid=behavior["probe"]["prior_sigma_grid"],
        uniform_floor_grid=behavior["probe"]["prior_uniform_floor_grid"],
    )
    return fit_spatial_prior(
        samples,
        fit_roles=("train", "validation"),
        validation_role=None,
        sigma_grid=[inner.sigma],
        uniform_floor_grid=[inner.uniform_floor],
    )


def load_map_index(
    root: Path,
    inference_manifest: Mapping[str, Any],
) -> dict[tuple[str, str], Path]:
    record = inference_manifest["map_manifest"]
    path = root / record["path"]
    if sha256_file(path) != record["sha256"]:
        raise RuntimeError("DeepGaze map manifest hash mismatch")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(frame) != int(record["rows"]):
        raise RuntimeError("DeepGaze map manifest row count mismatch")
    index: dict[tuple[str, str], Path] = {}
    for _, row in frame.iterrows():
        output = root / row["output_path"]
        if output.stat().st_size != int(row["output_bytes"]) or sha256_file(output) != row["output_sha256"]:
            raise RuntimeError(f"DeepGaze retained map mismatch: {output}")
        key = (row["dataset"], normalize_image_id(row["dataset"], row["image_id"]))
        if key in index:
            raise RuntimeError(f"Duplicate DeepGaze retained map identity: {key}")
        index[key] = output
    return index


def score_cell(
    *,
    dataset: str,
    fold: int | None,
    observation_path: Path,
    map_index: Mapping[tuple[str, str], Path],
    behavior: Mapping[str, Any],
) -> list[dict[str, Any]]:
    samples = prepare_fixation_samples(
        load_observations_csv(observation_path),
        geometry_spec={"mode": "isotropic_mean_colour_letterbox", "canvas": [224, 224]},
        target_size=tuple(int(value) for value in behavior["probe"]["target_size"]),
        horizon="full",
        correct_only=False,
        exclude_initial_center=dataset == "coco",
    )
    prior = fit_prior(samples, behavior)
    group_index = {group: index for index, group in enumerate(prior.groups)}
    rows: list[dict[str, Any]] = []
    test_samples = [sample for sample in samples if sample.outer_role == "test"]
    for sample in test_samples:
        image_id = normalize_image_id(dataset, sample.image_id)
        key = (dataset, image_id)
        if key not in map_index:
            raise KeyError(f"Missing source-native DeepGaze map {key}")
        with np.load(map_index[key]) as arrays:
            direct = np.asarray(arrays["official_native_density_transfer"], dtype=np.float64)
            residual = np.asarray(arrays["native_image_residual"], dtype=np.float64)
        prior_map = prior.densities[group_index[sample.group]]
        matched = normalized_exp(np.log(np.clip(prior_map, 1e-12, None)) + residual)
        gold = leave_one_observer_out_gold_ig(
            sample,
            prior_map,
            sigma=prior.sigma,
            uniform_floor=prior.uniform_floor,
        )
        gold_standard_status = (
            "available_leave_one_observer_out"
            if len(sample.observer_counts) >= 2
            else "unavailable_no_observer_level_fixations"
        )
        for method, prediction in (
            ("official_native_density_transfer", direct),
            ("native_residual_matched_prior", matched),
        ):
            row = per_image_metrics(sample, prediction, prior_map)
            row.update(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset": dataset,
                    "fold": "" if fold is None else fold,
                    "image_id": image_id if dataset == "coco" else sample.image_id,
                    "method": method,
                    "source_native_inference": True,
                    "gold_information_gain_bits_per_fixation": gold,
                    "gold_standard_status": gold_standard_status,
                    "prior_sigma": prior.sigma,
                    "prior_uniform_floor": prior.uniform_floor,
                }
            )
            rows.append(row)
    return rows


def historical_rows(root: Path, datasets: set[str]) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for dataset in sorted(datasets):
        paths = (
            sorted((root / "cat2000").glob("fold_*/per_image.csv"))
            if dataset == "cat2000"
            else [root / "coco" / "shared" / "per_image.csv"]
        )
        for path in paths:
            frame = pd.read_csv(path, dtype={"image_id": str}, low_memory=False)
            frame["image_id"] = frame["image_id"].map(lambda value: normalize_image_id(dataset, value))
            frame["method"] = "historical_224_letterbox_matched_prior"
            frame["source_native_inference"] = False
            frame["schema_version"] = SCHEMA_VERSION
            frame["gold_standard_status"] = np.where(
                pd.to_numeric(frame["observer_count"], errors="coerce") >= 2,
                "available_leave_one_observer_out",
                "unavailable_no_observer_level_fixations",
            )
            frames.append(frame)
    return frames


def cell_bootstrap(
    frame: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
    stratified: bool,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    frame = frame.copy()
    frame["image_id"] = frame["image_id"].astype(str)
    frame["target_category"] = frame["target_category"].fillna("").astype(str)
    categories_per_image = frame.groupby("image_id")["target_category"].nunique(dropna=False)
    if bool((categories_per_image != 1).any()):
        inconsistent = categories_per_image[categories_per_image != 1].index.tolist()[:10]
        raise RuntimeError(f"DeepGaze images disagree on target-category metadata: {inconsistent}")
    identity = frame[["image_id", "target_category"]].drop_duplicates("image_id").sort_values("image_id")
    image_ids = identity["image_id"].astype(str).tolist()
    image_index = {value: index for index, value in enumerate(image_ids)}
    method_index = {value: index for index, value in enumerate(METHODS)}
    shape = (len(image_ids), len(METHODS))
    values = np.full(shape, np.nan, dtype=np.float64)
    weights = np.full(shape, np.nan, dtype=np.float64)
    gold = np.full(shape, np.nan, dtype=np.float64)
    for _, row in frame.iterrows():
        i = image_index[str(row["image_id"])]
        j = method_index[str(row["method"])]
        if np.isfinite(values[i, j]):
            raise RuntimeError("Duplicate DeepGaze image/method cell")
        values[i, j] = float(row["information_gain_bits_per_fixation"])
        weights[i, j] = float(row["fixation_count"])
        gold[i, j] = float(row["gold_information_gain_bits_per_fixation"])
    if not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise RuntimeError("Incomplete DeepGaze paired bootstrap matrix")
    if not np.allclose(weights, weights[:, :1]):
        raise RuntimeError("DeepGaze methods do not share fixation weights")
    if not np.all(np.isfinite(gold) == np.isfinite(gold[:, :1])):
        raise RuntimeError("DeepGaze methods disagree on gold-standard availability")
    finite_gold = np.isfinite(gold[:, 0])
    if finite_gold.any() and not np.allclose(gold[finite_gold], gold[finite_gold, :1]):
        raise RuntimeError("DeepGaze methods do not share gold-standard values")
    strata = identity.set_index("image_id").loc[image_ids, "target_category"].fillna("").astype(str).to_numpy()
    arrays = bootstrap_matrix(
        values,
        weights,
        gold,
        strata,
        replicates=replicates,
        seed=seed,
        batch_size=256,
        equal_target_primary=False,
        stratified=stratified,
    )
    gold_low, gold_high = finite_quantiles(arrays["gold"], (0.025, 0.975))
    point_rows = []
    for method, column in method_index.items():
        local = frame[frame["method"] == method]
        fixation_weighted = float(
            np.sum(local["information_gain_bits_per_fixation"] * local["fixation_count"])
            / np.sum(local["fixation_count"])
        )
        equal_image = float(local["information_gain_bits_per_fixation"].mean())
        finite_gold = np.isfinite(local["gold_information_gain_bits_per_fixation"])
        aggregate_gold = (
            float(
                np.sum(
                    local.loc[finite_gold, "gold_information_gain_bits_per_fixation"]
                    * local.loc[finite_gold, "fixation_count"]
                )
                / np.sum(local.loc[finite_gold, "fixation_count"])
            )
            if finite_gold.any()
            else math.nan
        )
        gold_available = bool(finite_gold.any())
        fraction_defined = bool(np.isfinite(aggregate_gold) and aggregate_gold > 0)
        if not fraction_defined:
            arrays["fraction_explainable"][:, column] = np.nan
        low, high = np.quantile(arrays["fixation_weighted"][:, column], [0.025, 0.975])
        equal_low, equal_high = np.quantile(arrays["equal_image"][:, column], [0.025, 0.975])
        fraction_low, fraction_high = finite_quantiles(
            arrays["fraction_explainable"][:, [column]], (0.025, 0.975)
        )
        point_rows.append(
            {
                "method": method,
                "images": len(local),
                "fixations": int(local["fixation_count"].sum()),
                "information_gain_bits_per_fixation": fixation_weighted,
                "bootstrap_ci_low": float(low),
                "bootstrap_ci_high": float(high),
                "equal_image_information_gain_bits": equal_image,
                "equal_image_bootstrap_ci_low": float(equal_low),
                "equal_image_bootstrap_ci_high": float(equal_high),
                "gold_information_gain_bits_per_fixation": aggregate_gold,
                "gold_bootstrap_ci_low": float(gold_low[column]),
                "gold_bootstrap_ci_high": float(gold_high[column]),
                "gold_standard_status": (
                    "available_leave_one_observer_out"
                    if gold_available
                    else "unavailable_no_observer_level_fixations"
                ),
                "fraction_explainable_information_gain": (
                    fixation_weighted / aggregate_gold if fraction_defined else math.nan
                ),
                "fraction_explainable_bootstrap_ci_low": float(fraction_low[0]),
                "fraction_explainable_bootstrap_ci_high": float(fraction_high[0]),
                "fraction_explainable_interval_status": (
                    "complete"
                    if fraction_defined
                    else (
                        "undefined_missing_gold_standard"
                        if not gold_available
                        else "undefined_nonpositive_aggregate_gold"
                    )
                ),
                "bootstrap_replicates": replicates,
                "bootstrap_estimand": "fixation_weighted_paired_image_resampling",
                "bootstrap_stratified": stratified,
            }
        )
    return pd.DataFrame(point_rows), arrays


def delta_rows(point: pd.DataFrame, arrays: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    method_index = {value: index for index, value in enumerate(METHODS)}
    comparisons = [
        ("official_native_minus_historical_224", METHODS[0], METHODS[2]),
        ("native_matched_minus_historical_224", METHODS[1], METHODS[2]),
        ("native_matched_minus_official_native", METHODS[1], METHODS[0]),
    ]
    lookup = point.set_index("method")["information_gain_bits_per_fixation"]
    rows = []
    for name, left, right in comparisons:
        values = arrays["fixation_weighted"][:, method_index[left]] - arrays["fixation_weighted"][:, method_index[right]]
        low, high = np.quantile(values, [0.025, 0.975])
        rows.append(
            {
                "comparison": name,
                "left_method": left,
                "right_method": right,
                "estimate": float(lookup[left] - lookup[right]),
                "bootstrap_ci_low": float(low),
                "bootstrap_ci_high": float(high),
                "bootstrap_replicates": len(values),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_deepgaze_native_v2.yaml"))
    parser.add_argument("--inference-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--datasets", default="cat2000,coco")
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--allow-diagnostic-inference", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reducer_sha256 = sha256_file(Path(__file__).resolve())
    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    behavior_path = resolve(config["behavior_contract"])
    if sha256_file(behavior_path) != config["behavior_contract_sha256"]:
        raise RuntimeError("DeepGaze reduction does not bind the behavioral contract")
    behavior = yaml.safe_load(behavior_path.read_text(encoding="utf-8"))
    inference_root = resolve(args.inference_root or config["inference_output_root"])
    inference_manifest_path = inference_root / "manifest.json"
    inference_manifest = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    if inference_manifest["status"] != "complete" and not args.allow_diagnostic_inference:
        raise RuntimeError("Frozen DeepGaze reduction requires complete native inference")
    if inference_manifest["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("DeepGaze inference/config hash mismatch")
    final_output_root = resolve(args.output_root or config["analysis_output_root"])
    partial_output_root = final_output_root.with_name(final_output_root.name + ".partial")
    if final_output_root.exists():
        raise FileExistsError(f"Refusing to replace existing DeepGaze reduction: {final_output_root}")
    if partial_output_root.exists():
        raise FileExistsError(f"Inspect or move incomplete DeepGaze reduction first: {partial_output_root}")
    map_index = load_map_index(inference_root, inference_manifest)
    datasets = {value.strip() for value in args.datasets.split(",") if value.strip()}
    new_rows: list[dict[str, Any]] = []
    if "cat2000" in datasets:
        for fold in range(int(config["datasets"]["cat2000"]["folds"])):
            new_rows.extend(
                score_cell(
                    dataset="cat2000",
                    fold=fold,
                    observation_path=resolve(
                        config["datasets"]["cat2000"]["observation_pattern"].format(fold=fold)
                    ),
                    map_index=map_index,
                    behavior=behavior,
                )
            )
    if "coco" in datasets:
        new_rows.extend(
            score_cell(
                dataset="coco",
                fold=None,
                observation_path=resolve(config["datasets"]["coco"]["observations"]),
                map_index=map_index,
                behavior=behavior,
            )
        )
    new = pd.DataFrame(new_rows)
    historical = pd.concat(historical_rows(resolve(config["historical_control_root"]), datasets), ignore_index=True)
    shared_columns = sorted(set(new.columns) | set(historical.columns))
    per_image = pd.concat(
        [new.reindex(columns=shared_columns), historical.reindex(columns=shared_columns)], ignore_index=True
    )
    per_image["fold_key"] = per_image["fold"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
    per_image["image_id"] = [
        normalize_image_id(dataset, image_id)
        for dataset, image_id in zip(per_image["dataset"], per_image["image_id"])
    ]
    per_image["target_category"] = per_image["target_category"].fillna("").astype(str)

    expected_per_cell = {
        "cat2000": int(config["fail_closed"]["expected_cat2000_test_images_per_fold"]),
        "coco": int(config["fail_closed"]["expected_coco_test_images"]),
    }
    for (dataset, fold_key, method), group in per_image.groupby(["dataset", "fold_key", "method"]):
        if len(group) != expected_per_cell[dataset]:
            raise RuntimeError(f"DeepGaze cell grid failed: {dataset}/{fold_key}/{method}/{len(group)}")
    duplicate_key = ["dataset", "fold_key", "image_id", "method"]
    if per_image.duplicated(duplicate_key).any():
        raise RuntimeError("DeepGaze per-image output contains duplicates")
    for (dataset, fold_key), group in per_image.groupby(["dataset", "fold_key"]):
        methods = {method: local.set_index("image_id") for method, local in group.groupby("method")}
        identities = [set(local.index) for local in methods.values()]
        if not identities or any(identity != identities[0] for identity in identities[1:]):
            raise RuntimeError(f"DeepGaze methods are not image-paired: {dataset}/{fold_key}")
        histories = methods[METHODS[2]]
        native = methods[METHODS[1]].reindex(histories.index)
        if not np.allclose(
            native["prior_log_likelihood_bits_per_fixation"],
            histories["prior_log_likelihood_bits_per_fixation"],
            atol=1e-10,
            rtol=0.0,
        ):
            raise RuntimeError(f"DeepGaze historical/native priors differ: {dataset}/{fold_key}")

    replicates = int(args.bootstrap_replicates or config["inference"]["image_bootstrap_replicates"])
    output_root = partial_output_root
    output_root.mkdir(parents=True, exist_ok=True)
    replicate_root = output_root / "bootstrap_replicates"
    replicate_root.mkdir(exist_ok=True)
    aggregate_frames = []
    delta_output: list[dict[str, Any]] = []
    replicate_paths: list[Path] = []
    for (dataset, fold_key), group in per_image.groupby(["dataset", "fold_key"], sort=True):
        stratified = dataset == "cat2000"
        seed = stable_seed(int(config["inference"]["seed"]), [dataset, fold_key, "deepgaze_native"])
        point, arrays = cell_bootstrap(group, replicates=replicates, seed=seed, stratified=stratified)
        point.insert(0, "dataset", dataset)
        point.insert(1, "scope", "fold" if dataset == "cat2000" else "shared_test")
        point.insert(2, "fold", fold_key)
        aggregate_frames.append(point)
        for row in delta_rows(point, arrays):
            row.update({"dataset": dataset, "scope": point["scope"].iloc[0], "fold": fold_key})
            delta_output.append(row)
        path = replicate_root / f"{dataset}__{fold_key or 'shared'}.npz"
        with path.open("wb") as handle:
            np.savez_compressed(handle, methods=np.asarray(METHODS), **arrays)
        replicate_paths.append(path)
    pooled_frames = []
    pooled_delta: list[dict[str, Any]] = []
    for dataset, group in per_image.groupby("dataset", sort=True):
        stratified = dataset == "cat2000"
        seed = stable_seed(int(config["inference"]["seed"]), [dataset, "pooled", "deepgaze_native"])
        point, arrays = cell_bootstrap(group, replicates=replicates, seed=seed, stratified=stratified)
        point.insert(0, "dataset", dataset)
        point.insert(1, "scope", "pooled")
        pooled_frames.append(point)
        for row in delta_rows(point, arrays):
            row.update({"dataset": dataset, "scope": "pooled"})
            pooled_delta.append(row)
        path = replicate_root / f"{dataset}__pooled.npz"
        with path.open("wb") as handle:
            np.savez_compressed(handle, methods=np.asarray(METHODS), **arrays)
        replicate_paths.append(path)

    aggregate = pd.concat(aggregate_frames, ignore_index=True)
    pooled = pd.concat(pooled_frames, ignore_index=True)
    deltas = pd.DataFrame(delta_output)
    pooled_deltas = pd.DataFrame(pooled_delta)
    outputs = {
        "per_image": per_image.drop(columns=["fold_key"]),
        "cell_aggregate": aggregate,
        "pooled_aggregate": pooled,
        "cell_geometry_contrasts": deltas,
        "pooled_geometry_contrasts": pooled_deltas,
    }
    output_records = {}
    for name, frame in outputs.items():
        path = output_root / f"{name}.csv"
        atomic_csv(frame, path)
        output_records[name] = {"path": path.name, "rows": len(frame), "sha256": sha256_file(path)}
    qualification = {}
    gold_standard_availability = {}
    for dataset in sorted(datasets):
        row = pooled[(pooled["dataset"] == dataset) & (pooled["method"] == "native_residual_matched_prior")].iloc[0]
        qualification[dataset] = {
            "native_matched_point_positive": bool(row["information_gain_bits_per_fixation"] > 0),
            "native_matched_interval_lower_positive": bool(row["bootstrap_ci_low"] > 0),
        }
        gold_standard_availability[dataset] = {
            "status": str(row["gold_standard_status"]),
            "fraction_explainable_interval_status": str(row["fraction_explainable_interval_status"]),
        }
    frozen = (
        inference_manifest["status"] == "complete"
        and datasets == set(config["datasets"])
        and args.output_root is None
        and args.bootstrap_replicates is None
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if frozen else "diagnostic_complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha256_file(config_path),
        "reducer_sha256": reducer_sha256,
        "behavior_contract_sha256": sha256_file(behavior_path),
        "inference_manifest_sha256": sha256_file(inference_manifest_path),
        "inference_runner_sha256": inference_manifest["runner_sha256"],
        "inference_runtime_identity_sha256": inference_manifest["runtime_identity_sha256"],
        "historical_control_role": "retained_geometry_diagnostic_not_qualifying_positive_control",
        "historical_control_root": str(resolve(config["historical_control_root"])),
        "historical_per_image_inputs": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(resolve(config["historical_control_root"]).rglob("per_image.csv"))
        ],
        "bootstrap_replicates": replicates,
        "outputs": output_records,
        "replicate_files": [
            {
                "path": str(path.relative_to(output_root)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(replicate_paths)
        ],
        "qualification": qualification,
        "gold_standard_availability": gold_standard_availability,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(output_root, final_output_root)
    print(f"PAPER1_DEEPGAZE_NATIVE_V2_REDUCTION_{'PASS' if frozen else 'DIAGNOSTIC_PASS'}")
    print(f"manifest={final_output_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
