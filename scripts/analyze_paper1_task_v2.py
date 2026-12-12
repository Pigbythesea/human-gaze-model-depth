#!/usr/bin/env python3
"""Rebuild Paper 1 matched task effects and regime-by-stream inference."""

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
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_paper1_cross_axis_v2 import (
    benjamini_hochberg,
    center_anchors,
    dependence_map,
    joint_correlations,
    neural_subject_tensor,
    spearman,
)
from scripts.reduce_paper1_behavioral_v2 import bootstrap_matrix, stable_seed


SCHEMA_VERSION = "hma.paper1.analysis_v2.task_analysis.v1"


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, path)


def atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_complete_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError(f"Required upstream manifest is not complete: {path}")
    return payload


def verify_output_record(root: Path, record: Mapping[str, Any], label: str) -> Path:
    path = root / str(record["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing upstream {label}: {path}")
    observed = sha256_file(path)
    if observed != str(record["sha256"]):
        raise RuntimeError(
            f"Upstream {label} SHA-256 mismatch: expected {record['sha256']}, observed {observed}"
        )
    return path


def task_axis_id(profile: str, horizon: str, status: str, metric: str) -> str:
    profile_short = "canonical" if profile == "canonical_letterbox_14x14" else "native"
    metric_short = "raw_ig" if metric == "raw_information_gain" else "feig"
    return f"{profile_short}__{horizon}__{status}__{metric_short}"


def build_matched_pairs(
    image_scores: pd.DataFrame,
    *,
    profiles: Sequence[str],
    horizons: Mapping[str, Mapping[str, str]],
) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []
    base = image_scores[
        (image_scores["dataset"].astype(str) == "coco")
        & (image_scores["control_role"].astype(str) == "confirmatory")
    ].copy()
    join_key = ["model_id", "representation_id", "preprocessing_profile", "image_id"]
    for profile in profiles:
        for horizon, conditions in horizons.items():
            free = base[
                (base["preprocessing_profile"] == profile)
                & (base["condition"] == conditions["freeview_condition"])
            ].copy()
            search = base[
                (base["preprocessing_profile"] == profile)
                & (base["condition"] == conditions["search_condition"])
            ].copy()
            if free.duplicated(join_key).any():
                raise ValueError(f"Free-view rows are not unique for {profile}/{horizon}")
            free_columns = join_key + [
                "layer", "fixation_count", "information_gain_bits_per_fixation",
                "gold_information_gain_bits_per_fixation", "fraction_explainable_information_gain",
            ]
            search_columns = join_key + [
                "layer", "target_category", "target_status", "fixation_count",
                "information_gain_bits_per_fixation", "gold_information_gain_bits_per_fixation",
                "fraction_explainable_information_gain",
            ]
            paired = search[search_columns].merge(
                free[free_columns],
                on=join_key,
                how="left",
                validate="many_to_one",
                suffixes=("_search", "_freeview"),
                indicator=True,
            )
            if set(paired["_merge"]) != {"both"}:
                raise ValueError(f"Unmatched free/search image rows for {profile}/{horizon}")
            if not (paired["layer_search"].astype(str) == paired["layer_freeview"].astype(str)).all():
                raise ValueError(f"Layer mismatch in matched task rows for {profile}/{horizon}")
            paired = paired.drop(columns=["_merge", "layer_freeview"]).rename(columns={"layer_search": "layer"})
            paired["horizon"] = horizon
            paired["freeview_condition"] = conditions["freeview_condition"]
            paired["search_condition"] = conditions["search_condition"]
            free_gold = pd.to_numeric(paired["gold_information_gain_bits_per_fixation_freeview"], errors="coerce")
            search_gold = pd.to_numeric(paired["gold_information_gain_bits_per_fixation_search"], errors="coerce")
            paired["freeview_fraction_explainable_information_gain_recomputed"] = np.where(
                free_gold > 0,
                pd.to_numeric(paired["information_gain_bits_per_fixation_freeview"]) / free_gold,
                np.nan,
            )
            paired["search_fraction_explainable_information_gain_recomputed"] = np.where(
                search_gold > 0,
                pd.to_numeric(paired["information_gain_bits_per_fixation_search"]) / search_gold,
                np.nan,
            )
            paired["matched_task_delta_raw_information_gain"] = (
                pd.to_numeric(paired["information_gain_bits_per_fixation_search"])
                - pd.to_numeric(paired["information_gain_bits_per_fixation_freeview"])
            )
            paired["matched_task_delta_fraction_explainable_information_gain"] = (
                paired["search_fraction_explainable_information_gain_recomputed"]
                - paired["freeview_fraction_explainable_information_gain_recomputed"]
            )
            paired["freeview_gold_missing_or_nonpositive"] = ~(free_gold > 0)
            paired["search_gold_missing_or_nonpositive"] = ~(search_gold > 0)
            outputs.append(paired)
    result = pd.concat(outputs, ignore_index=True)
    raw_error = np.abs(
        result["matched_task_delta_raw_information_gain"]
        - (
            result["information_gain_bits_per_fixation_search"]
            - result["information_gain_bits_per_fixation_freeview"]
        )
    )
    feig_error = np.abs(
        result["matched_task_delta_fraction_explainable_information_gain"]
        - (
            result["search_fraction_explainable_information_gain_recomputed"]
            - result["freeview_fraction_explainable_information_gain_recomputed"]
        )
    )
    if raw_error.max() > 1e-12 or feig_error.max() > 1e-12:
        raise ValueError("Matched task delta algebra failed")
    return result


def equal_target_weighted(
    values: pd.Series,
    weights: pd.Series,
    categories: pd.Series,
    *,
    finite_only: bool = False,
) -> float:
    local = pd.DataFrame(
        {"value": pd.to_numeric(values), "weight": pd.to_numeric(weights), "category": categories.astype(str)}
    )
    category_values = []
    for _, group in local.groupby("category", sort=True):
        valid = (
            np.isfinite(group["value"].to_numpy(np.float64))
            & np.isfinite(group["weight"].to_numpy(np.float64))
            & (group["weight"].to_numpy(np.float64) > 0)
        )
        if not finite_only and not valid.all():
            raise ValueError("Non-finite value or invalid weight in task aggregation")
        local_group = group.loc[valid]
        if local_group.empty:
            category_values.append(math.nan)
        else:
            category_values.append(
                float(
                    np.sum(local_group["value"] * local_group["weight"])
                    / np.sum(local_group["weight"])
                )
            )
    if len(category_values) != 18:
        raise ValueError(f"Expected 18 task target categories, found {len(category_values)}")
    return float(np.mean(category_values))


def aggregate_task_representations(pairs: pd.DataFrame) -> pd.DataFrame:
    identity = [
        "model_id", "representation_id", "preprocessing_profile", "layer", "horizon", "target_status"
    ]
    rows: list[dict[str, Any]] = []
    for key, group in pairs.groupby(identity, sort=True, dropna=False):
        row = dict(zip(identity, key))
        categories = group["target_category"]
        free_ig = equal_target_weighted(
            group["information_gain_bits_per_fixation_freeview"], group["fixation_count_freeview"], categories
        )
        search_ig = equal_target_weighted(
            group["information_gain_bits_per_fixation_search"], group["fixation_count_search"], categories
        )
        free_gold_values = pd.to_numeric(
            group["gold_information_gain_bits_per_fixation_freeview"], errors="coerce"
        )
        search_gold_values = pd.to_numeric(
            group["gold_information_gain_bits_per_fixation_search"], errors="coerce"
        )
        finite_free = np.isfinite(free_gold_values)
        finite_search = np.isfinite(search_gold_values)
        free_gold = equal_target_weighted(
            group["gold_information_gain_bits_per_fixation_freeview"],
            group["fixation_count_freeview"],
            categories,
            finite_only=True,
        )
        search_gold = equal_target_weighted(
            group["gold_information_gain_bits_per_fixation_search"],
            group["fixation_count_search"],
            categories,
            finite_only=True,
        )
        free_feig = free_ig / free_gold if np.isfinite(free_gold) and free_gold > 0 else math.nan
        search_feig = search_ig / search_gold if np.isfinite(search_gold) and search_gold > 0 else math.nan
        row.update(
            {
                "matched_task_units": len(group),
                "target_categories": group["target_category"].nunique(),
                "freeview_fixations": int(pd.to_numeric(group["fixation_count_freeview"]).sum()),
                "search_fixations": int(pd.to_numeric(group["fixation_count_search"]).sum()),
                "freeview_raw_information_gain": free_ig,
                "search_raw_information_gain": search_ig,
                "task_delta_raw_information_gain": search_ig - free_ig,
                "freeview_gold_information_gain": free_gold,
                "search_gold_information_gain": search_gold,
                "freeview_aggregate_gold_positive": bool(np.isfinite(free_gold) and free_gold > 0),
                "search_aggregate_gold_positive": bool(np.isfinite(search_gold) and search_gold > 0),
                "freeview_fraction_explainable_information_gain": free_feig,
                "search_fraction_explainable_information_gain": search_feig,
                "task_delta_fraction_explainable_information_gain": search_feig - free_feig,
                "freeview_missing_gold_units": int((~finite_free).sum()),
                "search_missing_gold_units": int((~finite_search).sum()),
                "aggregation": "equal_target_category_then_fixation_weighted_within_category",
            }
        )
        rows.append(row)
    result = pd.DataFrame(rows)
    if len(result) != 480:
        raise ValueError(f"Task representation axis rows {len(result)} != 480")
    return result


def aggregate_task_models(representations: pd.DataFrame) -> pd.DataFrame:
    identity = ["model_id", "preprocessing_profile", "horizon", "target_status"]
    numeric = [
        "freeview_raw_information_gain", "search_raw_information_gain", "task_delta_raw_information_gain",
        "freeview_gold_information_gain", "search_gold_information_gain",
        "freeview_fraction_explainable_information_gain",
        "search_fraction_explainable_information_gain",
        "task_delta_fraction_explainable_information_gain",
    ]
    rows = []
    for key, group in representations.groupby(identity, sort=True):
        if len(group) != 4:
            raise ValueError(f"Task model group lacks four representations: {key}")
        row = dict(zip(identity, key))
        for column in numeric:
            values = pd.to_numeric(group[column], errors="coerce").to_numpy(np.float64)
            if "fraction_explainable" in column or column == "task_delta_fraction_explainable_information_gain":
                row[column] = float(values.mean()) if np.isfinite(values).all() else math.nan
            else:
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite required task model value for {key}/{column}")
                row[column] = float(values.mean())
        row["representation_ids"] = "|".join(sorted(group["representation_id"].astype(str)))
        row["anchor_weighting"] = "equal_anchor"
        rows.append(row)
    result = pd.DataFrame(rows)
    if len(result) != 120:
        raise ValueError(f"Task model axis rows {len(result)} != 120")
    return result


def swap_masks(models: int, *, family_blocks: Sequence[Sequence[int]] | None = None) -> np.ndarray:
    units = models if family_blocks is None else len(family_blocks)
    support = 2**units
    bits = ((np.arange(support, dtype=np.uint64)[:, None] >> np.arange(units, dtype=np.uint64)) & 1).astype(bool)
    if family_blocks is None:
        return bits
    expanded = np.zeros((support, models), dtype=bool)
    for unit, indices in enumerate(family_blocks):
        expanded[:, list(indices)] = bits[:, unit, None]
    return expanded


def regime_interaction_null(
    free_behavior: np.ndarray,
    search_behavior: np.ndarray,
    neural: np.ndarray,
    masks: np.ndarray,
    contrasts: Mapping[str, np.ndarray],
    *,
    anchors_per_model: int,
) -> dict[str, Any]:
    free_behavior = np.asarray(free_behavior, dtype=np.float64)
    search_behavior = np.asarray(search_behavior, dtype=np.float64)
    neural = np.asarray(neural, dtype=np.float64)
    if anchors_per_model not in (1, 4):
        raise ValueError("anchors_per_model must be 1 or 4")
    expanded_masks = np.repeat(masks, anchors_per_model, axis=1)
    observed_free = np.asarray([spearman(free_behavior, neural[:, region]) for region in range(neural.shape[1])])
    observed_search = np.asarray([spearman(search_behavior, neural[:, region]) for region in range(neural.shape[1])])
    observed_change = observed_search - observed_free

    def standardized_rank_scores(values: np.ndarray) -> np.ndarray:
        ranks = rankdata(np.asarray(values, dtype=np.float64), method="average")
        ranks -= ranks.mean()
        norm = float(np.sqrt(np.sum(ranks * ranks)))
        if not norm > 0:
            raise ValueError("Rank-score sign flip requires nonconstant values")
        return ranks / norm

    rank_difference = standardized_rank_scores(search_behavior) - standardized_rank_scores(free_behavior)
    signs = np.where(expanded_masks, -1.0, 1.0)
    neural_rank_scores = np.column_stack(
        [standardized_rank_scores(neural[:, region]) for region in range(neural.shape[1])]
    )
    null_change = (signs * rank_difference[None, :]) @ neural_rank_scores
    if not np.allclose(null_change[0], observed_change, atol=1e-12, rtol=0.0):
        raise ValueError("Rank-score null does not reproduce the observed Spearman change")
    observed_omnibus = float(np.sum((observed_change - observed_change.mean()) ** 2))
    null_omnibus = np.sum((null_change - null_change.mean(axis=1, keepdims=True)) ** 2, axis=1)
    observed_contrasts = {
        name: float(np.dot(observed_change, weights)) for name, weights in contrasts.items()
    }
    null_contrasts = {name: null_change @ weights for name, weights in contrasts.items()}
    return {
        "free_rho": observed_free,
        "search_rho": observed_search,
        "change": observed_change,
        "omnibus": observed_omnibus,
        "contrasts": observed_contrasts,
        "null_change": null_change,
        "null_omnibus": null_omnibus,
        "null_contrasts": null_contrasts,
    }


def task_pair_matrices(
    pairs: pd.DataFrame,
    *,
    profile: str,
    horizon: str,
    status: str,
    representation_order: Sequence[str],
) -> dict[str, np.ndarray]:
    subset = pairs[
        (pairs["preprocessing_profile"] == profile)
        & (pairs["horizon"] == horizon)
        & (pairs["target_status"] == status)
    ].copy()
    subset["sample_key"] = (
        subset["image_id"].astype(str) + "\x1f" + subset["target_category"].astype(str)
    )
    samples = sorted(subset["sample_key"].unique())
    sample_index = {value: index for index, value in enumerate(samples)}
    rep_index = {value: index for index, value in enumerate(representation_order)}
    row_index = subset["sample_key"].map(sample_index).to_numpy(np.int64)
    column_index = subset["representation_id"].map(rep_index)
    if column_index.isna().any():
        raise ValueError("Unexpected representation in task pair matrix")
    column_array = column_index.to_numpy(np.int64)
    shape = (len(samples), len(representation_order))
    flat = row_index * shape[1] + column_array
    if len(np.unique(flat)) != len(flat) or len(flat) != shape[0] * shape[1]:
        raise ValueError(f"Task pair matrix is incomplete/duplicated: {len(flat)} vs {shape}")
    output: dict[str, np.ndarray] = {}
    for regime in ("freeview", "search"):
        for field in ("value", "weight", "gold"):
            output[f"{regime}_{field}"] = np.full(shape, np.nan, dtype=np.float64)
        output[f"{regime}_value"][row_index, column_array] = pd.to_numeric(
            subset[f"information_gain_bits_per_fixation_{regime}"]
        )
        output[f"{regime}_weight"][row_index, column_array] = pd.to_numeric(
            subset[f"fixation_count_{regime}"]
        )
        output[f"{regime}_gold"][row_index, column_array] = pd.to_numeric(
            subset[f"gold_information_gain_bits_per_fixation_{regime}"]
        )
    sample_meta = subset.drop_duplicates("sample_key").set_index("sample_key").loc[samples]
    output["strata"] = sample_meta["target_category"].astype(str).to_numpy(object)
    return output


def fdr_column(frame: pd.DataFrame, group_columns: Sequence[str], p_column: str, q_column: str) -> pd.DataFrame:
    result = frame.copy()
    result[q_column] = np.nan
    for _, indices in result.groupby(list(group_columns), dropna=False).groups.items():
        result.loc[indices, q_column] = benjamini_hochberg(result.loc[indices, p_column])
    return result


def finite_interval(values: np.ndarray) -> tuple[float, float, int]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return math.nan, math.nan, 0
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high), int(len(finite))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_task_analysis_v2.yaml"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, help="Diagnostic override.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = PROJECT_ROOT
    config_path = resolve_path(project_root, args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    core_path = resolve_path(project_root, config["core_contract"])
    if sha256_file(core_path) != config["core_contract_sha256"]:
        raise RuntimeError("Task contract does not bind the current core contract")
    cross_contract_path = resolve_path(project_root, config["cross_axis_contract"])
    if sha256_file(cross_contract_path) != config["cross_axis_contract_sha256"]:
        raise RuntimeError("Task contract does not bind the current cross-axis contract")
    core = yaml.safe_load(core_path.read_text(encoding="utf-8"))
    output_root = args.output_root or resolve_path(project_root, config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    replicate_root = output_root / "bootstrap_replicates"
    null_root = output_root / "null_replicates"
    replicate_root.mkdir(exist_ok=True)
    null_root.mkdir(exist_ok=True)
    run_kind = "frozen" if args.output_root is None and args.bootstrap_replicates is None else "diagnostic_override"
    replicates = int(args.bootstrap_replicates or config["inference"]["joint_image_subject_bootstrap_replicates"])
    existing_manifest_path = output_root / "manifest.json"
    if run_kind == "frozen" and existing_manifest_path.exists():
        existing_manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        if existing_manifest.get("config_sha256") != sha256_file(config_path):
            raise RuntimeError(
                "Frozen task output root contains results from a different task contract; "
                "archive that directory before rerunning"
            )

    v2_root = resolve_path(project_root, core["paths"]["output_root"])
    behavior_root = v2_root / "behavioral"
    neural_root = v2_root / "neural"
    cross_root = v2_root / "cross_axis"
    behavior_manifest_path = behavior_root / "manifest.json"
    neural_manifest_path = neural_root / "manifest.json"
    cross_manifest_path = cross_root / "manifest.json"
    behavior_manifest = load_complete_manifest(behavior_manifest_path)
    neural_manifest = load_complete_manifest(neural_manifest_path)
    cross_manifest = load_complete_manifest(cross_manifest_path)
    for label, payload in (("behavioral", behavior_manifest), ("neural", neural_manifest)):
        if payload.get("config_sha256") != config["core_contract_sha256"]:
            raise RuntimeError(f"{label} manifest is not bound to the frozen core contract")
    if cross_manifest.get("core_contract_sha256") != config["core_contract_sha256"]:
        raise RuntimeError("Cross-axis manifest is not bound to the frozen core contract")
    if cross_manifest.get("config_sha256") != config["cross_axis_contract_sha256"]:
        raise RuntimeError("Cross-axis manifest is not bound to the frozen cross-axis contract")

    image_score_path = verify_output_record(
        behavior_root, behavior_manifest["outputs"]["primary_image_scores"], "primary image scores"
    )
    subject_composite_path = verify_output_record(
        neural_root, neural_manifest["outputs"]["subject_composite"], "neural subject composites"
    )
    subject_roi_path = verify_output_record(
        neural_root, neural_manifest["outputs"]["subject_roi"], "neural subject ROIs"
    )
    representation_neural_path = verify_output_record(
        neural_root,
        neural_manifest["outputs"]["representation_composite"],
        "neural representation composites",
    )
    subject_index_records = [
        record
        for record in cross_manifest["replicate_files"]
        if record["path"] == "bootstrap_replicates/subject_resample_indices.npy"
    ]
    if len(subject_index_records) != 1:
        raise RuntimeError("Cross-axis manifest must contain exactly one subject-resample index file")
    subject_index_path = verify_output_record(
        cross_root, subject_index_records[0], "cross-axis subject-resample indices"
    )

    image_scores = pd.read_csv(
        image_score_path,
        dtype={"image_id": str, "requested_rank": str},
        low_memory=False,
    )
    pairs = build_matched_pairs(
        image_scores,
        profiles=config["profiles"],
        horizons=config["horizons"],
    )
    expected_pairs = int(config["fail_closed"]["expected_matched_pair_rows"])
    if len(pairs) != expected_pairs:
        raise ValueError(f"Matched task pair rows {len(pairs)} != {expected_pairs}")
    representation_task = aggregate_task_representations(pairs)
    model_task = aggregate_task_models(representation_task)
    expected_units = config["fail_closed"]["expected_matched_task_units_per_representation"]
    for status, expected in expected_units.items():
        observed = set(
            representation_task.loc[
                representation_task["target_status"] == status, "matched_task_units"
            ].astype(int)
        )
        if observed != {int(expected)}:
            raise ValueError(f"Matched task units for {status} are {sorted(observed)}, expected {expected}")
    availability_rows: list[dict[str, Any]] = []
    availability_map: dict[tuple[str, str, str, str], bool] = {}
    for profile in config["profiles"]:
        for horizon in config["horizons"]:
            for status in config["target_statuses"]:
                local_rep = representation_task[
                    (representation_task["preprocessing_profile"] == profile)
                    & (representation_task["horizon"] == horizon)
                    & (representation_task["target_status"] == status)
                ]
                local_model = model_task[
                    (model_task["preprocessing_profile"] == profile)
                    & (model_task["horizon"] == horizon)
                    & (model_task["target_status"] == status)
                ]
                for metric in config["task_metrics"]:
                    free_column = f"freeview_{metric}"
                    search_column = f"search_{metric}"
                    rep_finite = np.isfinite(
                        local_rep[[free_column, search_column]].to_numpy(np.float64)
                    ).all(axis=1)
                    model_finite = np.isfinite(
                        local_model[[free_column, search_column]].to_numpy(np.float64)
                    ).all(axis=1)
                    analyzable = bool(
                        rep_finite.sum() == config["fail_closed"]["expected_representations_per_profile"]
                        and model_finite.sum() == config["fail_closed"]["expected_models"]
                    )
                    axis_name = task_axis_id(profile, horizon, status, metric)
                    availability_map[(profile, horizon, status, metric)] = analyzable
                    availability_rows.append(
                        {
                            "analysis_id": axis_name,
                            "preprocessing_profile": profile,
                            "horizon": horizon,
                            "target_status": status,
                            "task_metric": metric,
                            "finite_representations": int(rep_finite.sum()),
                            "expected_representations": int(len(local_rep)),
                            "finite_models": int(model_finite.sum()),
                            "expected_models": int(len(local_model)),
                            "analyzable": analyzable,
                            "reason": "complete_finite_panel" if analyzable else "undefined_nonpositive_or_missing_aggregate_gold",
                        }
                    )
    availability = pd.DataFrame(availability_rows)
    unavailable_axes = set(availability.loc[~availability["analyzable"], "analysis_id"])
    expected_unavailable = set(config["fail_closed"]["expected_unavailable_task_axes"])
    if unavailable_axes != expected_unavailable:
        raise ValueError(
            f"Unavailable task axes differ from frozen expectation: observed={sorted(unavailable_axes)}, "
            f"expected={sorted(expected_unavailable)}"
        )
    if int(availability["analyzable"].sum()) != int(config["fail_closed"]["expected_analyzable_task_axes"]):
        raise ValueError("Unexpected number of analyzable task axes")

    subject_composite = pd.read_csv(subject_composite_path, low_memory=False)
    subject_roi = pd.read_csv(subject_roi_path, low_memory=False)
    representation_neural = pd.read_csv(representation_neural_path, low_memory=False)
    blocks = core["dependence_blocks"]
    block_map = dependence_map(blocks)
    model_order = sorted(block_map)
    model_index = {model: index for index, model in enumerate(model_order)}
    family_indices = [[model_index[model] for model in models] for models in blocks.values()]
    model_masks = swap_masks(len(model_order))
    family_masks = swap_masks(len(model_order), family_blocks=family_indices)
    if len(model_masks) != config["inference"]["paired_model_rank_sign_flip_support"]:
        raise ValueError("Unexpected paired-model rank-sign-flip support")
    if len(family_masks) != config["inference"]["dependence_block_synchronized_rank_sign_flip_support"]:
        raise ValueError("Unexpected dependence-block rank-sign-flip support")
    streams = list(config["fail_closed"]["expected_streams"])
    contrast_weights = {
        name: np.asarray([mapping[stream] for stream in streams], dtype=np.float64)
        for name, mapping in config["planned_stream_contrasts"].items()
    }

    interaction_rows: list[dict[str, Any]] = []
    null_files: list[dict[str, Any]] = []
    generated_replicate_paths: list[Path] = []
    point_cache: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for profile in config["profiles"]:
        neural_meta = representation_neural[
            (representation_neural["stratum"] == "confirmatory")
            & (representation_neural["preprocessing_profile"] == profile)
            & (representation_neural["roi_composite"] == streams[0])
        ].copy()
        neural_meta["anchor_number"] = neural_meta["anchor"].str.extract(r"(\d+)").astype(int)
        neural_meta = neural_meta.sort_values(["model_id", "anchor_number"])
        representation_order = neural_meta["representation_id"].tolist()
        if neural_meta["model_id"].drop_duplicates().tolist() != model_order:
            raise ValueError("Task representation order does not match frozen model order")
        raw_tensor, _ = neural_subject_tensor(
            subject_composite,
            profile=profile,
            representation_order=representation_order,
            regions=streams,
            region_column="roi_composite",
            raw_column="neural_raw_pearson_r",
            normalized_column="neural_noise_normalized_score",
        )
        neural_point = raw_tensor.mean(axis=0)
        neural_model = neural_point.reshape(15, 4, len(streams)).mean(axis=1)
        neural_layer = center_anchors(neural_point.reshape(15, 4, len(streams)).transpose(0, 2, 1)).transpose(0, 2, 1).reshape(60, len(streams))

        for horizon in config["horizons"]:
            for status in config["target_statuses"]:
                local = representation_task[
                    (representation_task["preprocessing_profile"] == profile)
                    & (representation_task["horizon"] == horizon)
                    & (representation_task["target_status"] == status)
                ].copy()
                local["anchor_number"] = local["representation_id"].map(
                    dict(zip(neural_meta["representation_id"], neural_meta["anchor_number"]))
                )
                local = local.sort_values(["model_id", "anchor_number"])
                if local["representation_id"].tolist() != representation_order:
                    raise ValueError(f"Task-neural representation mismatch {profile}/{horizon}/{status}")
                for metric in config["task_metrics"]:
                    if not availability_map[(profile, horizon, status, metric)]:
                        print(f"TASK_UNAVAILABLE axis={task_axis_id(profile, horizon, status, metric)}", flush=True)
                        continue
                    if metric == "raw_information_gain":
                        free_column = "freeview_raw_information_gain"
                        search_column = "search_raw_information_gain"
                    else:
                        free_column = "freeview_fraction_explainable_information_gain"
                        search_column = "search_fraction_explainable_information_gain"
                    free_rep = pd.to_numeric(local[free_column]).to_numpy(np.float64)
                    search_rep = pd.to_numeric(local[search_column]).to_numpy(np.float64)
                    free_model = free_rep.reshape(15, 4).mean(axis=1)
                    search_model = search_rep.reshape(15, 4).mean(axis=1)
                    free_layer = center_anchors(free_rep.reshape(15, 4)).reshape(-1)
                    search_layer = center_anchors(search_rep.reshape(15, 4)).reshape(-1)
                    axis_name = task_axis_id(profile, horizon, status, metric)

                    for level, free_values, search_values, neural_values, anchors in (
                        ("model", free_model, search_model, neural_model, 1),
                        ("within_model_layer", free_layer, search_layer, neural_layer, 4),
                    ):
                        for null_name, masks in (
                            ("paired_model_rank_sign_flip", model_masks),
                            ("dependence_block_synchronized_rank_sign_flip", family_masks),
                        ):
                            result = regime_interaction_null(
                                free_values,
                                search_values,
                                neural_values,
                                masks,
                                contrast_weights,
                                anchors_per_model=anchors,
                            )
                            for region_index, region in enumerate(streams):
                                p = float(
                                    np.mean(
                                        np.abs(result["null_change"][:, region_index])
                                        >= abs(result["change"][region_index]) - 1e-15
                                    )
                                )
                                interaction_rows.append(
                                    {
                                        "analysis_id": axis_name, "preprocessing_profile": profile,
                                        "horizon": horizon, "target_status": status, "task_metric": metric,
                                        "analysis_level": level, "result_type": "stream_change", "result_name": region,
                                        "freeview_spearman_rho": result["free_rho"][region_index],
                                        "search_spearman_rho": result["search_rho"][region_index],
                                        "estimate": result["change"][region_index],
                                        "null": null_name, "null_support": len(masks), "p_value": p,
                                    }
                                )
                            omnibus_p = float(np.mean(result["null_omnibus"] >= result["omnibus"] - 1e-15))
                            interaction_rows.append(
                                {
                                    "analysis_id": axis_name, "preprocessing_profile": profile,
                                    "horizon": horizon, "target_status": status, "task_metric": metric,
                                    "analysis_level": level, "result_type": "omnibus_stream_interaction",
                                    "result_name": "regime_x_stream", "freeview_spearman_rho": math.nan,
                                    "search_spearman_rho": math.nan, "estimate": result["omnibus"],
                                    "null": null_name, "null_support": len(masks), "p_value": omnibus_p,
                                }
                            )
                            for contrast_name, estimate in result["contrasts"].items():
                                null = result["null_contrasts"][contrast_name]
                                p = float(np.mean(np.abs(null) >= abs(estimate) - 1e-15))
                                interaction_rows.append(
                                    {
                                        "analysis_id": axis_name, "preprocessing_profile": profile,
                                        "horizon": horizon, "target_status": status, "task_metric": metric,
                                        "analysis_level": level, "result_type": "planned_stream_contrast",
                                        "result_name": contrast_name, "freeview_spearman_rho": math.nan,
                                        "search_spearman_rho": math.nan, "estimate": estimate,
                                        "null": null_name, "null_support": len(masks), "p_value": p,
                                    }
                                )
                            null_path = null_root / f"{axis_name}__{level}__{null_name}.npz"
                            with null_path.open("wb") as handle:
                                np.savez_compressed(
                                    handle,
                                    masks=masks,
                                    stream_change=result["null_change"],
                                    omnibus=result["null_omnibus"],
                                    **{f"contrast__{name}": values for name, values in result["null_contrasts"].items()},
                                )
                            null_files.append(
                                {"path": str(null_path.relative_to(output_root)).replace("\\", "/"),
                                 "sha256": sha256_file(null_path), "bytes": null_path.stat().st_size}
                            )
                            generated_replicate_paths.append(null_path)
                            point_cache[(profile, horizon, status, metric, level)] = result
                    print(f"TASK_OBSERVED axis={axis_name}", flush=True)

    interactions = pd.DataFrame(interaction_rows)
    interactions["q_value"] = np.nan
    multiplicity_rows = interactions[interactions["result_type"].isin(["stream_change", "planned_stream_contrast"])]
    for _, indices in multiplicity_rows.groupby(
        ["analysis_id", "analysis_level", "null", "result_type"], dropna=False
    ).groups.items():
        interactions.loc[indices, "q_value"] = benjamini_hochberg(interactions.loc[indices, "p_value"])

    # Joint paired image/subject bootstrap for every frozen task axis.
    cross_subject_indices = np.load(subject_index_path)
    if cross_subject_indices.ndim != 2 or cross_subject_indices.shape[1] != 4:
        raise ValueError(
            f"Subject-resample indices have unexpected shape {cross_subject_indices.shape}; expected (*, 4)"
        )
    if args.bootstrap_replicates is None:
        if len(cross_subject_indices) != replicates:
            raise ValueError("Cross-axis subject bootstrap count differs from task contract")
        subject_indices = cross_subject_indices
    else:
        if replicates > len(cross_subject_indices):
            raise ValueError("Diagnostic task bootstrap exceeds available frozen subject resamples")
        subject_indices = cross_subject_indices[:replicates]
    bootstrap_rows: list[dict[str, Any]] = []
    primary_roi_replicates: dict[str, np.ndarray] = {}
    individual_roi_rows: list[dict[str, Any]] = []
    for profile in config["profiles"]:
        neural_meta = representation_neural[
            (representation_neural["stratum"] == "confirmatory")
            & (representation_neural["preprocessing_profile"] == profile)
            & (representation_neural["roi_composite"] == streams[0])
        ].copy()
        neural_meta["anchor_number"] = neural_meta["anchor"].str.extract(r"(\d+)").astype(int)
        neural_meta = neural_meta.sort_values(["model_id", "anchor_number"])
        representation_order = neural_meta["representation_id"].tolist()
        raw_tensor, _ = neural_subject_tensor(
            subject_composite, profile=profile, representation_order=representation_order,
            regions=streams, region_column="roi_composite",
            raw_column="neural_raw_pearson_r", normalized_column="neural_noise_normalized_score",
        )
        neural_boot = raw_tensor[subject_indices].mean(axis=1)
        for horizon in config["horizons"]:
            for status in config["target_statuses"]:
                matrices = task_pair_matrices(
                    pairs, profile=profile, horizon=horizon, status=status,
                    representation_order=representation_order,
                )
                strata = matrices["strata"]
                seed = stable_seed(int(config["inference"]["random_seed"]), [profile, horizon, status, "task_pairs"])
                regime_boot = {}
                for regime in ("freeview", "search"):
                    regime_boot[regime] = bootstrap_matrix(
                        matrices[f"{regime}_value"], matrices[f"{regime}_weight"], matrices[f"{regime}_gold"],
                        strata, replicates=replicates, seed=seed, batch_size=256,
                        equal_target_primary=True, stratified=True,
                    )
                replicate_payload: dict[str, np.ndarray] = {}
                for metric in config["task_metrics"]:
                    if not availability_map[(profile, horizon, status, metric)]:
                        continue
                    key = "fixation_weighted" if metric == "raw_information_gain" else "fraction_explainable"
                    free_values = regime_boot["freeview"][key]
                    search_values = regime_boot["search"][key]
                    free_model_rho, free_layer_rho = joint_correlations(free_values, neural_boot)
                    search_model_rho, search_layer_rho = joint_correlations(search_values, neural_boot)
                    for level, free_rho, search_rho in (
                        ("model", free_model_rho, search_model_rho),
                        ("within_model_layer", free_layer_rho, search_layer_rho),
                    ):
                        change = search_rho - free_rho
                        omnibus = np.sum((change - change.mean(axis=1, keepdims=True)) ** 2, axis=1)
                        axis_name = task_axis_id(profile, horizon, status, metric)
                        replicate_payload[f"{metric}__{level}__free_rho"] = free_rho
                        replicate_payload[f"{metric}__{level}__search_rho"] = search_rho
                        replicate_payload[f"{metric}__{level}__change"] = change
                        replicate_payload[f"{metric}__{level}__omnibus"] = omnibus
                        for region_index, region in enumerate(streams):
                            low, high, valid_replicates = finite_interval(change[:, region_index])
                            bootstrap_rows.append(
                                {"analysis_id": axis_name, "analysis_level": level,
                                 "result_type": "stream_change", "result_name": region,
                                 "estimate": point_cache[(profile, horizon, status, metric, level)]["change"][region_index],
                                 "ci_low": low, "ci_high": high, "replicates": replicates,
                                 "valid_replicates": valid_replicates,
                                 "bootstrap_unit": "target_category_stratified_paired_images_x_neural_subjects"}
                            )
                        low, high, valid_replicates = finite_interval(omnibus)
                        bootstrap_rows.append(
                            {"analysis_id": axis_name, "analysis_level": level,
                             "result_type": "omnibus_stream_interaction", "result_name": "regime_x_stream",
                             "estimate": point_cache[(profile, horizon, status, metric, level)]["omnibus"],
                             "ci_low": low, "ci_high": high, "replicates": replicates,
                             "valid_replicates": valid_replicates,
                             "bootstrap_unit": "target_category_stratified_paired_images_x_neural_subjects"}
                        )
                        for contrast_name, weights in contrast_weights.items():
                            values = change @ weights
                            replicate_payload[f"{metric}__{level}__contrast__{contrast_name}"] = values
                            low, high, valid_replicates = finite_interval(values)
                            bootstrap_rows.append(
                                {"analysis_id": axis_name, "analysis_level": level,
                                 "result_type": "planned_stream_contrast", "result_name": contrast_name,
                                 "estimate": point_cache[(profile, horizon, status, metric, level)]["contrasts"][contrast_name],
                                 "ci_low": low, "ci_high": high, "replicates": replicates,
                                 "valid_replicates": valid_replicates,
                                 "bootstrap_unit": "target_category_stratified_paired_images_x_neural_subjects"}
                            )

                replicate_path = replicate_root / f"{profile}__{horizon}__{status}.npz"
                with replicate_path.open("wb") as handle:
                    np.savez_compressed(
                        handle,
                        representation_ids=np.asarray(representation_order),
                        freeview_raw_ig=regime_boot["freeview"]["fixation_weighted"],
                        search_raw_ig=regime_boot["search"]["fixation_weighted"],
                        freeview_feig=regime_boot["freeview"]["fraction_explainable"],
                        search_feig=regime_boot["search"]["fraction_explainable"],
                        **replicate_payload,
                    )
                generated_replicate_paths.append(replicate_path)
                print(f"TASK_BOOTSTRAP axis={profile}/{horizon}/{status} replicates={replicates}", flush=True)

                roi_axis = config["individual_roi_secondary"]["axis"]
                if [profile, horizon, status, "fraction_explainable_information_gain"] == roi_axis:
                    rois = list(config["fail_closed"]["expected_rois"])
                    raw_roi, _ = neural_subject_tensor(
                        subject_roi, profile=profile, representation_order=representation_order,
                        regions=rois, region_column="roi",
                        raw_column="mean_raw_pearson_r", normalized_column="mean_noise_normalized_score",
                    )
                    roi_neural_boot = raw_roi[subject_indices].mean(axis=1)
                    free_roi, _ = joint_correlations(regime_boot["freeview"]["fraction_explainable"], roi_neural_boot)
                    search_roi, _ = joint_correlations(regime_boot["search"]["fraction_explainable"], roi_neural_boot)
                    change_roi = search_roi - free_roi
                    primary_roi_replicates = {"free_rho": free_roi, "search_rho": search_roi, "change": change_roi}
                    free_point = representation_task[
                        (representation_task["preprocessing_profile"] == profile)
                        & (representation_task["horizon"] == horizon)
                        & (representation_task["target_status"] == status)
                    ].copy()
                    free_point["anchor_number"] = free_point["representation_id"].map(
                        dict(zip(neural_meta["representation_id"], neural_meta["anchor_number"]))
                    )
                    free_point = free_point.sort_values(["model_id", "anchor_number"])
                    f = free_point["freeview_fraction_explainable_information_gain"].to_numpy().reshape(15, 4).mean(axis=1)
                    s = free_point["search_fraction_explainable_information_gain"].to_numpy().reshape(15, 4).mean(axis=1)
                    roi_point = raw_roi.mean(axis=0).reshape(15, 4, len(rois)).mean(axis=1)
                    for null_name, masks in (
                        ("paired_model_rank_sign_flip", model_masks),
                        ("dependence_block_synchronized_rank_sign_flip", family_masks),
                    ):
                        result = regime_interaction_null(
                            f, s, roi_point, masks, {}, anchors_per_model=1
                        )
                        for roi_index, roi in enumerate(rois):
                            p = float(np.mean(
                                np.abs(result["null_change"][:, roi_index])
                                >= abs(result["change"][roi_index]) - 1e-15
                            ))
                            low, high, valid_replicates = finite_interval(change_roi[:, roi_index])
                            individual_roi_rows.append(
                                {"analysis_id": task_axis_id(profile, horizon, status, "fraction_explainable_information_gain"),
                                 "roi": roi, "freeview_spearman_rho": result["free_rho"][roi_index],
                                 "search_spearman_rho": result["search_rho"][roi_index],
                                 "estimate_change": result["change"][roi_index],
                                 "bootstrap_ci_low": low, "bootstrap_ci_high": high,
                                 "bootstrap_replicates": replicates,
                                 "valid_bootstrap_replicates": valid_replicates,
                                 "null": null_name, "null_support": len(masks), "p_value": p}
                            )
                        roi_null_path = null_root / f"primary__individual_roi__{null_name}.npz"
                        with roi_null_path.open("wb") as handle:
                            np.savez_compressed(
                                handle,
                                masks=masks,
                                rois=np.asarray(rois),
                                stream_change=result["null_change"],
                            )
                        generated_replicate_paths.append(roi_null_path)

    if not primary_roi_replicates:
        raise RuntimeError("Primary individual-ROI bootstrap was not materialized")
    primary_roi_path = replicate_root / "primary_individual_roi.npz"
    with primary_roi_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            rois=np.asarray(config["fail_closed"]["expected_rois"]),
            **primary_roi_replicates,
        )
    generated_replicate_paths.append(primary_roi_path)

    bootstrap_intervals = pd.DataFrame(bootstrap_rows)
    individual_roi = pd.DataFrame(individual_roi_rows)
    individual_roi = fdr_column(individual_roi, ["analysis_id", "null"], "p_value", "q_value")

    primary = config["primary"]
    primary_key = (
        primary["preprocessing_profile"], primary["horizon"], primary["target_status"],
        primary["task_metric"], primary["analysis_level"],
    )
    primary_result = point_cache[primary_key]
    influence_rows = []
    local_rep = representation_task[
        (representation_task["preprocessing_profile"] == primary["preprocessing_profile"])
        & (representation_task["horizon"] == primary["horizon"])
        & (representation_task["target_status"] == primary["target_status"])
    ].copy()
    neural_meta = representation_neural[
        (representation_neural["stratum"] == "confirmatory")
        & (representation_neural["preprocessing_profile"] == primary["preprocessing_profile"])
        & (representation_neural["roi_composite"] == streams[0])
    ].copy()
    neural_meta["anchor_number"] = neural_meta["anchor"].str.extract(r"(\d+)").astype(int)
    neural_meta = neural_meta.sort_values(["model_id", "anchor_number"])
    local_rep["anchor_number"] = local_rep["representation_id"].map(
        dict(zip(neural_meta["representation_id"], neural_meta["anchor_number"]))
    )
    local_rep = local_rep.sort_values(["model_id", "anchor_number"])
    free_model = local_rep["freeview_fraction_explainable_information_gain"].to_numpy().reshape(15, 4).mean(axis=1)
    search_model = local_rep["search_fraction_explainable_information_gain"].to_numpy().reshape(15, 4).mean(axis=1)
    raw_tensor, _ = neural_subject_tensor(
        subject_composite, profile=primary["preprocessing_profile"],
        representation_order=neural_meta["representation_id"].tolist(), regions=streams,
        region_column="roi_composite", raw_column="neural_raw_pearson_r",
        normalized_column="neural_noise_normalized_score",
    )
    neural_model = raw_tensor.mean(axis=0).reshape(15, 4, 4).mean(axis=1)
    for deletion_type, deleted_values in (
        ("leave_one_model_out", model_order),
        ("leave_one_family_out", list(blocks)),
    ):
        for deleted in deleted_values:
            if deletion_type == "leave_one_model_out":
                keep = np.asarray([model != deleted for model in model_order])
            else:
                keep = np.asarray([block_map[model] != deleted for model in model_order])
            changes = np.asarray([
                spearman(search_model[keep], neural_model[keep, region])
                - spearman(free_model[keep], neural_model[keep, region])
                for region in range(4)
            ])
            for region, value in zip(streams, changes):
                influence_rows.append(
                    {"deletion_type": deletion_type, "deleted": deleted,
                     "result_type": "stream_change", "result_name": region, "estimate": value}
                )
            for contrast_name, weights in contrast_weights.items():
                influence_rows.append(
                    {"deletion_type": deletion_type, "deleted": deleted,
                     "result_type": "planned_stream_contrast", "result_name": contrast_name,
                     "estimate": float(changes @ weights)}
                )
            influence_rows.append(
                {
                    "deletion_type": deletion_type,
                    "deleted": deleted,
                    "result_type": "omnibus_stream_interaction",
                    "result_name": "regime_x_stream",
                    "estimate": float(np.sum((changes - changes.mean()) ** 2)),
                }
            )
    influence = pd.DataFrame(influence_rows)

    outputs = {
        "matched_task_pairs": pairs,
        "task_representation_axis": representation_task,
        "task_model_axis": model_task,
        "task_axis_availability": availability,
        "task_interaction_results": interactions,
        "task_bootstrap_intervals": bootstrap_intervals,
        "task_individual_roi_results": individual_roi,
        "task_influence_diagnostics": influence,
    }
    output_manifest = {}
    for name, frame in outputs.items():
        path = output_root / f"{name}.csv"
        atomic_csv(frame, path)
        output_manifest[name] = {"path": path.name, "rows": len(frame), "sha256": sha256_file(path)}
    replicate_files = []
    for path in sorted(set(generated_replicate_paths)):
        replicate_files.append(
            {"path": str(path.relative_to(output_root)).replace("\\", "/"),
             "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if run_kind == "frozen" else "diagnostic_complete",
        "run_kind": run_kind,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "core_contract_sha256": sha256_file(core_path),
        "cross_axis_contract_sha256": sha256_file(cross_contract_path),
        "upstream_manifests": {
            "behavioral": sha256_file(behavior_manifest_path),
            "neural": sha256_file(neural_manifest_path),
            "cross_axis": sha256_file(cross_manifest_path),
        },
        "historical_task_modulation_used_as_input": False,
        "matched_pair_rows": len(pairs),
        "task_representation_rows": len(representation_task),
        "task_model_rows": len(model_task),
        "analyzable_task_axes": int(availability["analyzable"].sum()),
        "unavailable_task_axes": sorted(unavailable_axes),
        "per_image_nonpositive_or_missing_gold": {
            "freeview": int(pairs["freeview_gold_missing_or_nonpositive"].sum()),
            "search": int(pairs["search_gold_missing_or_nonpositive"].sum()),
        },
        "paired_model_rank_sign_flip_support": len(model_masks),
        "dependence_block_synchronized_rank_sign_flip_support": len(family_masks),
        "rank_interaction_null": config["inference"]["rank_interaction_null"],
        "joint_image_subject_bootstrap_replicates": replicates,
        "primary_analysis_id": task_axis_id(
            primary["preprocessing_profile"], primary["horizon"],
            primary["target_status"], primary["task_metric"],
        ),
        "primary_observed_stream_changes": dict(zip(streams, primary_result["change"].tolist())),
        "interpretation_boundary": config["interpretation_boundary"],
        "outputs": output_manifest,
        "replicate_files": replicate_files,
    }
    atomic_json(manifest, output_root / "manifest.json")
    print(f"PAPER1_TASK_ANALYSIS_V2_{'PASS' if run_kind == 'frozen' else 'DIAGNOSTIC_PASS'}")
    print(f"manifest={output_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
