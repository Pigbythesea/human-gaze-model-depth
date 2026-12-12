#!/usr/bin/env python3
"""Generate traceable Paper 1 publication tables from the immutable v2 freeze.

This script is deliberately downstream-only. It verifies every canonical checksum,
requires the controlling bundle identity, reads only canonical component outputs,
and writes derived tables outside ``outputs/paper1_analysis_v2``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FREEZE_ROOT = PROJECT_ROOT / "outputs" / "paper1_analysis_v2" / "freeze"
ANALYSIS_ROOT = PROJECT_ROOT / "outputs" / "paper1_analysis_v2"
EXPECTED_BUNDLE_ID = "c6ff4565906b3d15eb454daead97efeac54c2aa548b06817ad2dd031360abb75"
PRIMARY_ANALYSIS_ID = "coco__canonical__rank_128__fixation_weighted__rawr"
PRIMARY_TASK_ID = "canonical__full__target_present__raw_ig"
HUMAN_ADJUSTMENT_ROOT = (
    PROJECT_ROOT / "outputs" / "paper1_scientific_adjustments_v1" / "human_reference_v1"
)
ROI_TASK_ADJUSTMENT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "paper1_scientific_adjustments_v1"
    / "task_individual_roi_layer_v1"
)
STREAMS = [
    "early_retinotopic",
    "dorsal_lateral_parietal",
    "ventral_semantic",
    "category_selective",
]
MODEL_LABELS = {
    "adaptivenn_deit_small": "AdaptiveNN DeiT-S",
    "convnext_tiny": "ConvNeXt-T",
    "deit_small_static": "DeiT-S static",
    "vit_small_patch14_dinov2": "DINOv2 ViT-S/14",
    "dinov3_small_patch16": "DINOv3 ViT-S/16",
    "dynamicvit_deit_small_keep_0_7": "DynamicViT DeiT-S",
    "hiera_tiny": "Hiera-T",
    "mambavision_t": "MambaVision-T",
    "resnet50": "ResNet-50",
    "siglip_base_patch16": "SigLIP ViT-B/16",
    "swin_tiny_patch4_window7_224": "Swin-T",
    "swinv2_tiny_window8_256": "SwinV2-T",
    "tome_deit_small_r13": "ToMe DeiT-S",
    "vit_base_patch16_224": "ViT-B/16 AugReg",
    "vit_base_patch16_clip_224": "OpenCLIP/ImageNet-FT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/paper1_publication_materials/c6ff4565906b3d15_amended_v2"),
    )
    return parser.parse_args()


def resolve_project(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def io_path(path: Path) -> Path:
    resolved = path.resolve()
    if os.name == "nt":
        return Path("\\\\?\\" + str(resolved))
    return resolved


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with io_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_adjustment(root: Path) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    manifest = json.loads(io_path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Scientific adjustment is not complete: {root}")
    if manifest.get("controlling_analysis_bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError(f"Scientific adjustment has the wrong controlling bundle: {root}")
    for record in manifest["outputs"]:
        path = root / str(record["path"])
        if not path.is_file() or sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(f"Scientific-adjustment output changed: {path}")
    return {
        "root": root.relative_to(PROJECT_ROOT).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "outputs_verified": len(manifest["outputs"]),
    }


def corrected_human_reference() -> dict[str, float]:
    frame = pd.read_csv(io_path(HUMAN_ADJUSTMENT_ROOT / "human_reference_aggregate.csv"))
    row = frame[
        frame["condition"].eq("coco_freeview__full")
        & frame["result_group"].eq("coco_freeview__full")
    ]
    if len(row) != 1:
        raise RuntimeError("Corrected COCO-FreeView human reference is not unique")
    value = row.iloc[0]
    return {
        "estimate": float(value["corrected_human_information_gain_bits_per_fixation"]),
        "ci_low": float(value["corrected_human_bootstrap_ci_low"]),
        "ci_high": float(value["corrected_human_bootstrap_ci_high"]),
    }


def verify_freeze() -> dict[str, Any]:
    manifest_path = FREEZE_ROOT / "manifest.json"
    checksum_path = FREEZE_ROOT / "canonical_files.sha256"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Freeze status is not complete: {manifest.get('status')!r}")
    if manifest.get("analysis_bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError(
            "Wrong analysis bundle: "
            f"{manifest.get('analysis_bundle_id')!r} != {EXPECTED_BUNDLE_ID!r}"
        )

    checked: list[dict[str, Any]] = []
    for line_number, line in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as error:
            raise RuntimeError(f"Malformed checksum line {line_number}") from error
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Canonical file is missing: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(f"Canonical hash mismatch: {relative}")
        checked.append({"path": relative, "sha256": observed, "bytes": path.stat().st_size})

    if len(checked) != int(manifest["canonical_file_count"]):
        raise RuntimeError(
            f"Canonical file count mismatch: {len(checked)} != {manifest['canonical_file_count']}"
        )
    if sum(item["bytes"] for item in checked) != int(manifest["canonical_bytes"]):
        raise RuntimeError("Canonical byte count does not match the freeze manifest")
    return {
        "bundle_id": EXPECTED_BUNDLE_ID,
        "freeze_manifest_sha256": sha256_file(manifest_path),
        "canonical_checksums_sha256": sha256_file(checksum_path),
        "canonical_files_verified": len(checked),
        "canonical_bytes_verified": sum(item["bytes"] for item in checked),
    }


def read_csv(relative: str) -> pd.DataFrame:
    return pd.read_csv(ANALYSIS_ROOT / relative)


def add_model_labels(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "model_id" in frame:
        frame.insert(
            frame.columns.get_loc("model_id") + 1,
            "model_label",
            frame["model_id"].map(MODEL_LABELS).fillna(frame["model_id"]),
        )
    return frame


def safe_rho(left: Iterable[float], right: Iterable[float]) -> float:
    result = spearmanr(np.asarray(list(left), dtype=float), np.asarray(list(right), dtype=float))
    return float(result.statistic)


def primary_model_table(
    model_axis: pd.DataFrame,
    representation_axis: pd.DataFrame,
    behavioral: pd.DataFrame,
    human_reference: dict[str, float],
) -> pd.DataFrame:
    rows = model_axis[model_axis["analysis_id"] == PRIMARY_ANALYSIS_ID].copy()
    if len(rows) != 15 * 4:
        raise RuntimeError(f"Unexpected primary model-axis rows: {len(rows)}")
    identity = (
        representation_axis[representation_axis["analysis_id"] == PRIMARY_ANALYSIS_ID]
        [["model_id", "family", "stratum", "dependence_block"]]
        .drop_duplicates()
    )
    if len(identity) != 15:
        raise RuntimeError("Primary model identity is incomplete")
    scores = rows.pivot(index="model_id", columns="roi_composite", values="neural_score")
    scores.columns = [f"neural_{column}" for column in scores.columns]
    behavior = rows.groupby("model_id", as_index=True)["behavior_score"].first().to_frame()
    table = identity.set_index("model_id").join(behavior).join(scores)
    table["neural_mean_four_composites"] = table[[f"neural_{s}" for s in STREAMS]].mean(axis=1)

    human = float(human_reference["estimate"])
    table["finite_observer_human_information_gain_bits_per_fixation"] = human
    table["fraction_of_finite_observer_reference"] = table["behavior_score"] / human

    bootstrap_path = (
        ANALYSIS_ROOT
        / "cross_axis"
        / "bootstrap_replicates"
        / "coco__canonical_letterbox_14x14.npz"
    )
    with np.load(bootstrap_path) as archive:
        representation_ids = archive["representation_ids"].astype(str)
        behavior_replicates = archive["behavior_fixation_weighted"]
    rep_map = (
        representation_axis[representation_axis["analysis_id"] == PRIMARY_ANALYSIS_ID]
        [["representation_id", "model_id"]]
        .drop_duplicates()
        .set_index("representation_id")["model_id"]
        .to_dict()
    )
    model_order = sorted(table.index)
    model_replicates = np.empty((behavior_replicates.shape[0], len(model_order)), dtype=float)
    for model_index, model_id in enumerate(model_order):
        columns = [i for i, rep_id in enumerate(representation_ids) if rep_map[rep_id] == model_id]
        if len(columns) != 4:
            raise RuntimeError(f"Expected four bootstrap columns for {model_id}, got {len(columns)}")
        model_replicates[:, model_index] = behavior_replicates[:, columns].mean(axis=1)
    winners = np.argmax(model_replicates, axis=1)
    table["behavior_bootstrap_ci_low"] = [
        np.quantile(model_replicates[:, model_order.index(model_id)], 0.025)
        for model_id in table.index
    ]
    table["behavior_bootstrap_ci_high"] = [
        np.quantile(model_replicates[:, model_order.index(model_id)], 0.975)
        for model_id in table.index
    ]
    table["bootstrap_probability_best"] = [
        np.mean(winners == model_order.index(model_id)) for model_id in table.index
    ]
    table["behavior_rank"] = table["behavior_score"].rank(method="min", ascending=False).astype(int)
    table = table.reset_index().sort_values(["behavior_rank", "model_id"])
    return add_model_labels(table)


def behavior_landscape_tables(model_axis: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_ids = [
        f"{dataset}__{profile}__rank_128__fixation_weighted__rawr"
        for dataset in ("cat2000", "coco", "salicon")
        for profile in ("canonical", "native")
    ]
    rows = model_axis[model_axis["analysis_id"].isin(selected_ids)].copy()
    rows = (
        rows.groupby(["analysis_id", "model_id", "dependence_block"], as_index=False)
        .agg(behavior_score=("behavior_score", "first"), neural_mean=("neural_score", "mean"))
    )
    parts = rows["analysis_id"].str.split("__", expand=True)
    rows["dataset"] = parts[0]
    rows["profile"] = parts[1]
    rows["behavior_rank"] = rows.groupby(["dataset", "profile"])["behavior_score"].rank(
        method="min", ascending=False
    ).astype(int)
    rows = add_model_labels(rows)
    rows = rows.sort_values(["dataset", "profile", "behavior_rank", "model_id"])

    vectors = {
        f"{dataset}__{profile}": group.set_index("model_id")["behavior_score"].sort_index()
        for (dataset, profile), group in rows.groupby(["dataset", "profile"])
    }
    rank_rows = []
    labels = sorted(vectors)
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1 :]:
            rank_rows.append(
                {
                    "axis_left": left,
                    "axis_right": right,
                    "spearman_rho_across_15_models": safe_rho(vectors[left], vectors[right]),
                }
            )
    return rows, pd.DataFrame(rank_rows)


def control_table(behavioral: pd.DataFrame, human_reference: dict[str, float]) -> pd.DataFrame:
    linear = behavioral.loc[
        behavioral["control_role"].isin(
            ["linear_positive_control", "low_level_fixed_control", "negative_control"]
        )
        & behavioral["fixation_weighted_bootstrap_ci_low"].notna()
        & behavioral["dataset"].isin(["coco", "cat2000"])
        & behavioral["condition"].isin(["coco_freeview__full", "cat2000__full"])
        & (behavioral["preprocessing_profile"] == "canonical_letterbox_14x14")
        & (behavioral["requested_rank"].astype(str) == "128"),
        [
            "dataset",
            "model_id",
            "layer",
            "control_role",
            "control_transform",
            "information_gain_bits_per_fixation",
            "fixation_weighted_bootstrap_ci_low",
            "fixation_weighted_bootstrap_ci_high",
        ],
    ].copy()
    linear.insert(0, "source_lane", "matched_linear_readout")
    linear["publication_role"] = "supplementary_matched_readout_diagnostic"
    linear = linear.rename(
        columns={
            "information_gain_bits_per_fixation": "information_gain",
            "fixation_weighted_bootstrap_ci_low": "ci_low",
            "fixation_weighted_bootstrap_ci_high": "ci_high",
        }
    )

    native = read_csv("deepgaze_native_control/pooled_aggregate.csv")
    native = native[native["method"].eq("official_native_density_transfer")].copy()
    native = native.rename(
        columns={
            "method": "model_id",
            "information_gain_bits_per_fixation": "information_gain",
            "bootstrap_ci_low": "ci_low",
            "bootstrap_ci_high": "ci_high",
        }
    )
    native["source_lane"] = "complete_external_system"
    native["layer"] = "source_output"
    native["control_role"] = "whole_system_external_benchmark"
    native["control_transform"] = ""
    native["publication_role"] = "optional_external_grounding"
    native = native[
        [
            "source_lane",
            "dataset",
            "model_id",
            "layer",
            "control_role",
            "control_transform",
            "publication_role",
            "information_gain",
            "ci_low",
            "ci_high",
        ]
    ]
    columns = list(native.columns)
    table = pd.concat([linear[columns], native], ignore_index=True).sort_values(
        ["dataset", "source_lane", "information_gain"], ascending=[True, True, False]
    )
    table["fraction_of_corrected_finite_observer_reference"] = np.where(
        table["dataset"].eq("coco"),
        table["information_gain"] / float(human_reference["estimate"]),
        np.nan,
    )
    table["valid_for_main_table"] = table["source_lane"].eq("complete_external_system")
    return table


def reference_and_external_benchmark_table(
    primary_models: pd.DataFrame, human_reference: dict[str, float]
) -> pd.DataFrame:
    dinov2 = primary_models[primary_models["model_id"].eq("vit_small_patch14_dinov2")]
    if len(dinov2) != 1:
        raise RuntimeError("DINOv2 primary-model row is not unique")
    dinov2 = dinov2.iloc[0]
    deepgaze = read_csv("deepgaze_native_control/pooled_aggregate.csv")
    deepgaze = deepgaze[
        deepgaze["dataset"].eq("coco")
        & deepgaze["method"].eq("official_native_density_transfer")
    ]
    if len(deepgaze) != 1:
        raise RuntimeError("Complete DeepGaze IIE external result is not unique")
    deepgaze = deepgaze.iloc[0]
    human = float(human_reference["estimate"])
    rows = [
        {
            "quantity": "Finite-observer human reference",
            "scientific_question": "Other observers predict one held-out observer",
            "information_gain_bits_per_fixation": human,
            "ci_low": human_reference["ci_low"],
            "ci_high": human_reference["ci_high"],
            "fraction_of_finite_observer_reference": 1.0,
            "paper_role": "primary_context_reference_not_ceiling",
        },
        {
            "quantity": "DINOv2 four-depth mean",
            "scientific_question": "Shared linear access to gaze information",
            "information_gain_bits_per_fixation": float(dinov2["behavior_score"]),
            "ci_low": float(dinov2["behavior_bootstrap_ci_low"]),
            "ci_high": float(dinov2["behavior_bootstrap_ci_high"]),
            "fraction_of_finite_observer_reference": float(dinov2["behavior_score"]) / human,
            "paper_role": "strongest_representation_in_fixed_panel",
        },
        {
            "quantity": "Complete DeepGaze IIE under intended processing",
            "scientific_question": "Whole gaze-supervised nonlinear system transfer",
            "information_gain_bits_per_fixation": float(
                deepgaze["information_gain_bits_per_fixation"]
            ),
            "ci_low": float(deepgaze["bootstrap_ci_low"]),
            "ci_high": float(deepgaze["bootstrap_ci_high"]),
            "fraction_of_finite_observer_reference": float(
                deepgaze["information_gain_bits_per_fixation"]
            )
            / human,
            "paper_role": "optional_external_whole_system_benchmark",
        },
    ]
    return pd.DataFrame(rows)


def association_table(
    associations: pd.DataFrame, intervals: pd.DataFrame
) -> pd.DataFrame:
    selected = associations[
        associations["analysis_id"].str.match(
            r"^(cat2000|coco|salicon)__(canonical|native)__rank_128__fixation_weighted__rawr$"
        )
    ].copy()
    interval_columns = intervals[
        ["analysis_id", "analysis_level", "region", "ci_low", "ci_high", "bootstrap_unit"]
    ].drop_duplicates()
    selected = selected.merge(
        interval_columns,
        on=["analysis_id", "analysis_level", "region"],
        how="left",
        validate="one_to_one",
    )
    parts = selected["analysis_id"].str.split("__", expand=True)
    selected["dataset"] = parts[0]
    selected["profile"] = parts[1]
    selected["dependence_block_note"] = (
        "Inference control only: exact within-block ordering null; blocks are not a scientific taxonomy."
    )
    return selected.sort_values(["dataset", "profile", "analysis_level", "region"])


def roi_table(individual_roi: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    selected = individual_roi[
        individual_roi["analysis_id"].isin(
            [
                "coco__canonical__rank_128__fixation_weighted__rawr",
                "coco__native__rank_128__fixation_weighted__rawr",
            ]
        )
    ].copy()
    roi_intervals = intervals[intervals["region_level"] == "individual_roi"][
        ["analysis_id", "analysis_level", "region", "ci_low", "ci_high", "bootstrap_unit"]
    ].drop_duplicates()
    selected = selected.merge(
        roi_intervals,
        on=["analysis_id", "analysis_level", "region"],
        how="left",
        validate="one_to_one",
    )
    selected["profile"] = np.where(selected["analysis_id"].str.contains("__native__"), "native", "canonical")
    return selected.sort_values(["profile", "analysis_level", "estimate"], ascending=[True, True, False])


def layer_profile_table(representation_axis: pd.DataFrame) -> pd.DataFrame:
    selected = representation_axis[representation_axis["analysis_id"] == PRIMARY_ANALYSIS_ID].copy()
    identity = [
        "model_id",
        "family",
        "stratum",
        "dependence_block",
        "representation_id",
        "anchor",
        "layer",
        "behavior_score",
        "behavior_centered_within_model",
    ]
    base = selected[identity].drop_duplicates()
    neural = selected.pivot(
        index=["model_id", "representation_id"], columns="roi_composite", values="neural_score"
    )
    neural.columns = [f"neural_{column}" for column in neural.columns]
    table = base.merge(neural.reset_index(), on=["model_id", "representation_id"], validate="one_to_one")
    table["neural_mean_four_composites"] = table[[f"neural_{s}" for s in STREAMS]].mean(axis=1)
    table["anchor_number"] = table["anchor"].str.extract(r"(\d+)").astype(int)
    table = table.sort_values(["model_id", "anchor_number"])
    return add_model_labels(table)


def task_interaction_table(
    interactions: pd.DataFrame, intervals: pd.DataFrame
) -> pd.DataFrame:
    selected = interactions[interactions["analysis_level"] == "within_model_layer"].copy()
    keys = [
        "analysis_id",
        "preprocessing_profile",
        "horizon",
        "target_status",
        "task_metric",
        "analysis_level",
        "result_type",
        "result_name",
        "freeview_spearman_rho",
        "search_spearman_rho",
        "estimate",
    ]
    base = selected[keys].drop_duplicates()
    paired = selected[selected["null"] == "paired_model_rank_sign_flip"][
        ["analysis_id", "result_type", "result_name", "null_support", "p_value", "q_value"]
    ].rename(
        columns={
            "null_support": "paired_model_null_support",
            "p_value": "paired_model_p",
            "q_value": "paired_model_q",
        }
    )
    block = selected[selected["null"] == "dependence_block_synchronized_rank_sign_flip"][
        ["analysis_id", "result_type", "result_name", "null_support", "p_value", "q_value"]
    ].rename(
        columns={
            "null_support": "block_synchronized_null_support",
            "p_value": "block_synchronized_p",
            "q_value": "block_synchronized_q",
        }
    )
    table = base.merge(
        paired, on=["analysis_id", "result_type", "result_name"], how="left", validate="one_to_one"
    ).merge(
        block, on=["analysis_id", "result_type", "result_name"], how="left", validate="one_to_one"
    )
    ci = intervals[
        intervals["analysis_level"] == "within_model_layer"
    ][["analysis_id", "result_type", "result_name", "ci_low", "ci_high", "bootstrap_unit"]]
    table = table.merge(
        ci,
        on=["analysis_id", "result_type", "result_name"],
        how="left",
        validate="one_to_one",
    )
    table["dependence_block_note"] = (
        "Synchronized inference control only; the six blocks are not a scientific taxonomy."
    )
    return table.sort_values(["analysis_id", "result_type", "result_name"])


def task_late_shift_table(
    task_representation: pd.DataFrame, representation_axis: pd.DataFrame
) -> pd.DataFrame:
    rep_identity = representation_axis[
        ["representation_id", "model_id", "anchor", "dependence_block", "family"]
    ].drop_duplicates()
    joined = task_representation.merge(
        rep_identity,
        on=["representation_id", "model_id"],
        how="left",
        validate="many_to_one",
    )
    if joined["anchor"].isna().any():
        raise RuntimeError("Task representations failed to join fixed anchors")
    joined["anchor_number"] = joined["anchor"].str.extract(r"(\d+)").astype(int)
    rows: list[dict[str, Any]] = []
    group_keys = [
        "model_id",
        "family",
        "dependence_block",
        "preprocessing_profile",
        "horizon",
        "target_status",
    ]
    metrics = {
        "raw_information_gain": ("freeview_raw_information_gain", "search_raw_information_gain"),
        "fraction_explainable_information_gain": (
            "freeview_fraction_explainable_information_gain",
            "search_fraction_explainable_information_gain",
        ),
    }
    for group_values, group in joined.groupby(group_keys, dropna=False):
        group = group.sort_values("anchor_number")
        if list(group["anchor_number"]) != [1, 2, 3, 4]:
            raise RuntimeError(f"Task anchor coverage is incomplete for {group_values}")
        identity = dict(zip(group_keys, group_values, strict=True))
        for metric, (free_column, search_column) in metrics.items():
            free = group[free_column].to_numpy(dtype=float)
            search = group[search_column].to_numpy(dtype=float)
            if np.isnan(free).any() or np.isnan(search).any():
                continue
            rows.append(
                {
                    **identity,
                    "metric": metric,
                    "freeview_a4_minus_a1": free[-1] - free[0],
                    "search_a4_minus_a1": search[-1] - search[0],
                    "late_shift_search_minus_freeview": (search[-1] - search[0]) - (free[-1] - free[0]),
                    "freeview_peak_anchor": f"a{int(np.argmax(free)) + 1}",
                    "search_peak_anchor": f"a{int(np.argmax(search)) + 1}",
                }
            )
    return add_model_labels(pd.DataFrame(rows)).sort_values(
        ["preprocessing_profile", "horizon", "target_status", "metric", "model_id"]
    )


def centered_task_neural_data(
    task_representation: pd.DataFrame,
    neural_representation: pd.DataFrame,
) -> pd.DataFrame:
    task = task_representation[
        (task_representation["preprocessing_profile"] == "canonical_letterbox_14x14")
        & (task_representation["horizon"] == "full")
        & (task_representation["target_status"] == "target_present")
    ].copy()
    neural = neural_representation[
        neural_representation["preprocessing_profile"] == "canonical_letterbox_14x14"
    ].copy()
    data = task.merge(
        neural[
            [
                "model_id",
                "representation_id",
                "anchor",
                "dependence_block",
                "roi_composite",
                "neural_raw_pearson_r",
            ]
        ],
        on=["model_id", "representation_id"],
        how="inner",
        validate="one_to_many",
    )
    if len(data) != 15 * 4 * 4:
        raise RuntimeError(f"Unexpected primary task-neural join size: {len(data)}")
    columns = [
        "freeview_raw_information_gain",
        "search_raw_information_gain",
        "neural_raw_pearson_r",
    ]
    for column in columns:
        data[f"{column}_centered"] = data[column] - data.groupby(
            ["model_id", "roi_composite"]
        )[column].transform("mean")
    return data


def task_change_by_stream(data: pd.DataFrame) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for stream, group in data.groupby("roi_composite"):
        free = safe_rho(
            group["freeview_raw_information_gain_centered"],
            group["neural_raw_pearson_r_centered"],
        )
        search = safe_rho(
            group["search_raw_information_gain_centered"],
            group["neural_raw_pearson_r_centered"],
        )
        results[str(stream)] = {"freeview_rho": free, "search_rho": search, "change": search - free}
    return results


def task_layer_influence_table(
    task_representation: pd.DataFrame,
    neural_representation: pd.DataFrame,
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    data = centered_task_neural_data(task_representation, neural_representation)
    baseline = task_change_by_stream(data)
    source = interactions[
        (interactions["analysis_id"] == PRIMARY_TASK_ID)
        & (interactions["analysis_level"] == "within_model_layer")
        & (interactions["result_type"] == "stream_change")
        & (interactions["null"] == "paired_model_rank_sign_flip")
    ].set_index("result_name")
    for stream in STREAMS:
        if not np.isclose(baseline[stream]["change"], float(source.loc[stream, "estimate"]), atol=1e-12):
            raise RuntimeError(f"Primary task change failed exact downstream reconstruction for {stream}")

    rows: list[dict[str, Any]] = []
    deletion_specs: list[tuple[str, str, str | None]] = [("none", "none", None)]
    deletion_specs.extend(("leave_one_model_out", "model_id", value) for value in sorted(data["model_id"].unique()))
    deletion_specs.extend(
        ("leave_one_dependence_block_out", "dependence_block", value)
        for value in sorted(data["dependence_block"].unique())
    )
    for deletion_type, column, deleted in deletion_specs:
        subset = data if deleted is None else data[data[column] != deleted]
        results = task_change_by_stream(subset)
        for stream in STREAMS:
            rows.append(
                {
                    "analysis_id": PRIMARY_TASK_ID,
                    "deletion_type": deletion_type,
                    "deleted": deleted or "none",
                    "models_remaining": subset["model_id"].nunique(),
                    "anchor_rows_remaining": len(subset) // 4,
                    "region": stream,
                    **results[stream],
                }
            )
        contrast = results["early_retinotopic"]["change"] - np.mean(
            [results[stream]["change"] for stream in STREAMS[1:]]
        )
        rows.append(
            {
                "analysis_id": PRIMARY_TASK_ID,
                "deletion_type": deletion_type,
                "deleted": deleted or "none",
                "models_remaining": subset["model_id"].nunique(),
                "anchor_rows_remaining": len(subset) // 4,
                "region": "early_vs_mean_higher",
                "freeview_rho": np.nan,
                "search_rho": np.nan,
                "change": contrast,
            }
        )
    return pd.DataFrame(rows)


def subject_cross_axis_table(
    representation_axis: pd.DataFrame,
    neural_subject: pd.DataFrame,
) -> pd.DataFrame:
    behavior = representation_axis[
        representation_axis["analysis_id"] == PRIMARY_ANALYSIS_ID
    ][["model_id", "representation_id", "anchor", "behavior_score"]].drop_duplicates()
    neural = neural_subject[
        neural_subject["preprocessing_profile"] == "canonical_letterbox_14x14"
    ][
        [
            "model_id",
            "representation_id",
            "subject_id",
            "dependence_block",
            "roi_composite",
            "neural_raw_pearson_r",
        ]
    ]
    data = behavior.merge(neural, on=["model_id", "representation_id"], validate="one_to_many")
    rows: list[dict[str, Any]] = []
    for (subject, stream), group in data.groupby(["subject_id", "roi_composite"]):
        model = group.groupby("model_id", as_index=False).agg(
            behavior_score=("behavior_score", "mean"),
            neural_score=("neural_raw_pearson_r", "mean"),
        )
        rows.append(
            {
                "analysis_id": PRIMARY_ANALYSIS_ID,
                "subject_id": subject,
                "analysis_level": "model",
                "region": stream,
                "spearman_rho": safe_rho(model["behavior_score"], model["neural_score"]),
                "n_models": len(model),
                "n_anchor_rows": len(group),
                "inference_status": "descriptive_subject_diagnostic_only",
            }
        )
        group = group.copy()
        group["behavior_centered"] = group["behavior_score"] - group.groupby("model_id")[
            "behavior_score"
        ].transform("mean")
        group["neural_centered"] = group["neural_raw_pearson_r"] - group.groupby("model_id")[
            "neural_raw_pearson_r"
        ].transform("mean")
        rows.append(
            {
                "analysis_id": PRIMARY_ANALYSIS_ID,
                "subject_id": subject,
                "analysis_level": "within_model_layer",
                "region": stream,
                "spearman_rho": safe_rho(group["behavior_centered"], group["neural_centered"]),
                "n_models": group["model_id"].nunique(),
                "n_anchor_rows": len(group),
                "inference_status": "descriptive_subject_diagnostic_only",
            }
        )
    return pd.DataFrame(rows).sort_values(["analysis_level", "region", "subject_id"])


def main() -> int:
    args = parse_args()
    output_root = resolve_project(args.output_root)
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite publication materials: {output_root}")
    freeze_audit = verify_freeze()
    adjustment_audit = {
        "human_reference": verify_adjustment(HUMAN_ADJUSTMENT_ROOT),
        "task_individual_roi_layer": verify_adjustment(ROI_TASK_ADJUSTMENT_ROOT),
    }
    human_reference = corrected_human_reference()

    behavioral = read_csv("behavioral/behavioral_aggregate_v2.csv")
    model_axis = read_csv("cross_axis/model_axis_scores.csv")
    representation_axis = read_csv("cross_axis/representation_axis_scores.csv")
    associations = read_csv("cross_axis/association_results.csv")
    intervals = read_csv("cross_axis/joint_bootstrap_intervals.csv")
    individual_roi = read_csv("cross_axis/individual_roi_results.csv")
    neural_representation = read_csv("neural/neural_representation_composite_v2.csv")
    neural_subject = read_csv("neural/neural_subject_composite_v2.csv")
    task_representation = read_csv("task_analysis/task_representation_axis.csv")
    task_model = read_csv("task_analysis/task_model_axis.csv")
    task_interactions = read_csv("task_analysis/task_interaction_results.csv")
    task_intervals = read_csv("task_analysis/task_bootstrap_intervals.csv")
    task_roi_layer = pd.read_csv(
        io_path(ROI_TASK_ADJUSTMENT_ROOT / "individual_roi_layer_profiles.csv")
    )

    landscape, rank_stability = behavior_landscape_tables(model_axis)
    primary_models = primary_model_table(
        model_axis, representation_axis, behavioral, human_reference
    )
    task_model = add_model_labels(task_model)
    task_model["feig_available"] = task_model[
        [
            "freeview_fraction_explainable_information_gain",
            "search_fraction_explainable_information_gain",
            "task_delta_fraction_explainable_information_gain",
        ]
    ].notna().all(axis=1)
    tables = {
        "table_00_reference_and_external_benchmark.csv": reference_and_external_benchmark_table(
            primary_models, human_reference
        ),
        "table_01_primary_model_scores.csv": primary_models,
        "table_02_behavior_dataset_profile_landscape.csv": landscape,
        "table_02b_behavior_rank_stability.csv": rank_stability,
        "table_03_supplementary_behavioral_controls.csv": control_table(
            behavioral, human_reference
        ),
        "table_04_cross_axis_associations.csv": association_table(associations, intervals),
        "table_05_individual_roi_localization.csv": roi_table(individual_roi, intervals),
        "table_06_primary_layer_profiles.csv": layer_profile_table(representation_axis),
        "table_07_task_interactions.csv": task_interaction_table(
            task_interactions, task_intervals
        ),
        "table_08_task_model_gains.csv": task_model.sort_values(
            ["preprocessing_profile", "horizon", "target_status", "model_id"]
        ),
        "table_09_task_late_shift.csv": task_late_shift_table(
            task_representation, representation_axis
        ),
        "table_10_task_layer_influence.csv": task_layer_influence_table(
            task_representation, neural_representation, task_interactions
        ),
        "table_11_subject_cross_axis_diagnostics.csv": subject_cross_axis_table(
            representation_axis, neural_subject
        ),
        "table_12_task_individual_roi_layer_localization.csv": task_roi_layer,
        "table_13_corrected_human_reference.csv": pd.read_csv(
            io_path(HUMAN_ADJUSTMENT_ROOT / "human_reference_aggregate.csv")
        ),
    }

    output_root.mkdir(parents=True)
    output_records = []
    for filename, frame in tables.items():
        path = output_root / filename
        frame.to_csv(path, index=False, lineterminator="\n")
        output_records.append(
            {
                "path": filename,
                "rows": len(frame),
                "columns": list(frame.columns),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    influence = tables["table_10_task_layer_influence.csv"]
    influence_summary = {}
    for deletion_type in ("leave_one_model_out", "leave_one_dependence_block_out"):
        selected = influence[
            (influence["deletion_type"] == deletion_type)
            & influence["region"].isin(STREAMS)
        ]
        influence_summary[deletion_type] = {
            stream: {
                "minimum_change": float(group["change"].min()),
                "maximum_change": float(group["change"].max()),
                "direction_preserved": bool(
                    (group["change"] < 0).all()
                    if stream == "early_retinotopic"
                    else (group["change"] > 0).all()
                ),
            }
            for stream, group in selected.groupby("region")
        }

    manifest = {
        "schema_version": "hma.paper1.publication_materials.v2",
        "status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": Path(__file__).relative_to(PROJECT_ROOT).as_posix(),
        "generator_sha256": sha256_file(Path(__file__)),
        "controlling_input": freeze_audit,
        "scientific_adjustments": adjustment_audit,
        "input_policy": {
            "canonical_bundle_read_only": True,
            "historical_or_diagnostic_directories_used": False,
            "output_outside_controlling_bundle": True,
        },
        "interpretation_boundaries": {
            "task": (
                "Behavioral-regime-specific model/layer rankings are related to the same "
                "image-viewing fMRI lane; this is not a search-fMRI activation shift."
            ),
            "dependence_blocks": (
                "The six blocks are inference controls for dependence, not a scientific taxonomy."
            ),
            "subject_diagnostics": "Descriptive only; no additional subject-level inference.",
            "human_reference": (
                "Use the corrected validation-calibrated finite-observer reference; "
                "raw information gain is primary and the reference is not a hard ceiling."
            ),
            "deepgaze": (
                "The complete official-density transfer is optional external grounding. "
                "The invalid native-residual matched-prior result is excluded."
            ),
            "task_individual_roi": (
                "The four composites remain primary; the 15-ROI within-model-layer "
                "analysis is BH-controlled secondary localization."
            ),
        },
        "derived_diagnostics": {
            "primary_task_layer_deletion_sensitivity": influence_summary,
        },
        "outputs": output_records,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PAPER1_PUBLICATION_MATERIALS_PASS")
    print(f"bundle_id={EXPECTED_BUNDLE_ID}")
    print(f"output_root={output_root}")
    print(f"tables={len(output_records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
