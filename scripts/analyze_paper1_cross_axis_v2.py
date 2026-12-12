#!/usr/bin/env python3
"""Correct Paper 1 cross-axis inference from frozen v2 evidence only."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.reduce_paper1_behavioral_v2 import bootstrap_matrix, stable_seed


SCHEMA_VERSION = "hma.paper1.analysis_v2.cross_axis.v1"


def _long_path(path: Path) -> str:
    value = str(path.resolve())
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return value
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


def read_json_path(path: Path) -> Any:
    with open(_long_path(path), "r", encoding="utf-8") as handle:
        return json.load(handle)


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


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    if x_array.shape != y_array.shape or x_array.ndim != 1 or len(x_array) < 3:
        raise ValueError("Spearman inputs must be equally shaped vectors of length >= 3")
    if not np.isfinite(x_array).all() or not np.isfinite(y_array).all():
        raise ValueError("Spearman inputs must be finite")
    x_rank = rankdata(x_array, method="average")
    y_rank = rankdata(y_array, method="average")
    x_rank -= x_rank.mean()
    y_rank -= y_rank.mean()
    denominator = math.sqrt(float(np.dot(x_rank, x_rank) * np.dot(y_rank, y_rank)))
    return float(np.dot(x_rank, y_rank) / denominator) if denominator > 0 else math.nan


def rowwise_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("rowwise_spearman expects equally shaped 2D arrays")
    x_rank = rankdata(x, axis=1, method="average")
    y_rank = rankdata(y, axis=1, method="average")
    x_rank -= x_rank.mean(axis=1, keepdims=True)
    y_rank -= y_rank.mean(axis=1, keepdims=True)
    numerator = np.sum(x_rank * y_rank, axis=1)
    denominator = np.sqrt(np.sum(x_rank * x_rank, axis=1) * np.sum(y_rank * y_rank, axis=1))
    return np.divide(numerator, denominator, out=np.full(len(x), np.nan), where=denominator > 0)


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    if ((p < 0) | (p > 1) | ~np.isfinite(p)).any():
        raise ValueError("BH correction requires finite p-values in [0, 1]")
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def dependence_map(blocks: Mapping[str, Sequence[str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for block, models in blocks.items():
        for model in models:
            if model in result:
                raise ValueError(f"Duplicate dependence-block model: {model}")
            result[str(model)] = str(block)
    return result


def exact_family_permutation_indices(
    model_ids: Sequence[str], blocks: Mapping[str, Sequence[str]]
) -> np.ndarray:
    model_ids = list(model_ids)
    index = {model: position for position, model in enumerate(model_ids)}
    block_indices: list[list[int]] = []
    for _, models in blocks.items():
        positions = [index[str(model)] for model in models]
        block_indices.append(positions)
    if sorted(position for positions in block_indices for position in positions) != list(range(len(model_ids))):
        raise ValueError("Dependence blocks do not partition the model panel")
    local_permutations = [list(itertools.permutations(positions)) for positions in block_indices]
    rows: list[np.ndarray] = []
    for combination in itertools.product(*local_permutations):
        permutation = np.arange(len(model_ids), dtype=np.int16)
        for destinations, sources in zip(block_indices, combination):
            permutation[np.asarray(destinations)] = np.asarray(sources)
        rows.append(permutation)
    return np.stack(rows)


def center_anchors(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1] != 4:
        raise ValueError("Anchor-centering requires exactly four anchors")
    return array - array.mean(axis=-1, keepdims=True)


def fdr_within(frame: pd.DataFrame, group_columns: Sequence[str], p_column: str, output_column: str) -> pd.DataFrame:
    result = frame.copy()
    result[output_column] = np.nan
    for _, indices in result.groupby(list(group_columns), dropna=False).groups.items():
        result.loc[indices, output_column] = benjamini_hochberg(result.loc[indices, p_column])
    return result


def behavior_representation_scores(
    aggregate: pd.DataFrame,
    *,
    dataset: str,
    condition: str,
    profile: str,
    requested_rank: str,
    weighting: str,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    subset = aggregate[
        (aggregate["dataset"].astype(str) == dataset)
        & (aggregate["condition"].astype(str) == condition)
        & (aggregate["preprocessing_profile"].astype(str) == profile)
        & (aggregate["requested_rank"].astype(str) == requested_rank)
        & (aggregate["control_role"].astype(str) == "confirmatory")
    ].copy()
    if weighting == "fixation_weighted":
        subset["score_numerator"] = (
            pd.to_numeric(subset["information_gain_bits_per_fixation"])
            * pd.to_numeric(subset["fixations"])
        )
        subset["score_denominator"] = pd.to_numeric(subset["fixations"])
    elif weighting == "equal_image":
        subset["score_numerator"] = (
            pd.to_numeric(subset["equal_image_information_gain_bits"])
            * pd.to_numeric(subset["images"])
        )
        subset["score_denominator"] = pd.to_numeric(subset["images"])
    else:
        raise ValueError(f"Unknown behavioral weighting: {weighting}")
    identity = ["model_id", "representation_id", "preprocessing_profile", "layer"]
    rows: list[dict[str, Any]] = []
    for key, group in subset.groupby(identity, dropna=False, sort=True):
        row = dict(zip(identity, key))
        row.update(
            {
                "behavior_score": float(group["score_numerator"].sum() / group["score_denominator"].sum()),
                "behavioral_weighting": weighting,
                "dataset": dataset,
                "condition": condition,
                "requested_rank": requested_rank,
                "fold_count": int(group["fold"].nunique(dropna=False)),
                "behavior_realized_rank": float(pd.to_numeric(group["realized_rank"]).mean()),
            }
        )
        rows.append(row)
    result = pd.DataFrame(rows)
    meta = metadata[
        (metadata["dataset"].astype(str) == dataset)
        & (metadata["preprocessing_profile"].astype(str) == profile)
    ]
    meta_summary = (
        meta.groupby(["model_id", "representation_id"], as_index=False)
        .agg(
            behavioral_effective_rank=("behavioral_effective_rank", "mean"),
            behavior_channel_count=("behavior_channel_count", "max"),
            behavior_component_count=("behavior_component_count", "max"),
        )
    )
    result = result.merge(meta_summary, on=["model_id", "representation_id"], how="left", validate="one_to_one")
    if len(result) != 60 or result["representation_id"].nunique() != 60 or result["model_id"].nunique() != 15:
        raise ValueError(
            f"Behavior axis {dataset}/{profile}/{requested_rank}/{weighting} has "
            f"rows={len(result)}, reps={result['representation_id'].nunique()}, models={result['model_id'].nunique()}"
        )
    return result


def load_behavior_metadata(core: Mapping[str, Any], project_root: Path) -> pd.DataFrame:
    public_metadata = project_root / "outputs/paper1_analysis_v2/reproduction_inputs/behavioral_metadata.csv"
    if public_metadata.is_file():
        frame = pd.read_csv(public_metadata, dtype={"fold": str}, keep_default_na=False)
        if len(frame) != 840:
            raise ValueError("Expected 840 fitted-cell metadata rows")
        return frame
    source_manifest = read_json_path(resolve_path(project_root, core["paths"]["evidence_source_manifest"]))
    snapshot_root = resolve_path(project_root, core["paths"]["evidence_snapshot_root"])
    paths = sorted(
        row["path"] for row in source_manifest["files"]
        if row["path"].startswith("outputs/paper1_publication_v1/behavioral_linear_fixation/cells/")
        and row["path"].endswith("/metadata.json")
    )
    rows: list[dict[str, Any]] = []
    for relative in paths:
        metadata = read_json_path(snapshot_root / Path(relative))
        cell = metadata.get("cell", {})
        if cell.get("control_role") != "confirmatory":
            continue
        final_pca = metadata.get("final_pca", {})
        rows.append(
            {
                "dataset": str(cell.get("dataset", "")),
                "model_id": str(cell.get("model_id", "")),
                "representation_id": str(cell.get("representation_id", "")),
                "preprocessing_profile": str(cell.get("preprocessing_profile", "")),
                "fold": str(cell.get("fold", "")),
                "layer": str(cell.get("layer", "")),
                "behavioral_effective_rank": float(final_pca.get("effective_rank", math.nan)),
                "behavior_channel_count": float(final_pca.get("channel_count", math.nan)),
                "behavior_component_count": float(final_pca.get("component_count", math.nan)),
            }
        )
    result = pd.DataFrame(rows)
    # 60 representations x 2 profiles x (5 CAT2000 folds + 1 COCO cell +
    # 1 SALICON cell) = 840 confirmatory fitted cells.
    if len(result) != 840:
        raise ValueError(f"Expected 840 confirmatory behavioral cell metadata rows, found {len(result)}")
    return result


def neural_representation_axis(
    representation: pd.DataFrame,
    subject_roi: pd.DataFrame,
    *,
    profile: str,
    neural_metric: str,
) -> pd.DataFrame:
    score_column = {
        "raw_pearson_r": "neural_raw_pearson_r",
        "noise_normalized_score": "neural_noise_normalized_score",
    }[neural_metric]
    subset = representation[
        (representation["stratum"] == "confirmatory")
        & (representation["preprocessing_profile"] == profile)
    ].copy()
    subset = subset.rename(columns={score_column: "neural_score"})
    ranks = (
        subject_roi[
            (subject_roi["stratum"] == "confirmatory")
            & (subject_roi["preprocessing_profile"] == profile)
        ]
        .groupby(["representation_id", "roi_composite"], as_index=False)
        .agg(neural_pca_rank=("pca_rank", "mean"))
    )
    subset = subset.merge(ranks, on=["representation_id", "roi_composite"], how="left", validate="one_to_one")
    expected = 60 * 4
    if len(subset) != expected:
        raise ValueError(f"Neural representation axis {profile}/{neural_metric}: {len(subset)} != {expected}")
    return subset


def analysis_id(dataset: str, profile: str, rank: str, weighting: str, neural_metric: str) -> str:
    profile_short = "canonical" if profile == "canonical_letterbox_14x14" else "native"
    neural_short = "rawr" if neural_metric == "raw_pearson_r" else "noise_norm"
    return f"{dataset}__{profile_short}__rank_{rank}__{weighting}__{neural_short}"


def assemble_axis(
    behavior: pd.DataFrame,
    neural: pd.DataFrame,
    *,
    axis_id: str,
    dependence: Mapping[str, str],
    parameters: Mapping[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = behavior.merge(
        neural,
        on=["model_id", "representation_id", "preprocessing_profile", "layer"],
        how="inner",
        validate="one_to_many",
        suffixes=("_behavior", "_neural"),
    )
    if len(merged) != 240:
        raise ValueError(f"Exact representation join {axis_id} produced {len(merged)} rows, expected 240")
    merged["analysis_id"] = axis_id
    merged["dependence_block"] = merged["model_id"].map(dependence)
    merged["parameter_count"] = merged["model_id"].map(parameters)
    merged["log_parameter_count"] = np.log(pd.to_numeric(merged["parameter_count"]))
    merged["behavior_centered_within_model"] = merged["behavior_score"] - merged.groupby("model_id")["behavior_score"].transform("mean")
    merged["neural_centered_within_model"] = merged["neural_score"] - merged.groupby(["model_id", "roi_composite"])["neural_score"].transform("mean")
    if merged[["dependence_block", "parameter_count"]].isna().any().any():
        raise ValueError(f"Missing dependence or parameter metadata in {axis_id}")

    model_rows: list[dict[str, Any]] = []
    for (model_id, stream), group in merged.groupby(["model_id", "roi_composite"], sort=True):
        if set(group["anchor"].astype(str)) != {"a1", "a2", "a3", "a4"} or len(group) != 4:
            raise ValueError(f"Model axis does not contain four anchors: {axis_id}/{model_id}/{stream}")
        model_rows.append(
            {
                "analysis_id": axis_id,
                "model_id": model_id,
                "dependence_block": dependence[model_id],
                "roi_composite": stream,
                "behavior_score": float(group["behavior_score"].mean()),
                "neural_score": float(group["neural_score"].mean()),
                "behavioral_effective_rank": float(group["behavioral_effective_rank"].mean()),
                "behavior_realized_rank": float(group["behavior_realized_rank"].mean()),
                "neural_pca_rank": float(group["neural_pca_rank"].mean()),
                "parameter_count": float(group["parameter_count"].iloc[0]),
                "log_parameter_count": float(group["log_parameter_count"].iloc[0]),
            }
        )
    return merged, pd.DataFrame(model_rows)


def exact_model_results(
    model_axis: pd.DataFrame,
    *,
    permutations: np.ndarray,
    model_order: Sequence[str],
    streams: Sequence[str],
    null_root: Path,
) -> pd.DataFrame:
    axis_id = str(model_axis["analysis_id"].iloc[0])
    rows: list[dict[str, Any]] = []
    null_arrays: dict[str, np.ndarray] = {}
    behavior_by_model = (
        model_axis.drop_duplicates("model_id").set_index("model_id").loc[list(model_order), "behavior_score"].to_numpy(np.float64)
    )
    permuted_behavior = behavior_by_model[permutations]
    for stream in streams:
        neural = model_axis[model_axis["roi_composite"] == stream].set_index("model_id").loc[list(model_order), "neural_score"].to_numpy(np.float64)
        observed = spearman(behavior_by_model, neural)
        null = rowwise_spearman(permuted_behavior, np.broadcast_to(neural, permuted_behavior.shape))
        p = float(np.mean(np.abs(null) >= abs(observed) - 1e-15))
        null_arrays[stream] = null
        rows.append(
            {
                "analysis_id": axis_id,
                "analysis_level": "model",
                "region": stream,
                "statistic": "spearman_rho",
                "estimate": observed,
                "null": "exact_within_dependence_block_model_permutation",
                "null_support": len(null),
                "p_value_two_sided": p,
                "null_role": "within_lineage_ordering_not_between_lineage_effect",
            }
        )
    path = null_root / f"{axis_id}.npz"
    with path.open("wb") as handle:
        np.savez_compressed(handle, model_ids=np.asarray(model_order), permutation_indices=permutations, **null_arrays)
    return pd.DataFrame(rows)


def layer_permutation_results(
    representation_axis: pd.DataFrame,
    *,
    model_order: Sequence[str],
    streams: Sequence[str],
    replicates: int,
    seed: int,
    null_root: Path,
) -> pd.DataFrame:
    axis_id = str(representation_axis["analysis_id"].iloc[0])
    base = representation_axis.drop_duplicates(["model_id", "representation_id"]).copy()
    base["anchor_number"] = base["anchor"].astype(str).str.extract(r"(\d+)").astype(int)
    base = base.sort_values(["model_id", "anchor_number"])
    if list(base["model_id"].drop_duplicates()) != list(model_order):
        raise ValueError("Layer permutation model order mismatch")
    behavior = base["behavior_centered_within_model"].to_numpy(np.float64).reshape(len(model_order), 4)
    rng = np.random.default_rng(int(seed))
    local_permutations = np.argsort(rng.random((replicates, len(model_order), 4)), axis=2)
    permuted = np.take_along_axis(np.broadcast_to(behavior, local_permutations.shape), local_permutations, axis=2)
    permuted = permuted.reshape(replicates, -1)
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    for stream in streams:
        neural = representation_axis[representation_axis["roi_composite"] == stream].copy()
        neural["anchor_number"] = neural["anchor"].astype(str).str.extract(r"(\d+)").astype(int)
        neural = neural.sort_values(["model_id", "anchor_number"])
        values = neural["neural_centered_within_model"].to_numpy(np.float64)
        observed = spearman(behavior.reshape(-1), values)
        null = rowwise_spearman(permuted, np.broadcast_to(values, permuted.shape))
        p = float((1 + np.sum(np.abs(null) >= abs(observed) - 1e-15)) / (replicates + 1))
        arrays[stream] = null
        rows.append(
            {
                "analysis_id": axis_id,
                "analysis_level": "within_model_layer",
                "region": stream,
                "statistic": "spearman_rho_on_within_model_centered_anchors",
                "estimate": observed,
                "null": "independent_anchor_label_permutation_within_model",
                "null_support": replicates,
                "p_value_two_sided": p,
            }
        )
    path = null_root / f"{axis_id}__layer.npz"
    with path.open("wb") as handle:
        np.savez_compressed(handle, seed=np.asarray(seed), local_permutation_indices=local_permutations, **arrays)
    return pd.DataFrame(rows)


def descriptive_layer_results(
    representation_axis: pd.DataFrame,
    *,
    streams: Sequence[str],
) -> pd.DataFrame:
    axis_id = str(representation_axis["analysis_id"].iloc[0])
    rows = []
    for stream in streams:
        local = representation_axis[representation_axis["roi_composite"] == stream]
        rows.append(
            {
                "analysis_id": axis_id,
                "analysis_level": "within_model_layer",
                "region": stream,
                "statistic": "spearman_rho_on_within_model_centered_anchors",
                "estimate": spearman(
                    local["behavior_centered_within_model"],
                    local["neural_centered_within_model"],
                ),
                "null": "not_run_sensitivity_axis",
                "null_support": 0,
                "p_value_two_sided": math.nan,
                "q_value_bh": math.nan,
            }
        )
    return pd.DataFrame(rows)


def behavior_bootstrap_matrices(
    image_scores: pd.DataFrame,
    *,
    dataset: str,
    condition: str,
    profile: str,
    representation_order: Sequence[str],
    replicates: int,
    seed: int,
) -> dict[str, np.ndarray]:
    subset = image_scores[
        (image_scores["dataset"].astype(str) == dataset)
        & (image_scores["condition"].astype(str) == condition)
        & (image_scores["preprocessing_profile"].astype(str) == profile)
        & (image_scores["control_role"].astype(str) == "confirmatory")
    ].copy()
    subset["sample_key"] = subset["fold"].fillna("").astype(str) + "\x1f" + subset["image_id"].astype(str)
    samples = sorted(subset["sample_key"].unique())
    sample_index = {value: index for index, value in enumerate(samples)}
    rep_index = {value: index for index, value in enumerate(representation_order)}
    rows = subset["sample_key"].map(sample_index).to_numpy(np.int64)
    columns = subset["representation_id"].map(rep_index)
    if columns.isna().any():
        raise ValueError(f"Unexpected representation in bootstrap axis {dataset}/{profile}")
    columns_array = columns.to_numpy(np.int64)
    shape = (len(samples), len(representation_order))
    flat = rows * shape[1] + columns_array
    if len(np.unique(flat)) != len(flat) or len(flat) != shape[0] * shape[1]:
        raise ValueError(f"Incomplete or duplicate paired behavior matrix {dataset}/{profile}: {len(flat)} vs {shape}")
    values = np.full(shape, np.nan, dtype=np.float64)
    weights = np.full(shape, np.nan, dtype=np.float64)
    gold = np.full(shape, np.nan, dtype=np.float64)
    values[rows, columns_array] = pd.to_numeric(subset["information_gain_bits_per_fixation"])
    weights[rows, columns_array] = pd.to_numeric(subset["fixation_count"])
    gold[rows, columns_array] = pd.to_numeric(subset["gold_information_gain_bits_per_fixation"], errors="coerce")
    sample_meta = subset.drop_duplicates("sample_key").set_index("sample_key").loc[samples]
    strata = sample_meta["target_category"].fillna("").astype(str).to_numpy(object)
    return bootstrap_matrix(
        values, weights, gold, strata,
        replicates=replicates,
        seed=seed,
        batch_size=256,
        equal_target_primary=False,
        stratified=dataset == "cat2000",
    )


def neural_subject_tensor(
    frame: pd.DataFrame,
    *,
    profile: str,
    representation_order: Sequence[str],
    regions: Sequence[str],
    region_column: str,
    raw_column: str,
    normalized_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    subset = frame[
        (frame["stratum"] == "confirmatory")
        & (frame["preprocessing_profile"] == profile)
    ].copy()
    subjects = ["subj01", "subj02", "subj03", "subj04"]
    tensors = []
    for score_column in (raw_column, normalized_column):
        tensor = np.full((4, len(representation_order), len(regions)), np.nan, dtype=np.float64)
        for si, subject in enumerate(subjects):
            for ri, region in enumerate(regions):
                local = subset[(subset["subject_id"] == subject) & (subset[region_column] == region)]
                values = local.set_index("representation_id").reindex(representation_order)[score_column]
                tensor[si, :, ri] = pd.to_numeric(values, errors="coerce")
        if not np.isfinite(tensor).all():
            raise ValueError(f"Incomplete neural subject tensor {profile}/{region_column}/{score_column}")
        tensors.append(tensor)
    return tensors[0], tensors[1]


def joint_correlations(
    behavior: np.ndarray,
    neural: np.ndarray,
    *,
    models: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    replicates, representations = behavior.shape
    if representations != models * 4 or neural.shape[:2] != behavior.shape:
        raise ValueError("Joint correlation arrays have incompatible shapes")
    regions = neural.shape[2]
    behavior_grouped = behavior.reshape(replicates, models, 4)
    behavior_model = behavior_grouped.mean(axis=2)
    behavior_layer = center_anchors(behavior_grouped).reshape(replicates, -1)
    model_result = np.empty((replicates, regions), dtype=np.float64)
    layer_result = np.empty((replicates, regions), dtype=np.float64)
    for region in range(regions):
        neural_grouped = neural[:, :, region].reshape(replicates, models, 4)
        neural_model = neural_grouped.mean(axis=2)
        neural_layer = center_anchors(neural_grouped).reshape(replicates, -1)
        model_result[:, region] = rowwise_spearman(behavior_model, neural_model)
        layer_result[:, region] = rowwise_spearman(behavior_layer, neural_layer)
    return model_result, layer_result


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: pd.DataFrame) -> tuple[float, list[str]]:
    x_rank = rankdata(np.asarray(x, dtype=np.float64))
    y_rank = rankdata(np.asarray(y, dtype=np.float64))
    active: list[str] = []
    columns = []
    for column in covariates.columns:
        values = pd.to_numeric(covariates[column], errors="coerce").to_numpy(np.float64)
        if np.isfinite(values).all() and np.std(values) > 0:
            columns.append(rankdata(values))
            active.append(str(column))
    design = np.column_stack([np.ones(len(x_rank))] + columns)
    residual_x = x_rank - design @ np.linalg.lstsq(design, x_rank, rcond=None)[0]
    residual_y = y_rank - design @ np.linalg.lstsq(design, y_rank, rcond=None)[0]
    return float(np.corrcoef(residual_x, residual_y)[0, 1]), active


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_cross_axis_v2.yaml"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, help="Diagnostic override.")
    parser.add_argument("--layer-permutations", type=int, help="Diagnostic override.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    config_path = resolve_path(project_root, args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    core_path = resolve_path(project_root, config["core_contract"])
    if sha256_file(core_path) != config["core_contract_sha256"]:
        raise RuntimeError("Core v2 contract hash does not match the cross-axis contract")
    core = yaml.safe_load(core_path.read_text(encoding="utf-8"))
    output_root = args.output_root or resolve_path(project_root, config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    null_root = output_root / "null_replicates"
    bootstrap_root = output_root / "bootstrap_replicates"
    null_root.mkdir(exist_ok=True)
    bootstrap_root.mkdir(exist_ok=True)
    run_kind = "frozen" if args.output_root is None and args.bootstrap_replicates is None and args.layer_permutations is None else "diagnostic_override"
    bootstrap_replicates = int(args.bootstrap_replicates or config["inference"]["joint_image_subject_bootstrap_replicates"])
    layer_permutations = int(args.layer_permutations or config["inference"]["layer_anchor_permutation_replicates"])

    behavior_root = resolve_path(project_root, core["paths"]["output_root"]) / "behavioral"
    neural_root = resolve_path(project_root, core["paths"]["output_root"]) / "neural"
    behavior_manifest = json.loads((behavior_root / "manifest.json").read_text(encoding="utf-8"))
    neural_manifest = json.loads((neural_root / "manifest.json").read_text(encoding="utf-8"))
    if behavior_manifest.get("status") != "complete" or neural_manifest.get("status") != "complete":
        raise RuntimeError("Cross-axis v2 requires completed behavioral and neural v2 manifests")
    for manifest, root in ((behavior_manifest, behavior_root), (neural_manifest, neural_root)):
        for output in manifest["outputs"].values():
            if isinstance(output, dict) and "path" in output and "sha256" in output:
                if sha256_file(root / output["path"]) != output["sha256"]:
                    raise RuntimeError(f"Source output hash mismatch: {root / output['path']}")

    aggregate = pd.read_csv(behavior_root / "behavioral_aggregate_v2.csv", dtype={"requested_rank": str}, low_memory=False)
    image_scores = pd.read_csv(behavior_root / "primary_rank_image_scores.csv.gz", dtype={"requested_rank": str}, low_memory=False)
    representation = pd.read_csv(neural_root / "neural_representation_composite_v2.csv", low_memory=False)
    subject_composite = pd.read_csv(neural_root / "neural_subject_composite_v2.csv", low_memory=False)
    subject_roi = pd.read_csv(neural_root / "neural_subject_roi_v2.csv", low_memory=False)
    metadata = load_behavior_metadata(core, project_root)
    efficiency = pd.read_csv(
        project_root / "outputs/paper1_analysis_v2/reproduction_inputs/efficiency_profiles.csv",
        low_memory=False,
    )
    dependence = dependence_map(core["dependence_blocks"])
    parameter_rows = efficiency[efficiency["model_id"].isin(dependence)].drop_duplicates("model_id")
    parameters = dict(zip(parameter_rows["model_id"], pd.to_numeric(parameter_rows["parameter_count"])))
    if set(parameters) != set(dependence):
        raise ValueError(f"Efficiency parameter coverage mismatch: {set(dependence) - set(parameters)}")

    model_order = sorted(dependence)
    streams = list(config["fail_closed"]["expected_roi_composites"])
    permutation_indices = exact_family_permutation_indices(model_order, core["dependence_blocks"])
    if len(permutation_indices) != int(config["inference"]["exact_family_permutations"]):
        raise ValueError(f"Exact family support is {len(permutation_indices)}")

    axes: list[tuple[str, str, str, str, str]] = []
    grid = config["observed_sensitivity_grid"]
    for dataset in grid["datasets"]:
        for profile in grid["preprocessing_profiles"]:
            for weighting in grid["behavioral_weightings"]:
                for neural_metric in grid["neural_metrics"]:
                    axes.append((dataset, profile, "128", weighting, neural_metric))
    for profile in grid["preprocessing_profiles"]:
        for rank in grid["requested_ranks"]:
            axes.append((grid["rank_sensitivity_dataset"], profile, str(rank), "fixation_weighted", "raw_pearson_r"))
    axes = list(dict.fromkeys(axes))

    representation_axes: list[pd.DataFrame] = []
    model_axes: list[pd.DataFrame] = []
    association_results: list[pd.DataFrame] = []
    axis_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for dataset, profile, rank, weighting, neural_metric in axes:
        axis_name = analysis_id(dataset, profile, rank, weighting, neural_metric)
        behavior = behavior_representation_scores(
            aggregate,
            dataset=dataset,
            condition=config["freeview_conditions"][dataset],
            profile=profile,
            requested_rank=rank,
            weighting=weighting,
            metadata=metadata,
        )
        neural = neural_representation_axis(
            representation, subject_roi, profile=profile, neural_metric=neural_metric
        )
        rep_axis, model_axis = assemble_axis(
            behavior, neural, axis_id=axis_name, dependence=dependence, parameters=parameters
        )
        representation_axes.append(rep_axis)
        model_axes.append(model_axis)
        axis_cache[axis_name] = (rep_axis, model_axis)
        association_results.append(
            exact_model_results(
                model_axis,
                permutations=permutation_indices,
                model_order=model_order,
                streams=streams,
                null_root=null_root,
            )
        )
        print(f"OBSERVED axis={axis_name}", flush=True)

    associations = pd.concat(association_results, ignore_index=True)
    associations = fdr_within(associations, ["analysis_id", "analysis_level"], "p_value_two_sided", "q_value_bh")

    layer_results: list[pd.DataFrame] = []
    for dataset, profile in config["layer_permutation_axes"]:
        axis_name = analysis_id(dataset, profile, "128", "fixation_weighted", "raw_pearson_r")
        rep_axis = axis_cache[axis_name][0]
        layer_results.append(
            layer_permutation_results(
                rep_axis,
                model_order=model_order,
                streams=streams,
                replicates=layer_permutations,
                seed=stable_seed(int(config["inference"]["random_seed"]), [axis_name, "layer_null"]),
                null_root=null_root,
            )
        )
    layer_associations = pd.concat(layer_results, ignore_index=True)
    layer_associations = fdr_within(
        layer_associations, ["analysis_id", "analysis_level"], "p_value_two_sided", "q_value_bh"
    )
    inferential_layer_ids = set(layer_associations["analysis_id"])
    descriptive_layers = pd.concat(
        [
            descriptive_layer_results(rep_axis, streams=streams)
            for axis_name, (rep_axis, _) in axis_cache.items()
            if axis_name not in inferential_layer_ids
        ],
        ignore_index=True,
    )
    associations = pd.concat([associations, layer_associations, descriptive_layers], ignore_index=True)

    rep_axes = pd.concat(representation_axes, ignore_index=True)
    mod_axes = pd.concat(model_axes, ignore_index=True)
    primary = config["primary_axis"]
    primary_id = analysis_id(
        primary["dataset"], primary["preprocessing_profile"], primary["requested_rank"],
        primary["behavioral_weighting"], primary["neural_metric"],
    )

    influence_rows: list[dict[str, Any]] = []
    primary_rep, primary_model = axis_cache[primary_id]
    for stream in streams:
        local_model = primary_model[primary_model["roi_composite"] == stream].set_index("model_id").loc[model_order]
        for omitted in model_order:
            keep = local_model.index != omitted
            influence_rows.append(
                {"analysis_id": primary_id, "analysis_level": "model", "region": stream,
                 "deletion_type": "leave_one_model_out", "deleted": omitted,
                 "estimate": spearman(local_model.loc[keep, "behavior_score"], local_model.loc[keep, "neural_score"])}
            )
        for block in core["dependence_blocks"]:
            keep = local_model["dependence_block"] != block
            influence_rows.append(
                {"analysis_id": primary_id, "analysis_level": "model", "region": stream,
                 "deletion_type": "leave_one_family_out", "deleted": block,
                 "estimate": spearman(local_model.loc[keep, "behavior_score"], local_model.loc[keep, "neural_score"])}
            )
        local_rep = primary_rep[primary_rep["roi_composite"] == stream].copy()
        for omitted in model_order:
            keep = local_rep["model_id"] != omitted
            influence_rows.append(
                {"analysis_id": primary_id, "analysis_level": "within_model_layer", "region": stream,
                 "deletion_type": "leave_one_model_out", "deleted": omitted,
                 "estimate": spearman(local_rep.loc[keep, "behavior_centered_within_model"], local_rep.loc[keep, "neural_centered_within_model"])}
            )
        for block in core["dependence_blocks"]:
            keep = local_rep["dependence_block"] != block
            influence_rows.append(
                {"analysis_id": primary_id, "analysis_level": "within_model_layer", "region": stream,
                 "deletion_type": "leave_one_family_out", "deleted": block,
                 "estimate": spearman(local_rep.loc[keep, "behavior_centered_within_model"], local_rep.loc[keep, "neural_centered_within_model"])}
            )
    influence = pd.DataFrame(influence_rows)

    capacity_rows: list[dict[str, Any]] = []
    for stream in streams:
        local = primary_model[primary_model["roi_composite"] == stream].set_index("model_id").loc[model_order]
        estimate, active = partial_spearman(
            local["behavior_score"].to_numpy(),
            local["neural_score"].to_numpy(),
            local[["log_parameter_count", "behavioral_effective_rank", "neural_pca_rank"]],
        )
        capacity_rows.append(
            {
                "analysis_id": primary_id,
                "region": stream,
                "statistic": "partial_spearman_rank_residual_correlation",
                "estimate": estimate,
                "active_covariates": "|".join(active),
                "models": len(local),
                "role": config["capacity_sensitivity"]["role"],
            }
        )
    capacity = pd.DataFrame(capacity_rows)

    bootstrap_interval_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(config["inference"]["random_seed"]))
    subject_indices = rng.integers(0, 4, size=(bootstrap_replicates, 4), dtype=np.int8)
    subject_index_path = bootstrap_root / "subject_resample_indices.npy"
    with subject_index_path.open("wb") as handle:
        np.save(handle, subject_indices)

    roi_results: list[pd.DataFrame] = []
    roi_names = list(config["fail_closed"]["expected_individual_rois"])
    for dataset, profile in config["joint_bootstrap_axes"]:
        condition = config["freeview_conditions"][dataset]
        neural_meta = representation[
            (representation["stratum"] == "confirmatory")
            & (representation["preprocessing_profile"] == profile)
            & (representation["roi_composite"] == streams[0])
        ].copy()
        neural_meta["anchor_number"] = neural_meta["anchor"].str.extract(r"(\d+)").astype(int)
        neural_meta = neural_meta.sort_values(["model_id", "anchor_number"])
        representation_order = neural_meta["representation_id"].tolist()
        if neural_meta["model_id"].drop_duplicates().tolist() != model_order:
            raise ValueError("Bootstrap representation order does not follow the frozen model order")
        behavior_boot = behavior_bootstrap_matrices(
            image_scores,
            dataset=dataset,
            condition=condition,
            profile=profile,
            representation_order=representation_order,
            replicates=bootstrap_replicates,
            seed=stable_seed(int(config["inference"]["random_seed"]), [dataset, profile, "behavior_bootstrap"]),
        )
        raw_tensor, normalized_tensor = neural_subject_tensor(
            subject_composite,
            profile=profile,
            representation_order=representation_order,
            regions=streams,
            region_column="roi_composite",
            raw_column="neural_raw_pearson_r",
            normalized_column="neural_noise_normalized_score",
        )
        replicate_arrays: dict[str, np.ndarray] = {
            "behavior_fixation_weighted": behavior_boot["fixation_weighted"],
            "behavior_equal_image": behavior_boot["equal_image"],
        }
        for neural_name, tensor in (("raw_pearson_r", raw_tensor), ("noise_normalized_score", normalized_tensor)):
            neural_boot = tensor[subject_indices].mean(axis=1)
            for weighting, behavior_values in (
                ("fixation_weighted", behavior_boot["fixation_weighted"]),
                ("equal_image", behavior_boot["equal_image"]),
            ):
                model_rho, layer_rho = joint_correlations(behavior_values, neural_boot)
                point_axis_id = analysis_id(dataset, profile, "128", weighting, neural_name)
                point_rep = axis_cache[point_axis_id][0].copy()
                point_rep["anchor_number"] = point_rep["anchor"].astype(str).str.extract(r"(\d+)").astype(int)
                point_behavior = (
                    point_rep.drop_duplicates(["model_id", "representation_id"])
                    .sort_values(["model_id", "anchor_number"])["behavior_score"]
                    .to_numpy(np.float64)[None, :]
                )
                point_neural = tensor.mean(axis=0)[None, :, :]
                point_model_rho, point_layer_rho = joint_correlations(point_behavior, point_neural)
                replicate_arrays[f"model__{weighting}__{neural_name}"] = model_rho
                replicate_arrays[f"layer__{weighting}__{neural_name}"] = layer_rho
                for level, matrix in (("model", model_rho), ("within_model_layer", layer_rho)):
                    for region_index, region in enumerate(streams):
                        low, high = np.quantile(matrix[:, region_index], [0.025, 0.975])
                        bootstrap_interval_rows.append(
                            {
                                "dataset": dataset, "preprocessing_profile": profile,
                                "behavioral_weighting": weighting, "neural_metric": neural_name,
                                "analysis_level": level, "region_level": "roi_composite", "region": region,
                                "analysis_id": point_axis_id,
                                "estimate": float(
                                    (point_model_rho if level == "model" else point_layer_rho)[0, region_index]
                                ),
                                "bootstrap_replicates": bootstrap_replicates,
                                "ci_low": float(low), "ci_high": float(high),
                                "bootstrap_unit": "paired_behavior_images_x_neural_subjects",
                            }
                        )

        if [dataset, profile] in config["individual_roi_axes"]:
            raw_roi, normalized_roi = neural_subject_tensor(
                subject_roi,
                profile=profile,
                representation_order=representation_order,
                regions=roi_names,
                region_column="roi",
                raw_column="mean_raw_pearson_r",
                normalized_column="mean_noise_normalized_score",
            )
            for neural_name, tensor in (("raw_pearson_r", raw_roi), ("noise_normalized_score", normalized_roi)):
                neural_boot = tensor[subject_indices].mean(axis=1)
                for weighting, behavior_values in (
                    ("fixation_weighted", behavior_boot["fixation_weighted"]),
                    ("equal_image", behavior_boot["equal_image"]),
                ):
                    model_rho, layer_rho = joint_correlations(behavior_values, neural_boot)
                    point_axis_id = analysis_id(dataset, profile, "128", weighting, neural_name)
                    point_rep = axis_cache[point_axis_id][0].copy()
                    point_rep["anchor_number"] = point_rep["anchor"].astype(str).str.extract(r"(\d+)").astype(int)
                    point_behavior = (
                        point_rep.drop_duplicates(["model_id", "representation_id"])
                        .sort_values(["model_id", "anchor_number"])["behavior_score"]
                        .to_numpy(np.float64)[None, :]
                    )
                    point_neural = tensor.mean(axis=0)[None, :, :]
                    point_model_rho, point_layer_rho = joint_correlations(point_behavior, point_neural)
                    replicate_arrays[f"roi_model__{weighting}__{neural_name}"] = model_rho
                    replicate_arrays[f"roi_layer__{weighting}__{neural_name}"] = layer_rho
                    for level, matrix in (("model", model_rho), ("within_model_layer", layer_rho)):
                        for region_index, region in enumerate(roi_names):
                            low, high = np.quantile(matrix[:, region_index], [0.025, 0.975])
                            bootstrap_interval_rows.append(
                                {
                                    "dataset": dataset, "preprocessing_profile": profile,
                                    "behavioral_weighting": weighting, "neural_metric": neural_name,
                                    "analysis_level": level, "region_level": "individual_roi", "region": region,
                                    "analysis_id": point_axis_id,
                                    "estimate": float(
                                        (point_model_rho if level == "model" else point_layer_rho)[0, region_index]
                                    ),
                                    "bootstrap_replicates": bootstrap_replicates,
                                    "ci_low": float(low), "ci_high": float(high),
                                    "bootstrap_unit": "paired_behavior_images_x_neural_subjects",
                                }
                            )

            # Observed individual-ROI family-null results for the raw primary score.
            behavior_point = behavior_representation_scores(
                aggregate, dataset=dataset, condition=condition, profile=profile,
                requested_rank="128", weighting="fixation_weighted", metadata=metadata,
            )
            roi_subject_means = (
                subject_roi[
                    (subject_roi["stratum"] == "confirmatory")
                    & (subject_roi["preprocessing_profile"] == profile)
                ]
                .groupby(["model_id", "representation_id", "anchor", "layer", "roi"], as_index=False)
                .agg(neural_score=("mean_raw_pearson_r", "mean"))
            )
            joined = behavior_point.merge(
                roi_subject_means,
                on=["model_id", "representation_id", "layer"],
                how="inner",
                validate="one_to_many",
            )
            roi_axis_id = analysis_id(dataset, profile, "128", "fixation_weighted", "raw_pearson_r")
            joined["behavior_centered_within_model"] = (
                joined["behavior_score"] - joined.groupby(["model_id", "roi"])["behavior_score"].transform("mean")
            )
            joined["neural_centered_within_model"] = (
                joined["neural_score"] - joined.groupby(["model_id", "roi"])["neural_score"].transform("mean")
            )
            joined["anchor_number"] = joined["anchor"].astype(str).str.extract(r"(\d+)").astype(int)
            behavior_layer_base = (
                joined.drop_duplicates(["model_id", "representation_id"])
                .sort_values(["model_id", "anchor_number"])["behavior_centered_within_model"]
                .to_numpy(np.float64)
                .reshape(len(model_order), 4)
            )
            layer_rng = np.random.default_rng(
                stable_seed(int(config["inference"]["random_seed"]), [roi_axis_id, "roi_layer_null"])
            )
            roi_local_permutations = np.argsort(
                layer_rng.random((layer_permutations, len(model_order), 4)), axis=2
            )
            permuted_behavior_layers = np.take_along_axis(
                np.broadcast_to(behavior_layer_base, roi_local_permutations.shape),
                roi_local_permutations,
                axis=2,
            ).reshape(layer_permutations, -1)
            rows = []
            null_payload: dict[str, np.ndarray] = {}
            for roi in roi_names:
                local = joined[joined["roi"] == roi]
                model_local = local.groupby("model_id", as_index=False).agg(
                    behavior_score=("behavior_score", "mean"), neural_score=("neural_score", "mean")
                ).set_index("model_id").loc[model_order]
                observed = spearman(model_local["behavior_score"], model_local["neural_score"])
                permuted_behavior = model_local["behavior_score"].to_numpy()[permutation_indices]
                neural_values = model_local["neural_score"].to_numpy()
                null = rowwise_spearman(permuted_behavior, np.broadcast_to(neural_values, permuted_behavior.shape))
                p = float(np.mean(np.abs(null) >= abs(observed) - 1e-15))
                rows.append(
                    {"analysis_id": roi_axis_id, "analysis_level": "model", "region": roi,
                     "statistic": "spearman_rho", "estimate": observed,
                     "null": "exact_within_dependence_block_model_permutation",
                     "null_support": len(null), "p_value_two_sided": p}
                )
                null_payload[roi] = null
                local_layer = local.sort_values(["model_id", "anchor_number"])
                neural_layer_values = local_layer["neural_centered_within_model"].to_numpy(np.float64)
                layer_observed = spearman(behavior_layer_base.reshape(-1), neural_layer_values)
                layer_null = rowwise_spearman(
                    permuted_behavior_layers,
                    np.broadcast_to(neural_layer_values, permuted_behavior_layers.shape),
                )
                layer_p = float(
                    (1 + np.sum(np.abs(layer_null) >= abs(layer_observed) - 1e-15))
                    / (layer_permutations + 1)
                )
                rows.append(
                    {"analysis_id": roi_axis_id, "analysis_level": "within_model_layer", "region": roi,
                     "statistic": "spearman_rho_on_within_model_centered_anchors",
                     "estimate": layer_observed, "null": "independent_anchor_label_permutation_within_model",
                     "null_support": layer_permutations, "p_value_two_sided": layer_p}
                )
                null_payload[f"layer__{roi}"] = layer_null
            roi_frame = pd.DataFrame(rows)
            roi_frame = fdr_within(
                roi_frame, ["analysis_id", "analysis_level"], "p_value_two_sided", "q_value_bh"
            )
            roi_results.append(roi_frame)
            with (null_root / f"{roi_axis_id}__individual_roi.npz").open("wb") as handle:
                np.savez_compressed(handle, **null_payload)

        replicate_path = bootstrap_root / f"{dataset}__{profile}.npz"
        with replicate_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                representation_ids=np.asarray(representation_order),
                regions=np.asarray(streams),
                individual_rois=np.asarray(roi_names),
                **replicate_arrays,
            )
        print(f"BOOTSTRAP axis={dataset}/{profile} replicates={bootstrap_replicates}", flush=True)

    bootstrap_intervals = pd.DataFrame(bootstrap_interval_rows)
    individual_roi = pd.concat(roi_results, ignore_index=True)

    outputs = {
        "representation_axis_scores": rep_axes,
        "model_axis_scores": mod_axes,
        "association_results": associations,
        "joint_bootstrap_intervals": bootstrap_intervals,
        "individual_roi_results": individual_roi,
        "influence_diagnostics": influence,
        "capacity_sensitivity": capacity,
    }
    output_manifest: dict[str, Any] = {}
    for name, frame in outputs.items():
        path = output_root / f"{name}.csv"
        atomic_csv(frame, path)
        output_manifest[name] = {"path": path.name, "rows": len(frame), "sha256": sha256_file(path)}

    replicate_files = []
    for path in sorted(list(null_root.glob("*.npz")) + list(bootstrap_root.glob("*.npz")) + [subject_index_path]):
        replicate_files.append(
            {"path": str(path.relative_to(output_root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if run_kind == "frozen" else "diagnostic_complete",
        "run_kind": run_kind,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "core_contract_sha256": sha256_file(core_path),
        "historical_cross_axis_used_as_input": False,
        "primary_analysis_id": primary_id,
        "observed_axes": len(axes),
        "exact_family_permutation_support": len(permutation_indices),
        "layer_anchor_permutation_replicates": layer_permutations,
        "joint_image_subject_bootstrap_replicates": bootstrap_replicates,
        "outputs": output_manifest,
        "replicate_files": replicate_files,
        "inference_separation": {
            "finite_panel": "observed Spearman association among the fixed 15-model or 60-representation panel",
            "family_null": "exact within-lineage ordering null; not evidence for or against between-family ordering",
            "human_sample": "paired behavioral-image and neural-subject bootstrap",
            "influence": "leave-one-model and leave-one-dependence-block deletion",
        },
    }
    atomic_json(manifest, output_root / "manifest.json")
    print(f"PAPER1_CROSS_AXIS_V2_{'PASS' if run_kind == 'frozen' else 'DIAGNOSTIC_PASS'}")
    print(f"manifest={output_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
