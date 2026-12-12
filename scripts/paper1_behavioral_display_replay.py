#!/usr/bin/env python3
"""Regenerate selected-image fixation densities for Paper 1 display.

This is a bounded display replay.  It uses the frozen primary rank and frozen
hyperparameters, refits only the corresponding final PCA/readout on the
original training roles, and refuses to export maps unless held-out image-level
information gain reproduces the controlling frozen table.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


ANALYSIS_BUNDLE_ID = "c6ff4565906b3d15eb454daead97efeac54c2aa548b06817ad2dd031360abb75"
FREEZE_MANIFEST_SHA256 = "13de28c29224e8c0a7bd444ac5b55ab2175b531b6002b84595e37a8b4ad9a928"
MODEL_ID = "vit_small_patch14_dinov2"
PROFILE = "canonical_letterbox_14x14"
SELECTED_IMAGE_ID = "000000104326"
PRIMARY_RANK = 128
PROFILE_LAYERS = ("blocks.2", "blocks.5", "blocks.8", "blocks.11")
LAYERS = PROFILE_LAYERS
CONDITIONS = ("coco_freeview__full", "coco_search__full")
SEARCH_GROUP = "target_present::oven"
REPRESENTATIONS = {
    "blocks.2": "p1.vit_small_patch14_dinov2.canonical.a1",
    "blocks.5": "p1.vit_small_patch14_dinov2.canonical.a2",
    "blocks.8": "p1.vit_small_patch14_dinov2.canonical.a3",
    "blocks.11": "p1.vit_small_patch14_dinov2.canonical.a4",
}
EXPECTED_FROZEN_ROWS = {
    "coco_freeview__full": 623,
    "coco_search__full": 668,
}
CLAIM_EXAMPLE_COUNT = 10
CLAIM_EXAMPLE_EXPECTED = (
    (1, "000000246928", "chair", 0.493782612),
    (2, "000000022158", "microwave", 0.518839410),
    (3, "000000473849", "sink", 0.613383572),
    (4, "000000079634", "bottle", 0.715358092),
    (5, "000000096183", "oven", 0.717203024),
    (6, "000000158222", "laptop", 0.731330573),
    (7, "000000374782", "keyboard", 0.740811280),
    (8, "000000394180", "mouse", 0.840852149),
    (9, "000000511430", "tv", 0.959897048),
    (10, "000000491856", "chair", 1.007514081),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--artifact-dir",
        default=(
            "outputs/paper1_publication_v1/behavioral_linear_fixation/external/"
            "coco/vit_small_patch14_dinov2/canonical_letterbox_14x14"
        ),
    )
    parser.add_argument(
        "--freeze-manifest",
        default="outputs/paper1_analysis_v2/freeze/manifest.json",
    )
    parser.add_argument("--behavioral-aggregate", default=None)
    parser.add_argument("--frozen-image-scores", default=None)
    parser.add_argument(
        "--output-npz",
        default="outputs/paper1_figure_assets_v1/paper1_behavioral_display_replay.npz",
    )
    parser.add_argument(
        "--output-json",
        default="outputs/paper1_figure_assets_v1/paper1_behavioral_display_replay.json",
    )
    parser.add_argument("--maximum-image-ig-error", type=float, default=0.00005)
    parser.add_argument(
        "--image-set",
        choices=("single", "claim_top10"),
        default="single",
        help="Export the original single example or the ten claim-representative examples.",
    )
    parser.add_argument("--contract-only", action="store_true")
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded_file(project_root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.resolve().relative_to(project_root).as_posix(),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_frozen_file(
    project_root: Path,
    freeze: Mapping[str, Any],
    component: str,
    relative_path: str,
    *,
    explicit_path: Path | None = None,
) -> Path:
    component_record = freeze["canonical_components"][component]
    records = {str(item["path"]): item for item in component_record["files"]}
    if relative_path not in records:
        raise RuntimeError(f"Frozen component does not record {relative_path}")
    path = (
        explicit_path
        if explicit_path is not None
        else resolve(project_root, component_record["root"]) / relative_path
    )
    record = records[relative_path]
    if not path.is_file() or int(path.stat().st_size) != int(record["bytes"]):
        raise RuntimeError(f"Frozen file is absent or has changed size: {path}")
    if sha256_file(path) != str(record["sha256"]):
        raise RuntimeError(f"Frozen file content changed: {path}")
    return path


def load_controlling_tables(
    project_root: Path,
    *,
    freeze_path: Path,
    aggregate_override: Path | None,
    image_scores_override: Path | None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, Path, Path]:
    if sha256_file(freeze_path) != FREEZE_MANIFEST_SHA256:
        raise RuntimeError("Controlling Paper 1 freeze manifest content changed")
    freeze = read_json(freeze_path)
    if freeze.get("status") != "complete" or freeze.get("analysis_bundle_id") != ANALYSIS_BUNDLE_ID:
        raise RuntimeError("Controlling Paper 1 analysis bundle identity changed")
    aggregate_path = verify_frozen_file(
        project_root,
        freeze,
        "behavioral",
        "behavioral_aggregate_v2.csv",
        explicit_path=aggregate_override,
    )
    image_path = verify_frozen_file(
        project_root,
        freeze,
        "behavioral",
        "primary_rank_image_scores.csv.gz",
        explicit_path=image_scores_override,
    )
    aggregate = pd.read_csv(aggregate_path, low_memory=False)
    images = pd.read_csv(
        image_path,
        compression="gzip",
        low_memory=False,
        dtype={"image_id": str, "group": str},
    )
    return freeze, aggregate, images, aggregate_path, image_path


def normal_rows(frame: pd.DataFrame) -> pd.Series:
    return frame["control_transform"].fillna("").astype(str).eq("")


def frozen_aggregate_rows(frame: pd.DataFrame, layer: str, condition: str) -> pd.DataFrame:
    selected = frame.loc[
        frame["dataset"].astype(str).eq("coco")
        & frame["model_id"].astype(str).eq(MODEL_ID)
        & frame["preprocessing_profile"].astype(str).eq(PROFILE)
        & frame["representation_id"].astype(str).eq(REPRESENTATIONS[layer])
        & frame["layer"].astype(str).eq(layer)
        & frame["condition"].astype(str).eq(condition)
        & pd.to_numeric(frame["requested_rank"], errors="coerce").eq(PRIMARY_RANK)
        & normal_rows(frame)
    ].copy()
    expected = 1 if condition == "coco_freeview__full" else 2
    if len(selected) != expected:
        raise RuntimeError(
            f"Expected {expected} frozen aggregate rows for {layer} {condition}, found {len(selected)}"
        )
    return selected


def one_setting(rows: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(rows[column], errors="raise").drop_duplicates().tolist()
    if len(values) != 1:
        raise RuntimeError(f"Frozen {column} is not unique: {values}")
    return float(values[0])


def frozen_settings(aggregate: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    settings: dict[str, dict[str, dict[str, float]]] = {}
    for layer in LAYERS:
        settings[layer] = {}
        for condition in CONDITIONS:
            rows = frozen_aggregate_rows(aggregate, layer, condition)
            realized = one_setting(rows, "realized_rank")
            if realized != PRIMARY_RANK:
                raise RuntimeError(f"Frozen realized rank changed for {layer} {condition}")
            settings[layer][condition] = {
                "alpha": one_setting(rows, "alpha"),
                "blur_sigma": one_setting(rows, "blur_sigma"),
                "prior_sigma": one_setting(rows, "prior_sigma"),
                "prior_uniform_floor": one_setting(rows, "prior_uniform_floor"),
            }
    return settings


def frozen_profile_vector(
    aggregate: pd.DataFrame,
    condition: str,
) -> np.ndarray:
    values: list[float] = []
    for layer in PROFILE_LAYERS:
        rows = frozen_aggregate_rows(aggregate, layer, condition)
        if condition == "coco_search__full":
            rows = rows.loc[rows["result_group"].astype(str).eq("target_present")]
        if len(rows) != 1:
            raise RuntimeError(
                f"Expected one aggregate profile value for {layer} {condition}, found {len(rows)}"
            )
        values.append(float(rows.iloc[0]["information_gain_bits_per_fixation"]))
    vector = np.asarray(values, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise RuntimeError(f"Aggregate profile contains non-finite values for {condition}")
    return vector


def _has_target_box(value: Any) -> bool:
    try:
        box = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return False
    if not isinstance(box, list) or len(box) != 4:
        return False
    try:
        numbers = np.asarray(box, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(numbers).all() and numbers[2] > 0.0 and numbers[3] > 0.0)


def observation_coverage(
    project_root: Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, int], dict[tuple[str, str], dict[str, Any]]]:
    """Recover the observer and target-box eligibility used for display selection."""

    dataset = config["datasets"]["coco"]
    common = [
        "image_id",
        "outer_role",
        "subject_id",
        "correct",
    ]
    free = pd.read_csv(
        resolve(project_root, dataset["freeview_observations"]),
        usecols=common,
        dtype={"image_id": str, "subject_id": str},
        low_memory=False,
    )
    search = pd.read_csv(
        resolve(project_root, dataset["search_observations"]),
        usecols=common + ["target_category", "target_status", "bbox"],
        dtype={"image_id": str, "subject_id": str, "target_category": str},
        low_memory=False,
    )
    for frame in (free, search):
        keep = frame["outer_role"].astype(str).eq("test")
        if bool(dataset["correct_only"]):
            keep &= ~pd.to_numeric(frame["correct"], errors="coerce").eq(0)
        frame.drop(index=frame.index[~keep], inplace=True)

    free_counts = {
        str(image_id): int(count)
        for image_id, count in free.groupby("image_id")["subject_id"].nunique().items()
    }
    search = search.loc[search["target_status"].astype(str).eq("target_present")].copy()
    search_records: dict[tuple[str, str], dict[str, Any]] = {}
    for (image_id, category), frame in search.groupby(
        ["image_id", "target_category"], sort=True
    ):
        search_records[(str(image_id), str(category))] = {
            "observers": int(frame["subject_id"].nunique()),
            "target_box_present": bool(frame["bbox"].map(_has_target_box).all()),
        }
    return free_counts, search_records


def derive_claim_examples(
    project_root: Path,
    config: Mapping[str, Any],
    aggregate: pd.DataFrame,
    frozen_images: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select ten held-out images whose two task profiles match the mean claim."""

    free_tables: dict[str, pd.DataFrame] = {}
    search_tables: dict[str, pd.DataFrame] = {}
    for layer in PROFILE_LAYERS:
        free = frozen_image_rows(frozen_images, layer, "coco_freeview__full")
        if free.duplicated(["image_id"]).any():
            raise RuntimeError(f"Free-viewing profile repeats images for {layer}")
        free_tables[layer] = free.set_index("image_id")
        search = frozen_image_rows(frozen_images, layer, "coco_search__full")
        search = search.loc[search["target_status"].astype(str).eq("target_present")]
        if len(search) != 332 or search.duplicated(["image_id", "target_category"]).any():
            raise RuntimeError(f"Target-present matched-pair universe changed for {layer}")
        search_tables[layer] = search.set_index(["image_id", "target_category"])

    pair_index = list(search_tables[PROFILE_LAYERS[0]].index)
    if len(pair_index) != 332:
        raise RuntimeError(f"Expected 332 target-present matched pairs, found {len(pair_index)}")
    for layer in PROFILE_LAYERS[1:]:
        if set(search_tables[layer].index) != set(pair_index):
            raise RuntimeError(f"Matched-pair membership changed across layers at {layer}")

    free_scores = np.empty((len(pair_index), len(PROFILE_LAYERS)), dtype=np.float64)
    search_scores = np.empty_like(free_scores)
    free_fixations = np.empty(len(pair_index), dtype=np.int64)
    search_fixations = np.empty(len(pair_index), dtype=np.int64)
    for row_index, (image_id, category) in enumerate(pair_index):
        for layer_index, layer in enumerate(PROFILE_LAYERS):
            free_row = free_tables[layer].loc[str(image_id)]
            search_row = search_tables[layer].loc[(str(image_id), str(category))]
            free_scores[row_index, layer_index] = float(
                free_row["information_gain_bits_per_fixation"]
            )
            search_scores[row_index, layer_index] = float(
                search_row["information_gain_bits_per_fixation"]
            )
            if layer_index == 0:
                free_fixations[row_index] = int(free_row["fixation_count"])
                search_fixations[row_index] = int(search_row["fixation_count"])
            elif (
                int(free_row["fixation_count"]) != int(free_fixations[row_index])
                or int(search_row["fixation_count"]) != int(search_fixations[row_index])
            ):
                raise RuntimeError("Fixation counts changed across the four profile layers")

    free_centered = free_scores - free_scores.mean(axis=1, keepdims=True)
    search_centered = search_scores - search_scores.mean(axis=1, keepdims=True)
    coordinate_variance = np.concatenate(
        [free_centered.var(axis=0, ddof=0), search_centered.var(axis=0, ddof=0)]
    )
    if np.any(coordinate_variance <= 0.0) or not np.isfinite(coordinate_variance).all():
        raise RuntimeError("Matched-image profile variance is invalid")
    aggregate_free = frozen_profile_vector(aggregate, "coco_freeview__full")
    aggregate_search = frozen_profile_vector(aggregate, "coco_search__full")
    aggregate_centered = np.concatenate(
        [aggregate_free - aggregate_free.mean(), aggregate_search - aggregate_search.mean()]
    )
    standardized_distance = np.sqrt(
        np.sum(
            (
                np.concatenate([free_centered, search_centered], axis=1)
                - aggregate_centered[None, :]
            )
            ** 2
            / coordinate_variance[None, :],
            axis=1,
        )
        / float(len(PROFILE_LAYERS))
    )

    free_observers, search_coverage = observation_coverage(project_root, config)
    candidates: list[dict[str, Any]] = []
    for index, (image_id, category) in enumerate(pair_index):
        image_id = str(image_id)
        category = str(category)
        coverage = search_coverage.get((image_id, category), {})
        free_profile = free_scores[index]
        search_profile = search_scores[index]
        eligible = (
            int(free_observers.get(image_id, 0)) == 10
            and int(coverage.get("observers", 0)) == 10
            and bool(coverage.get("target_box_present", False))
            and int(free_fixations[index]) >= 115
            and int(search_fixations[index]) >= 18
            and bool(
                free_profile[2] > free_profile[1] > free_profile[3] > free_profile[0]
            )
            and bool(
                search_profile[3] > search_profile[2] > search_profile[1] > search_profile[0]
            )
        )
        if not eligible:
            continue
        candidates.append(
            {
                "image_id": image_id,
                "target_category": category,
                "target_status": "target_present",
                "outer_role": "test",
                "freeview_group": "freeview",
                "search_group": f"target_present::{category}",
                "freeview_observers": 10,
                "search_observers": 10,
                "freeview_fixations": int(free_fixations[index]),
                "search_fixations": int(search_fixations[index]),
                "freeview_four_depth_ig": [float(value) for value in free_profile],
                "search_four_depth_ig": [float(value) for value in search_profile],
                "profile_distance": float(standardized_distance[index]),
            }
        )
    candidates.sort(
        key=lambda item: (
            float(item["profile_distance"]),
            str(item["image_id"]),
            str(item["target_category"]),
        )
    )
    selected = candidates[:CLAIM_EXAMPLE_COUNT]
    if len(selected) != CLAIM_EXAMPLE_COUNT:
        raise RuntimeError(f"Only {len(selected)} eligible claim examples were found")
    for record, expected in zip(selected, CLAIM_EXAMPLE_EXPECTED, strict=True):
        panel_index, image_id, category, distance = expected
        record["panel_index"] = int(panel_index)
        if (
            str(record["image_id"]) != image_id
            or str(record["target_category"]) != category
            or abs(float(record["profile_distance"]) - float(distance)) > 2e-6
        ):
            raise RuntimeError(
                "Claim-example selection changed: "
                f"observed={record['image_id']} {record['target_category']} "
                f"{record['profile_distance']:.9f}, expected={image_id} {category} {distance:.9f}"
            )

    audit = {
        "selection_role": "post_hoc_publication_display_only",
        "matched_target_present_pairs": int(len(pair_index)),
        "eligible_pairs_after_coverage_profile_and_fixation_rules": int(len(candidates)),
        "selected_pairs": CLAIM_EXAMPLE_COUNT,
        "observer_rule": "exactly 10 recorded observers in each task",
        "minimum_post_initial_fixations": {"free_viewing": 115, "target_search": 18},
        "target_box_required": True,
        "profile_rule": {
            "free_viewing": "blocks.8 > blocks.5 > blocks.11 > blocks.2",
            "target_search": "blocks.11 > blocks.8 > blocks.5 > blocks.2",
        },
        "ranking_rule": (
            "ascending standardized Euclidean distance between each image's "
            "within-task-centered four-depth profiles and the corresponding "
            "frozen aggregate profiles; each coordinate is scaled by its "
            "population variance across all 332 matched target-present pairs"
        ),
        "test_image_scores_used_for_display_selection": True,
        "test_images_used_for_model_fitting": False,
    }
    return selected, audit


def frozen_image_rows(frame: pd.DataFrame, layer: str, condition: str) -> pd.DataFrame:
    selected = frame.loc[
        frame["dataset"].astype(str).eq("coco")
        & frame["model_id"].astype(str).eq(MODEL_ID)
        & frame["preprocessing_profile"].astype(str).eq(PROFILE)
        & frame["representation_id"].astype(str).eq(REPRESENTATIONS[layer])
        & frame["layer"].astype(str).eq(layer)
        & frame["condition"].astype(str).eq(condition)
        & pd.to_numeric(frame["requested_rank"], errors="coerce").eq(PRIMARY_RANK)
        & normal_rows(frame)
    ].copy()
    expected = EXPECTED_FROZEN_ROWS[condition]
    if len(selected) != expected:
        raise RuntimeError(
            f"Expected {expected} frozen image rows for {layer} {condition}, found {len(selected)}"
        )
    if selected.duplicated(["image_id", "group"]).any():
        raise RuntimeError(f"Frozen image rows repeat image/group keys for {layer} {condition}")
    return selected


def verify_export_row(project_root: Path) -> dict[str, str]:
    import csv

    campaign_path = resolve(
        project_root,
        "outputs/paper1_publication_v1/preflight/behavioral_v1_jobs/campaign_manifest.json",
    )
    campaign = read_json(campaign_path)
    table = resolve(
        project_root,
        "outputs/paper1_publication_v1/preflight/behavioral_v1_jobs/behavioral_v1_exports.csv",
    )
    table_relative = table.relative_to(project_root).as_posix()
    if sha256_file(table) != str(campaign["tables"][table_relative]):
        raise RuntimeError("Original behavioral export table changed")
    for relative, expected in (
        ("configs/paper1_behavioral_linear_fixation_v1.yaml", campaign["config_sha256"]),
        ("configs/paper1_representation_contract.yaml", campaign["representation_contract_sha256"]),
    ):
        if sha256_file(resolve(project_root, relative)) != str(expected):
            raise RuntimeError(f"Frozen behavioral campaign input changed: {relative}")
    with table.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = rows[64]
    expected = {
        "export_index": "64",
        "dataset": "coco",
        "model_id": MODEL_ID,
        "runtime_model_id": MODEL_ID,
        "preprocessing_profile": PROFILE,
        "layers": "blocks.11|blocks.2|blocks.5|blocks.8",
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise RuntimeError(f"Original DINOv2 export row changed at {key}: {row.get(key)!r}")
    return row


def configure_imports(project_root: Path) -> dict[str, Any]:
    for path in (project_root, project_root / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from hma.behavioral.linear_fixation import (  # type: ignore
        evaluate_readout,
        fit_readout,
        fit_spatial_channel_pca,
        fit_spatial_prior,
        predict_density,
        transform_features_to_pca_cache,
    )
    from hma.external.artifacts import load_external_features_to_memmaps  # type: ignore
    from hma.representations import load_representation_contract, model_image_geometry  # type: ignore
    from scripts.run_paper1_behavioral_linear_fixation_v1 import (  # type: ignore
        load_condition_samples,
        pca_metadata,
    )

    return {
        "evaluate_readout": evaluate_readout,
        "fit_readout": fit_readout,
        "fit_spatial_channel_pca": fit_spatial_channel_pca,
        "fit_spatial_prior": fit_spatial_prior,
        "predict_density": predict_density,
        "transform_features_to_pca_cache": transform_features_to_pca_cache,
        "load_external_features_to_memmaps": load_external_features_to_memmaps,
        "load_representation_contract": load_representation_contract,
        "model_image_geometry": model_image_geometry,
        "load_condition_samples": load_condition_samples,
        "pca_metadata": pca_metadata,
    }


def selected_sample(
    samples: Sequence[Any],
    condition: str,
    spec: Mapping[str, Any],
) -> Any:
    image_id = str(spec["image_id"])
    expected_group = (
        str(spec["search_group"])
        if condition == "coco_search__full"
        else str(spec["freeview_group"])
    )
    selected = [
        sample
        for sample in samples
        if str(sample.image_id) == image_id and str(sample.group) == expected_group
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one selected sample for {image_id} {condition}, found {len(selected)}"
        )
    sample = selected[0]
    if str(sample.outer_role) != "test":
        raise RuntimeError(f"Selected display image {image_id} is not held out for {condition}")
    if not sample.observer_counts:
        raise RuntimeError(f"Selected display image has no contributing observers: {image_id} {condition}")
    return sample


def compare_image_scores(
    frozen: pd.DataFrame,
    replayed: Sequence[Mapping[str, Any]],
    *,
    tolerance: float,
    layer: str,
    condition: str,
    selected_specs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    frozen_by_key = {
        (str(row.image_id), str(row.group)): row
        for row in frozen.itertuples(index=False)
    }
    replay_by_key = {
        (str(row["image_id"]), str(row["group"])): row
        for row in replayed
    }
    if set(frozen_by_key) != set(replay_by_key):
        missing = sorted(set(frozen_by_key) - set(replay_by_key))[:5]
        extra = sorted(set(replay_by_key) - set(frozen_by_key))[:5]
        raise RuntimeError(
            f"Held-out image/group keys changed for {layer} {condition}; missing={missing}, extra={extra}"
        )
    differences = []
    selected_keys = {
        (
            str(spec["image_id"]),
            str(spec["search_group"] if condition == "coco_search__full" else spec["freeview_group"]),
        ): int(spec["panel_index"])
        for spec in selected_specs
    }
    selected_records: list[dict[str, Any]] = []
    for key in sorted(frozen_by_key):
        old = frozen_by_key[key]
        new = replay_by_key[key]
        if int(old.fixation_count) != int(new["fixation_count"]):
            raise RuntimeError(f"Fixation count changed for {layer} {condition} {key}")
        expected = float(old.information_gain_bits_per_fixation)
        observed = float(new["information_gain_bits_per_fixation"])
        difference = observed - expected
        differences.append(difference)
        if key in selected_keys:
            selected_records.append({
                "panel_index": selected_keys[key],
                "image_id": key[0],
                "group": key[1],
                "frozen_information_gain_bits_per_fixation": expected,
                "replayed_information_gain_bits_per_fixation": observed,
                "absolute_error": abs(difference),
                "fixations": int(new["fixation_count"]),
            })
    values = np.asarray(differences, dtype=np.float64)
    maximum = float(np.max(np.abs(values)))
    if maximum > float(tolerance):
        raise RuntimeError(
            f"Display replay differs from frozen image-level IG for {layer} {condition}: "
            f"maximum error {maximum} > {tolerance}"
        )
    if len(selected_records) != len(selected_specs):
        raise RuntimeError(
            f"Only {len(selected_records)} of {len(selected_specs)} selected display images "
            f"were present in replay validation for {condition}"
        )
    selected_records.sort(key=lambda item: int(item["panel_index"]))
    result = {
        "rows": int(values.size),
        "maximum_absolute_image_ig_error": maximum,
        "mean_absolute_image_ig_error": float(np.mean(np.abs(values))),
        "root_mean_squared_image_ig_error": float(np.sqrt(np.mean(values**2))),
        "maximum_allowed_absolute_image_ig_error": float(tolerance),
        "selected_images": selected_records,
    }
    if len(selected_records) == 1:
        result["selected_image"] = selected_records[0]
    return result


def ensure_density(values: np.ndarray, label: str) -> np.ndarray:
    density = np.asarray(values, dtype=np.float64)
    if density.shape != (64, 64) or not np.isfinite(density).all() or np.any(density <= 0.0):
        raise RuntimeError(f"Invalid probability density for {label}")
    total = float(density.sum())
    if abs(total - 1.0) > 1e-10:
        raise RuntimeError(f"Probability density is not normalized for {label}: {total}")
    return density.astype(np.float32)


def write_outputs(
    project_root: Path,
    output_npz: Path,
    output_json: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    *,
    replace: bool,
) -> None:
    for path in (output_npz, output_json):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not replace:
            raise FileExistsError(f"Refusing to overwrite completed display replay: {path}")
    token = f"{os.getpid()}_{int(time.time())}"
    temporary_npz = output_npz.parent / f".{output_npz.name}.{token}.tmp.npz"
    temporary_json = output_json.parent / f".{output_json.name}.{token}.tmp"
    try:
        np.savez_compressed(temporary_npz, **arrays)
        temporary_json.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_npz, output_npz)
        os.replace(temporary_json, output_json)
    finally:
        temporary_npz.unlink(missing_ok=True)
        temporary_json.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.expanduser().resolve()
    if not (project_root / "src" / "hma").is_dir():
        raise RuntimeError(f"Not a Paper 1 project root: {project_root}")
    started = time.perf_counter()
    freeze_path = resolve(project_root, args.freeze_manifest)
    aggregate_override = (
        resolve(project_root, args.behavioral_aggregate)
        if args.behavioral_aggregate is not None
        else None
    )
    image_scores_override = (
        resolve(project_root, args.frozen_image_scores)
        if args.frozen_image_scores is not None
        else None
    )
    freeze, aggregate, frozen_images, aggregate_path, image_scores_path = (
        load_controlling_tables(
            project_root,
            freeze_path=freeze_path,
            aggregate_override=aggregate_override,
            image_scores_override=image_scores_override,
        )
    )
    settings = frozen_settings(aggregate)
    export_row = verify_export_row(project_root)
    config_path = resolve(project_root, "configs/paper1_behavioral_linear_fixation_v1.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.image_set == "claim_top10":
        selected_specs, selection_audit = derive_claim_examples(
            project_root,
            config,
            aggregate,
            frozen_images,
        )
    else:
        representative_path = resolve(
            project_root,
            "outputs/paper1_preliminary_subfigures_local_v1/representative_image_selection.json",
        )
        if representative_path.is_file():
            representative = read_json(representative_path)
            if str(representative.get("image_id")) != SELECTED_IMAGE_ID:
                raise RuntimeError("Selected behavioral example changed")
        selected_specs = [
            {
                "panel_index": 1,
                "image_id": SELECTED_IMAGE_ID,
                "outer_role": "test",
                "freeview_group": "freeview",
                "search_group": SEARCH_GROUP,
                "target_category": "oven",
                "target_status": "target_present",
                "freeview_observers": 10,
                "search_observers": 10,
            }
        ]
        selection_audit = {
            "selection_role": "original_provisional_layout_example",
            "test_image_scores_used_for_display_selection": False,
            "test_images_used_for_model_fitting": False,
        }
    if args.contract_only:
        print("PAPER1_BEHAVIORAL_DISPLAY_REPLAY_CONTRACT_PASS")
        print(
            json.dumps(
                {
                    "export_index": 64,
                    "image_set": args.image_set,
                    "selected_images": selected_specs,
                    "selection": selection_audit,
                    "layers": LAYERS,
                    "conditions": CONDITIONS,
                    "settings": settings,
                },
                indent=2,
            )
        )
        return 0

    helpers = configure_imports(project_root)
    contract = helpers["load_representation_contract"](config["representation_contract"])
    geometry = helpers["model_image_geometry"](contract, MODEL_ID, profile=PROFILE)
    samples_by_condition = helpers["load_condition_samples"](
        config, dataset="coco", fold=None, geometry=geometry
    )
    for condition in CONDITIONS:
        if condition not in samples_by_condition:
            raise RuntimeError(f"Required behavioral condition is absent: {condition}")
        for spec in selected_specs:
            selected_sample(samples_by_condition[condition], condition, spec)
    final_train_ids = {
        str(sample.image_id)
        for sample in samples_by_condition["coco_freeview__full"]
        if str(sample.outer_role) in {"train", "validation"}
    }
    if not final_train_ids:
        raise RuntimeError("No final PCA training images were found")

    artifact_dir = resolve(project_root, args.artifact_dir)
    if not (artifact_dir / "manifest.json").is_file():
        raise FileNotFoundError(
            f"DINOv2 behavioral feature artifact is absent: {artifact_dir}. "
            "Run the exact original export row 64 before this replay."
        )
    output_npz = resolve(project_root, args.output_npz)
    output_json = resolve(project_root, args.output_json)

    arrays: dict[str, np.ndarray] = {
        "layers": np.asarray(LAYERS),
        "conditions": np.asarray(CONDITIONS),
    }
    if args.image_set == "single":
        arrays["image_id"] = np.asarray(SELECTED_IMAGE_ID)
    else:
        arrays["image_ids"] = np.asarray(
            [str(spec["image_id"]) for spec in selected_specs]
        )
        arrays["panel_indices"] = np.asarray(
            [int(spec["panel_index"]) for spec in selected_specs], dtype=np.int64
        )
        arrays["target_categories"] = np.asarray(
            [str(spec["target_category"]) for spec in selected_specs]
        )
    layer_records: list[dict[str, Any]] = []
    scratch_parent_value = os.environ.get("SLURM_TMPDIR")
    scratch_parent = Path(scratch_parent_value).resolve() if scratch_parent_value else None
    with tempfile.TemporaryDirectory(prefix="paper1_behavioral_display_", dir=scratch_parent) as temporary:
        temporary_root = Path(temporary)
        image_ids, feature_map, artifact_manifest = helpers[
            "load_external_features_to_memmaps"
        ](
            artifact_dir,
            layers=list(LAYERS),
            storage_dir=temporary_root / "raw_feature_memmap",
            verify_hashes=True,
        )
        analysis_image_ids = [str(item) for item in image_ids]
        image_index = {image_id: index for index, image_id in enumerate(analysis_image_ids)}
        missing_images = [
            str(spec["image_id"])
            for spec in selected_specs
            if str(spec["image_id"]) not in image_index
        ]
        if missing_images:
            raise RuntimeError(
                f"Selected display images are absent from the DINOv2 artifact: {missing_images}"
            )

        probe = config["probe"]
        for layer in LAYERS:
            print(f"[behavioral-display] final PCA {layer}", flush=True)
            features = feature_map[layer]
            pca = helpers["fit_spatial_channel_pca"](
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
            if int(pca.component_count) < PRIMARY_RANK:
                raise RuntimeError(f"PCA rank {PRIMARY_RANK} cannot be realized for {layer}")
            pca_cache = helpers["transform_features_to_pca_cache"](
                features,
                pca,
                output_path=temporary_root / f"{layer.replace('.', '_')}_final_pca.npy",
                batch_size=int(probe["pca_batch_size"]),
            )
            rank_features = pca_cache[:, :PRIMARY_RANK]
            condition_records: list[dict[str, Any]] = []
            for condition in CONDITIONS:
                chosen = settings[layer][condition]
                samples = samples_by_condition[condition]
                prior = helpers["fit_spatial_prior"](
                    samples,
                    fit_roles=("train", "validation"),
                    validation_role=None,
                    sigma_grid=[chosen["prior_sigma"]],
                    uniform_floor_grid=[chosen["prior_uniform_floor"]],
                )
                print(
                    f"[behavioral-display] readout {layer} {condition} "
                    f"alpha={chosen['alpha']:g} blur={chosen['blur_sigma']:g}",
                    flush=True,
                )
                fit = helpers["fit_readout"](
                    rank_features,
                    analysis_image_ids,
                    samples,
                    prior,
                    fit_roles=("train", "validation"),
                    alpha=chosen["alpha"],
                    blur_sigma=chosen["blur_sigma"],
                    device=str(probe["device"]),
                    batch_size=int(probe["analysis_batch_size"]),
                    max_iter=int(probe["optimizer_max_iter"]),
                    tolerance=float(probe["optimizer_tolerance"]),
                )
                if not fit.converged:
                    raise RuntimeError(f"Display readout did not converge for {layer} {condition}")
                _, replay_rows = helpers["evaluate_readout"](
                    rank_features,
                    analysis_image_ids,
                    samples,
                    prior,
                    fit,
                    roles=("test",),
                )
                validation = compare_image_scores(
                    frozen_image_rows(frozen_images, layer, condition),
                    replay_rows,
                    tolerance=float(args.maximum_image_ig_error),
                    layer=layer,
                    condition=condition,
                    selected_specs=selected_specs,
                )
                group_index = {str(group): index for index, group in enumerate(prior.groups)}
                condition_key = "freeview" if condition == "coco_freeview__full" else "search"
                display_arrays: list[dict[str, Any]] = []
                for spec in selected_specs:
                    sample = selected_sample(samples, condition, spec)
                    group = group_index[str(sample.group)]
                    density = helpers["predict_density"](
                        np.asarray(
                            rank_features[image_index[str(spec["image_id"])]],
                            dtype=np.float64,
                        ),
                        prior_density=prior.densities[group],
                        weights=fit.weights[group],
                        blur_sigma=fit.blur_sigma,
                    )
                    base_key = f"{layer.replace('.', '_')}__{condition_key}_density"
                    array_key = (
                        base_key
                        if args.image_set == "single"
                        else f"p{int(spec['panel_index'])}__{base_key}"
                    )
                    arrays[array_key] = ensure_density(density, array_key)
                    display_arrays.append(
                        {
                            "panel_index": int(spec["panel_index"]),
                            "image_id": str(spec["image_id"]),
                            "array": array_key,
                            "selected_group": str(sample.group),
                            "target_category": str(sample.target_category),
                            "target_status": str(sample.target_status),
                        }
                    )
                condition_records.append(
                    {
                        "condition": condition,
                        "display_array": (
                            display_arrays[0]["array"]
                            if args.image_set == "single"
                            else None
                        ),
                        "display_arrays": display_arrays,
                        "frozen_settings": chosen,
                        "readout_converged": bool(fit.converged),
                        "readout_iterations": int(fit.iterations),
                        "validation": validation,
                    }
                )
                del fit, replay_rows
                gc.collect()
            layer_records.append(
                {
                    "layer": layer,
                    "representation_id": REPRESENTATIONS[layer],
                    "primary_rank": PRIMARY_RANK,
                    "pca": helpers["pca_metadata"](pca),
                    "conditions": condition_records,
                }
            )
            del pca_cache, rank_features, pca
            gc.collect()

    metadata = {
        "schema_version": "hma.paper1.behavioral_display_replay.v1",
        "status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analysis_bundle_id": ANALYSIS_BUNDLE_ID,
        "display_only": True,
        "scientific_result_changed": False,
        "image_set": args.image_set,
        "test_images_used_for_selection_or_fitting": bool(
            selection_audit["test_image_scores_used_for_display_selection"]
        ),
        "test_image_scores_used_for_display_selection": bool(
            selection_audit["test_image_scores_used_for_display_selection"]
        ),
        "test_images_used_for_model_fitting": False,
        "model_id": MODEL_ID,
        "preprocessing_profile": PROFILE,
        "primary_rank": PRIMARY_RANK,
        "selected_image": dict(selected_specs[0]) if args.image_set == "single" else None,
        "selected_images": [dict(spec) for spec in selected_specs],
        "selection": selection_audit,
        "panels": {
            "2C1": {"layer": "blocks.2", "depth": "early"},
            "2C2": {"layer": "blocks.5", "depth": "depth 2"},
            "2C3": {"layer": "blocks.8", "depth": "depth 3"},
            "2C4": {"layer": "blocks.11", "depth": "late"},
        },
        "layers": layer_records,
        "validation_rule": {
            "object": "all held-out primary-rank image-level information-gain values",
            "maximum_allowed_absolute_error_bits_per_fixation": float(
                args.maximum_image_ig_error
            ),
            "failure_prevents_map_export": True,
        },
        "replay_scope": {
            "feature_extraction": "exact original DINOv2 export row 64",
            "hyperparameter_selection_repeated": False,
            "frozen_hyperparameters_used": True,
            "final_training_roles": ["train", "validation"],
            "final_pca_and_linear_readout_refit": True,
            "rank_sensitivities_or_bootstraps_repeated": False,
            "heldout_display_selection_changes_fitted_model_or_reported_scores": False,
        },
        "inputs": {
            "controlling_freeze": recorded_file(
                project_root,
                freeze_path,
            ),
            "behavioral_aggregate": recorded_file(project_root, aggregate_path),
            "frozen_image_scores": recorded_file(project_root, image_scores_path),
            "behavior_config": recorded_file(
                project_root,
                resolve(project_root, "configs/paper1_behavioral_linear_fixation_v1.yaml"),
            ),
            "feature_artifact_manifest": recorded_file(
                project_root, artifact_dir / "manifest.json"
            ),
            "feature_artifact_provenance": artifact_manifest.get("provenance", {}),
            "original_export_row": export_row,
            "replay_script": recorded_file(project_root, Path(__file__).resolve()),
        },
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    write_outputs(
        project_root,
        output_npz,
        output_json,
        arrays,
        metadata,
        replace=bool(args.replace),
    )
    print("PAPER1_BEHAVIORAL_DISPLAY_REPLAY_PASS", flush=True)
    print(f"output_npz={output_npz}", flush=True)
    print(f"output_json={output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
