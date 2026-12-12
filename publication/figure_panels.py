"""Publication panel rendering helpers."""

from __future__ import annotations

import json

from pathlib import Path

import sys

from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from PIL import Image

from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from publication import figure_data as base

from hma.preprocessing import compute_letterbox_geometry

def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()

def behavioral_replay_array_key(layer: str, condition: str) -> str:
    suffix = "freeview" if condition == "coco_freeview__full" else "search"
    return f"{layer.replace('.', '_')}__{suffix}_density"

def behavioral_claim_array_key(panel_index: int, layer: str, condition: str) -> str:
    return f"p{int(panel_index)}__{behavioral_replay_array_key(layer, condition)}"

def inverse_letterbox_density_extent(
    image: np.ndarray,
    canvas_shape: tuple[int, int] = (224, 224),
) -> tuple[float, float, float, float]:
    """Map a square assay density back onto the displayed source photograph."""

    height, width = image.shape[:2]
    geometry = compute_letterbox_geometry((height, width), canvas_shape)
    x_min = -float(geometry.offset_x) / float(geometry.scale_x)
    x_max = float(geometry.canvas_width - geometry.offset_x) / float(
        geometry.scale_x
    )
    y_min = -float(geometry.offset_y) / float(geometry.scale_y)
    y_max = float(geometry.canvas_height - geometry.offset_y) / float(
        geometry.scale_y
    )
    return (x_min, x_max, y_max, y_min)

def draw_behavioral_replay_density(
    ax: plt.Axes,
    *,
    image: np.ndarray,
    density: np.ndarray,
    shared_peak: float,
    extent: tuple[float, float, float, float],
    title: str,
    bbox: Sequence[float] | None,
) -> None:
    gray = np.dot(
        np.asarray(image, dtype=np.float64)[..., :3],
        np.asarray([0.2126, 0.7152, 0.0722]),
    )
    low, high = np.percentile(gray, [2.0, 98.0])
    if high > low:
        gray = np.clip((gray - low) / (high - low), 0.0, 1.0)
    else:
        gray = np.zeros_like(gray)
    gray = 0.13 + 0.62 * gray
    ax.imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    normalized = np.clip(np.asarray(density, dtype=np.float64) / shared_peak, 0.0, 1.0)
    alpha = np.clip(np.power(normalized, 0.34) * 0.96, 0.0, 0.96)
    ax.imshow(
        normalized,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        alpha=alpha,
        extent=extent,
        interpolation="bilinear",
    )
    if bbox is not None:
        base.draw_bbox(ax, bbox)
    ax.set_title(title)

def load_claim_example_materials(
    parent: Mapping[str, Any],
    selected_images: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    behavior = parent["behavioral_inputs"]
    free = base.read_csv(
        resolve(behavior["freeview_observations"]),
        dtype={"image_id": str, "subject_id": str},
        low_memory=False,
    )
    search = base.read_csv(
        resolve(behavior["search_observations"]),
        dtype={"image_id": str, "subject_id": str, "target_category": str},
        low_memory=False,
    )
    image_root = resolve(behavior["image_root"])
    exclude_initial = bool(behavior["exclude_initial_center_fixation"])
    display = parent["display"]
    materials: list[dict[str, Any]] = []
    for spec in selected_images:
        panel_index = int(spec["panel_index"])
        image_id = str(spec["image_id"])
        category = str(spec["target_category"])
        free_rows = free.loc[
            free["image_id"].astype(str).eq(image_id)
            & free["outer_role"].astype(str).eq("test")
        ].copy()
        search_rows = search.loc[
            search["image_id"].astype(str).eq(image_id)
            & search["outer_role"].astype(str).eq("test")
            & search["target_status"].astype(str).eq("target_present")
            & search["target_category"].astype(str).eq(category)
        ].copy()
        if bool(behavior["search_correct_only"]):
            search_rows = search_rows.loc[
                pd.to_numeric(search_rows["correct"], errors="coerce").eq(1)
            ].copy()
        if (
            int(free_rows["subject_id"].nunique()) != int(spec["freeview_observers"])
            or int(search_rows["subject_id"].nunique()) != int(spec["search_observers"])
        ):
            raise RuntimeError(f"Observer coverage changed for claim example p{panel_index}")
        free_points, _ = base.collect_points(free_rows, exclude_initial)
        search_points, _ = base.collect_points(search_rows, exclude_initial)
        if (
            len(free_points) != int(spec["freeview_fixations"])
            or len(search_points) != int(spec["search_fixations"])
        ):
            raise RuntimeError(f"Fixation coverage changed for claim example p{panel_index}")
        image_paths = search_rows["image_path"].dropna().astype(str).drop_duplicates().tolist()
        if len(image_paths) != 1:
            raise RuntimeError(f"Source image path is not unique for claim example p{panel_index}")
        image_path = image_root / image_paths[0]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image = np.asarray(Image.open(image_path).convert("RGB"))
        boxes = search_rows["bbox"].dropna().astype(str).drop_duplicates().tolist()
        parsed_boxes = [json.loads(value) for value in boxes]
        parsed_boxes = [box for box in parsed_boxes if isinstance(box, list) and len(box) == 4]
        if len(parsed_boxes) != 1:
            raise RuntimeError(f"Target box is not unique for claim example p{panel_index}")
        bbox = [float(value) for value in parsed_boxes[0]]
        free_density = base.density_from_points(
            free_points,
            image.shape[1],
            image.shape[0],
            int(display["density_grid_short_axis"]),
            float(display["density_gaussian_sigma_fraction_short_axis"]),
        )
        search_density = base.density_from_points(
            search_points,
            image.shape[1],
            image.shape[0],
            int(display["density_grid_short_axis"]),
            float(display["density_gaussian_sigma_fraction_short_axis"]),
        )
        materials.append(
            {
                "panel_index": panel_index,
                "image_id": image_id,
                "target_category": category,
                "image_path": image_path,
                "image_sha256": base.sha256_file(image_path),
                "image": image,
                "bbox": bbox,
                "free_points": free_points,
                "search_points": search_points,
                "free_density": free_density,
                "search_density": search_density,
            }
        )
    return materials

def derive_task_subject_roi_correspondence(
    task_representation: pd.DataFrame,
    neural_roi: pd.DataFrame,
    roi_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Derive matched free-view/search participant matrices from retained scores."""

    behavior = task_representation[
        task_representation["preprocessing_profile"].eq("canonical_letterbox_14x14")
        & task_representation["horizon"].eq("full")
        & task_representation["target_status"].eq("target_present")
    ][
        [
            "model_id",
            "representation_id",
            "freeview_raw_information_gain",
            "search_raw_information_gain",
        ]
    ].copy()
    if len(behavior) != 60 or behavior[["model_id", "representation_id"]].duplicated().any():
        raise RuntimeError(
            f"Expected 60 unique matched-task representation rows, found {len(behavior)}"
        )
    behavior = behavior.rename(
        columns={
            "freeview_raw_information_gain": "freeview_score",
            "search_raw_information_gain": "search_score",
        }
    )
    neural = neural_roi[
        ["model_id", "representation_id", "subject_id", "roi", "mean_raw_pearson_r"]
    ].copy()
    joined = behavior.merge(
        neural,
        on=["model_id", "representation_id"],
        how="inner",
        validate="one_to_many",
    )
    expected_rows = 15 * 4 * 4 * len(base.ROI_ORDER)
    if len(joined) != expected_rows:
        raise RuntimeError(f"Matched-task subject join changed: {len(joined)} != {expected_rows}")
    for task_name in ("freeview", "search"):
        score = f"{task_name}_score"
        joined[f"{task_name}_centered"] = joined[score] - joined.groupby("model_id")[
            score
        ].transform("mean")
    joined["neural_centered"] = joined["mean_raw_pearson_r"] - joined.groupby(
        ["model_id", "subject_id", "roi"]
    )["mean_raw_pearson_r"].transform("mean")

    rows: list[dict[str, Any]] = []
    for (subject_id, roi), frame in joined.groupby(["subject_id", "roi"], sort=True):
        for task_name in ("freeview", "search"):
            rows.append(
                {
                    "task": task_name,
                    "subject_id": str(subject_id),
                    "roi": str(roi),
                    "spearman_rho": float(
                        spearmanr(
                            frame[f"{task_name}_centered"], frame["neural_centered"]
                        ).statistic
                    ),
                    "n_models": int(frame["model_id"].nunique()),
                    "n_anchor_rows": int(len(frame)),
                    "inference_status": "descriptive_subject_localization",
                }
            )
    result = pd.DataFrame(rows)
    if len(result) != 2 * 4 * len(base.ROI_ORDER):
        raise RuntimeError(f"Expected 120 task-participant-ROI cells, found {len(result)}")
    if set(result["n_models"]) != {15} or set(result["n_anchor_rows"]) != {60}:
        raise RuntimeError("Task participant cells no longer contain 15 models x 4 stages")

    group = (
        joined.groupby(["model_id", "representation_id", "roi"], as_index=False)
        .agg(
            freeview_score=("freeview_score", "first"),
            search_score=("search_score", "first"),
            mean_raw_pearson_r=("mean_raw_pearson_r", "mean"),
        )
    )
    for task_name in ("freeview", "search"):
        score = f"{task_name}_score"
        group[f"{task_name}_centered"] = group[score] - group.groupby("model_id")[
            score
        ].transform("mean")
    group["neural_centered"] = group["mean_raw_pearson_r"] - group.groupby(
        ["model_id", "roi"]
    )["mean_raw_pearson_r"].transform("mean")
    checks: list[dict[str, Any]] = []
    reference = roi_reference.set_index("roi")
    for roi, frame in group.groupby("roi"):
        checks.append(
            {
                "roi": str(roi),
                "freeview": float(
                    spearmanr(frame["freeview_centered"], frame["neural_centered"]).statistic
                ),
                "search": float(
                    spearmanr(frame["search_centered"], frame["neural_centered"]).statistic
                ),
                "freeview_reference": float(reference.loc[roi, "freeview_spearman_rho"]),
                "search_reference": float(reference.loc[roi, "search_spearman_rho"]),
            }
        )
    check = pd.DataFrame(checks)
    maximum_error = float(
        max(
            np.max(np.abs(check["freeview"] - check["freeview_reference"])),
            np.max(np.abs(check["search"] - check["search_reference"])),
        )
    )
    if len(check) != len(base.ROI_ORDER) or maximum_error > 1e-12:
        raise RuntimeError(
            "Task participant derivation failed the published group-level check: "
            f"n={len(check)}, max_error={maximum_error}"
        )
    audit = {
        "task_participant_roi_cells": int(len(result)),
        "tasks": 2,
        "participants": 4,
        "rois": len(base.ROI_ORDER),
        "models_per_cell": 15,
        "stages_per_model": 4,
        "rows_per_cell": 60,
        "matched_task_axis": "canonical full target-present raw information gain",
        "published_group_roi_cells_reconstructed": int(len(check) * 2),
        "maximum_absolute_group_reconstruction_error": maximum_error,
        "scientific_result_changed": False,
        "inference_status": "descriptive_subject_localization",
    }
    return result, audit
