"""Statistical transformations and panels used in the publication figures."""

from __future__ import annotations

import sys

from pathlib import Path

from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from publication import figure_data as base

from publication import figure_panels as legacy

SCORE_MAX = 0.85

ANCHORS = ("a1", "a2", "a3", "a4")

LAYERS = ("blocks.2", "blocks.5", "blocks.8", "blocks.11")

ANCHOR_COLORS = {
    "a1": "#2468B4",
    "a2": "#25A6A1",
    "a3": "#E0A51A",
    "a4": "#D64A3A",
}

SYSTEM_ORDER = (
    "early_retinotopic",
    "dorsal_lateral_parietal",
    "ventral_semantic",
    "category_selective",
)

MODEL_SHORT = {
    "vit_small_patch14_dinov2": "DINOv2",
    "vit_base_patch16_clip_224": "OpenCLIP",
    "siglip_base_patch16": "SigLIP",
    "dinov3_small_patch16": "DINOv3",
    "deit_small_static": "DeiT-S",
    "vit_base_patch16_224": "ViT-B/16",
    "tome_deit_small_r13": "ToMe",
    "dynamicvit_deit_small_keep_0_7": "DynamicViT",
    "convnext_tiny": "ConvNeXt-T",
    "swinv2_tiny_window8_256": "SwinV2-T",
    "resnet50": "ResNet-50",
    "mambavision_t": "MambaVision-T",
    "swin_tiny_patch4_window7_224": "Swin-T",
    "hiera_tiny": "Hiera-T",
    "adaptivenn_deit_small": "AdaptiveNN",
}

HIGHLIGHTS = {
    "resnet50": ("ResNet-50", base.RESNET),
    "vit_small_patch14_dinov2": ("DINOv2", base.DINOV2),
    "dinov3_small_patch16": ("DINOv3", base.DINOV3),
}

TRAJECTORY_LABEL_MODELS = (
    "resnet50",
    "vit_small_patch14_dinov2",
    "dinov3_small_patch16",
    "adaptivenn_deit_small",
)

ADAPTIVE_LINE_COLOR = "#6E7680"

TASK_PROFILE_METRIC = "standardized_rank_of_within_model_centered_raw_ig"

DATASET_ORDER = ("coco", "cat2000", "salicon")

DATASET_LABELS = {
    "coco": "COCO",
    "cat2000": "CAT2000",
    "salicon": "SALICON",
}

def configure_matplotlib() -> None:
    base.configure_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

def select_material(
    materials: Sequence[Mapping[str, Any]], panel_index: int
) -> Mapping[str, Any]:
    selected = [
        material
        for material in materials
        if int(material["panel_index"]) == int(panel_index)
    ]
    if len(selected) != 1:
        raise RuntimeError(f"Behavioral candidate p{panel_index} is not unique")
    return selected[0]

def selected_example_spec(
    metadata: Mapping[str, Any], panel_index: int
) -> Mapping[str, Any]:
    selected = [
        item
        for item in metadata["selected_images"]
        if int(item["panel_index"]) == int(panel_index)
    ]
    if len(selected) != 1:
        raise RuntimeError(f"Behavioral score record p{panel_index} is not unique")
    return selected[0]

def draw_density_cell(
    ax: plt.Axes,
    *,
    image: np.ndarray,
    density: np.ndarray,
    peak: float,
    extent: tuple[float, float, float, float],
    bbox: Sequence[float] | None = None,
) -> None:
    if peak <= 0:
        raise RuntimeError("Density display peak is non-positive")
    legacy.draw_behavioral_replay_density(
        ax,
        image=image,
        density=density,
        shared_peak=peak,
        extent=extent,
        title="",
        bbox=bbox,
    )

def primary_task_profiles(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize the rank coordinate used by the task Spearman analysis.

    Center raw IG within each model, then rank all 60 centered values within
    each task. Standardizing ranks to mean zero and population SD one changes
    only their display scale: these are sqrt(60) times the unit-norm rank
    scores used in the frozen rank-sign-flip analysis. Human-reference scores
    are not inputs. Raw and centered IG remain available as separate columns.
    """
    selected = frame.loc[
        frame["preprocessing_profile"].eq("canonical_letterbox_14x14")
        & frame["horizon"].eq("full")
        & frame["target_status"].eq("target_present"),
        [
            "model_id", "representation_id", "preprocessing_profile", "layer",
            "horizon", "target_status", "freeview_raw_information_gain",
            "search_raw_information_gain",
        ],
    ].copy()
    selected["anchor"] = selected["representation_id"].str.extract(r"(a[1-4])$")
    if (
        selected.shape[0] != 60
        or selected["model_id"].nunique() != 15
        or selected["anchor"].isna().any()
        or selected["representation_id"].duplicated().any()
        or not selected.groupby("model_id")["anchor"].apply(
            lambda anchors: set(anchors) == set(ANCHORS) and len(anchors) == 4
        ).all()
    ):
        raise RuntimeError(f"Primary task profile slice changed: {selected.shape}")
    summary_columns = []
    for prefix in ("freeview", "search"):
        source = f"{prefix}_raw_information_gain"
        if not np.isfinite(selected[source].to_numpy(dtype=float)).all():
            raise ValueError(f"Task profile requires finite raw IG: {source}")
        centered = f"{prefix}_raw_centered"
        selected[centered] = selected[source] - selected.groupby("model_id")[
            source
        ].transform("mean")
        ranks = selected[centered].rank(method="average")
        rank_sd = float(ranks.std(ddof=0))
        if not rank_sd > 0:
            raise ValueError(f"Task profile requires nonconstant centered IG: {prefix}")
        rank_score = f"{prefix}_centered_rank_z"
        selected[rank_score] = (ranks - ranks.mean()) / rank_sd
        summary_columns.extend([source, centered, rank_score])
    selected["anchor_number"] = selected["anchor"].str[1:].astype(int)
    summary = (
        selected.groupby(["anchor", "anchor_number"], as_index=False)[
            summary_columns
        ]
        .mean()
        .sort_values("anchor_number")
        .reset_index(drop=True)
    )
    summary["display_metric"] = TASK_PROFILE_METRIC
    summary["display_units"] = "dimensionless_rank_z_score"
    return selected, summary

def centered_depth_data(
    layers: pd.DataFrame,
    associations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if layers.shape[0] != 60 or layers["model_id"].nunique() != 15:
        raise RuntimeError("Primary layer table is not the frozen 15 x 4 panel")
    centered = layers.copy()
    for system in SYSTEM_ORDER:
        source = base.SYSTEM_COLUMNS[system]
        centered[f"{source}_centered"] = centered[source] - centered.groupby(
            "model_id"
        )[source].transform("mean")
    stats = associations.loc[
        associations["analysis_id"].str.startswith("coco__canonical")
        & associations["analysis_level"].eq("within_model_layer")
        & associations["region"].isin(SYSTEM_ORDER)
    ].copy()
    stats = stats.set_index("region").loc[list(SYSTEM_ORDER)].reset_index()
    if stats.shape[0] != 4:
        raise RuntimeError("Centered association statistics changed")
    return centered, stats

def spread_label_positions(
    values: Mapping[str, float], minimum_gap: float
) -> dict[str, float]:
    ordered = sorted(values.items(), key=lambda item: item[1])
    adjusted: list[tuple[str, float]] = []
    for key, value in ordered:
        position = value if not adjusted else max(value, adjusted[-1][1] + minimum_gap)
        adjusted.append((key, position))
    shift = max(0.0, adjusted[-1][1] - max(values.values()))
    if shift:
        adjusted = [(key, position - shift) for key, position in adjusted]
    return dict(adjusted)
