#!/usr/bin/env python3
"""Generate the first-principles standalone subfigure pack for Paper 1.

This generator intentionally stops before full numbered-figure composition.
It preserves the successful preliminary scientific panels, rebuilds the
qualitative examples from frozen replay arrays, and creates only the direct
quantitative panels specified by the revised figure-composition handoff.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import generate_paper1_preliminary_figures_local_v1 as base
from scripts import generate_paper1_preliminary_subfigures_local_v1 as legacy
from scripts import render_paper1_dinov2_cortical_depth_maps as surface_source
from scripts.paper1_cortical_rendering import (
    DEPTH_COLORS,
    draw_flat_surface,
    preferred_depth_rgba,
)


SCHEMA_VERSION = "hma.paper1.figure_panels.v3"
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
SYSTEM_LABELS = {
    "early_retinotopic": "Early retinotopic",
    "dorsal_lateral_parietal": "Dorsal / lateral / parietal",
    "ventral_semantic": "Ventral semantic",
    "category_selective": "Category-selective",
}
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
SUPERSEDED_STEMS = (
    "fig2_a_task_switch_p4",
    "fig3_a_freeview_depth_p2",
    "fig4_c_heldout_neural_surface",
    "fig4_d_model_landscape",
)
DATASET_ORDER = ("coco", "cat2000", "salicon")
DATASET_LABELS = {
    "coco": "COCO",
    "cat2000": "CAT2000",
    "salicon": "SALICON",
}


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def record_file(path: Path, root: Path | None = None) -> dict[str, Any]:
    try:
        displayed = path.resolve().relative_to((root or PROJECT_ROOT).resolve()).as_posix()
    except ValueError:
        displayed = path.resolve().as_posix()
    return {
        "path": displayed,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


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


def save_figure(
    fig: plt.Figure,
    root: Path,
    stem: str,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    for suffix in formats:
        path = root / f"{stem}.{suffix}"
        fig.savefig(
            path,
            format=suffix,
            dpi=dpi if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.035,
            metadata={
                "Title": stem,
                "Author": "Paper 1 first-principles subfigure generator",
                "Subject": "Standalone review panel; not a composed numbered figure",
            },
        )
        outputs.append(record_file(path, root))
    plt.close(fig)


def clean_axis(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, color=base.GRID, linewidth=0.65, zorder=0)
    ax.tick_params(length=3.0, width=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def contrast_text_color(rgba: Sequence[float]) -> str:
    """Choose black or white from the rendered cell color, not its scalar value."""

    rgb = np.asarray(rgba[:3], dtype=float)
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        np.power((rgb + 0.055) / 1.055, 2.4),
    )
    luminance = float(np.dot(linear, np.asarray([0.2126, 0.7152, 0.0722])))
    white_contrast = 1.05 / (luminance + 0.05)
    dark_contrast = (luminance + 0.05) / 0.05
    return "white" if white_contrast >= dark_contrast else "#18212A"


def retire_superseded_outputs(root: Path) -> None:
    """Remove only obsolete files previously owned by this generator."""

    locations = (root, root / "panel_data", root / "review" / "pdf_renders")
    for location in locations:
        if not location.exists():
            continue
        if root.resolve() not in (location.resolve(), *location.resolve().parents):
            raise RuntimeError(f"Refusing to clean outside the output root: {location}")
        for stem in SUPERSEDED_STEMS:
            for suffix in (".png", ".pdf", ".csv"):
                (location / f"{stem}{suffix}").unlink(missing_ok=True)


def write_panel_data(
    frame: pd.DataFrame,
    data_root: Path,
    stem: str,
    data_outputs: list[dict[str, Any]],
    root: Path,
) -> None:
    path = data_root / f"{stem}.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    data_outputs.append(record_file(path, root))


def copy_reusable_panels(
    root: Path,
    preliminary_root: Path,
    mapping: Mapping[str, str],
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> list[dict[str, str]]:
    provenance: list[dict[str, str]] = []
    for destination_stem, source_stem in mapping.items():
        for suffix in formats:
            source = preliminary_root / f"{source_stem}.{suffix}"
            destination = root / f"{destination_stem}.{suffix}"
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, destination)
            outputs.append(record_file(destination, root))
            provenance.append(
                {
                    "destination": destination.name,
                    "source": source.relative_to(PROJECT_ROOT).as_posix(),
                    "source_sha256": sha256_file(source),
                }
            )
    return provenance


def load_behavioral_materials(
    preliminary_root: Path,
    parent_config: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], Mapping[str, np.ndarray], Mapping[str, Any]]:
    metadata_path = preliminary_root / legacy.BEHAVIORAL_CLAIM_JSON
    arrays_path = preliminary_root / legacy.BEHAVIORAL_CLAIM_NPZ
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(arrays_path, allow_pickle=False) as loaded:
        arrays = {key: np.asarray(loaded[key]).copy() for key in loaded.files}
    materials = legacy.load_claim_example_materials(
        parent_config, metadata["selected_images"]
    )
    return materials, arrays, metadata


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


def packed_surface_axes(
    fig: plt.Figure,
    *,
    geometry: Mapping[str, np.ndarray],
    hemisphere_grid: Sequence[Sequence[str]],
    bounds: tuple[float, float, float, float],
    column_gap: float,
    row_gap: float,
) -> np.ndarray:
    """Create equal-scale surface axes packed by the visible flat geometry.

    Equal-aspect cortical plots were previously centered inside wide subplot
    cells, leaving large internal gutters even with negative ``wspace``.  The
    axes here are sized from the actual finite flat-patch aspect ratios, so the
    visible surface-to-surface gap is controlled directly without stretching.
    """

    rows = len(hemisphere_grid)
    columns = len(hemisphere_grid[0]) if rows else 0
    if rows == 0 or columns == 0 or any(
        len(row) != columns for row in hemisphere_grid
    ):
        raise ValueError("hemisphere_grid must be a non-empty rectangle")

    aspects: dict[str, float] = {}
    for hemisphere in {item for row in hemisphere_grid for item in row}:
        coordinates = np.asarray(
            geometry[f"{hemisphere}_flat_coordinates"], dtype=float
        )
        projected = np.column_stack((coordinates[:, 1], -coordinates[:, 0]))
        projected = projected[np.isfinite(projected).all(axis=1)]
        if projected.size == 0:
            raise RuntimeError(f"No finite flat coordinates for {hemisphere}")
        x_span = float(np.ptp(projected[:, 0]))
        y_span = float(np.ptp(projected[:, 1]))
        if x_span <= 0.0 or y_span <= 0.0:
            raise RuntimeError(f"Degenerate flat coordinates for {hemisphere}")
        aspects[hemisphere] = x_span / y_span

    left, bottom, right, top = bounds
    available_width = right - left
    available_height = top - bottom
    row_height = (available_height - row_gap * (rows - 1)) / rows
    figure_width, figure_height = fig.get_size_inches()
    column_aspects = [
        max(aspects[hemisphere_grid[row][column]] for row in range(rows))
        for column in range(columns)
    ]
    column_widths = [
        aspect * row_height * figure_height / figure_width
        for aspect in column_aspects
    ]
    packed_width = sum(column_widths) + column_gap * (columns - 1)
    if packed_width > available_width + 1e-9:
        raise RuntimeError(
            "Packed cortical axes exceed their horizontal bounds: "
            f"{packed_width:.4f} > {available_width:.4f}"
        )

    x_positions: list[float] = []
    cursor = left + (available_width - packed_width) / 2.0
    for width in column_widths:
        x_positions.append(cursor)
        cursor += width + column_gap

    axes = np.empty((rows, columns), dtype=object)
    for row in range(rows):
        y = top - (row + 1) * row_height - row * row_gap
        for column in range(columns):
            axes[row, column] = fig.add_axes(
                [x_positions[column], y, column_widths[column], row_height]
            )
    return axes


def render_fig2_a_task_switch(
    root: Path,
    *,
    material: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    score_spec: Mapping[str, Any],
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    image = np.asarray(material["image"])
    panel_index = int(material["panel_index"])
    bbox = [float(value) for value in material["bbox"]]
    human = {
        "free": np.asarray(material["free_density"], dtype=float),
        "search": np.asarray(material["search_density"], dtype=float),
    }
    model: dict[tuple[str, str], np.ndarray] = {}
    for anchor, layer in zip(ANCHORS, LAYERS, strict=True):
        for condition, assay in (
            ("free", "coco_freeview__full"),
            ("search", "coco_search__full"),
        ):
            model[(condition, anchor)] = np.asarray(
                arrays[
                    legacy.behavioral_claim_array_key(panel_index, layer, assay)
                ],
                dtype=float,
            )
    human_peak = max(float(np.max(value)) for value in human.values())
    model_peak = max(float(np.max(value)) for value in model.values())
    human_extent = (0.0, float(image.shape[1]), float(image.shape[0]), 0.0)
    model_extent = legacy.inverse_letterbox_density_extent(image)

    fig, axes = plt.subplots(2, 5, figsize=(11.8, 3.25))
    fig.subplots_adjust(
        left=0.064, right=0.997, top=0.90, bottom=0.012, wspace=0.018, hspace=0.012
    )
    for row, condition in enumerate(("free", "search")):
        draw_density_cell(
            axes[row, 0],
            image=image,
            density=human[condition],
            peak=human_peak,
            extent=human_extent,
            bbox=bbox if condition == "search" else None,
        )
        for column, anchor in enumerate(ANCHORS, start=1):
            draw_density_cell(
                axes[row, column],
                image=image,
                density=model[(condition, anchor)],
                peak=model_peak,
                extent=model_extent,
            )
    # The density helper clears axis titles, so apply the column identities
    # after every cell is drawn.
    column_labels = ("Human", "a1", "a2", "a3", "a4")
    for column, label in enumerate(column_labels):
        axes[0, column].set_title(
            label,
            fontsize=10.0,
            pad=4,
            color=base.TEXT if column == 0 else ANCHOR_COLORS[label],
            fontweight="bold" if column == 0 else "semibold",
        )
    axes[0, 0].text(
        -0.08,
        0.5,
        "Free viewing",
        transform=axes[0, 0].transAxes,
        ha="right",
        va="center",
        rotation=90,
        fontsize=9.0,
        fontweight="semibold",
        color=base.FREEVIEW,
    )
    axes[1, 0].text(
        -0.08,
        0.5,
        f"Search: {material['target_category']}",
        transform=axes[1, 0].transAxes,
        ha="right",
        va="center",
        rotation=90,
        fontsize=9.0,
        fontweight="semibold",
        color=base.SEARCH,
    )
    for text_artist in axes[1, 0].texts:
        if text_artist.get_text() == "search target":
            text_artist.set_text(str(material["target_category"]))
    save_figure(
        fig,
        root,
        f"fig2_a_task_switch_p{panel_index}",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    rows = []
    for condition, values in (
        ("free_viewing", score_spec["freeview_four_depth_ig"]),
        ("target_search", score_spec["search_four_depth_ig"]),
    ):
        for anchor, value in zip(ANCHORS, values, strict=True):
            rows.append(
                {
                    "candidate": f"p{panel_index}",
                    "image_id": str(material["image_id"]),
                    "target_category": str(material["target_category"]),
                    "condition": condition,
                    "anchor": anchor,
                    "information_gain_bits_per_fixation": float(value),
                }
            )
    return pd.DataFrame(rows)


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


def render_fig2_b_task_profiles(
    root: Path,
    summary: pd.DataFrame,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    x = summary["anchor_number"].to_numpy(dtype=float)
    free = summary["freeview_centered_rank_z"].to_numpy(dtype=float)
    search = summary["search_centered_rank_z"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6.7, 4.65), layout="constrained")
    ax.axhline(0.0, color="#8F969E", linewidth=0.85, zorder=0)
    ax.plot(
        x,
        free,
        color=base.FREEVIEW,
        marker="o",
        markersize=6.0,
        linewidth=2.6,
        zorder=3,
    )
    ax.plot(
        x,
        search,
        color=base.SEARCH,
        marker="s",
        markersize=5.8,
        linewidth=2.6,
        zorder=3,
    )
    for values, other, color in (
        (free, search, base.FREEVIEW),
        (search, free, base.SEARCH),
    ):
        for xx, value, other_value in zip(x, values, other, strict=True):
            vertical = 8 if value >= other_value else -13
            ax.annotate(
                f"{value:+.3f}",
                (xx, value),
                xytext=(0, vertical),
                textcoords="offset points",
                ha="center",
                va="bottom" if vertical > 0 else "top",
                fontsize=8.0,
                color=color,
                fontweight="semibold",
            )
    ax.text(
        4.10,
        free[-1],
        "Free viewing",
        color=base.FREEVIEW,
        ha="left",
        va="center",
        fontsize=9.0,
        fontweight="semibold",
        clip_on=False,
    )
    ax.text(
        4.10,
        search[-1],
        "Target search",
        color=base.SEARCH,
        ha="left",
        va="center",
        fontsize=9.0,
        fontweight="semibold",
        clip_on=False,
    )
    ax.set_xticks([1, 2, 3, 4], ANCHORS)
    ax.set_xlim(0.75, 4.72)
    low, high = min(free.min(), search.min()), max(free.max(), search.max())
    pad = (high - low) * 0.18
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlabel("Ordered representation anchor")
    ax.set_ylabel("Relative fixation accessibility\n(standardized rank)")
    clean_axis(ax, grid_axis="y")
    save_figure(
        fig,
        root,
        "fig2_b_task_depth_profiles",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )


def render_fig2_c_cortical_redistribution(
    root: Path,
    roi_task: pd.DataFrame,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Render the successful task-surface design without a panel-level title."""

    geometry, surfaces, audit = legacy.load_task_stream_surfaces(roi_task)
    cmap = mpl.colormaps["inferno"]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=0.9)
    fig = plt.figure(figsize=(4.45, 3.65))
    axes = packed_surface_axes(
        fig,
        geometry=geometry,
        hemisphere_grid=(("lh", "rh"), ("lh", "rh")),
        bounds=(0.105, 0.19, 0.998, 0.925),
        column_gap=0.008,
        row_gap=-0.035,
    )
    for row, task_name in enumerate(("freeview", "search")):
        for column, hemisphere in enumerate(("lh", "rh")):
            draw_flat_surface(
                axes[row, column],
                geometry=geometry,
                hemisphere=hemisphere,
                scores=surfaces[task_name][hemisphere],
                cmap=cmap,
                norm=norm,
            )
    axes[0, 0].set_title("Left hemisphere", fontsize=8.2, pad=1.5)
    axes[0, 1].set_title("Right hemisphere", fontsize=8.2, pad=1.5)
    for axis, label, color in (
        (axes[0, 0], "Free viewing", base.FREEVIEW),
        (axes[1, 0], "Target search", base.SEARCH),
    ):
        axis.text(
            -0.035,
            0.5,
            label,
            transform=axis.transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=8.5,
            fontweight="semibold",
            color=color,
        )
    # Keep the scale visually attached to the cortical block.  The former
    # standalone render left a large empty band below the lower brain row.
    colorbar_axis = fig.add_axes([0.17, 0.125, 0.66, 0.032])
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_ticks([0.0, 0.3, 0.6, 0.9])
    colorbar.set_label("Layer-wise alignment (Spearman $\\rho$)", labelpad=2)
    colorbar.outline.set_linewidth(0.6)
    save_figure(
        fig,
        root,
        "fig2_c_cortical_system_redistribution",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    return audit


def render_fig2_d_roi_redistribution(
    root: Path,
    roi_task: pd.DataFrame,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.05), layout="constrained")
    legacy.plot_roi_task_pairs(ax, roi_task)
    ax.set_title("")
    save_figure(
        fig,
        root,
        "fig2_d_roi_task_redistribution",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )


def plot_participant_roi_matrix(
    ax: plt.Axes,
    subjects: pd.DataFrame,
    task_name: str,
    *,
    show_xlabels: bool,
    show_group_headers: bool,
) -> mpl.image.AxesImage:
    subject_order = ["subj01", "subj02", "subj03", "subj04"]
    frame = subjects.loc[subjects["task"].eq(task_name)]
    pivot = frame.pivot(index="subject_id", columns="roi", values="spearman_rho").loc[
        subject_order, base.ROI_ORDER
    ]
    if pivot.shape != (4, 15) or pivot.isna().any().any():
        raise RuntimeError(f"Incomplete {task_name} participant-by-ROI matrix: {pivot.shape}")
    heatmap = ax.imshow(
        pivot.to_numpy(dtype=float),
        cmap="viridis",
        vmin=-0.10,
        vmax=0.95,
        aspect="auto",
    )
    if show_xlabels:
        ax.set_xticks(
            np.arange(len(base.ROI_ORDER)),
            base.ROI_ORDER,
            rotation=40,
            ha="right",
        )
    else:
        ax.set_xticks(np.arange(len(base.ROI_ORDER)), [])
    ax.set_yticks(np.arange(4), ["P1", "P2", "P3", "P4"])
    ax.set_ylabel("Free viewing" if task_name == "freeview" else "Target search", labelpad=7)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = float(pivot.iloc[row, column])
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=contrast_text_color(heatmap.cmap(heatmap.norm(value))),
                fontsize=6.1,
                fontweight="medium",
            )
    for boundary in (4.5, 8.5, 10.5):
        ax.axvline(boundary, color="white", linewidth=1.7)
    if show_group_headers:
        top = ax.secondary_xaxis("top")
        top.set_xticks(
            [2.0, 6.5, 9.5, 12.5],
            [label for label, _ in legacy.ROI_GROUPS],
        )
        top.tick_params(axis="x", length=0, pad=2, labelsize=7.0)
        top.spines["top"].set_visible(False)
    return heatmap


def render_fig2_e_participant_heatmap(
    root: Path,
    subjects: pd.DataFrame,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    averaged = (
        subjects.groupby(["task", "roi"], as_index=False, sort=False)
        .agg(
            mean_spearman_rho=("spearman_rho", "mean"),
            participant_sd=("spearman_rho", "std"),
            participant_count=("subject_id", "nunique"),
        )
    )
    if averaged.shape[0] != 30 or not averaged["participant_count"].eq(4).all():
        raise RuntimeError(
            "Participant-averaged task-by-ROI matrix is incomplete: "
            f"{averaged.shape}"
        )
    pivot = (
        averaged.pivot(index="roi", columns="task", values="mean_spearman_rho")
        .loc[base.ROI_ORDER, ["freeview", "search"]]
    )

    fig, ax = plt.subplots(figsize=(4.25, 5.0))
    fig.subplots_adjust(left=0.29, right=0.84, bottom=0.055, top=0.90)
    heatmap = ax.imshow(
        pivot.to_numpy(dtype=float),
        cmap="viridis",
        vmin=-0.10,
        vmax=0.95,
        aspect="auto",
    )
    ax.set_xticks([0, 1], ["Free viewing", "Target search"])
    ax.xaxis.tick_top()
    for tick, color in zip(
        ax.get_xticklabels(), (base.FREEVIEW, base.SEARCH), strict=True
    ):
        tick.set_color(color)
        tick.set_fontweight("semibold")
    ax.set_yticks(np.arange(len(base.ROI_ORDER)), base.ROI_ORDER)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = float(pivot.iloc[row, column])
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=contrast_text_color(heatmap.cmap(heatmap.norm(value))),
                fontsize=7.1,
                fontweight="medium",
            )
    for boundary in (4.5, 8.5, 10.5):
        ax.axhline(boundary, color="white", linewidth=1.7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    colorbar_axis = fig.add_axes([0.885, 0.19, 0.025, 0.62])
    colorbar = fig.colorbar(heatmap, cax=colorbar_axis, orientation="vertical")
    colorbar.set_ticks([-0.1, 0.2, 0.5, 0.8])
    colorbar.set_label("Spearman $\\rho$", labelpad=4)
    save_figure(
        fig,
        root,
        "fig2_e_participant_roi_heatmap",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    task_order = {"freeview": 0, "search": 1}
    roi_order = {roi: index for index, roi in enumerate(base.ROI_ORDER)}
    averaged = averaged.assign(
        task_order=averaged["task"].map(task_order),
        roi_order=averaged["roi"].map(roi_order),
    ).sort_values(["task_order", "roi_order"])
    return averaged.drop(columns=["task_order", "roi_order"]).reset_index(drop=True)


def render_fig3_a_freeview_depth(
    root: Path,
    *,
    material: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    score_spec: Mapping[str, Any],
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    image = np.asarray(material["image"])
    panel_index = int(material["panel_index"])
    human = np.asarray(material["free_density"], dtype=float)
    model = {
        anchor: np.asarray(
            arrays[
                legacy.behavioral_claim_array_key(
                    panel_index, layer, "coco_freeview__full"
                )
            ],
            dtype=float,
        )
        for anchor, layer in zip(ANCHORS, LAYERS, strict=True)
    }
    human_peak = float(np.max(human))
    model_peak = max(float(np.max(value)) for value in model.values())
    human_extent = (0.0, float(image.shape[1]), float(image.shape[0]), 0.0)
    model_extent = legacy.inverse_letterbox_density_extent(image)
    scores = [
        float(value) for value in score_spec["freeview_four_depth_ig"]
    ]

    fig, axes = plt.subplots(1, 5, figsize=(11.8, 2.45))
    fig.subplots_adjust(left=0.012, right=0.997, top=0.91, bottom=0.18, wspace=0.018)
    draw_density_cell(
        axes[0],
        image=image,
        density=human,
        peak=human_peak,
        extent=human_extent,
    )
    axes[0].set_title("Human", fontsize=10.0, pad=4)
    for index, anchor in enumerate(ANCHORS, start=1):
        draw_density_cell(
            axes[index],
            image=image,
            density=model[anchor],
            peak=model_peak,
            extent=model_extent,
        )
        axes[index].set_title(
            f"{anchor}{'  best' if anchor == 'a3' else ''}",
            fontsize=10.0,
            pad=4,
            color=ANCHOR_COLORS[anchor],
            fontweight="bold" if anchor == "a3" else "semibold",
        )
        axes[index].text(
            0.5,
            -0.075,
            f"{scores[index - 1]:.3f} bits/fix.",
            transform=axes[index].transAxes,
            ha="center",
            va="top",
            fontsize=8.0,
            color=ANCHOR_COLORS[anchor],
            fontweight="semibold" if anchor in ("a3", "a4") else "normal",
        )
    save_figure(
        fig,
        root,
        f"fig3_a_freeview_depth_p{panel_index}",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    return pd.DataFrame(
        {
            "candidate": [f"p{panel_index}"] * 4,
            "image_id": [str(material["image_id"])] * 4,
            "condition": ["free_viewing"] * 4,
            "anchor": list(ANCHORS),
            "information_gain_bits_per_fixation": scores,
        }
    )


def load_verified_surface_inputs(
    config: Mapping[str, Any],
) -> tuple[Mapping[str, np.ndarray], Mapping[str, Mapping[str, np.ndarray]], Mapping[str, Any]]:
    spec = config["neural_surfaces"]
    archive = resolve(spec["archive"])
    checksum = resolve(spec["archive_checksum"])
    if not archive.is_file() or not checksum.is_file():
        raise FileNotFoundError("Verified DINOv2 neural surface archive is missing")
    if (
        surface_source.archive_checksum(checksum) != surface_source.ARCHIVE_SHA256
        or sha256_file(archive) != surface_source.ARCHIVE_SHA256
    ):
        raise RuntimeError("DINOv2 neural surface archive identity changed")
    surface_config = load_yaml(resolve(spec["config"]))
    surfaces, audit = surface_source.load_layer_surfaces(
        archive=archive, config=surface_config
    )
    geometry_path = resolve(spec["geometry"])
    geometry_manifest_path = resolve(spec["geometry_manifest"])
    geometry_manifest = json.loads(
        geometry_manifest_path.read_text(encoding="utf-8")
    )
    if (
        sha256_file(geometry_path)
        != str(geometry_manifest["normalized_geometry"]["sha256"])
    ):
        raise RuntimeError("fsaverage display geometry identity changed")
    with np.load(geometry_path, allow_pickle=False) as loaded:
        geometry = {key: np.asarray(loaded[key]).copy() for key in loaded.files}
    return geometry, surfaces, audit


def render_fig3_b_cortical_depth_sequence(
    root: Path,
    *,
    geometry: Mapping[str, np.ndarray],
    surfaces: Mapping[str, Mapping[str, np.ndarray]],
    surface_audit: Mapping[str, Any],
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    centered_surfaces: dict[str, dict[str, np.ndarray]] = {
        anchor: {} for anchor in ANCHORS
    }
    centered_values: list[np.ndarray] = []
    for hemisphere in ("lh", "rh"):
        stack = np.stack(
            [np.asarray(surfaces[anchor][hemisphere], dtype=float) for anchor in ANCHORS],
            axis=0,
        )
        finite_count = np.sum(np.isfinite(stack), axis=0)
        vertex_sum = np.nansum(stack, axis=0)
        vertex_mean = np.divide(
            vertex_sum,
            finite_count,
            out=np.full(vertex_sum.shape, np.nan, dtype=float),
            where=finite_count > 0,
        )
        for index, anchor in enumerate(ANCHORS):
            centered = stack[index] - vertex_mean
            centered_surfaces[anchor][hemisphere] = centered
            centered_values.append(centered[np.isfinite(centered)])
    pooled = np.concatenate(centered_values)
    display_bound = float(np.quantile(np.abs(pooled), 0.98))
    if not 0.08 < display_bound < 0.16:
        raise RuntimeError(f"Unexpected centered cortical display range: {display_bound}")
    cmap = mpl.colormaps["RdBu_r"]
    norm = TwoSlopeNorm(vmin=-display_bound, vcenter=0.0, vmax=display_bound)
    fig = plt.figure(figsize=(8.7, 4.15))
    axes = packed_surface_axes(
        fig,
        geometry=geometry,
        hemisphere_grid=(
            ("lh", "lh", "lh", "lh"),
            ("rh", "rh", "rh", "rh"),
        ),
        bounds=(0.048, 0.20, 0.998, 0.925),
        column_gap=0.006,
        row_gap=-0.035,
    )
    for column, (anchor, layer) in enumerate(zip(ANCHORS, LAYERS, strict=True)):
        axes[0, column].set_title(
            f"{anchor}  {layer}",
            color=ANCHOR_COLORS[anchor],
            fontsize=10.0,
            fontweight="bold",
            pad=4,
        )
        for row, hemisphere in enumerate(("lh", "rh")):
            draw_flat_surface(
                axes[row, column],
                geometry=geometry,
                hemisphere=hemisphere,
                scores=centered_surfaces[anchor][hemisphere],
                cmap=cmap,
                norm=norm,
            )
    axes[0, 0].text(
        -0.04,
        0.5,
        "Left hemisphere",
        transform=axes[0, 0].transAxes,
        ha="right",
        va="center",
        rotation=90,
        fontsize=8.5,
        color=base.MUTED,
    )
    axes[1, 0].text(
        -0.04,
        0.5,
        "Right hemisphere",
        transform=axes[1, 0].transAxes,
        ha="right",
        va="center",
        rotation=90,
        fontsize=8.5,
        color=base.MUTED,
    )
    colorbar_axis = fig.add_axes([0.24, 0.065, 0.52, 0.034])
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_ticks([-display_bound, 0.0, display_bound])
    colorbar.ax.set_xticklabels(
        [f"{-display_bound:.2f}", "0", f"+{display_bound:.2f}"]
    )
    colorbar.set_label(
        "Depth-specific deviation from each vertex's four-anchor mean ($\\Delta$ Pearson r)",
        labelpad=4,
    )
    colorbar.outline.set_linewidth(0.65)
    save_figure(
        fig,
        root,
        "fig3_b_dinov2_cortical_depth_sequence",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    rows = []
    for anchor in ANCHORS:
        layer = surface_audit["layers"][anchor]
        rows.append(
            {
                "anchor": anchor,
                "layer": layer["layer"],
                "representation_id": layer["representation_id"],
                "scored_vertices": int(layer["scored_vertices"]),
                "minimum_raw_pearson_r": float(layer["minimum_raw_pearson_r"]),
                "maximum_raw_pearson_r": float(layer["maximum_raw_pearson_r"]),
                "mean_raw_pearson_r": float(layer["mean_raw_pearson_r"]),
                "display_quantity": "raw_pearson_r_minus_vertex_mean_across_a1_to_a4",
                "display_symmetric_bound": display_bound,
            }
        )
    return pd.DataFrame(rows)


def render_fig3_c_preferred_depth(
    root: Path,
    *,
    geometry: Mapping[str, np.ndarray],
    surfaces: Mapping[str, Mapping[str, np.ndarray]],
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    """Render the raw-score argmax surface in a tight, title-free layout."""

    fig = plt.figure(figsize=(6.45, 3.45))
    packed = packed_surface_axes(
        fig,
        geometry=geometry,
        hemisphere_grid=(("lh", "rh"),),
        bounds=(0.02, 0.22, 0.98, 0.955),
        column_gap=0.008,
        row_gap=0.0,
    )
    axes = tuple(packed[0, :])
    rows: list[dict[str, Any]] = []
    for axis, hemisphere in zip(axes, ("lh", "rh"), strict=True):
        rgba, winner, winning_score = preferred_depth_rgba(
            [np.asarray(surfaces[anchor][hemisphere]) for anchor in ANCHORS],
            minimum_accuracy=0.0,
            maximum_accuracy=surface_source.SCORE_MAX,
        )
        draw_flat_surface(
            axis,
            geometry=geometry,
            hemisphere=hemisphere,
            scores=None,
            vertex_rgba=rgba,
        )
        axis.set_title(
            "Left hemisphere" if hemisphere == "lh" else "Right hemisphere",
            fontsize=8.2,
            pad=1.5,
        )
        common = winner >= 0
        for index, anchor in enumerate(ANCHORS):
            selected = winner == index
            rows.append(
                {
                    "hemisphere": hemisphere,
                    "anchor": anchor,
                    "preferred_vertex_count": int(np.sum(selected)),
                    "common_scored_vertices": int(np.sum(common)),
                    "winning_accuracy_mean": float(np.nanmean(winning_score[selected]))
                    if np.any(selected)
                    else np.nan,
                }
            )
    handles = [
        Patch(facecolor=color, edgecolor="none", label=anchor)
        for color, anchor in zip(DEPTH_COLORS, ANCHORS, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=False,
        fontsize=8.0,
        title="DINOv2 anchor with highest held-out prediction accuracy",
        title_fontsize=8.0,
        handletextpad=0.45,
        columnspacing=1.0,
    )
    save_figure(
        fig,
        root,
        "fig3_c_preferred_cortical_depth",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    return pd.DataFrame(rows)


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


def render_fig3_d_centered_correspondence(
    root: Path,
    *,
    centered: pd.DataFrame,
    stats: pd.DataFrame,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> None:
    x_column = "behavior_centered_within_model"
    y_columns = [
        f"{base.SYSTEM_COLUMNS[system]}_centered" for system in SYSTEM_ORDER
    ]
    x_bound = float(np.max(np.abs(centered[x_column].to_numpy(dtype=float)))) * 1.08
    y_bound = float(
        np.max(np.abs(centered[y_columns].to_numpy(dtype=float)))
    ) * 1.08
    fig, axes = plt.subplots(
        2, 2, figsize=(8.4, 6.6), sharex=True, sharey=True
    )
    fig.subplots_adjust(
        left=0.11, right=0.985, top=0.925, bottom=0.12, wspace=0.12, hspace=0.18
    )
    for ax, system in zip(axes.flat, SYSTEM_ORDER, strict=True):
        neural_column = f"{base.SYSTEM_COLUMNS[system]}_centered"
        for _, model in centered.groupby("model_id", sort=False):
            ordered = model.sort_values("anchor_number")
            ax.plot(
                ordered[x_column],
                ordered[neural_column],
                color="#AEB5BC",
                alpha=0.46,
                linewidth=0.8,
                zorder=1,
            )
        for anchor in ANCHORS:
            subset = centered.loc[centered["anchor"].eq(anchor)]
            ax.scatter(
                subset[x_column],
                subset[neural_column],
                s=28,
                color=ANCHOR_COLORS[anchor],
                alpha=0.82,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
        stat = stats.loc[stats["region"].eq(system)].iloc[0]
        ax.text(
            0.035,
            0.95,
            rf"$\rho$ = {float(stat['estimate']):.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.0,
            fontweight="semibold",
            color=base.TEXT,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 1.5,
            },
        )
        ax.axhline(0, color="#C4C9CF", linewidth=0.7, zorder=0)
        ax.axvline(0, color="#C4C9CF", linewidth=0.7, zorder=0)
        ax.set_title(SYSTEM_LABELS[system], fontsize=9.5)
        ax.set_xlim(-x_bound, x_bound)
        ax.set_ylim(-y_bound, y_bound)
        clean_axis(ax)
    fig.supxlabel(
        "Within-model centered fixation accessibility (bits/fixation)",
        fontsize=9.0,
        y=0.035,
    )
    fig.supylabel(
        "Within-model centered cortical prediction (Pearson r)",
        fontsize=9.0,
        x=0.02,
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=ANCHOR_COLORS[anchor],
            label=anchor,
            markersize=5.0,
        )
        for anchor in ANCHORS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=4,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.9,
    )
    save_figure(
        fig,
        root,
        "fig3_d_centered_depth_correspondence",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )


def render_fig4_a_behavior_ranking(
    root: Path,
    models: pd.DataFrame,
    *,
    human_value: float,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    selected = models.sort_values("behavior_score", ascending=True).reset_index(
        drop=True
    )
    if selected.shape[0] != 15 or selected["model_id"].nunique() != 15:
        raise RuntimeError("Model ranking table changed")
    y = np.arange(len(selected))
    colors = [
        base.DINOV2 if model_id == "vit_small_patch14_dinov2" else "#A9BDD2"
        for model_id in selected["model_id"]
    ]
    fig, ax = plt.subplots(figsize=(7.4, 6.15), layout="constrained")
    ax.barh(
        y,
        selected["behavior_score"],
        color=colors,
        edgecolor="none",
        height=0.68,
        zorder=2,
    )
    lower = (
        selected["behavior_score"] - selected["behavior_bootstrap_ci_low"]
    ).to_numpy(dtype=float)
    upper = (
        selected["behavior_bootstrap_ci_high"] - selected["behavior_score"]
    ).to_numpy(dtype=float)
    ax.errorbar(
        selected["behavior_score"],
        y,
        xerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="#36414B",
        elinewidth=0.9,
        capsize=2.0,
        capthick=0.9,
        zorder=3,
    )
    for yy, value, model_id in zip(
        y,
        selected["behavior_score"],
        selected["model_id"],
        strict=True,
    ):
        ax.text(
            float(value) + 0.010,
            yy,
            f"{float(value):.3f}",
            ha="left",
            va="center",
            fontsize=8.0,
            color=base.DINOV2
            if model_id == "vit_small_patch14_dinov2"
            else base.TEXT,
            fontweight="bold"
            if model_id == "vit_small_patch14_dinov2"
            else "normal",
        )
    ax.axvline(
        human_value,
        color="#4D535A",
        linestyle="--",
        linewidth=1.25,
        zorder=1,
    )
    ax.text(
        human_value - 0.008,
        (len(selected) - 1) / 2,
        f"Finite-observer reference  {human_value:.3f}",
        ha="right",
        va="center",
        rotation=90,
        fontsize=8.0,
        color="#4D535A",
        fontweight="semibold",
    )
    ax.set_yticks(
        y, [MODEL_SHORT[model_id] for model_id in selected["model_id"]]
    )
    ax.set_xlim(0.0, 0.82)
    ax.set_ylim(-0.7, len(selected) - 0.05)
    ax.set_xlabel("Held-out fixation information gain (bits/fixation)")
    clean_axis(ax, grid_axis="x")
    return_frame = selected.copy()
    save_figure(
        fig,
        root,
        "fig4_a_behavior_model_ranking",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    return return_frame


def render_fig4_b_roi_distributions(
    root: Path,
    neural_roi: pd.DataFrame,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(7.2, 5.5), layout="constrained")
    base.plot_roi_distributions(ax, neural_roi)
    ax.set_title("")
    clean_axis(ax)
    save_figure(
        fig,
        root,
        "fig4_b_roi_neural_distributions",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    rows = []
    for roi in base.ROI_ORDER:
        values = neural_roi.loc[neural_roi["roi"].eq(roi), "raw_pearson_r"].dropna()
        rows.append(
            {
                "roi": roi,
                "n": int(values.size),
                "mean_raw_pearson_r": float(values.mean()),
                "median_raw_pearson_r": float(values.median()),
                "q25_raw_pearson_r": float(values.quantile(0.25)),
                "q75_raw_pearson_r": float(values.quantile(0.75)),
            }
        )
    return pd.DataFrame(rows)


def render_fig4_c_model_landscape(
    root: Path,
    model_scores: pd.DataFrame,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(6.4, 4.85), layout="constrained")
    legacy.plot_model_landscape(ax, model_scores)
    ax.set_title("")
    clean_axis(ax)
    save_figure(
        fig,
        root,
        "fig4_c_model_landscape",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    return model_scores[
        [
            "model_id",
            "model_label",
            "behavior_score",
            "neural_mean_four_composites",
        ]
    ].copy()


def render_fig4_d_rank_stability(
    root: Path,
    rank_landscape: pd.DataFrame,
    rank_stability: pd.DataFrame,
    *,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = rank_landscape.loc[
        rank_landscape["profile"].eq("canonical")
        & rank_landscape["dataset"].isin(DATASET_ORDER)
    ].copy()
    if selected.shape[0] != 45 or selected["model_id"].nunique() != 15:
        raise RuntimeError(f"Canonical cross-dataset rank panel changed: {selected.shape}")
    pivot = selected.pivot(index="model_id", columns="dataset", values="behavior_rank").loc[
        :, list(DATASET_ORDER)
    ]
    order = pivot.mean(axis=1).sort_values().index
    pivot = pivot.loc[order]

    canonical_pairs = rank_stability.loc[
        rank_stability["axis_left"].str.endswith("__canonical")
        & rank_stability["axis_right"].str.endswith("__canonical")
    ].copy()
    if canonical_pairs.shape[0] != 3:
        raise RuntimeError("Expected three canonical cross-dataset rank correlations")

    pair_values: dict[frozenset[str], float] = {}
    for row in canonical_pairs.itertuples(index=False):
        left_dataset = str(row.axis_left).split("__", maxsplit=1)[0]
        right_dataset = str(row.axis_right).split("__", maxsplit=1)[0]
        pair_values[frozenset((left_dataset, right_dataset))] = float(
            row.spearman_rho_across_15_models
        )
    pair_order = (
        ("coco", "cat2000"),
        ("coco", "salicon"),
        ("cat2000", "salicon"),
    )
    correlations = np.asarray(
        [pair_values[frozenset(pair)] for pair in pair_order], dtype=float
    )
    pair_labels = [
        f"{DATASET_LABELS[left]} vs {DATASET_LABELS[right]}"
        for left, right in pair_order
    ]

    fig, ax = plt.subplots(figsize=(6.4, 2.45))
    fig.subplots_adjust(left=0.29, right=0.985, top=0.94, bottom=0.25)
    y = np.arange(len(pair_order))
    ax.barh(
        y,
        correlations,
        height=0.58,
        color=base.DINOV2,
        alpha=0.82,
        zorder=2,
    )
    for position, value in zip(y, correlations, strict=True):
        ax.text(
            value - 0.025,
            position,
            rf"$\rho$ = {value:.2f}",
            ha="right",
            va="center",
            fontsize=9.0,
            fontweight="semibold",
            color="white",
            zorder=3,
        )
    ax.set_yticks(y, pair_labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel(r"Rank-order agreement across 15 models (Spearman $\rho$)")
    ax.tick_params(axis="y", length=0)
    clean_axis(ax, grid_axis="x")
    save_figure(
        fig,
        root,
        "fig4_d_cross_dataset_rank_stability",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    selected["model_mean_canonical_rank"] = selected["model_id"].map(
        pivot.mean(axis=1).to_dict()
    )
    return selected, canonical_pairs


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


def render_trajectory(
    root: Path,
    layers: pd.DataFrame,
    *,
    value_column: str,
    y_label: str,
    stem: str,
    dpi: int,
    formats: Sequence[str],
    outputs: list[dict[str, Any]],
) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(8.4, 5.45), layout="constrained")
    for model_id, model in layers.groupby("model_id", sort=False):
        ordered = model.sort_values("anchor_number")
        x = ordered["anchor_number"].to_numpy(dtype=float)
        y = ordered[value_column].to_numpy(dtype=float)
        if model_id in HIGHLIGHTS:
            _, color = HIGHLIGHTS[model_id]
            ax.plot(
                x,
                y,
                color=color,
                linewidth=2.45,
                marker="o",
                markersize=4.8,
                zorder=4,
            )
        elif model_id == "adaptivenn_deit_small":
            ax.plot(
                x,
                y,
                color=ADAPTIVE_LINE_COLOR,
                linewidth=1.35,
                linestyle="--",
                marker="D",
                markersize=4.0,
                markerfacecolor="white",
                markeredgecolor=ADAPTIVE_LINE_COLOR,
                zorder=3,
            )
        else:
            ax.plot(
                x,
                y,
                color="#BCC2C8",
                linewidth=1.0,
                alpha=0.84,
                zorder=1,
            )
    mean_rows = (
        layers.groupby(["anchor", "anchor_number"], as_index=False)[value_column]
        .mean()
        .sort_values("anchor_number")
    )
    ax.plot(
        mean_rows["anchor_number"],
        mean_rows[value_column],
        color="#151B22",
        linewidth=2.9,
        marker="o",
        markersize=5.3,
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=3,
    )
    endpoint_rows = layers.loc[
        layers["model_id"].isin(TRAJECTORY_LABEL_MODELS)
        & layers["anchor"].eq("a4")
    ]
    endpoints = dict(
        zip(
            endpoint_rows["model_id"],
            endpoint_rows[value_column].astype(float),
            strict=True,
        )
    )
    endpoints["__mean__"] = float(
        mean_rows.loc[mean_rows["anchor"].eq("a4"), value_column].iloc[0]
    )
    data_range = float(layers[value_column].max() - layers[value_column].min())
    positions = spread_label_positions(
        endpoints, minimum_gap=max(data_range * 0.055, 0.0045)
    )
    for model_id, endpoint in endpoints.items():
        if model_id == "__mean__":
            label, color = "Across-model mean", "#151B22"
            model = mean_rows
        elif model_id == "adaptivenn_deit_small":
            label, color = "AdaptiveNN", ADAPTIVE_LINE_COLOR
            model = layers.loc[layers["model_id"].eq(model_id)].sort_values(
                "anchor_number"
            )
        else:
            label, color = HIGHLIGHTS[model_id]
            model = layers.loc[layers["model_id"].eq(model_id)].sort_values(
                "anchor_number"
            )
        a3 = float(model.loc[model["anchor"].eq("a3"), value_column].iloc[0])
        a4 = float(model.loc[model["anchor"].eq("a4"), value_column].iloc[0])
        direct = f"{label}  {a3:.3f} -> {a4:.3f}"
        ax.annotate(
            direct,
            xy=(4.0, endpoint),
            xytext=(4.16, positions[model_id]),
            ha="left",
            va="center",
            fontsize=8.0,
            color=color,
            fontweight="bold" if model_id == "__mean__" else "semibold",
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.75},
            clip_on=False,
        )
    ax.axvspan(3.0, 4.0, color="#7B848E", alpha=0.07, zorder=0)
    ax.text(
        3.5,
        0.985,
        "terminal stage",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=7.5,
        color=base.MUTED,
    )
    ax.set_xticks([1, 2, 3, 4], ANCHORS)
    ax.set_xlim(0.82, 5.08)
    margin = max(data_range * 0.09, 0.006)
    ax.set_ylim(
        float(layers[value_column].min()) - margin,
        float(layers[value_column].max()) + margin,
    )
    ax.set_xlabel("Ordered representation anchor")
    ax.set_ylabel(y_label)
    clean_axis(ax, grid_axis="y")
    save_figure(
        fig,
        root,
        stem,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    returned = layers[
        ["model_id", "model_label", "anchor", "anchor_number", value_column]
    ].copy()
    mean_output = mean_rows.copy()
    mean_output["model_id"] = "all_model_mean"
    mean_output["model_label"] = "Across-model mean"
    mean_output = mean_output[
        ["model_id", "model_label", "anchor", "anchor_number", value_column]
    ]
    return pd.concat([returned, mean_output], ignore_index=True)


def write_inventory(root: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    path = root / "panel_inventory.csv"
    fieldnames = [
        "figure",
        "panel",
        "stem",
        "status",
        "visual_form",
        "primary_source",
        "review_note",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_contact_sheet(
    root: Path,
    review_root: Path,
    inventory: Sequence[Mapping[str, str]],
) -> Path:
    image_rows = [
        row
        for row in inventory
        if int(row["figure"]) >= 2
    ]
    columns = 3
    rows = int(np.ceil(len(image_rows) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(17.0, rows * 4.4))
    flat_axes = np.asarray(axes).reshape(-1)
    for ax, row in zip(flat_axes, image_rows, strict=False):
        image_path = root / f"{row['stem']}.png"
        image = np.asarray(Image.open(image_path).convert("RGB"))
        ax.imshow(image)
        ax.set_axis_off()
        ax.set_title(
            f"Figure {row['figure']}{row['panel']} - {row['stem']}",
            fontsize=9.0,
            loc="left",
            pad=5,
        )
    for ax in flat_axes[len(image_rows) :]:
        ax.set_axis_off()
    fig.suptitle(
        "SUBPANEL REVIEW INDEX - NOT A MANUSCRIPT FIGURE",
        fontsize=14.0,
        fontweight="bold",
        y=0.998,
    )
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.985))
    path = review_root / "subpanel_contact_sheet.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return path


def build_readme() -> str:
    return """# Paper 1 figure assets and full compositions

This directory contains the 19 standalone PDF/PNG review panels and the five
composed numbered figures. The composites are generated by
`scripts/generate_paper1_full_figures_v1.py`; their provenance and QA state are
recorded in `full_figure_manifest.json`. Manuscript integration is intentionally
outside this pass.

## Standalone locked examples

- Figure 2A: candidate p10, COCO 000000491856, target chair.
- Supplementary candidate: p7, COCO 000000374782, free-viewing depth sequence.

## Composition policy

Result panels contain no overarching panel title, panel letter, or explanatory
footnote. They retain only intrinsic axes, row/column identities, facet labels,
legends, and direct data annotations. The five `figure*.{png,pdf}` files add the
uniform declarative headings and panel letters exactly once at composition time.

The final main Figure 3 remaps the standalone assets deliberately: final 3A is
the DINOv2 cortical depth sequence (standalone 3B), final 3B is the centered
behavior/cortex correspondence (standalone 3D), and final 3C is the preferred-
depth cortical surface (standalone 3C). The p7 free-viewing sequence is not in
the main composition. Figure 5 contains A and B only.

## Review order

Use panel_inventory.csv as the authoritative checklist. Inspect each PNG at
ordinary manuscript zoom, then inspect the corresponding PDF render in
review/pdf_renders. For the composites, inspect `figure1_...` through
`figure5_...` and their independent PDF renders. The full-figure overview is
`review/full_figure_contact_sheet.png`; it is an index, not a replacement for
embedded-scale inspection.

The Figure 1 motifs are copied unchanged. Successful preliminary result designs
are redrawn from their existing data so typography, spacing, and title policy
are consistent. Figure 2E is the participant-averaged task-by-ROI summary.
Figure 4C is the labeled model landscape; Figure 4D is the concise pairwise
cross-dataset rank-stability summary. The ambiguous standalone accuracy surface
is not part of the main-figure panel set.
"""


def inventory_rows(config: Mapping[str, Any]) -> list[dict[str, str]]:
    reused_sources = config["reusable_panels"]
    return [
        {"figure": "1", "panel": "A", "stem": "fig1_a_freeview_fixations", "status": "reused", "visual_form": "fixation illustration", "primary_source": reused_sources["fig1_a_freeview_fixations"], "review_note": "Reusable schematic motif only"},
        {"figure": "1", "panel": "B", "stem": "fig1_b_search_fixations", "status": "reused", "visual_form": "fixation illustration", "primary_source": reused_sources["fig1_b_search_fixations"], "review_note": "Reusable schematic motif only"},
        {"figure": "1", "panel": "C", "stem": "fig1_c_predicted_cortical_response", "status": "reused", "visual_form": "cortical illustration", "primary_source": reused_sources["fig1_c_predicted_cortical_response"], "review_note": "Reusable schematic motif only"},
        {"figure": "1", "panel": "D", "stem": "fig1_d_measured_cortical_response", "status": "reused", "visual_form": "cortical illustration", "primary_source": reused_sources["fig1_d_measured_cortical_response"], "review_note": "Reusable schematic motif only"},
        {"figure": "2", "panel": "A", "stem": "fig2_a_task_switch_p10", "status": "generated", "visual_form": "2 x 5 image-density matrix", "primary_source": legacy.BEHAVIORAL_CLAIM_NPZ, "review_note": "p10 chair; strongest direct task contrast"},
        {"figure": "2", "panel": "B", "stem": "fig2_b_task_depth_profiles", "status": "generated", "visual_form": "two direct depth trajectories", "primary_source": Path(config["task_representation_axis"]["path"]).name, "review_note": "No paired model rows"},
        {"figure": "2", "panel": "C", "stem": "fig2_c_cortical_system_redistribution", "status": "redrawn", "visual_form": "cortical system surfaces", "primary_source": "table_12_task_individual_roi_layer_localization.csv", "review_note": "Preliminary design retained; tighter title-free render"},
        {"figure": "2", "panel": "D", "stem": "fig2_d_roi_task_redistribution", "status": "redrawn", "visual_form": "15-ROI free/search dumbbell", "primary_source": "table_12_task_individual_roi_layer_localization.csv", "review_note": "Only dumbbell in main figures"},
        {"figure": "2", "panel": "E", "stem": "fig2_e_participant_roi_heatmap", "status": "redrawn", "visual_form": "participant-mean 2-task x 15-ROI heatmap", "primary_source": "task_representation_axis.csv + neural_subject_roi_v2.csv", "review_note": "Four-participant mean with contrast-aware cell labels"},
        {"figure": "3", "panel": "A", "stem": "fig3_a_freeview_depth_p7", "status": "generated", "visual_form": "human plus a1-a4 image strip", "primary_source": legacy.BEHAVIORAL_CLAIM_NPZ, "review_note": "p7 has the clearest high-IG a3 > a4 demonstration"},
        {"figure": "3", "panel": "B", "stem": "fig3_b_dinov2_cortical_depth_sequence", "status": "generated", "visual_form": "2 x 4 matched cortical deviation maps", "primary_source": Path(config["neural_surfaces"]["archive"]).name, "review_note": "Vertex-centered shared diverging scale exposes depth differences"},
        {"figure": "3", "panel": "C", "stem": "fig3_c_preferred_cortical_depth", "status": "redrawn", "visual_form": "preferred-depth cortical surface", "primary_source": Path(config["neural_surfaces"]["archive"]).name, "review_note": "Tight matched hemispheres; raw-score argmax preserved"},
        {"figure": "3", "panel": "D", "stem": "fig3_d_centered_depth_correspondence", "status": "generated", "visual_form": "2 x 2 centered scatter facets", "primary_source": "table_06_primary_layer_profiles.csv + table_04_cross_axis_associations.csv", "review_note": "Large facets; no detached number grid"},
        {"figure": "4", "panel": "A", "stem": "fig4_a_behavior_model_ranking", "status": "generated", "visual_form": "horizontal bars with intervals", "primary_source": "table_01_primary_model_scores.csv", "review_note": "Single metric only"},
        {"figure": "4", "panel": "B", "stem": "fig4_b_roi_neural_distributions", "status": "redrawn", "visual_form": "15-ROI box distributions", "primary_source": "neural_subject_roi_v2.csv", "review_note": "Successful preliminary distribution design retained"},
        {"figure": "4", "panel": "C", "stem": "fig4_c_model_landscape", "status": "redrawn", "visual_form": "directly labeled model scatter", "primary_source": "table_01_primary_model_scores.csv", "review_note": "Descriptive model geometry"},
        {"figure": "4", "panel": "D", "stem": "fig4_d_cross_dataset_rank_stability", "status": "generated", "visual_form": "three pairwise canonical rank correlations", "primary_source": "table_02_behavior_dataset_profile_landscape.csv + table_02b_behavior_rank_stability.csv", "review_note": "Concise main-text stability summary; full ranks retained in panel data"},
        {"figure": "5", "panel": "A", "stem": "fig5_a_gaze_depth_trajectories", "status": "generated", "visual_form": "all-model depth trajectories plus mean", "primary_source": "table_06_primary_layer_profiles.csv", "review_note": "Consistent endpoint labels include AdaptiveNN and across-model mean"},
        {"figure": "5", "panel": "B", "stem": "fig5_b_neural_depth_trajectories", "status": "generated", "visual_form": "all-model depth trajectories plus mean", "primary_source": "table_06_primary_layer_profiles.csv", "review_note": "Consistent endpoint labels include AdaptiveNN and across-model mean"},
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/paper1_figure_panels_v3_first_principles.yaml",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Allow overwriting this generator's known outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve(args.config)
    config = load_yaml(config_path)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"Unexpected config schema: {config.get('schema_version')}")
    root = resolve(config["output_root"])
    if root.exists() and any(root.iterdir()) and not args.replace:
        raise FileExistsError(f"Output directory is not empty: {root}; pass --replace")
    root.mkdir(parents=True, exist_ok=True)
    data_root = root / "panel_data"
    review_root = root / "review"
    pdf_render_root = review_root / "pdf_renders"
    data_root.mkdir(exist_ok=True)
    review_root.mkdir(exist_ok=True)
    pdf_render_root.mkdir(exist_ok=True)
    if args.replace:
        retire_superseded_outputs(root)

    configure_matplotlib()
    display = config["display"]
    dpi = int(display["png_dpi"])
    formats = tuple(str(value).lower() for value in display["output_formats"])
    if formats != ("png", "pdf"):
        raise RuntimeError(f"Expected PNG and PDF output formats, got {formats}")

    publication_root = resolve(config["publication_materials"]["root"])
    preliminary_root = resolve(
        config["behavioral_replay"]["preliminary_panel_root"]
    )
    parent_config = load_yaml(
        resolve(config["behavioral_replay"]["parent_layout_config"])
    )
    table_paths = {
        "models": publication_root / "table_01_primary_model_scores.csv",
        "rank_landscape": publication_root / "table_02_behavior_dataset_profile_landscape.csv",
        "rank_stability": publication_root / "table_02b_behavior_rank_stability.csv",
        "associations": publication_root / "table_04_cross_axis_associations.csv",
        "layers": publication_root / "table_06_primary_layer_profiles.csv",
        "task_roi": publication_root / "table_12_task_individual_roi_layer_localization.csv",
        "human": publication_root / "table_13_corrected_human_reference.csv",
        "task_axis": resolve(config["task_representation_axis"]["path"]),
    }
    tables = {
        key: pd.read_csv(path, low_memory=False)
        for key, path in table_paths.items()
    }
    human_rows = tables["human"].loc[
        tables["human"]["condition"].eq("coco_freeview__full")
        & tables["human"]["preprocessing_profile"].eq(
            "canonical_letterbox_14x14"
        )
    ]
    if human_rows.shape[0] != 1:
        raise RuntimeError("Corrected human reference is not unique")
    human_value = float(
        human_rows["corrected_human_information_gain_bits_per_fixation"].iloc[0]
    )
    neural_path = resolve(config["neural_inputs"]["subject_roi"])
    neural_roi = pd.read_csv(neural_path, low_memory=False)
    neural_roi = neural_roi.loc[
        neural_roi["preprocessing_profile"].eq("canonical_letterbox_14x14")
        & neural_roi["stratum"].eq("confirmatory")
        & neural_roi["roi"].isin(base.ROI_ORDER)
    ].copy()
    if neural_roi.empty or neural_roi["roi"].nunique() != 15:
        raise RuntimeError("Canonical confirmatory neural ROI panel is incomplete")
    task_subject_rois, task_subject_roi_audit = legacy.derive_task_subject_roi_correspondence(
        tables["task_axis"], neural_roi, tables["task_roi"]
    )

    outputs: list[dict[str, Any]] = []
    data_outputs: list[dict[str, Any]] = []
    copied = copy_reusable_panels(
        root,
        preliminary_root,
        config["reusable_panels"],
        formats,
        outputs,
    )

    materials, arrays, behavior_metadata = load_behavioral_materials(
        preliminary_root, parent_config
    )
    task_candidate = int(
        config["behavioral_replay"]["task_example_candidate"]
    )
    depth_candidate = int(
        config["behavioral_replay"]["freeview_depth_candidate"]
    )
    fig2a_data = render_fig2_a_task_switch(
        root,
        material=select_material(materials, task_candidate),
        arrays=arrays,
        score_spec=selected_example_spec(behavior_metadata, task_candidate),
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig2a_data,
        data_root,
        f"fig2_a_task_switch_p{task_candidate}",
        data_outputs,
        root,
    )

    task_rows, task_summary = primary_task_profiles(tables["task_axis"])
    render_fig2_b_task_profiles(
        root,
        task_summary,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        task_summary,
        data_root,
        "fig2_b_task_depth_profiles",
        data_outputs,
        root,
    )
    write_panel_data(
        task_rows,
        data_root,
        "fig2_b_task_depth_profiles_model_rows",
        data_outputs,
        root,
    )
    fig2c_audit = render_fig2_c_cortical_redistribution(
        root,
        tables["task_roi"],
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        tables["task_roi"],
        data_root,
        "fig2_c_cortical_system_redistribution",
        data_outputs,
        root,
    )
    render_fig2_d_roi_redistribution(
        root,
        tables["task_roi"],
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        tables["task_roi"],
        data_root,
        "fig2_d_roi_task_redistribution",
        data_outputs,
        root,
    )
    fig2e_data = render_fig2_e_participant_heatmap(
        root,
        task_subject_rois,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig2e_data,
        data_root,
        "fig2_e_participant_roi_heatmap",
        data_outputs,
        root,
    )

    fig3a_data = render_fig3_a_freeview_depth(
        root,
        material=select_material(materials, depth_candidate),
        arrays=arrays,
        score_spec=selected_example_spec(behavior_metadata, depth_candidate),
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig3a_data,
        data_root,
        f"fig3_a_freeview_depth_p{depth_candidate}",
        data_outputs,
        root,
    )

    geometry, surfaces, surface_audit = load_verified_surface_inputs(config)
    fig3b_data = render_fig3_b_cortical_depth_sequence(
        root,
        geometry=geometry,
        surfaces=surfaces,
        surface_audit=surface_audit,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig3b_data,
        data_root,
        "fig3_b_dinov2_cortical_depth_sequence",
        data_outputs,
        root,
    )
    fig3c_data = render_fig3_c_preferred_depth(
        root,
        geometry=geometry,
        surfaces=surfaces,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig3c_data,
        data_root,
        "fig3_c_preferred_cortical_depth",
        data_outputs,
        root,
    )

    centered, centered_stats = centered_depth_data(
        tables["layers"], tables["associations"]
    )
    render_fig3_d_centered_correspondence(
        root,
        centered=centered,
        stats=centered_stats,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        centered,
        data_root,
        "fig3_d_centered_depth_correspondence",
        data_outputs,
        root,
    )
    write_panel_data(
        centered_stats,
        data_root,
        "fig3_d_centered_depth_correspondence_statistics",
        data_outputs,
        root,
    )

    fig4a_data = render_fig4_a_behavior_ranking(
        root,
        tables["models"],
        human_value=human_value,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig4a_data,
        data_root,
        "fig4_a_behavior_model_ranking",
        data_outputs,
        root,
    )
    fig4b_data = render_fig4_b_roi_distributions(
        root,
        neural_roi,
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig4b_data,
        data_root,
        "fig4_b_roi_neural_distributions",
        data_outputs,
        root,
    )
    fig4c_data = render_fig4_c_model_landscape(
        root,
        tables["models"],
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig4c_data,
        data_root,
        "fig4_c_model_landscape",
        data_outputs,
        root,
    )
    fig4d_data, fig4d_stats = render_fig4_d_rank_stability(
        root,
        tables["rank_landscape"],
        tables["rank_stability"],
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig4d_data,
        data_root,
        "fig4_d_cross_dataset_rank_stability",
        data_outputs,
        root,
    )
    write_panel_data(
        fig4d_stats,
        data_root,
        "fig4_d_cross_dataset_rank_stability_statistics",
        data_outputs,
        root,
    )

    fig5a_data = render_trajectory(
        root,
        tables["layers"],
        value_column="behavior_score",
        y_label="Fixation information gain (bits/fixation)",
        stem="fig5_a_gaze_depth_trajectories",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig5a_data,
        data_root,
        "fig5_a_gaze_depth_trajectories",
        data_outputs,
        root,
    )
    fig5b_data = render_trajectory(
        root,
        tables["layers"],
        value_column="neural_mean_four_composites",
        y_label="Mean cortical prediction (Pearson r)",
        stem="fig5_b_neural_depth_trajectories",
        dpi=dpi,
        formats=formats,
        outputs=outputs,
    )
    write_panel_data(
        fig5b_data,
        data_root,
        "fig5_b_neural_depth_trajectories",
        data_outputs,
        root,
    )

    inventory = inventory_rows(config)
    inventory_path = write_inventory(root, inventory)
    outputs.append(record_file(inventory_path, root))
    readme_path = root / "README.md"
    readme_path.write_text(build_readme(), encoding="utf-8", newline="\n")
    outputs.append(record_file(readme_path, root))
    contact_sheet_path = make_contact_sheet(root, review_root, inventory)
    review_outputs = [record_file(contact_sheet_path, root)]

    input_paths = [
        config_path,
        *table_paths.values(),
        neural_path,
        preliminary_root / legacy.BEHAVIORAL_CLAIM_JSON,
        preliminary_root / legacy.BEHAVIORAL_CLAIM_NPZ,
        resolve(config["neural_surfaces"]["archive"]),
        resolve(config["neural_surfaces"]["archive_checksum"]),
        resolve(config["neural_surfaces"]["geometry"]),
        resolve(config["neural_surfaces"]["geometry_manifest"]),
        resolve(config["neural_surfaces"]["config"]),
    ]
    panel_pdf_count = sum(
        record["path"].endswith(".pdf") for record in outputs
    )
    panel_png_count = sum(
        record["path"].endswith(".png") for record in outputs
    )
    if panel_pdf_count != 19 or panel_png_count != 19:
        raise RuntimeError(
            f"Expected 19 PDF and 19 PNG panels, got {panel_pdf_count} and {panel_png_count}"
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "version": str(config["version"]),
        "status": "generated_pending_pdf_render_qa",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "standalone_subfigures_only": True,
            "composed_numbered_figures_generated": False,
            "embedded_panel_letters": False,
            "manuscript_modified": False,
            "rejected_v2_renderings_reused": False,
        },
        "locked_examples": {
            "figure2a": {
                "candidate": task_candidate,
                "image_id": str(
                    select_material(materials, task_candidate)["image_id"]
                ),
                "target_category": str(
                    select_material(materials, task_candidate)[
                        "target_category"
                    ]
                ),
            },
            "figure3a": {
                "candidate": depth_candidate,
                "image_id": str(
                    select_material(materials, depth_candidate)["image_id"]
                ),
                "condition": "free_viewing",
            },
        },
        "panel_inventory": inventory,
        "reused_panel_provenance": copied,
        "inputs": [record_file(path) for path in input_paths],
        "panel_outputs": sorted(outputs, key=lambda item: item["path"]),
        "panel_data_outputs": sorted(
            data_outputs, key=lambda item: item["path"]
        ),
        "review_outputs": review_outputs,
        "verification": {
            "panel_pdf_count": panel_pdf_count,
            "panel_png_count": panel_png_count,
            "task_profile_model_anchor_rows": int(task_rows.shape[0]),
            "task_profile_metric": TASK_PROFILE_METRIC,
            "centered_profile_model_anchor_rows": int(centered.shape[0]),
            "cortical_depth_anchors": list(ANCHORS),
            "cortical_surface_archive_verified": True,
            "figure2c_task_surface_audit": fig2c_audit,
            "figure2e_task_subject_roi_audit": task_subject_roi_audit,
            "human_reference_bits_per_fixation": human_value,
            "pdf_render_qa_complete": False,
        },
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "output_root": str(root),
                "standalone_panels": len(inventory),
                "pdfs": panel_pdf_count,
                "pngs": panel_png_count,
                "full_figures": 0,
                "manuscript_edits": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
