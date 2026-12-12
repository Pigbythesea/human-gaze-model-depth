"""Shared components for the publication figures."""

from __future__ import annotations

from publication.cortical_surface import preferred_depth_rgba

import sys

from dataclasses import dataclass

from pathlib import Path

from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl

import matplotlib.pyplot as plt

from matplotlib.font_manager import FontProperties

from matplotlib.textpath import TextPath

from matplotlib.transforms import Bbox

import numpy as np

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from publication import figure_statistics as panels

from publication import figure_data as base

from publication import figure_panels as legacy

from publication.cortical_surface import draw_flat_surface

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "figure_inputs.yaml"

ANCHORS = panels.ANCHORS

LAYERS = panels.LAYERS

ANCHOR_COLORS = panels.ANCHOR_COLORS

SYSTEM_ORDER = panels.SYSTEM_ORDER

MODEL_SHORT = panels.MODEL_SHORT

@dataclass(frozen=True)
class FigureStyle:
    width_inches: float = 12.0
    panel_letter_points: float = 15.0
    axis_label_points: float = 10.0
    tick_points: float = 9.0
    annotation_points: float = 8.5
    legend_points: float = 8.7

STYLE = FigureStyle()

def configure_matplotlib() -> None:
    panels.configure_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": STYLE.tick_points,
            "axes.titlesize": STYLE.axis_label_points,
            "axes.titleweight": "semibold",
            "axes.labelsize": STYLE.axis_label_points,
            "xtick.labelsize": STYLE.tick_points,
            "ytick.labelsize": STYLE.tick_points,
            "legend.fontsize": STYLE.legend_points,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.w_pad": compact_layout_pad_inches(),
            "figure.constrained_layout.h_pad": compact_layout_pad_inches(),
            "figure.constrained_layout.wspace": 0.0,
            "figure.constrained_layout.hspace": 0.0,
        }
    )

def panel_letter(subfig: mpl.figure.SubFigure, letter: str) -> None:
    """Reserve a layout-managed header slot for a panel letter.

    A SubFigure suptitle participates in constrained layout, so its clearance
    follows the rendered glyph instead of a manually selected x/y offset.
    """

    artist = subfig.suptitle(
        letter,
        x=0.0,
        ha="left",
        va="top",
        fontsize=STYLE.panel_letter_points,
        fontweight="bold",
        color=base.TEXT,
    )
    artist.set_in_layout(True)

def compact_layout_pad_inches() -> float:
    """Small edge clearance derived from the active tick-font height."""

    return STYLE.tick_points * 0.18 / 72.0

def make_figure(height_inches: float) -> plt.Figure:
    fig = plt.figure(
        figsize=(STYLE.width_inches, float(height_inches)),
        layout="compressed",
    )
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(
            w_pad=compact_layout_pad_inches(),
            h_pad=compact_layout_pad_inches(),
            wspace=0.0,
            hspace=0.0,
        )
    return fig

def estimated_text_width_inches(labels: Sequence[str], points: float | None = None) -> float:
    """Measure categorical label width with Matplotlib's actual font metrics."""

    point_size = STYLE.tick_points if points is None else float(points)
    properties = FontProperties(family="DejaVu Sans", size=point_size)
    widths = [
        TextPath((0.0, 0.0), str(label), prop=properties).get_extents().width
        for label in labels
        if str(label)
    ]
    return max(widths, default=0.0) / 72.0

def row_panel_height_inches(rows: int) -> float:
    """Minimum height from readable categorical row pitch plus axis bands."""

    row_pitch_points = STYLE.tick_points * 1.75
    axis_bands_points = STYLE.axis_label_points * 4.2
    return (rows * row_pitch_points + axis_bands_points) / 72.0

def clean_axis(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, color=base.GRID, linewidth=0.7, zorder=0)
    ax.tick_params(length=3.0, width=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

@dataclass
class SourceData:
    config: Mapping[str, Any]
    publication_root: Path
    output_root: Path
    preliminary_root: Path
    models: pd.DataFrame
    rank_landscape: pd.DataFrame
    rank_stability: pd.DataFrame
    associations: pd.DataFrame
    layers: pd.DataFrame
    task_roi: pd.DataFrame
    task_axis: pd.DataFrame
    neural_roi: pd.DataFrame
    task_subject_rois: pd.DataFrame
    task_summary: pd.DataFrame
    task_material: Mapping[str, Any]
    task_arrays: Mapping[str, np.ndarray]
    task_score_spec: Mapping[str, Any]
    surface_geometry: Mapping[str, np.ndarray]
    surface_scores: Mapping[str, Mapping[str, np.ndarray]]
    surface_audit: Mapping[str, Any]
    task_surface_geometry: Mapping[str, np.ndarray]
    task_surfaces: Mapping[str, Mapping[str, np.ndarray]]
    human_reference: float

def load_source_data(config_path=None, output_root=None):
    from publication.loaders import load_source_data as load
    return load(config_path, output_root)

def draw_task_example(subfig: mpl.figure.SubFigure, data: SourceData) -> None:
    material = data.task_material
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
            key = legacy.behavioral_claim_array_key(panel_index, layer, assay)
            model[(condition, anchor)] = np.asarray(data.task_arrays[key], dtype=float)
    human_peak = max(float(np.max(value)) for value in human.values())
    model_peak = max(float(np.max(value)) for value in model.values())
    human_extent = (0.0, float(image.shape[1]), float(image.shape[0]), 0.0)
    model_extent = legacy.inverse_letterbox_density_extent(image)
    ig_by_condition = {
        "free": np.asarray(data.task_score_spec["freeview_four_depth_ig"], dtype=float),
        "search": np.asarray(data.task_score_spec["search_four_depth_ig"], dtype=float),
    }
    if any(values.shape != (4,) for values in ig_by_condition.values()):
        raise RuntimeError("Figure 2A IG values do not match the four anchors")

    axes = np.asarray(subfig.subplots(2, 5, squeeze=False))
    for row, condition in enumerate(("free", "search")):
        panels.draw_density_cell(
            axes[row, 0],
            image=image,
            density=human[condition],
            peak=human_peak,
            extent=human_extent,
            bbox=bbox if condition == "search" else None,
        )
        for column, anchor in enumerate(ANCHORS, start=1):
            panels.draw_density_cell(
                axes[row, column],
                image=image,
                density=model[(condition, anchor)],
                peak=model_peak,
                extent=model_extent,
            )
            axes[row, column].text(
                0.035,
                0.045,
                f"IG {ig_by_condition[condition][column - 1]:.3f}",
                transform=axes[row, column].transAxes,
                ha="left",
                va="bottom",
                fontsize=7.7,
                fontweight="semibold",
                color=base.TEXT,
                bbox={
                    "boxstyle": "round,pad=0.18,rounding_size=0.05",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                },
                zorder=8,
            )
    for column, label in enumerate(("Human", "a1", "a2", "a3", "a4")):
        axes[0, column].set_title(
            label,
            fontsize=9.6,
            pad=3,
            color=base.TEXT if column == 0 else ANCHOR_COLORS[label],
            fontweight="bold" if column == 0 else "semibold",
        )
    panel_letter(subfig, "A")
    for axis, label, color in (
        (axes[0, 0], "Free", base.FREEVIEW),
        (axes[1, 0], "Search", base.SEARCH),
    ):
        axis.text(
            -0.07,
            0.5,
            label,
            transform=axis.transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=9.2,
            fontweight="semibold",
            color=color,
        )
    for text_artist in axes[1, 0].texts:
        if text_artist.get_text() == "search target":
            text_artist.set_text(str(material["target_category"]))

def draw_task_profile(subfig: mpl.figure.SubFigure, summary: pd.DataFrame) -> None:
    ax = subfig.subplots()
    panel_letter(subfig, "B")
    x = summary["anchor_number"].to_numpy(dtype=float)
    free = summary["freeview_centered_rank_z"].to_numpy(dtype=float)
    search = summary["search_centered_rank_z"].to_numpy(dtype=float)
    ax.axhline(0.0, color="#8F969E", linewidth=0.9, zorder=0)
    for values, color, marker, label in (
        (free, base.FREEVIEW, "o", "Free"),
        (search, base.SEARCH, "s", "Search"),
    ):
        ax.plot(x, values, color=color, marker=marker, markersize=6.2, linewidth=2.7, zorder=3)
        ax.annotate(
            label,
            xy=(4.0, values[-1]),
            xytext=(7.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10.5,
            color=color,
            fontweight="semibold",
            annotation_clip=False,
        )
    ax.set_xticks([1, 2, 3, 4], ANCHORS)
    ax.set_xlim(0.86, 4.78)
    data_min = float(min(np.min(free), np.min(search)))
    data_max = float(max(np.max(free), np.max(search)))
    data_pad = (data_max - data_min) * 0.12
    ax.set_ylim(data_min - data_pad, data_max + data_pad)
    ax.set_xlabel("")
    ax.set_ylabel("Rank z-score", fontsize=11.5)
    clean_axis(ax, grid_axis="y")

def draw_task_cortical_surface(subfig: mpl.figure.SubFigure, data: SourceData) -> None:
    geometry = data.task_surface_geometry
    cmap = mpl.colormaps["inferno"]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=0.9)
    axes = np.asarray(subfig.subplots(2, 2, squeeze=False))
    for row, task_name in enumerate(("freeview", "search")):
        for column, hemisphere in enumerate(("lh", "rh")):
            draw_flat_surface(
                axes[row, column],
                geometry=geometry,
                hemisphere=hemisphere,
                scores=data.task_surfaces[task_name][hemisphere],
                cmap=cmap,
                norm=norm,
            )
    panel_letter(subfig, "C")
    axes[0, 0].set_title("LH", fontsize=9.0, pad=1.5)
    axes[0, 1].set_title("RH", fontsize=9.0, pad=1.5)
    for axis, label, color in (
        (axes[0, 0], "Free", base.FREEVIEW),
        (axes[1, 0], "Search", base.SEARCH),
    ):
        axis.text(
            -0.035,
            0.5,
            label,
            transform=axis.transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=9.0,
            fontweight="semibold",
            color=color,
        )
    colorbar = subfig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes.ravel().tolist(),
        orientation="horizontal",
        location="bottom",
        pad=0.018,
        fraction=0.055,
        aspect=36,
        shrink=0.50,
    )
    colorbar.set_ticks([0.0, 0.3, 0.6, 0.9])
    colorbar.set_label("Gaze-brain alignment ($\\rho$)", labelpad=2)
    colorbar.outline.set_linewidth(0.65)
    colorbar.ax.tick_params(labelsize=8.2, pad=1)

def draw_roi_task(subfig: mpl.figure.SubFigure, roi_task: pd.DataFrame) -> None:
    ax = subfig.subplots()
    panel_letter(subfig, "D")
    frame = roi_task.set_index("roi").loc[base.ROI_ORDER].reset_index()
    y = np.arange(len(frame))[::-1]
    for index, row in frame.iterrows():
        yy = y[index]
        free = float(row["freeview_spearman_rho"])
        search = float(row["search_spearman_rho"])
        ax.plot([free, search], [yy, yy], color="#A7ADB4", linewidth=1.5, zorder=1)
        ax.scatter(free, yy, s=38, color=base.FREEVIEW, marker="o", edgecolor="white", linewidth=0.55, zorder=3)
        ax.scatter(search, yy, s=41, color=base.SEARCH, marker="s", edgecolor="white", linewidth=0.55, zorder=3)
    for boundary in (9.5, 5.5, 3.5):
        ax.axhline(boundary, color="#C8CDD3", linewidth=0.85)
    ax.set_yticks(y, frame["roi"])
    observed = frame[["freeview_spearman_rho", "search_spearman_rho"]].to_numpy(dtype=float)
    observed_range = float(np.ptp(observed))
    observed_pad = max(0.06, observed_range * 0.08)
    ax.set_xlim(float(np.min(observed)) - observed_pad, float(np.max(observed)) + observed_pad)
    ax.set_xlabel("Gaze-brain alignment ($\\rho$)")
    ax.grid(axis="x", color=base.GRID, linewidth=0.7)
    first = frame.iloc[0]
    for column, label, color in (
        ("freeview_spearman_rho", "Free", base.FREEVIEW),
        ("search_spearman_rho", "Search", base.SEARCH),
    ):
        ax.annotate(
            label,
            xy=(float(first[column]), float(y[0])),
            xytext=(0.0, 8.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=color,
            fontweight="semibold",
            annotation_clip=False,
        )
    clean_axis(ax)

def centered_cortical_surfaces(
    surfaces: Mapping[str, Mapping[str, np.ndarray]],
) -> tuple[dict[str, dict[str, np.ndarray]], float]:
    centered: dict[str, dict[str, np.ndarray]] = {anchor: {} for anchor in ANCHORS}
    pooled: list[np.ndarray] = []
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
            values = stack[index] - vertex_mean
            centered[anchor][hemisphere] = values
            pooled.append(values[np.isfinite(values)])
    display_bound = float(np.quantile(np.abs(np.concatenate(pooled)), 0.98))
    if not 0.08 < display_bound < 0.16:
        raise RuntimeError(f"Unexpected centered cortical range: {display_bound}")
    return centered, display_bound

def draw_behavior_ranking(subfig: mpl.figure.SubFigure, data: SourceData) -> None:
    selected = data.models.sort_values("behavior_score", ascending=True).reset_index(drop=True)
    if selected.shape[0] != 15:
        raise RuntimeError("Behavioral ranking no longer has 15 models")
    ax = subfig.subplots()
    panel_letter(subfig, "A")
    y = np.arange(len(selected))
    colors = [
        base.DINOV2 if model_id == "vit_small_patch14_dinov2" else "#A9BDD2"
        for model_id in selected["model_id"]
    ]
    ax.barh(y, selected["behavior_score"], color=colors, edgecolor="none", height=0.68, zorder=2)
    lower = (selected["behavior_score"] - selected["behavior_bootstrap_ci_low"]).to_numpy(dtype=float)
    upper = (selected["behavior_bootstrap_ci_high"] - selected["behavior_score"]).to_numpy(dtype=float)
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
    maximum = float(selected["behavior_bootstrap_ci_high"].max())
    value_pad = max(maximum * 0.012, 0.006)
    for yy, value, upper_ci, model_id in zip(
        y,
        selected["behavior_score"],
        selected["behavior_bootstrap_ci_high"],
        selected["model_id"],
        strict=True,
    ):
        ax.text(
            float(upper_ci) + value_pad,
            yy,
            f"{float(value):.3f}",
            ha="left",
            va="center",
            fontsize=8.1,
            color=base.DINOV2 if model_id == "vit_small_patch14_dinov2" else base.TEXT,
            fontweight="bold" if model_id == "vit_small_patch14_dinov2" else "normal",
        )
    ax.set_yticks(y, [MODEL_SHORT[model_id] for model_id in selected["model_id"]])
    ax.set_xlim(0.0, maximum * 1.16)
    ax.set_ylim(-0.7, len(selected) - 0.05)
    ax.set_xlabel("Fixation IG (bits/fix.)")
    clean_axis(ax, grid_axis="x")

def bbox_overlap_area(left: Bbox, right: Bbox) -> float:
    """Return intersection area for two display-coordinate bounding boxes."""

    width = max(0.0, min(left.x1, right.x1) - max(left.x0, right.x0))
    height = max(0.0, min(left.y1, right.y1) - max(left.y0, right.y0))
    return width * height

def local_point_label_layout(
    ax: plt.Axes,
    points: Sequence[tuple[float, float]],
    labels: Sequence[str],
    *,
    priority_labels: set[str],
    font_points: float,
) -> list[tuple[float, float]]:
    """Place point labels locally using measured glyph boxes and collisions.

    Candidate positions are generated around each point in display space.  The
    selected position minimizes label overlap, point occlusion, boundary
    overflow, and leader length in that order.  This replaces the former table
    of hand-authored data coordinates while remaining deterministic.
    """

    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    dpi_scale = figure.dpi / 72.0
    font_height = font_points * 1.18 * dpi_scale
    pad = font_points * 0.42 * dpi_scale
    point_pixels = [np.asarray(ax.transData.transform(point), dtype=float) for point in points]
    point_boxes = [Bbox.from_bounds(point[0] - pad, point[1] - pad, 2.0 * pad, 2.0 * pad) for point in point_pixels]
    text_widths = [
        max(estimated_text_width_inches([label], font_points) * figure.dpi * 1.08, font_height)
        for label in labels
    ]
    placements: list[Bbox | None] = [None] * len(labels)
    centers: list[np.ndarray | None] = [None] * len(labels)
    order = sorted(
        range(len(labels)),
        key=lambda index: (labels[index] not in priority_labels, -point_pixels[index][1], point_pixels[index][0]),
    )
    directions = (
        np.asarray((1.0, 0.0)),
        np.asarray((-1.0, 0.0)),
        np.asarray((1.0, 1.0)),
        np.asarray((-1.0, 1.0)),
        np.asarray((1.0, -1.0)),
        np.asarray((-1.0, -1.0)),
        np.asarray((0.0, 1.0)),
        np.asarray((0.0, -1.0)),
    )
    for index in order:
        point = point_pixels[index]
        width = text_widths[index]
        height = font_height
        candidates: list[tuple[float, Bbox, np.ndarray]] = []
        for radius in (1.0, 1.65, 2.30, 3.0):
            for direction in directions:
                unit = direction / max(float(np.linalg.norm(direction)), 1.0)
                radial_x = width / 2.0 + pad
                radial_y = height / 2.0 + pad
                center = point + np.asarray((unit[0] * radial_x, unit[1] * radial_y)) * radius
                center[0] = float(np.clip(center[0], axes_box.x0 + width / 2.0 + pad, axes_box.x1 - width / 2.0 - pad))
                center[1] = float(np.clip(center[1], axes_box.y0 + height / 2.0 + pad, axes_box.y1 - height / 2.0 - pad))
                box = Bbox.from_bounds(center[0] - width / 2.0, center[1] - height / 2.0, width, height)
                inside_width = max(0.0, min(box.x1, axes_box.x1) - max(box.x0, axes_box.x0))
                inside_height = max(0.0, min(box.y1, axes_box.y1) - max(box.y0, axes_box.y0))
                outside_area = box.width * box.height - inside_width * inside_height
                label_overlap = sum(
                    bbox_overlap_area(box, placed)
                    for placed in placements
                    if placed is not None
                )
                point_overlap = sum(bbox_overlap_area(box, obstacle) for obstacle in point_boxes)
                distance = float(np.linalg.norm(center - point))
                score = outside_area * 1_000_000.0 + label_overlap * 10_000.0 + point_overlap * 100.0 + distance
                candidates.append((score, box, center))
        _, chosen_box, chosen_center = min(candidates, key=lambda candidate: candidate[0])
        placements[index] = chosen_box
        centers[index] = chosen_center
    inverse = ax.transData.inverted()
    return [tuple(inverse.transform(center)) for center in centers if center is not None]

def draw_model_landscape(
    subfig: mpl.figure.SubFigure,
    data: SourceData,
    *,
    letter: str = "B",
) -> None:
    ax = subfig.subplots()
    panel_letter(subfig, letter)
    frame = data.models.copy()
    x = frame["behavior_score"].to_numpy(dtype=float)
    y = frame["neural_mean_four_composites"].to_numpy(dtype=float)
    ax.scatter(x, y, s=38, color="#8D97A2", edgecolor="white", linewidth=0.55, zorder=3)

    x_range = float(np.ptp(x))
    y_range = float(np.ptp(y))
    ax.set_xlim(float(np.min(x)) - x_range * 0.08, float(np.max(x)) + x_range * 0.08)
    ax.set_ylim(float(np.min(y)) - y_range * 0.10, float(np.max(y)) + y_range * 0.10)
    ax.set_xlabel("Fixation IG")
    ax.set_ylabel("Cortical $r$")
    clean_axis(ax)
    ax.grid(color=base.GRID, linewidth=0.6, zorder=0)

    highlight_ids = {
        "vit_small_patch14_dinov2": (base.DINOV2, "o"),
        "siglip_base_patch16": (base.NEURAL, "o"),
        "adaptivenn_deit_small": (panels.ADAPTIVE_LINE_COLOR, "D"),
    }
    indexed = frame.set_index("model_id")
    for model_id, (color, marker) in highlight_ids.items():
        row = indexed.loc[model_id]
        is_adaptive = model_id == "adaptivenn_deit_small"
        ax.scatter(
            float(row["behavior_score"]),
            float(row["neural_mean_four_composites"]),
            s=64 if is_adaptive else 56,
            marker=marker,
            facecolor="white" if is_adaptive else color,
            edgecolor=color,
            linewidth=1.2,
            zorder=5,
        )

    model_ids = frame["model_id"].astype(str).tolist()
    labels = [MODEL_SHORT[model_id] for model_id in model_ids]
    points = list(zip(x, y, strict=True))
    priority_labels = {MODEL_SHORT[model_id] for model_id in highlight_ids}
    label_positions = local_point_label_layout(
        ax,
        points,
        labels,
        priority_labels=priority_labels,
        font_points=7.3,
    )
    highlight_colors = {
        MODEL_SHORT["vit_small_patch14_dinov2"]: base.DINOV2,
        MODEL_SHORT["siglip_base_patch16"]: base.NEURAL,
        MODEL_SHORT["adaptivenn_deit_small"]: panels.ADAPTIVE_LINE_COLOR,
    }
    for point, position, label in zip(points, label_positions, labels, strict=True):
        color = highlight_colors.get(label, base.TEXT)
        annotation = ax.annotate(
            label,
            xy=point,
            xytext=position,
            textcoords="data",
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="semibold" if label in priority_labels else "normal",
            color=color,
            arrowprops={
                "arrowstyle": "-",
                "color": "#AAB1B9",
                "linewidth": 0.48,
                "shrinkA": 2.0,
                "shrinkB": 2.0,
            },
            zorder=4,
        )
        annotation.set_in_layout(False)
    rho = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
    ax.text(
        0.02,
        0.02,
        rf"$\rho$ = {rho:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=base.TEXT,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
        zorder=6,
    )
    rendered_labels = {artist.get_text() for artist in ax.texts}
    missing_labels = set(labels) - rendered_labels
    if missing_labels:
        raise RuntimeError("Figure 4 model landscape is missing labels: " + ", ".join(sorted(missing_labels)))

def canonical_rank_correlations(data: SourceData) -> dict[frozenset[str], float]:
    pairs = data.rank_stability.loc[
        data.rank_stability["axis_left"].str.endswith("__canonical")
        & data.rank_stability["axis_right"].str.endswith("__canonical")
    ]
    if pairs.shape[0] != 3:
        raise RuntimeError("Expected three canonical rank correlations")
    values: dict[frozenset[str], float] = {}
    for row in pairs.itertuples(index=False):
        left = str(row.axis_left).split("__", maxsplit=1)[0]
        right = str(row.axis_right).split("__", maxsplit=1)[0]
        values[frozenset((left, right))] = float(row.spearman_rho_across_15_models)
    return values

def draw_rank_stability(
    subfig: mpl.figure.SubFigure,
    data: SourceData,
    *,
    letter: str = "C",
) -> None:
    datasets = list(panels.DATASET_ORDER)
    values = canonical_rank_correlations(data)
    ax = subfig.subplots()
    panel_letter(subfig, letter)
    triangle_height = float(np.sqrt(3.0) / 2.0)
    positions = {
        datasets[0]: np.asarray((0.50, triangle_height)),
        datasets[1]: np.asarray((0.00, 0.00)),
        datasets[2]: np.asarray((1.00, 0.00)),
    }
    cmap = mpl.colormaps["Blues"]
    norm = mpl.colors.Normalize(vmin=0.82, vmax=1.0)
    for left_index, left in enumerate(datasets):
        for right in datasets[left_index + 1 :]:
            pair = frozenset((left, right))
            value = values[pair]
            start = positions[left]
            end = positions[right]
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=cmap(norm(value)),
                linewidth=1.4 + 2.4 * norm(value),
                solid_capstyle="round",
                zorder=1,
            )
            midpoint = (start + end) / 2.0
            ax.text(
                midpoint[0],
                midpoint[1],
                rf"$\rho$ = {value:.2f}",
                ha="center",
                va="center",
                fontsize=8.7,
                fontweight="semibold",
                color=base.TEXT,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
                zorder=3,
            )
    for dataset, position in positions.items():
        ax.text(
            position[0],
            position[1],
            panels.DATASET_LABELS[dataset],
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color=base.TEXT,
            bbox={
                "boxstyle": "round,pad=0.35,rounding_size=0.12",
                "facecolor": "#EFF4F9",
                "edgecolor": "#7791AB",
                "linewidth": 1.0,
            },
            zorder=4,
        )
    ax.update_datalim(np.stack(list(positions.values())))
    ax.autoscale_view()
    ax.margins(x=0.12, y=0.18)
    ax.set_aspect("auto")
    ax.set_anchor("C")
    ax.set_axis_off()

def compact_delta(value: float) -> str:
    return f"{value:+.3f}"

def draw_trajectory_panel(
    subfig: mpl.figure.SubFigure,
    layers: pd.DataFrame,
    *,
    letter: str,
    value_column: str,
    y_label: str,
) -> None:
    ax = subfig.subplots()
    panel_letter(subfig, letter)
    for model_id, model in layers.groupby("model_id", sort=False):
        ordered = model.sort_values("anchor_number")
        x = ordered["anchor_number"].to_numpy(dtype=float)
        y = ordered[value_column].to_numpy(dtype=float)
        if model_id in panels.HIGHLIGHTS:
            _, color = panels.HIGHLIGHTS[model_id]
            ax.plot(x, y, color=color, linewidth=2.5, marker="o", markersize=5.0, zorder=4)
        elif model_id == "adaptivenn_deit_small":
            ax.plot(
                x,
                y,
                color=panels.ADAPTIVE_LINE_COLOR,
                linewidth=1.45,
                linestyle="--",
                marker="D",
                markersize=4.2,
                markerfacecolor="white",
                markeredgecolor=panels.ADAPTIVE_LINE_COLOR,
                zorder=3,
            )
        else:
            ax.plot(x, y, color="#BCC2C8", linewidth=1.0, alpha=0.82, zorder=1)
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
        markersize=5.4,
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=3,
    )
    endpoints: dict[str, float] = {}
    deltas: dict[str, float] = {}
    for model_id in panels.TRAJECTORY_LABEL_MODELS:
        model = layers.loc[layers["model_id"].eq(model_id)].sort_values("anchor_number")
        a3 = float(model.loc[model["anchor"].eq("a3"), value_column].iloc[0])
        a4 = float(model.loc[model["anchor"].eq("a4"), value_column].iloc[0])
        endpoints[model_id] = a4
        deltas[model_id] = a4 - a3
    mean_a3 = float(mean_rows.loc[mean_rows["anchor"].eq("a3"), value_column].iloc[0])
    mean_a4 = float(mean_rows.loc[mean_rows["anchor"].eq("a4"), value_column].iloc[0])
    endpoints["__mean__"] = mean_a4
    deltas["__mean__"] = mean_a4 - mean_a3

    data_range = float(layers[value_column].max() - layers[value_column].min())
    positions = panels.spread_label_positions(endpoints, minimum_gap=max(data_range * 0.055, 0.0045))
    for model_id, endpoint in endpoints.items():
        if model_id == "__mean__":
            label, color, weight = "Mean", "#151B22", "bold"
        elif model_id == "adaptivenn_deit_small":
            label, color, weight = "AdaptiveNN", panels.ADAPTIVE_LINE_COLOR, "semibold"
        else:
            label, color = panels.HIGHLIGHTS[model_id]
            weight = "semibold"
        ax.annotate(
            f"{label}  {compact_delta(deltas[model_id])}",
            xy=(4.0, endpoint),
            xytext=(4.08, positions[model_id]),
            ha="left",
            va="center",
            fontsize=8.1,
            color=color,
            fontweight=weight,
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.75},
            clip_on=False,
        )
    ax.axvspan(3.0, 4.0, color="#7B848E", alpha=0.07, zorder=0)
    ax.set_xticks([1, 2, 3, 4], ANCHORS)
    ax.set_xlim(0.82, 4.78)
    margin = max(data_range * 0.09, 0.006)
    ax.set_ylim(float(layers[value_column].min()) - margin, float(layers[value_column].max()) + margin)
    ax.set_ylabel(y_label)
    clean_axis(ax, grid_axis="y")
