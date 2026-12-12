#!/usr/bin/env python3
"""Generate the local-only preliminary Paper 1 figure pack.

The script reads the immutable Paper 1 analysis bundle and additive scientific
amendments.  It renders only quantities available locally.  Panels requiring
per-image model or neural predictions are visibly reserved rather than
approximated by a different quantity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "hma.paper1.preliminary_figures_local.v1"

FREEVIEW = "#177E89"
SEARCH = "#D95F02"
NEGATIVE = "#2878B5"
POSITIVE = "#D95F02"
STABLE = "#6B7280"
NEURAL = "#6A51A3"
DINOV2 = "#1F4E79"
DINOV3 = "#2A9D8F"
RESNET = "#A23B3B"
HIERA = "#D08C2F"
GRID = "#D7DBE0"
TEXT = "#20242A"
MUTED = "#68707A"

SYSTEM_LABELS = {
    "early_retinotopic": "Early retinotopic",
    "dorsal_lateral_parietal": "Dorsal / lateral / parietal",
    "ventral_semantic": "Ventral",
    "category_selective": "Category-selective",
}
SYSTEM_COLUMNS = {
    "early_retinotopic": "neural_early_retinotopic",
    "dorsal_lateral_parietal": "neural_dorsal_lateral_parietal",
    "ventral_semantic": "neural_ventral_semantic",
    "category_selective": "neural_category_selective",
}
ROI_ORDER = [
    "V1",
    "V2",
    "V3",
    "hV4",
    "early",
    "lateral",
    "midlateral",
    "midparietal",
    "parietal",
    "midventral",
    "ventral",
    "face",
    "place",
    "body",
    "word",
]


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def io_path(path: Path) -> Path:
    """Use an extended Win32 path for long/ACL-sensitive output trees."""

    resolved = path.resolve()
    if os.name == "nt" and not str(resolved).startswith("\\\\?\\"):
        return Path("\\\\?\\" + str(resolved))
    return resolved


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with io_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(io_path(path).read_text(encoding="utf-8"))


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(io_path(path), **kwargs)


def output_record(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(root)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def verify_records(root: Path, records: Sequence[Mapping[str, Any]]) -> None:
    for record in records:
        path = root / str(record["path"])
        if not io_path(path).is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(f"Input changed: {path}")


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#AEB4BC",
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.075,
        1.06,
        label,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color=TEXT,
    )


def preliminary_mark(fig: plt.Figure, label: str) -> None:
    fig.text(
        0.995,
        0.995,
        label,
        ha="right",
        va="top",
        fontsize=7,
        color="#8A9098",
    )


def pending_panel(ax: plt.Axes, title: str, lines: Sequence[str]) -> None:
    ax.set_facecolor("#F5F6F7")
    patch = Rectangle(
        (0, 0),
        1,
        1,
        transform=ax.transAxes,
        facecolor="#F5F6F7",
        edgecolor="#C7CCD2",
        linewidth=0.8,
        hatch="///",
        alpha=0.35,
    )
    ax.add_patch(patch)
    ax.text(0.5, 0.62, title, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(
        0.5,
        0.42,
        "\n".join(lines),
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
        linespacing=1.4,
        wrap=True,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def parse_points(value: Any) -> np.ndarray:
    points = json.loads(value) if isinstance(value, str) else value
    array = np.asarray(points or [], dtype=np.float64)
    return array.reshape(-1, 2) if array.size else np.zeros((0, 2), dtype=np.float64)


def collect_points(frame: pd.DataFrame, exclude_initial: bool) -> tuple[np.ndarray, list[np.ndarray]]:
    trials: list[np.ndarray] = []
    for value in frame["fixation_points"]:
        points = parse_points(value)
        if exclude_initial and len(points):
            points = points[1:]
        if len(points):
            trials.append(points)
    if not trials:
        return np.zeros((0, 2), dtype=np.float64), []
    return np.vstack(trials), trials


def density_from_points(
    points: np.ndarray,
    width: int,
    height: int,
    short_axis: int,
    sigma_fraction: float,
) -> np.ndarray:
    if width >= height:
        grid_h = int(short_axis)
        grid_w = int(round(short_axis * width / height))
    else:
        grid_w = int(short_axis)
        grid_h = int(round(short_axis * height / width))
    counts = np.zeros((grid_h, grid_w), dtype=np.float64)
    if len(points):
        x = np.floor(points[:, 0] / width * grid_w).astype(int)
        y = np.floor(points[:, 1] / height * grid_h).astype(int)
        good = (x >= 0) & (x < grid_w) & (y >= 0) & (y < grid_h)
        np.add.at(counts, (y[good], x[good]), 1.0)
    sigma = float(sigma_fraction) * min(grid_h, grid_w)
    density = gaussian_filter(counts, sigma=sigma, mode="constant")
    return density / density.max() if density.max() > 0 else density


def draw_bbox(ax: plt.Axes, bbox: Sequence[float], *, label: bool = True) -> None:
    x, y, width, height = [float(value) for value in bbox]
    ax.add_patch(
        Rectangle((x, y), width, height, fill=False, edgecolor="#43A047", linewidth=2.0)
    )
    if label:
        ax.text(
            x,
            max(0.0, y - 8.0),
            "search target",
            color="#1B7F35",
            fontsize=8,
            fontweight="bold",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
        )


def image_axis(ax: plt.Axes, image: np.ndarray) -> None:
    ax.imshow(image)
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_fixations(
    ax: plt.Axes,
    image: np.ndarray,
    points: np.ndarray,
    color: str,
    bbox: Sequence[float] | None = None,
) -> None:
    image_axis(ax, image)
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=18,
        c=color,
        alpha=0.62,
        edgecolors="white",
        linewidths=0.35,
    )
    if bbox is not None:
        draw_bbox(ax, bbox)


def draw_density(
    ax: plt.Axes,
    image: np.ndarray,
    density: np.ndarray,
    bbox: Sequence[float] | None = None,
) -> None:
    image_axis(ax, image)
    alpha = np.clip(np.power(density, 0.65) * 0.82, 0.0, 0.82)
    ax.imshow(
        density,
        cmap="magma",
        alpha=alpha,
        extent=(0, image.shape[1], image.shape[0], 0),
        interpolation="bilinear",
    )
    if bbox is not None:
        draw_bbox(ax, bbox)


def letterbox_image(image: np.ndarray, size: int = 512) -> np.ndarray:
    source = Image.fromarray(image)
    scale = min(size / source.width, size / source.height)
    resized = source.resize(
        (max(1, round(source.width * scale)), max(1, round(source.height * scale))),
        Image.Resampling.BILINEAR,
    )
    mean = np.asarray(image, dtype=np.float64).mean(axis=(0, 1)).round().astype(np.uint8)
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[...] = mean
    x = (size - resized.width) // 2
    y = (size - resized.height) // 2
    canvas[y : y + resized.height, x : x + resized.width] = np.asarray(resized)
    return canvas


def save_figure(
    fig: plt.Figure,
    root: Path,
    stem: str,
    dpi: int,
    outputs: list[dict[str, Any]],
) -> None:
    for suffix in ("png", "pdf"):
        path = root / f"{stem}.{suffix}"
        fig.savefig(
            path,
            dpi=dpi if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.08,
            metadata={"Title": stem, "Author": "Paper 1 local figure generator"},
        )
        outputs.append(output_record(root, path))
    plt.close(fig)


def figure1(
    root: Path,
    image: np.ndarray,
    free_points: np.ndarray,
    search_points: np.ndarray,
    bbox: Sequence[float],
    display: Mapping[str, Any],
    outputs: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0), constrained_layout=True)
    draw_fixations(axes[0, 0], image, free_points, FREEVIEW)
    axes[0, 0].set_title(f"Free viewing: {len(free_points)} post-initial fixations")
    panel_label(axes[0, 0], "A")

    draw_fixations(axes[0, 1], image, search_points, SEARCH, bbox)
    axes[0, 1].set_title(f"Target search (oven present): {len(search_points)} fixations")
    panel_label(axes[0, 1], "B")

    pending_panel(
        axes[1, 0],
        "Predicted cortical response",
        [
            "One preselected model / representation / subject / image",
            "requires a display-only neural replay",
            "No aggregate score will be recomputed or replaced.",
        ],
    )
    panel_label(axes[1, 0], "C")
    pending_panel(
        axes[1, 1],
        "Measured cortical response",
        [
            "Measured arrays and ROI masks are local.",
            "Rendering is deferred until panel C is fixed",
            "so both panels use the identical surface, mask, and scale.",
        ],
    )
    panel_label(axes[1, 1], "D")
    preliminary_mark(fig, str(display["preliminary_label"]))
    save_figure(fig, root, "figure1_observed_signals_local_draft", int(display["png_dpi"]), outputs)


def plot_task_composites(ax: plt.Axes, task: pd.DataFrame) -> None:
    order = [
        "early_retinotopic",
        "dorsal_lateral_parietal",
        "ventral_semantic",
        "category_selective",
    ]
    task = task.set_index("region").loc[order].reset_index()
    y = np.arange(len(order))[::-1]
    for index, row in task.iterrows():
        free = float(row["freeview_rho"])
        search = float(row["search_rho"])
        change = float(row["change"])
        line_color = NEGATIVE if change < 0 else POSITIVE
        ax.plot([free, search], [y[index], y[index]], color=line_color, linewidth=2.2)
        ax.scatter(free, y[index], s=46, color=FREEVIEW, marker="o", zorder=3)
        ax.scatter(search, y[index], s=50, color=SEARCH, marker="s", zorder=3)
        ax.text(free, y[index] + 0.18, f"{free:.3f}", ha="center", fontsize=7.5, color=FREEVIEW)
        ax.text(search, y[index] - 0.22, f"{search:.3f}", ha="center", fontsize=7.5, color=SEARCH)
        ax.text(0.91, y[index], f"$\\Delta\\rho$ {change:+.3f}", ha="right", va="center", fontsize=8, color=line_color)
    ax.set_yticks(y, [SYSTEM_LABELS[item] for item in order])
    ax.set_xlim(0.28, 0.94)
    ax.set_xlabel("Gaze-neural depth correspondence (Spearman $\\rho$)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="", color=FREEVIEW, label="Free viewing"),
            Line2D([0], [0], marker="s", linestyle="", color=SEARCH, label="Target search"),
        ],
        frameon=False,
        loc="lower right",
        fontsize=8,
    )
    ax.set_title("Task redistributes the neural depth correspondence")


def plot_roi_change(ax: plt.Axes, roi: pd.DataFrame) -> None:
    frame = roi.set_index("roi").loc[ROI_ORDER].reset_index()
    y = np.arange(len(frame))[::-1]
    for index, row in frame.iterrows():
        value = float(row["change_spearman_rho"])
        low = float(row["change_bootstrap_ci_low"])
        high = float(row["change_bootstrap_ci_high"])
        excludes = bool(row["change_bootstrap_interval_excludes_zero"])
        color = NEGATIVE if high < 0 else POSITIVE if low > 0 else STABLE
        marker = "o" if excludes else "s"
        ax.plot([low, high], [y[index], y[index]], color=color, linewidth=2.0)
        ax.scatter([value], [y[index]], s=34, color=color, marker=marker, zorder=3)
        ax.text(high + 0.012, y[index], f"{value:+.3f}", va="center", fontsize=7.5, color=color)
    ax.axvline(0, color="#80868E", linewidth=0.9)
    ax.set_yticks(y, frame["roi"])
    ax.set_xlim(-0.43, 0.39)
    ax.set_xlabel("Search minus free-viewing $\\rho$ (95% joint interval)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_title("Individual ROIs localize the redistribution")


def figure2(
    root: Path,
    image: np.ndarray,
    free_density: np.ndarray,
    search_density: np.ndarray,
    bbox: Sequence[float],
    task: pd.DataFrame,
    roi: pd.DataFrame,
    display: Mapping[str, Any],
    outputs: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(15.5, 12.0), constrained_layout=True)
    grid = fig.add_gridspec(3, 6, height_ratios=[1.0, 0.68, 1.42])
    source_ax = fig.add_subplot(grid[0, 0:2])
    free_ax = fig.add_subplot(grid[0, 2:4])
    search_ax = fig.add_subplot(grid[0, 4:6])
    early_ax = fig.add_subplot(grid[1, 0:2])
    middle_ax = fig.add_subplot(grid[1, 2:4])
    late_ax = fig.add_subplot(grid[1, 4:6])
    composite_ax = fig.add_subplot(grid[2, 0:3])
    roi_ax = fig.add_subplot(grid[2, 3:6])

    image_axis(source_ax, image)
    draw_bbox(source_ax, bbox)
    source_ax.set_title("Exact shared image: COCO 000000104326")
    panel_label(source_ax, "A")
    draw_density(free_ax, image, free_density)
    free_ax.set_title("Human free-viewing density")
    panel_label(free_ax, "B1")
    draw_density(search_ax, image, search_density, bbox)
    search_ax.set_title("Human target-search density")
    panel_label(search_ax, "B2")

    for ax, label, layer in zip(
        (early_ax, middle_ax, late_ax),
        ("C1", "C2", "C3"),
        ("DINOv2 early: blocks.2", "DINOv2 middle: blocks.8", "DINOv2 late: blocks.11"),
    ):
        pending_panel(
            ax,
            layer,
            ["Selected-image fixation density", "will be filled by the minimal behavioral display replay."],
        )
        panel_label(ax, label)

    plot_task_composites(composite_ax, task)
    panel_label(composite_ax, "D")
    plot_roi_change(roi_ax, roi)
    panel_label(roi_ax, "E")
    preliminary_mark(fig, str(display["preliminary_label"]))
    save_figure(fig, root, "figure2_task_depth_neural_local_draft", int(display["png_dpi"]), outputs)


def plot_roi_distributions(ax: plt.Axes, neural: pd.DataFrame) -> None:
    values = [
        neural.loc[neural["roi"].eq(roi), "raw_pearson_r"].dropna().to_numpy(dtype=float)
        for roi in ROI_ORDER
    ]
    positions = np.arange(len(ROI_ORDER))[::-1]
    box = ax.boxplot(
        values,
        positions=positions,
        vert=False,
        widths=0.56,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
    )
    for patch in box["boxes"]:
        patch.set(facecolor="#DCE6F2", edgecolor=DINOV2, linewidth=0.8)
    for median in box["medians"]:
        median.set(color=TEXT, linewidth=1.2)
    for item in box["whiskers"] + box["caps"]:
        item.set(color="#7F8B98", linewidth=0.7)
    ax.set_yticks(positions, ROI_ORDER)
    ax.set_xlabel("Held-out neural prediction (raw Pearson $r$)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_title("Prediction distributions across models, depths, and subjects")


def plot_subject_matrix(ax: plt.Axes, subjects: pd.DataFrame) -> None:
    order = list(SYSTEM_LABELS)
    pivot = subjects.pivot(index="subject_id", columns="region", values="spearman_rho").loc[
        ["subj01", "subj02", "subj03", "subj04"], order
    ]
    image = ax.imshow(pivot.to_numpy(), cmap="viridis", vmin=0.25, vmax=0.90, aspect="auto")
    ax.set_xticks(np.arange(len(order)), [SYSTEM_LABELS[item].replace(" / ", "\n") for item in order], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = float(pivot.iloc[row, column])
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.58 else TEXT, fontsize=8)
    ax.set_title("Within-model depth correspondence by subject")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="Spearman $\\rho$")


def plot_association_levels(ax: plt.Axes, associations: pd.DataFrame) -> None:
    order = list(SYSTEM_LABELS)
    for y, region in enumerate(order[::-1]):
        rows = associations[associations["region"].eq(region)].set_index("analysis_level")
        model = float(rows.loc["model", "estimate"])
        depth = float(rows.loc["within_model_layer", "estimate"])
        ax.plot([model, depth], [y, y], color="#AEB4BC", linewidth=2)
        ax.scatter(model, y, s=48, color="#8B95A1", marker="o", label="Across models" if y == 0 else None)
        ax.scatter(depth, y, s=52, color=NEURAL, marker="s", label="Within-model depth" if y == 0 else None)
        ax.text(model, y + 0.15, f"{model:.2f}", ha="center", fontsize=7)
        ax.text(depth, y - 0.20, f"{depth:.2f}", ha="center", fontsize=7, color=NEURAL)
    labels = [SYSTEM_LABELS[item] for item in order[::-1]]
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlim(0.25, 0.92)
    ax.set_xlabel("Gaze-neural association (Spearman $\\rho$)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Model ordering and depth ordering are distinct")


def plot_model_scatter(ax: plt.Axes, model_scores: pd.DataFrame) -> None:
    x = model_scores["behavior_score"].to_numpy(dtype=float)
    y = model_scores["neural_mean_four_composites"].to_numpy(dtype=float)
    rho = float(spearmanr(x, y).statistic)
    ax.scatter(x, y, s=38, color="#9AA3AD", alpha=0.85)
    labels = {
        "vit_small_patch14_dinov2": (DINOV2, "DINOv2"),
        "adaptivenn_deit_small": (SEARCH, "AdaptiveNN"),
        "siglip_base_patch16": (NEURAL, "SigLIP"),
    }
    for model_id, (color, label) in labels.items():
        row = model_scores[model_scores["model_id"].eq(model_id)].iloc[0]
        ax.scatter(row["behavior_score"], row["neural_mean_four_composites"], s=62, color=color, edgecolor="white", linewidth=0.7, zorder=3)
        ax.annotate(label, (row["behavior_score"], row["neural_mean_four_composites"]), xytext=(5, 5), textcoords="offset points", fontsize=8, color=color)
    ax.text(0.03, 0.96, f"Across-model $\\rho$ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlabel("Fixation information gain (bits/fixation)")
    ax.set_ylabel("Mean held-out neural Pearson $r$")
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_title("Raw model landscape (descriptive)")


def plot_model_system_table(ax: plt.Axes, model_scores: pd.DataFrame) -> None:
    frame = model_scores.sort_values("behavior_rank")
    columns = [
        ("model_label", "Model"),
        ("neural_early_retinotopic", "Early"),
        ("neural_dorsal_lateral_parietal", "Dorsal"),
        ("neural_ventral_semantic", "Ventral"),
        ("neural_category_selective", "Category"),
    ]
    cells: list[list[str]] = []
    for _, row in frame.iterrows():
        cells.append([str(row[columns[0][0]])] + [f"{float(row[key]):.3f}" for key, _ in columns[1:]])
    table = ax.table(
        cellText=cells,
        colLabels=[label for _, label in columns],
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=(0.0, 0.0, 1.0, 0.94),
        colWidths=[0.42, 0.145, 0.145, 0.145, 0.145],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#D8DCE1")
        cell.set_linewidth(0.45)
        if row == 0:
            cell.set_facecolor("#E8ECF1")
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F7F8F9")
        else:
            cell.set_facecolor("white")
        if column == 0 and row > 0:
            cell.set_text_props(ha="left")
    ax.axis("off")
    ax.set_title("Model-by-system held-out Pearson $r$ (four-depth means)", pad=4)


def figure3(
    root: Path,
    model_scores: pd.DataFrame,
    associations: pd.DataFrame,
    subjects: pd.DataFrame,
    neural_roi: pd.DataFrame,
    display: Mapping[str, Any],
    outputs: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(16.0, 14.0), constrained_layout=True)
    grid = fig.add_gridspec(3, 6, height_ratios=[1.15, 1.0, 1.6])
    surface_ax = fig.add_subplot(grid[0, 0:2])
    roi_ax = fig.add_subplot(grid[0, 2:6])
    subject_ax = fig.add_subplot(grid[1, 0:2])
    level_ax = fig.add_subplot(grid[1, 2:4])
    scatter_ax = fig.add_subplot(grid[1, 4:6])
    table_ax = fig.add_subplot(grid[2, :])

    pending_panel(
        surface_ax,
        "Cortical surface: held-out prediction accuracy",
        [
            "Target-level Pearson-r files existed at cluster handoff.",
            "Read-only inspection and download are sufficient; no rerun.",
        ],
    )
    panel_label(surface_ax, "A")
    plot_roi_distributions(roi_ax, neural_roi)
    panel_label(roi_ax, "B")
    plot_subject_matrix(subject_ax, subjects)
    panel_label(subject_ax, "C")
    plot_association_levels(level_ax, associations)
    panel_label(level_ax, "D")
    plot_model_scatter(scatter_ax, model_scores)
    panel_label(scatter_ax, "E")
    plot_model_system_table(table_ax, model_scores)
    panel_label(table_ax, "F")
    preliminary_mark(fig, str(display["preliminary_label"]))
    save_figure(fig, root, "figure3_neural_landscape_local_draft", int(display["png_dpi"]), outputs)


def plot_dinov2_profile(ax: plt.Axes, layers: pd.DataFrame) -> None:
    frame = layers[layers["model_id"].eq("vit_small_patch14_dinov2")].sort_values("anchor_number")
    x = frame["anchor_number"].to_numpy(dtype=float)
    behavior = frame["behavior_score"].to_numpy(dtype=float)
    neural = frame["neural_mean_four_composites"].to_numpy(dtype=float)
    ax.plot(x, behavior, color=FREEVIEW, marker="o", linewidth=2.2)
    ax.set_ylabel("Fixation IG", color=FREEVIEW)
    ax.tick_params(axis="y", colors=FREEVIEW)
    ax.set_xlim(0.82, 4.18)
    ax.set_ylim(0.32, 0.64)
    twin = ax.twinx()
    twin.plot(x, neural, color=NEURAL, marker="s", linewidth=2.2)
    twin.set_ylabel("Neural Pearson $r$", color=NEURAL)
    twin.tick_params(axis="y", colors=NEURAL)
    twin.spines["right"].set_visible(True)
    twin.set_ylim(0.335, 0.45)
    ax.set_xticks(x, [f"a{int(value)}" for value in x])
    ax.set_xlabel("Fixed representation depth")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_title("DINOv2: both axes rise into middle depth")
    for xx, value in zip(x, behavior):
        ax.annotate(f"{value:.3f}", (xx, value), xytext=(0, 9), textcoords="offset points", color=FREEVIEW, ha="center", fontsize=7)
    for xx, value in zip(x, neural):
        twin.annotate(f"{value:.3f}", (xx, value), xytext=(0, -14), textcoords="offset points", color=NEURAL, ha="center", fontsize=7)


def plot_all_trajectories(
    ax: plt.Axes,
    layers: pd.DataFrame,
    value: str,
    ylabel: str,
    title: str,
    *,
    label_adaptivenn: bool = False,
) -> None:
    highlight = {
        "vit_small_patch14_dinov2": (DINOV2, "DINOv2"),
        "dinov3_small_patch16": (DINOV3, "DINOv3"),
        "resnet50": (RESNET, "ResNet-50"),
        "hiera_tiny": (HIERA, "Hiera-T"),
    }
    for model_id, frame in layers.groupby("model_id"):
        frame = frame.sort_values("anchor_number")
        color, label = highlight.get(model_id, ("#C2C7CD", None))
        if label_adaptivenn and model_id == "adaptivenn_deit_small":
            color, label = ("#747D87", "AdaptiveNN")
        width = 2.1 if label else 0.8
        alpha = 1.0 if label else 0.65
        linestyle = "--" if label == "AdaptiveNN" else "-"
        ax.plot(
            frame["anchor_number"],
            frame[value],
            color=color,
            linewidth=width,
            alpha=alpha,
            linestyle=linestyle,
            marker="o" if label else None,
            markersize=3.5,
        )
        if label:
            offsets = {
                "DINOv2": -0.006,
                "DINOv3": 0.007,
                "ResNet-50": -0.004,
                "Hiera-T": 0.004,
                "AdaptiveNN": 0.0,
            }
            if label == "AdaptiveNN":
                ax.annotate(
                    label,
                    (2.55, float(np.interp(2.55, frame["anchor_number"], frame[value]))),
                    xytext=(9, -12),
                    textcoords="offset points",
                    color=color,
                    fontsize=7.5,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.7},
                )
            else:
                ax.text(
                    4.06,
                    float(frame[value].iloc[-1]) + offsets[label],
                    label,
                    color=color,
                    va="center",
                    fontsize=7.5,
                )
    ax.set_xticks([1, 2, 3, 4], ["a1", "a2", "a3", "a4"])
    ax.set_xlim(0.9, 4.55)
    ax.set_xlabel("Fixed representation depth")
    ax.set_ylabel(ylabel)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_title(title)


def plot_centered_scatter(ax: plt.Axes, layers: pd.DataFrame, region: str, label: str) -> None:
    neural_column = SYSTEM_COLUMNS[region]
    x = layers["behavior_centered_within_model"].to_numpy(dtype=float)
    centered_neural = layers[neural_column] - layers.groupby("model_id")[neural_column].transform("mean")
    y = centered_neural.to_numpy(dtype=float)
    anchors = layers["anchor_number"].to_numpy(dtype=int)
    palette = plt.get_cmap("viridis")(np.linspace(0.18, 0.86, 4))
    for anchor in range(1, 5):
        mask = anchors == anchor
        ax.scatter(x[mask], y[mask], s=24, color=palette[anchor - 1], alpha=0.72, edgecolors="none")
    dino = layers["model_id"].eq("vit_small_patch14_dinov2").to_numpy()
    ax.scatter(x[dino], y[dino], s=48, facecolors="none", edgecolors=DINOV2, linewidths=1.2)
    rho = float(spearmanr(x, y).statistic)
    ax.axhline(0, color="#A7ADB4", linewidth=0.7)
    ax.axvline(0, color="#A7ADB4", linewidth=0.7)
    ax.text(0.04, 0.94, f"$\\rho$ = {rho:.3f}", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_title(SYSTEM_LABELS[region])
    ax.set_xlabel("Centered fixation IG")
    if label:
        ax.set_ylabel("Centered neural Pearson $r$")
    ax.grid(color=GRID, linewidth=0.5)


def figure4(
    root: Path,
    layers: pd.DataFrame,
    display: Mapping[str, Any],
    outputs: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(16.0, 9.5), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.88, 1.12])
    top = outer[0].subgridspec(1, 3, wspace=0.32)
    bottom = outer[1].subgridspec(1, 4, wspace=0.28)
    dino_ax = fig.add_subplot(top[0, 0])
    behavior_ax = fig.add_subplot(top[0, 1])
    neural_ax = fig.add_subplot(top[0, 2])
    scatter_axes = [fig.add_subplot(bottom[0, index]) for index in range(4)]

    plot_dinov2_profile(dino_ax, layers)
    panel_label(dino_ax, "A")
    plot_all_trajectories(
        behavior_ax,
        layers,
        "behavior_score",
        "Fixation IG (bits/fixation)",
        "All-model gaze trajectories",
    )
    panel_label(behavior_ax, "B")
    plot_all_trajectories(
        neural_ax,
        layers,
        "neural_mean_four_composites",
        "Mean neural Pearson $r$",
        "All-model neural trajectories",
    )
    panel_label(neural_ax, "C")
    for index, (ax, region) in enumerate(zip(scatter_axes, SYSTEM_LABELS)):
        plot_centered_scatter(ax, layers, region, "D" if index == 0 else "")
        if index == 0:
            panel_label(ax, "D")
    palette = plt.get_cmap("viridis")(np.linspace(0.18, 0.86, 4))
    scatter_axes[0].text(
        0.98,
        0.04,
        "anchor depth: a1 purple -> a4 yellow\nopen rings: DINOv2",
        transform=scatter_axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color=MUTED,
    )
    preliminary_mark(fig, str(display["preliminary_label"]))
    save_figure(fig, root, "figure4_depth_organization_local_draft", int(display["png_dpi"]), outputs)


def deepgaze_panel(
    root: Path,
    image: np.ndarray,
    density: np.ndarray,
    display: Mapping[str, Any],
    outputs: list[dict[str, Any]],
) -> None:
    canvas = letterbox_image(image)
    density = density / density.max() if density.max() > 0 else density
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.1), constrained_layout=True)
    image_axis(axes[0], canvas)
    axes[0].set_title("Common full-field image")
    panel_label(axes[0], "A")
    image_axis(axes[1], canvas)
    alpha = np.clip(np.power(density, 0.60) * 0.84, 0.0, 0.84)
    axes[1].imshow(density, cmap="magma", alpha=alpha, extent=(0, 512, 512, 0), interpolation="bilinear")
    axes[1].set_title("Complete DeepGaze IIE density\n(external whole-system benchmark)")
    panel_label(axes[1], "B")
    preliminary_mark(fig, str(display["preliminary_label"]))
    save_figure(fig, root, "optional_complete_deepgaze_example", int(display["png_dpi"]), outputs)


def write_notes(root: Path, config: Mapping[str, Any], outputs: list[dict[str, Any]]) -> None:
    example = config["representative_behavior_example"]
    notes = f"""# Paper 1 preliminary local figure pack

This pack contains only panels supported by retained local material. It is a
layout and scientific-communication draft, not the final journal artwork.

## Provisional behavioral example

- Image: COCO `{example['image_id']}`
- Search condition: `{example['target_category']}` `{example['target_status']}`
- Selection rule: {example['selection_policy']}
- Free-viewing observations: {example['expected_freeview_observers']} observers,
  {example['expected_freeview_post_initial_fixations']} post-initial fixations
- Search observations: {example['expected_search_observers']} observers,
  {example['expected_search_post_initial_fixations']} post-initial fixations

This is a provisional illustrative choice. It may be replaced after scientific
and visual review, but it must never be selected using a model's prediction on
that image.

## Files and interpretation

- `figure1_observed_signals_local_draft`: genuine human fixation points; the
  cortical pair is explicitly reserved.
- `figure2_task_depth_neural_local_draft`: genuine human density displays and
  frozen task/ROI statistics; the three generic DINOv2 density maps are
  explicitly reserved.
- `figure3_neural_landscape_local_draft`: all numerical neural panels are local;
  only the anatomical held-out-r surface awaits retrieval of existing scores.
- `figure4_depth_organization_local_draft`: fully local frozen depth results.
- `optional_complete_deepgaze_example`: complete-system DeepGaze density,
  labeled as an external benchmark rather than a generic representation map.

## Remaining remote work after the layout is accepted

1. Retrieve existing selected neural target-score files for the anatomical
   held-out-r surface; no computation is required.
2. Replay three preselected DINOv2 behavioral cells solely to save the selected
   image's early/middle/late densities.
3. If the literal response pair remains in Figure 1, replay one preselected
   neural cell and save its measured and predicted held-out response arrays.

The frozen scientific results are not modified by any of these display steps.
"""
    path = root / "README.md"
    path.write_text(notes, encoding="utf-8")
    outputs.append(output_record(root, path))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/paper1_preliminary_figures_local_v1.yaml"),
    )
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args(argv)

    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    controlling = config["controlling_analysis_bundle"]
    bundle_id = str(controlling["analysis_bundle_id"])
    freeze_path = resolve(controlling["manifest"])
    freeze = load_json(freeze_path)
    if str(freeze.get("analysis_bundle_id")) != bundle_id:
        raise RuntimeError("Controlling analysis bundle identity changed")

    publication = config["publication_materials"]
    publication_root = resolve(publication["root"])
    publication_manifest_path = resolve(publication["manifest"])
    publication_manifest = load_json(publication_manifest_path)
    if publication_manifest.get("status") != "complete":
        raise RuntimeError("Publication materials are incomplete")
    if str(publication_manifest["controlling_input"]["bundle_id"]) != bundle_id:
        raise RuntimeError("Publication materials are bound to another bundle")
    if sha256_file(freeze_path) != str(publication_manifest["controlling_input"]["freeze_manifest_sha256"]):
        raise RuntimeError("Freeze manifest changed after publication-table generation")
    verify_records(publication_root, publication_manifest["outputs"])

    audit = config["figure_asset_audit"]
    audit_root = resolve(audit["root"])
    audit_manifest_path = resolve(audit["manifest"])
    audit_manifest = load_json(audit_manifest_path)
    if str(audit_manifest.get("controlling_analysis_bundle_id")) != bundle_id:
        raise RuntimeError("Figure-asset audit is bound to another bundle")
    if bool(audit_manifest.get("cluster_access_performed")):
        raise RuntimeError("Local-only figure audit unexpectedly records cluster access")
    verify_records(audit_root, audit_manifest["outputs"])

    neural_path = resolve(config["neural_inputs"]["subject_roi"])
    neural_record = next(
        record
        for record in freeze["canonical_components"]["neural"]["files"]
        if record["path"] == neural_path.name
    )
    if sha256_file(neural_path) != str(neural_record["sha256"]):
        raise RuntimeError("Frozen neural ROI table changed")

    output_root = resolve(args.output_root or config["output_root"])
    if output_root.exists() and bool(config["refuse_overwrite"]):
        raise FileExistsError(f"Refusing to overwrite preliminary figures: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".paper1_preliminary_figures_local_v1_", dir=output_root.parent))

    try:
        configure_matplotlib()
        tables = {
            "model": read_csv(publication_root / "table_01_primary_model_scores.csv"),
            "association": read_csv(publication_root / "table_04_cross_axis_associations.csv"),
            "layers": read_csv(publication_root / "table_06_primary_layer_profiles.csv"),
            "task": read_csv(publication_root / "table_10_task_layer_influence.csv"),
            "subjects": read_csv(publication_root / "table_11_subject_cross_axis_diagnostics.csv"),
            "roi_task": read_csv(publication_root / "table_12_task_individual_roi_layer_localization.csv"),
        }
        candidates_path = resolve(audit["matched_images"])
        candidates = read_csv(candidates_path)
        example = config["representative_behavior_example"]
        image_number = int(str(example["image_id"]))
        selected = candidates[
            pd.to_numeric(candidates["image_key"], errors="coerce").eq(image_number)
            & candidates["target_status"].eq(example["target_status"])
            & candidates["target_category"].eq(example["target_category"])
        ]
        if len(selected) != 1:
            raise RuntimeError("Representative behavior example is not unique")
        selected_row = selected.iloc[0]
        image_path = Path(str(selected_row["local_image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image = np.asarray(Image.open(image_path).convert("RGB"))
        bbox = json.loads(str(selected_row["bbox"]))

        behavior = config["behavioral_inputs"]
        freeview_path = resolve(behavior["freeview_observations"])
        search_path = resolve(behavior["search_observations"])
        freeview = read_csv(freeview_path, low_memory=False)
        search = read_csv(search_path, low_memory=False)
        freeview = freeview[
            pd.to_numeric(freeview["image_id"], errors="coerce").eq(image_number)
            & freeview["outer_role"].eq("test")
        ].copy()
        search = search[
            pd.to_numeric(search["image_id"], errors="coerce").eq(image_number)
            & search["outer_role"].eq("test")
            & search["target_status"].eq(example["target_status"])
            & search["target_category"].eq(example["target_category"])
        ].copy()
        if bool(behavior["search_correct_only"]):
            search = search[pd.to_numeric(search["correct"], errors="coerce").eq(1)].copy()
        exclude_initial = bool(behavior["exclude_initial_center_fixation"])
        free_points, _ = collect_points(freeview, exclude_initial)
        search_points, _ = collect_points(search, exclude_initial)
        expected = example
        checks = {
            "freeview_observers": freeview["subject_id"].nunique(),
            "search_observers": search["subject_id"].nunique(),
            "freeview_fixations": len(free_points),
            "search_fixations": len(search_points),
        }
        expected_checks = {
            "freeview_observers": int(expected["expected_freeview_observers"]),
            "search_observers": int(expected["expected_search_observers"]),
            "freeview_fixations": int(expected["expected_freeview_post_initial_fixations"]),
            "search_fixations": int(expected["expected_search_post_initial_fixations"]),
        }
        if checks != expected_checks:
            raise RuntimeError(f"Representative-image coverage changed: {checks} != {expected_checks}")

        display = config["display"]
        free_density = density_from_points(
            free_points,
            image.shape[1],
            image.shape[0],
            int(display["density_grid_short_axis"]),
            float(display["density_gaussian_sigma_fraction_short_axis"]),
        )
        search_density = density_from_points(
            search_points,
            image.shape[1],
            image.shape[0],
            int(display["density_grid_short_axis"]),
            float(display["density_gaussian_sigma_fraction_short_axis"]),
        )

        associations = tables["association"]
        associations = associations[
            associations["analysis_id"].eq("coco__canonical__rank_128__fixation_weighted__rawr")
        ].copy()
        task = tables["task"]
        task = task[
            task["analysis_id"].eq("canonical__full__target_present__raw_ig")
            & task["deletion_type"].eq("none")
            & task["region"].isin(SYSTEM_LABELS)
        ].copy()
        subjects = tables["subjects"]
        subjects = subjects[
            subjects["analysis_id"].eq("coco__canonical__rank_128__fixation_weighted__rawr")
            & subjects["analysis_level"].eq("within_model_layer")
            & subjects["region"].isin(SYSTEM_LABELS)
        ].copy()
        neural_roi = read_csv(neural_path, low_memory=False)
        neural_roi = neural_roi[
            neural_roi["preprocessing_profile"].eq("canonical_letterbox_14x14")
            & neural_roi["stratum"].eq("confirmatory")
            & neural_roi["roi"].isin(ROI_ORDER)
        ].copy()

        outputs: list[dict[str, Any]] = []
        figure1(temporary, image, free_points, search_points, bbox, display, outputs)
        figure2(temporary, image, free_density, search_density, bbox, task, tables["roi_task"], display, outputs)
        figure3(temporary, tables["model"], associations, subjects, neural_roi, display, outputs)
        figure4(temporary, tables["layers"], display, outputs)

        deepgaze_root = Path(str(freeze["deepgaze_import"]["inference_root"]))
        deepgaze_path = deepgaze_root / str(selected_row["deepgaze_map_path"])
        with np.load(deepgaze_path) as payload:
            deepgaze_density = np.asarray(payload["official_native_density_transfer"], dtype=np.float64)
        deepgaze_panel(temporary, image, deepgaze_density, display, outputs)
        write_notes(temporary, config, outputs)

        selection_path = temporary / "representative_image_selection.json"
        selection_payload = {
            "image_id": str(example["image_id"]),
            "target_category": str(example["target_category"]),
            "target_status": str(example["target_status"]),
            "selection_role": str(example["selection_role"]),
            "selection_policy": str(example["selection_policy"]),
            "model_score_used_for_selection": False,
            "coverage": checks,
            "bbox_xywh": bbox,
            "image_path": str(image_path),
            "image_sha256": sha256_file(image_path),
        }
        selection_path.write_text(json.dumps(selection_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        outputs.append(output_record(temporary, selection_path))

        inventory = pd.DataFrame(
            [
                {"figure": "Figure 1", "output_stem": "figure1_observed_signals_local_draft", "local_content_complete": False, "remaining": "selected predicted/measured cortical response pair"},
                {"figure": "Figure 2", "output_stem": "figure2_task_depth_neural_local_draft", "local_content_complete": False, "remaining": "three selected generic-model fixation density maps"},
                {"figure": "Figure 3", "output_stem": "figure3_neural_landscape_local_draft", "local_content_complete": False, "remaining": "retrieve existing target scores for anatomical held-out-r surface"},
                {"figure": "Figure 4", "output_stem": "figure4_depth_organization_local_draft", "local_content_complete": True, "remaining": "none"},
                {"figure": "Optional", "output_stem": "optional_complete_deepgaze_example", "local_content_complete": True, "remaining": "none"},
            ]
        )
        inventory_path = temporary / "figure_inventory.csv"
        inventory.to_csv(inventory_path, index=False)
        outputs.append(output_record(temporary, inventory_path))

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "controlling_analysis_bundle_id": bundle_id,
            "frozen_bundle_mutated": False,
            "cluster_access_performed": False,
            "config": {"path": str(config_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(config_path)},
            "generator": {"path": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(Path(__file__).resolve())},
            "inputs": [
                {"path": str(freeze_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(freeze_path)},
                {"path": str(publication_manifest_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(publication_manifest_path)},
                {"path": str(audit_manifest_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(audit_manifest_path)},
                {"path": str(candidates_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(candidates_path)},
                {"path": str(freeview_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(freeview_path)},
                {"path": str(search_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(search_path)},
                {"path": str(neural_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "sha256": sha256_file(neural_path)},
                {"path": str(image_path), "sha256": sha256_file(image_path)},
                {"path": str(deepgaze_path), "sha256": sha256_file(deepgaze_path)},
            ],
            "representative_behavior_example": selection_payload,
            "outputs": outputs,
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, output_root)
    except Exception:
        # Retain the temporary directory for diagnosis; it contains derived
        # display files only and never replaces a scientific result.
        raise

    print(f"output_root={output_root.relative_to(PROJECT_ROOT)}")
    print(f"figure_files={sum(record['path'].endswith(('.png', '.pdf')) for record in outputs)}")
    print(f"representative_image={config['representative_behavior_example']['image_id']}")
    print("cluster_access_performed=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
