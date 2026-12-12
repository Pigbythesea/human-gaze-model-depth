#!/usr/bin/env python3
"""Compose the approved Paper 1 full figures at a common final display scale.

The standalone review panels remain provenance artifacts.  This script redraws
the statistical panels and cortical maps inside their final compositions so
type, line weight, color bars, and label density are controlled at the figure
level rather than inherited from independently sized canvases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import generate_paper1_figure_panels_v3_first_principles as panels
from scripts import generate_paper1_preliminary_figures_local_v1 as base
from scripts import generate_paper1_preliminary_subfigures_local_v1 as legacy
from scripts.paper1_cortical_rendering import (
    DEPTH_COLORS,
    draw_flat_surface,
    preferred_depth_rgba,
)


SCHEMA_VERSION = "hma.paper1.full_figures.v2"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paper1_figure_panels_v3_first_principles.yaml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "paper1_figure_panels_v3_first_principles"
ANCHORS = panels.ANCHORS
LAYERS = panels.LAYERS
ANCHOR_COLORS = panels.ANCHOR_COLORS
SYSTEM_ORDER = panels.SYSTEM_ORDER
SYSTEM_LABELS = panels.SYSTEM_LABELS
MODEL_SHORT = panels.MODEL_SHORT

FIGURE_STEMS = {
    1: "figure1_study_schematic",
    2: "figure2_task_redistribution",
    3: "figure3_depth_organization",
    4: "figure4_prediction_breadth",
    5: "figure5_terminal_depth_profiles",
}


@dataclass(frozen=True)
class FigureStyle:
    width_inches: float = 12.0
    panel_letter_points: float = 15.0
    axis_label_points: float = 10.0
    tick_points: float = 9.0
    annotation_points: float = 8.5
    legend_points: float = 8.7


STYLE = FigureStyle()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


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


def export_pad_inches() -> float:
    """Tight-export guard derived from typography rather than canvas size."""

    return STYLE.tick_points * 0.30 / 72.0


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


def flat_surface_aspect(geometry: Mapping[str, np.ndarray], hemisphere: str) -> float:
    """Return the rendered flat-map width/height ratio from source geometry."""

    coordinates = np.asarray(geometry[f"{hemisphere}_flat_coordinates"], dtype=float)
    projected = np.column_stack((coordinates[:, 1], -coordinates[:, 0]))
    finite = np.isfinite(projected).all(axis=1)
    extent = np.ptp(projected[finite], axis=0)
    if np.any(extent <= 0):
        raise RuntimeError(f"Degenerate {hemisphere} flat-map geometry")
    return float(extent[0] / extent[1])


def clean_axis(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, color=base.GRID, linewidth=0.7, zorder=0)
    ax.tick_params(length=3.0, width=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_full_figure(
    fig: plt.Figure,
    output_root: Path,
    stem: str,
    *,
    dpi: int,
) -> list[dict[str, Any]]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    shared_bbox_inches = fig.get_tightbbox(renderer).padded(export_pad_inches())
    records: list[dict[str, Any]] = []
    for suffix in ("png", "pdf"):
        path = output_root / f"{stem}.{suffix}"
        fig.savefig(
            path,
            format=suffix,
            dpi=dpi if suffix == "png" else None,
            facecolor="white",
            edgecolor="none",
            bbox_inches=shared_bbox_inches,
            pad_inches=0.0,
            metadata={
                "Title": stem,
                "Author": "Paper 1 full-figure generator",
                "Subject": "Final-scale preliminary manuscript figure",
            },
        )
        records.append(file_record(path, output_root))
    plt.close(fig)
    return records


def crop_motif(path: Path, crop: tuple[float, float, float, float]) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    left, top, right, bottom = crop
    cropped = image.crop(
        (
            int(round(left * width)),
            int(round(top * height)),
            int(round(right * width)),
            int(round(bottom * height)),
        )
    )
    return np.asarray(cropped)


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


def load_source_data(config_path: Path, output_root: Path) -> SourceData:
    config = panels.load_yaml(config_path)
    publication_root = resolve(config["publication_materials"]["root"])
    preliminary_root = resolve(config["behavioral_replay"]["preliminary_panel_root"])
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
    tables = {key: pd.read_csv(path, low_memory=False) for key, path in table_paths.items()}

    neural_roi = pd.read_csv(resolve(config["neural_inputs"]["subject_roi"]), low_memory=False)
    neural_roi = neural_roi.loc[
        neural_roi["preprocessing_profile"].eq("canonical_letterbox_14x14")
        & neural_roi["stratum"].eq("confirmatory")
        & neural_roi["roi"].isin(base.ROI_ORDER)
    ].copy()
    task_subject_rois, _ = legacy.derive_task_subject_roi_correspondence(
        tables["task_axis"], neural_roi, tables["task_roi"]
    )
    _, task_summary = panels.primary_task_profiles(tables["task_axis"])

    parent_config = panels.load_yaml(resolve(config["behavioral_replay"]["parent_layout_config"]))
    materials, arrays, metadata = panels.load_behavioral_materials(preliminary_root, parent_config)
    candidate = int(config["behavioral_replay"]["task_example_candidate"])
    task_material = panels.select_material(materials, candidate)
    task_score_spec = panels.selected_example_spec(metadata, candidate)

    surface_geometry, surface_scores, surface_audit = panels.load_verified_surface_inputs(config)
    task_surface_geometry, task_surfaces, _ = legacy.load_task_stream_surfaces(tables["task_roi"])

    human_rows = tables["human"].loc[
        tables["human"]["condition"].eq("coco_freeview__full")
        & tables["human"]["preprocessing_profile"].eq("canonical_letterbox_14x14")
    ]
    if human_rows.shape[0] != 1:
        raise RuntimeError("Corrected human reference is not unique")
    human_reference = float(
        human_rows["corrected_human_information_gain_bits_per_fixation"].iloc[0]
    )

    return SourceData(
        config=config,
        publication_root=publication_root,
        output_root=output_root,
        preliminary_root=preliminary_root,
        models=tables["models"],
        rank_landscape=tables["rank_landscape"],
        rank_stability=tables["rank_stability"],
        associations=tables["associations"],
        layers=tables["layers"],
        task_roi=tables["task_roi"],
        task_axis=tables["task_axis"],
        neural_roi=neural_roi,
        task_subject_rois=task_subject_rois,
        task_summary=task_summary,
        task_material=task_material,
        task_arrays=arrays,
        task_score_spec=task_score_spec,
        surface_geometry=surface_geometry,
        surface_scores=surface_scores,
        surface_audit=surface_audit,
        task_surface_geometry=task_surface_geometry,
        task_surfaces=task_surfaces,
        human_reference=human_reference,
    )


def draw_figure1(data: SourceData, *, dpi: int) -> tuple[plt.Figure, list[dict[str, Any]]]:
    free_image = crop_motif(
        data.output_root / "fig1_a_freeview_fixations.png",
        (0.075, 0.045, 0.925, 0.995),
    )
    search_image = crop_motif(
        data.output_root / "fig1_b_search_fixations.png",
        (0.075, 0.045, 0.925, 0.995),
    )
    predicted = crop_motif(
        data.output_root / "fig1_c_predicted_cortical_response.png",
        (0.015, 0.06, 0.985, 0.82),
    )
    measured = crop_motif(
        data.output_root / "fig1_d_measured_cortical_response.png",
        (0.015, 0.06, 0.985, 0.82),
    )

    minimum_widths = np.asarray([3.15, 4.15, 3.75], dtype=float)
    column_widths = minimum_widths * (STYLE.width_inches / minimum_widths.sum())
    behavior_aspect = float(free_image.shape[1] / free_image.shape[0])
    figure_height = max(4.15, 2.0 * column_widths[0] / behavior_aspect + 0.52)
    fig = make_figure(figure_height)
    outer = fig.add_gridspec(
        2,
        3,
        width_ratios=column_widths,
        height_ratios=[1.5, 1.0],
    )
    subfig_a = fig.add_subfigure(outer[:, 0])
    subfig_b = fig.add_subfigure(outer[:, 1])
    subfig_c = fig.add_subfigure(outer[0, 2])
    subfig_d = fig.add_subfigure(outer[1, 2])

    axes_a = np.asarray(subfig_a.subplots(2, 1, squeeze=False)).reshape(2)
    for axis, image, title, color in (
        (axes_a[0], free_image, "Free viewing", base.FREEVIEW),
        (axes_a[1], search_image, "Target search", base.SEARCH),
    ):
        axis.imshow(image)
        axis.set_axis_off()
        axis.set_title(title, fontsize=9.6, color=color, fontweight="semibold", pad=2)
    panel_letter(subfig_a, "A")

    axis_b = subfig_b.subplots()
    axis_b.set_axis_off()
    panel_letter(subfig_b, "B")
    box_x = [1.0, 2.0, 3.0, 4.0]
    box_labels = ["a1\nearly", "a2\nintermediate", "a3\nlate", "a4\nterminal"]
    for index, (x_value, anchor, label) in enumerate(zip(box_x, ANCHORS, box_labels, strict=True)):
        axis_b.add_patch(
            FancyBboxPatch(
                (x_value - 0.38, 0.26),
                0.76,
                0.48,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=mpl.colors.to_hex(
                    mpl.colors.to_rgba(ANCHOR_COLORS[anchor], 0.12),
                    keep_alpha=False,
                ),
                edgecolor=ANCHOR_COLORS[anchor],
                linewidth=1.1,
            )
        )
        axis_b.text(
            x_value,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="semibold",
            color=base.TEXT,
        )
        if index:
            axis_b.add_patch(
                FancyArrowPatch(
                    (box_x[index - 1] + 0.40, 0.5),
                    (x_value - 0.40, 0.5),
                    arrowstyle="-|>",
                    mutation_scale=11,
                    linewidth=1.25,
                    color="#68727D",
                )
            )
    axis_b.set_xlim(0.48, 4.52)
    axis_b.set_ylim(0.0, 1.0)

    axis_c = subfig_c.subplots()
    axis_c.set_axis_off()
    panel_letter(subfig_c, "C")
    axis_c.text(
        0.5,
        0.5,
        "Fixation-density readout\nheld-out likelihood (bits/fixation)",
        transform=axis_c.transAxes,
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="semibold",
        color=base.TEXT,
        bbox={
            "boxstyle": "round,pad=0.55,rounding_size=0.08",
            "facecolor": "#EEF7F7",
            "edgecolor": base.FREEVIEW,
            "linewidth": 1.1,
        },
    )

    axes_d = np.asarray(subfig_d.subplots(1, 2, squeeze=False)).reshape(2)
    for axis, image, title in (
        (axes_d[0], predicted, "Predicted"),
        (axes_d[1], measured, "Measured"),
    ):
        axis.imshow(image)
        axis.set_axis_off()
        axis.set_title(title, fontsize=9.2, fontweight="semibold", pad=1)
    panel_letter(subfig_d, "D")
    subfig_d.supxlabel(
        "Held-out Pearson r",
        fontsize=9.0,
        color=base.NEURAL,
        fontweight="semibold",
    )

    for source_axis, target_y in ((axes_a[0], 0.62), (axes_a[1], 0.38)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(1.0, 0.5),
                coordsA=source_axis.transAxes,
                xyB=(0.0, target_y),
                coordsB=axis_b.transAxes,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.2,
                color="#68727D",
            )
        )
    for target_axis, target_y in ((axis_c, 0.5), (axes_d[0], 0.65)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(1.0, 0.5),
                coordsA=axis_b.transAxes,
                xyB=(0.0, target_y),
                coordsB=target_axis.transAxes,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.2,
                color="#68727D",
            )
        )

    records = save_full_figure(fig, data.output_root, FIGURE_STEMS[1], dpi=dpi)
    return fig, records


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


def participant_average(task_subject_rois: pd.DataFrame) -> pd.DataFrame:
    averaged = (
        task_subject_rois.groupby(["task", "roi"], as_index=False, sort=False)
        .agg(
            mean_spearman_rho=("spearman_rho", "mean"),
            participant_sd=("spearman_rho", "std"),
            participant_count=("subject_id", "nunique"),
        )
    )
    if averaged.shape[0] != 30 or not averaged["participant_count"].eq(4).all():
        raise RuntimeError("Participant average is incomplete")
    return averaged


def draw_task_heatmap(subfig: mpl.figure.SubFigure, task_subject_rois: pd.DataFrame) -> None:
    averaged = participant_average(task_subject_rois)
    pivot = (
        averaged.pivot(index="roi", columns="task", values="mean_spearman_rho")
        .loc[base.ROI_ORDER, ["freeview", "search"]]
    )
    ax = subfig.subplots()
    panel_letter(subfig, "E")
    heatmap = ax.imshow(pivot.to_numpy(dtype=float), cmap="viridis", vmin=-0.10, vmax=0.95, aspect="auto")
    ax.set_xticks([0, 1], ["Free\u2002", "\u2002Search"])
    ax.xaxis.tick_top()
    for tick, color in zip(ax.get_xticklabels(), (base.FREEVIEW, base.SEARCH), strict=True):
        tick.set_color(color)
        tick.set_fontweight("semibold")
        tick.set_fontsize(7.8)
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
                color=panels.contrast_text_color(heatmap.cmap(heatmap.norm(value))),
                fontsize=8.4,
                fontweight="medium",
            )
    for boundary in (4.5, 8.5, 10.5):
        ax.axhline(boundary, color="white", linewidth=1.7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = subfig.colorbar(
        heatmap,
        ax=ax,
        location="right",
        pad=0.025,
        fraction=0.065,
        aspect=24,
    )
    colorbar.set_ticks([-0.1, 0.2, 0.5, 0.8])
    colorbar.set_label("$\\rho$", labelpad=3)
    colorbar.ax.tick_params(labelsize=8.2)


def draw_figure2(data: SourceData, *, dpi: int) -> tuple[plt.Figure, list[dict[str, Any]]]:
    image = np.asarray(data.task_material["image"])
    image_aspect = float(image.shape[1] / image.shape[0])
    example_height = 2.0 * ((STYLE.width_inches - 0.45) / 5.0) / image_aspect + 0.25
    lower_height = max(row_panel_height_inches(15), 4.35)
    profile_height = max(1.42, STYLE.axis_label_points * 9.5 / 72.0)
    surface_height = lower_height - profile_height

    roi_label_width = estimated_text_width_inches(base.ROI_ORDER)
    heatmap_cell_width = estimated_text_width_inches(["0.00"], STYLE.annotation_points) + 0.18
    heatmap_width = max(2.45, roi_label_width + 2.0 * heatmap_cell_width + 0.55)
    left_width = max(3.75, surface_height * 1.18)
    roi_width = STYLE.width_inches - left_width - heatmap_width
    if roi_width < 5.20:
        deficit = 5.20 - roi_width
        left_width -= deficit * 0.55
        heatmap_width -= deficit * 0.45
        roi_width = 5.20

    fig = make_figure(example_height + lower_height)
    outer = fig.add_gridspec(
        3,
        3,
        height_ratios=[example_height, profile_height, surface_height],
        width_ratios=[left_width, roi_width, heatmap_width],
    )
    subfigures = {
        "A": fig.add_subfigure(outer[0, :]),
        "B": fig.add_subfigure(outer[1, 0]),
        "C": fig.add_subfigure(outer[2, 0]),
        "D": fig.add_subfigure(outer[1:, 1]),
        "E": fig.add_subfigure(outer[1:, 2]),
    }
    draw_task_example(subfigures["A"], data)
    draw_task_profile(subfigures["B"], data.task_summary)
    draw_task_cortical_surface(subfigures["C"], data)
    draw_roi_task(subfigures["D"], data.task_roi)
    draw_task_heatmap(subfigures["E"], data.task_subject_rois)
    records = save_full_figure(fig, data.output_root, FIGURE_STEMS[2], dpi=dpi)
    return fig, records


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


def draw_cortical_depth_sequence(subfig: mpl.figure.SubFigure, data: SourceData) -> None:
    centered, display_bound = centered_cortical_surfaces(data.surface_scores)
    cmap = mpl.colormaps["RdBu_r"]
    norm = TwoSlopeNorm(vmin=-display_bound, vcenter=0.0, vmax=display_bound)
    axes = np.asarray(subfig.subplots(2, 4, squeeze=False))
    panel_letter(subfig, "A")
    for column, (anchor, layer) in enumerate(zip(ANCHORS, LAYERS, strict=True)):
        block_number = str(layer).rsplit(".", maxsplit=1)[-1]
        axes[0, column].set_title(
            f"block {block_number}",
            color=ANCHOR_COLORS[anchor],
            fontsize=10.0,
            fontweight="bold",
            pad=3,
        )
        for row, hemisphere in enumerate(("lh", "rh")):
            draw_flat_surface(
                axes[row, column],
                geometry=data.surface_geometry,
                hemisphere=hemisphere,
                scores=centered[anchor][hemisphere],
                cmap=cmap,
                norm=norm,
            )
    for axis, label in (
        (axes[0, 0], "LH"),
        (axes[1, 0], "RH"),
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
            color=base.MUTED,
        )
    colorbar = subfig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes.ravel().tolist(),
        location="bottom",
        pad=0.02,
        fraction=0.055,
        aspect=48,
        shrink=0.32,
    )
    colorbar.set_ticks([-display_bound, 0.0, display_bound])
    colorbar.ax.set_xticklabels([f"{-display_bound:.2f}", "0", f"+{display_bound:.2f}"])
    colorbar.set_label(
        "Within-vertex cortical $\\Delta r$",
        labelpad=2,
    )
    colorbar.outline.set_linewidth(0.65)
    colorbar.ax.tick_params(labelsize=8.2, pad=1)


def draw_centered_correspondence(
    subfig: mpl.figure.SubFigure,
    data: SourceData,
) -> None:
    centered, stats = panels.centered_depth_data(data.layers, data.associations)
    x_column = "behavior_centered_within_model"
    y_columns = [f"{base.SYSTEM_COLUMNS[system]}_centered" for system in SYSTEM_ORDER]
    x_bound = float(np.max(np.abs(centered[x_column].to_numpy(dtype=float)))) * 1.08
    y_bound = float(np.max(np.abs(centered[y_columns].to_numpy(dtype=float)))) * 1.08
    axes = np.asarray(subfig.subplots(2, 2, sharex=True, sharey=True, squeeze=False))
    panel_letter(subfig, "B")
    for ax, system in zip(axes.flat, SYSTEM_ORDER, strict=True):
        neural_column = f"{base.SYSTEM_COLUMNS[system]}_centered"
        for _, model in centered.groupby("model_id", sort=False):
            ordered = model.sort_values("anchor_number")
            ax.plot(
                ordered[x_column],
                ordered[neural_column],
                color="#AEB5BC",
                alpha=0.46,
                linewidth=0.85,
                zorder=1,
            )
        for anchor in ANCHORS:
            subset = centered.loc[centered["anchor"].eq(anchor)]
            ax.scatter(
                subset[x_column],
                subset[neural_column],
                s=30,
                color=ANCHOR_COLORS[anchor],
                alpha=0.84,
                edgecolor="white",
                linewidth=0.45,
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
            fontsize=8.8,
            fontweight="semibold",
            color=base.TEXT,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.3},
        )
        ax.axhline(0, color="#C4C9CF", linewidth=0.7, zorder=0)
        ax.axvline(0, color="#C4C9CF", linewidth=0.7, zorder=0)
        ax.set_title(SYSTEM_LABELS[system], fontsize=9.2, pad=3)
        ax.set_xlim(-x_bound, x_bound)
        ax.set_ylim(-y_bound, y_bound)
        ax.set_box_aspect(0.68)
        clean_axis(ax)
    subfig.supxlabel(
        "Centered fixation IG",
        fontsize=9.2,
    )
    subfig.supylabel(
        "Centered cortical $r$",
        fontsize=9.2,
    )


def draw_preferred_depth(subfig: mpl.figure.SubFigure, data: SourceData) -> None:
    axes = np.asarray(subfig.subplots(2, 1, squeeze=False)).reshape(2)
    panel_letter(subfig, "C")
    for row, hemisphere in enumerate(("lh", "rh")):
        rgba, _, _ = preferred_depth_rgba(
            [np.asarray(data.surface_scores[anchor][hemisphere]) for anchor in ANCHORS],
            minimum_accuracy=0.0,
            maximum_accuracy=panels.surface_source.SCORE_MAX,
        )
        draw_flat_surface(
            axes[row],
            geometry=data.surface_geometry,
            hemisphere=hemisphere,
            scores=None,
            vertex_rgba=rgba,
        )
        axes[row].text(
            -0.025,
            0.5,
            "LH" if hemisphere == "lh" else "RH",
            transform=axes[row].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=8.8,
            color=base.MUTED,
        )


def draw_figure3(data: SourceData, *, dpi: int) -> tuple[plt.Figure, list[dict[str, Any]]]:
    surface_aspect = float(
        np.mean(
            [
                flat_surface_aspect(data.surface_geometry, hemisphere)
                for hemisphere in ("lh", "rh")
            ]
        )
    )
    depth_height = 2.0 * ((STYLE.width_inches - 0.55) / 4.0) / surface_aspect + 0.52
    bottom_height = 5.35
    preferred_width = max(
        3.90,
        surface_aspect * (bottom_height - 0.72) / 2.0 + 1.10,
    )
    correspondence_width = STYLE.width_inches - preferred_width

    shared_legend_height = STYLE.legend_points * 2.4 / 72.0
    fig = make_figure(depth_height + bottom_height + shared_legend_height)
    outer = fig.add_gridspec(
        2,
        2,
        height_ratios=[depth_height, bottom_height],
        width_ratios=[correspondence_width, preferred_width],
    )
    subfigures = {
        "A": fig.add_subfigure(outer[0, :]),
        "B": fig.add_subfigure(outer[1, 0]),
        "C": fig.add_subfigure(outer[1, 1]),
    }
    draw_cortical_depth_sequence(subfigures["A"], data)
    draw_centered_correspondence(
        subfigures["B"],
        data,
    )
    draw_preferred_depth(subfigures["C"], data)
    shared_handles = [
        Patch(facecolor=color, edgecolor="none", label=anchor)
        for color, anchor in zip(DEPTH_COLORS, ANCHORS, strict=True)
    ]
    fig.legend(
        handles=shared_handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=8.6,
        title="Anchor",
        title_fontsize=8.6,
        handletextpad=0.45,
        columnspacing=1.0,
    )
    records = save_full_figure(fig, data.output_root, FIGURE_STEMS[3], dpi=dpi)
    return fig, records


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


def draw_roi_distributions(
    subfig: mpl.figure.SubFigure,
    data: SourceData,
    *,
    letter: str = "B",
) -> None:
    ax = subfig.subplots()
    panel_letter(subfig, letter)
    values = [
        data.neural_roi.loc[data.neural_roi["roi"].eq(roi), "raw_pearson_r"].dropna().to_numpy(dtype=float)
        for roi in base.ROI_ORDER
    ]
    positions = np.arange(len(base.ROI_ORDER))[::-1]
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
        patch.set(facecolor="#DCE6F2", edgecolor=base.DINOV2, linewidth=0.85)
    for median in box["medians"]:
        median.set(color=base.TEXT, linewidth=1.2)
    for item in box["whiskers"] + box["caps"]:
        item.set(color="#7F8B98", linewidth=0.75)
    for boundary in (9.5, 5.5, 3.5):
        ax.axhline(boundary, color="#C8CDD3", linewidth=0.75, zorder=0)
    ax.set_yticks(positions, base.ROI_ORDER)
    pooled = np.concatenate(values)
    pooled_range = float(np.ptp(pooled))
    pooled_pad = max(0.015, pooled_range * 0.06)
    ax.set_xlim(float(np.min(pooled)) - pooled_pad, float(np.max(pooled)) + pooled_pad)
    ax.set_xlabel("Cortical $r$")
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


def draw_figure4(data: SourceData, *, dpi: int) -> tuple[plt.Figure, list[dict[str, Any]]]:
    figure_height = max(row_panel_height_inches(15) + 0.85, 5.25)
    minimum_widths = np.asarray(
        [
            estimated_text_width_inches(MODEL_SHORT.values()) + 2.35,
            max(4.45, estimated_text_width_inches(MODEL_SHORT.values()) + 3.25),
            estimated_text_width_inches(base.ROI_ORDER) + 2.35,
        ],
        dtype=float,
    )
    column_widths = minimum_widths * (STYLE.width_inches / minimum_widths.sum())
    fig = make_figure(figure_height)
    outer = fig.add_gridspec(
        2,
        3,
        width_ratios=column_widths,
        height_ratios=[2.2, 1.0],
    )
    subfigures = {
        "A": fig.add_subfigure(outer[:, 0]),
        "B": fig.add_subfigure(outer[0, 1]),
        "C": fig.add_subfigure(outer[1, 1]),
        "D": fig.add_subfigure(outer[:, 2]),
    }
    draw_behavior_ranking(subfigures["A"], data)
    draw_roi_distributions(subfigures["D"], data, letter="D")
    draw_rank_stability(subfigures["C"], data, letter="C")
    draw_model_landscape(subfigures["B"], data, letter="B")
    records = save_full_figure(fig, data.output_root, FIGURE_STEMS[4], dpi=dpi)
    return fig, records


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


def draw_figure5(data: SourceData, *, dpi: int) -> tuple[plt.Figure, list[dict[str, Any]]]:
    figure_height = max(3.35, STYLE.axis_label_points * 20.0 / 72.0)
    fig = make_figure(figure_height)
    outer = fig.add_gridspec(1, 2)
    subfigures = {
        "A": fig.add_subfigure(outer[0, 0]),
        "B": fig.add_subfigure(outer[0, 1]),
    }
    draw_trajectory_panel(
        subfigures["A"],
        data.layers,
        letter="A",
        value_column="behavior_score",
        y_label="Fixation IG (bits/fix.)",
    )
    draw_trajectory_panel(
        subfigures["B"],
        data.layers,
        letter="B",
        value_column="neural_mean_four_composites",
        y_label="Cortical $r$",
    )
    records = save_full_figure(fig, data.output_root, FIGURE_STEMS[5], dpi=dpi)
    return fig, records


def build_manifest(
    data: SourceData,
    config_path: Path,
    output_records: Sequence[Mapping[str, Any]],
    regenerated_figures: Sequence[int],
) -> dict[str, Any]:
    input_paths = [
        config_path,
        Path(__file__),
        Path(panels.__file__),
        data.publication_root / "table_01_primary_model_scores.csv",
        data.publication_root / "table_02_behavior_dataset_profile_landscape.csv",
        data.publication_root / "table_02b_behavior_rank_stability.csv",
        data.publication_root / "table_04_cross_axis_associations.csv",
        data.publication_root / "table_06_primary_layer_profiles.csv",
        data.publication_root / "table_12_task_individual_roi_layer_localization.csv",
        resolve(data.config["task_representation_axis"]["path"]),
        resolve(data.config["neural_inputs"]["subject_roi"]),
        resolve(data.config["neural_surfaces"]["archive"]),
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "version": "2.4.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "generated_pending_pdf_render_qa",
        "scope": {
            "full_numbered_figures_generated": True,
            "figure_count": 5,
            "manuscript_modified": True,
            "supplementary_generated": False,
            "standalone_review_panels_preserved": True,
            "figures_regenerated": list(regenerated_figures),
            "figures_revised_in_version": [2],
            "figure1_untouched": 1 not in regenerated_figures,
        },
        "final_panel_mapping": {
            "figure2": ["2A", "2B", "2C", "2D", "2E"],
            "figure3": {
                "3A": "former standalone 3B cortical depth sequence",
                "3B": "former standalone 3D centered correspondence",
                "3C": "former standalone 3C preferred cortical depth",
                "former_3A": "excluded from main composition; supplementary deferred",
            },
            "figure4": {
                "4A": "behavioral model ranking",
                "4B": "fully labelled behavioral-neural model landscape",
                "4C": "cross-dataset rank-correlation triangle",
                "4D": "ROI-wise neural prediction distributions",
            },
            "figure5": ["5A", "5B"],
        },
        "composition_policy": {
            "title_free_panels": True,
            "content_measured_layout": True,
            "absolute_panel_axes": False,
            "intrinsic_labels_retained": True,
            "figure2e_visual_form": "participant-averaged 15-by-2 ROI heatmap",
            "figure2a_ig_labels": "all eight model density cells",
            "figure2b_metric": panels.TASK_PROFILE_METRIC,
            "figure2b_units": "dimensionless_rank_z_score",
            "figure2c_colorbar": "centered attached 50-percent-width bar",
            "figure3a_colorbar": "centered attached 32-percent-width bar",
            "figure3b_facet_geometry": "near-square shared-scale 2-by-2 facets",
            "figure3_shared_anchor_legend": True,
            "figure3a_column_titles": ["block 2", "block 5", "block 8", "block 11"],
            "panel_letters": "layout-managed subfigure headers measured from rendered glyphs",
            "export_crop": "artist-tight with a font-derived safety pad",
            "figure4_reading_order": ["4A", "4B", "4C", "4D"],
            "figure4b_model_label_count": 15,
            "figure4b_model_label_layout": "measured local collision resolution",
            "figure4b_grid": "restrained full two-axis reference grid",
            "figure4a_values_clear_upper_confidence_limits": True,
            "figure4c_visual_form": "centered three-node dataset correlation triangle",
            "figure5_visual_form": "two compact shallow trajectory panels",
        },
        "inputs": [
            {
                "path": path.resolve().relative_to(PROJECT_ROOT).as_posix(),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
            for path in input_paths
        ],
        "outputs": list(output_records),
        "verification": {
            "manual_visual_qa_complete": False,
            "pdf_render_qa_complete": False,
            "figure2e_participant_count": 4,
            "figure3_surface_subject": "subj01",
            "figure3_surface_task_identity": "NSD natural-scene viewing; not free viewing or target search",
            "figure5_has_panel_c": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--figures",
        nargs="+",
        type=int,
        choices=sorted(FIGURE_STEMS),
        default=sorted(FIGURE_STEMS),
        help="Numbered figures to regenerate; unselected existing outputs remain untouched.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    selected_figures = tuple(dict.fromkeys(int(number) for number in args.figures))
    expected_paths = [
        output_root / f"{FIGURE_STEMS[number]}.{suffix}"
        for number in selected_figures
        for suffix in ("png", "pdf")
    ]
    existing = [path for path in expected_paths if path.exists()]
    if existing and not args.replace:
        raise FileExistsError("Selected full-figure outputs already exist; pass --replace")

    configure_matplotlib()
    data = load_source_data(config_path, output_root)
    renderers = {
        1: draw_figure1,
        2: draw_figure2,
        3: draw_figure3,
        4: draw_figure4,
        5: draw_figure5,
    }
    for number in selected_figures:
        renderer = renderers[number]
        _, records = renderer(data, dpi=int(args.dpi))
    all_output_paths = [
        output_root / f"{stem}.{suffix}"
        for stem in FIGURE_STEMS.values()
        for suffix in ("png", "pdf")
    ]
    missing_outputs = [path for path in all_output_paths if not path.is_file()]
    if missing_outputs:
        raise FileNotFoundError(
            "Complete full-figure pack is required: "
            + ", ".join(path.name for path in missing_outputs)
        )
    output_records = [file_record(path, output_root) for path in all_output_paths]

    manifest = build_manifest(data, config_path, output_records, selected_figures)
    manifest_path = output_root / "full_figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "figure_pngs": len([record for record in output_records if str(record["path"]).endswith(".png")]),
                "figure_pdfs": len([record for record in output_records if str(record["path"]).endswith(".pdf")]),
                "output_root": output_root.as_posix(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
