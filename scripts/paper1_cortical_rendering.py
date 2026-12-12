#!/usr/bin/env python3
"""Shared high-resolution cortical rendering for Paper 1 figure panels."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np


TEXT = "#20242A"
MUTED = "#555B63"
OUTSIDE_LABEL = "Cortex outside analyzed visual-stream targets"
DEPTH_COLORS = ("#2468B4", "#25A6A1", "#F0B83E", "#D64A3A")


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _padded_faces(faces: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64)
    padded = np.empty((len(faces), 4), dtype=np.int64)
    padded[:, 0] = 3
    padded[:, 1:] = faces
    return padded.ravel()


def _camera_position(coordinates: np.ndarray, camera_x_sign: int) -> list[Any]:
    minimum = np.min(coordinates, axis=0)
    maximum = np.max(coordinates, axis=0)
    center = (minimum + maximum) / 2.0
    span = maximum - minimum
    distance = float(max(span) * 4.0)
    position = center.copy()
    position[0] += float(camera_x_sign) * distance
    return [position.tolist(), center.tolist(), [0.0, 0.0, 1.0]]


def _add_inflated_surface(
    plotter: Any,
    *,
    coordinates: np.ndarray,
    faces: np.ndarray,
    sulc: np.ndarray,
    scores: np.ndarray,
    camera_x_sign: int,
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
) -> None:
    import pyvista as pv

    coordinates = np.asarray(coordinates, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    sulc = np.asarray(sulc, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if coordinates.shape != (len(scores), 3) or sulc.shape != scores.shape:
        raise RuntimeError("Inflated geometry and surface values do not align")

    surface = pv.PolyData(coordinates, _padded_faces(faces))
    gray = mpl.colors.LinearSegmentedColormap.from_list(
        "paper1_cortex_gray", ["#252525", "#6D6D6D"]
    )
    sulc_limits = np.quantile(sulc[np.isfinite(sulc)], [0.04, 0.96])
    sulc_norm = mpl.colors.Normalize(
        vmin=float(sulc_limits[0]), vmax=float(sulc_limits[1]), clip=True
    )
    display_rgb = gray(sulc_norm(sulc))[:, :3]
    scored = np.isfinite(scores)
    display_rgb[scored] = cmap(norm(scores[scored]))[:, :3]
    # A single RGB mesh is essential here. Drawing the colored targets over an
    # identical gray mesh produces depth-buffer stippling even though the
    # underlying values are valid.
    surface["display_rgb"] = np.rint(display_rgb * 255.0).astype(np.uint8)
    plotter.add_mesh(
        surface,
        scalars="display_rgb",
        rgb=True,
        show_scalar_bar=False,
        smooth_shading=True,
        ambient=0.42,
        diffuse=0.72,
        specular=0.12,
        specular_power=16.0,
    )

    plotter.camera_position = _camera_position(coordinates, camera_x_sign)
    plotter.camera.parallel_projection = True
    span = np.ptp(coordinates, axis=0)
    plotter.camera.parallel_scale = float(max(span[1], span[2]) * 0.53)


def _crop_white_pixels(image: np.ndarray, padding: int = 6) -> np.ndarray:
    """Crop a PyVista view to its rendered cortex, retaining a tiny white rim."""

    image = np.asarray(image)
    rgb = image[:, :, :3]
    foreground = np.any(rgb < 250, axis=2)
    if not foreground.any():
        raise RuntimeError("Inflated cortical screenshot contains no visible surface")
    rows, columns = np.where(foreground)
    row_start = max(int(rows.min()) - padding, 0)
    row_stop = min(int(rows.max()) + padding + 1, image.shape[0])
    column_start = max(int(columns.min()) - padding, 0)
    column_stop = min(int(columns.max()) + padding + 1, image.shape[1])
    return image[row_start:row_stop, column_start:column_stop]


def _pack_image_grid(
    cells: Sequence[np.ndarray],
    *,
    rows: int,
    columns: int,
    gap: int = 10,
) -> np.ndarray:
    """Join tightly cropped cortical views without PyVista's empty subplot area."""

    if len(cells) != rows * columns:
        raise RuntimeError("Inflated view count does not match the requested grid")
    channels = int(cells[0].shape[2])
    dtype = cells[0].dtype
    packed_rows: list[np.ndarray] = []
    for row in range(rows):
        selected = list(cells[row * columns : (row + 1) * columns])
        height = max(int(cell.shape[0]) for cell in selected)
        width = sum(int(cell.shape[1]) for cell in selected) + gap * (columns - 1)
        canvas = np.full((height, width, channels), 255, dtype=dtype)
        cursor = 0
        for cell in selected:
            top = (height - int(cell.shape[0])) // 2
            canvas[top : top + cell.shape[0], cursor : cursor + cell.shape[1]] = cell
            cursor += int(cell.shape[1]) + gap
        packed_rows.append(canvas)
    width = max(int(row.shape[1]) for row in packed_rows)
    height = sum(int(row.shape[0]) for row in packed_rows) + gap * (rows - 1)
    packed = np.full((height, width, channels), 255, dtype=dtype)
    cursor = 0
    for row in packed_rows:
        left = (width - int(row.shape[1])) // 2
        packed[cursor : cursor + row.shape[0], left : left + row.shape[1]] = row
        cursor += int(row.shape[0]) + gap
    return packed


def _render_inflated_view_grid(
    *,
    geometry: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    views: Sequence[tuple[str, int]],
    rows: int,
    columns: int,
    window_size: tuple[int, int],
) -> np.ndarray:
    try:
        import pyvista as pv
    except ImportError as exc:
        raise RuntimeError(
            "PyVista and VTK are required for the publication-style 3D cortical rendering"
        ) from exc

    plotter = pv.Plotter(
        shape=(rows, columns),
        off_screen=True,
        window_size=window_size,
        border=False,
    )
    plotter.set_background("white")
    try:
        plotter.enable_anti_aliasing("ssaa")
    except Exception:
        pass
    for index, (hemisphere, camera_sign) in enumerate(views):
        plotter.subplot(index // columns, index % columns)
        _add_inflated_surface(
            plotter,
            coordinates=np.asarray(geometry[f"{hemisphere}_inflated_coordinates"]),
            faces=np.asarray(geometry[f"{hemisphere}_faces"]),
            sulc=np.asarray(geometry[f"{hemisphere}_sulc"]),
            scores=np.asarray(scores[hemisphere]),
            camera_x_sign=camera_sign,
            cmap=cmap,
            norm=norm,
        )
    image = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise RuntimeError("PyVista returned an invalid cortical screenshot")

    row_edges = np.linspace(0, image.shape[0], rows + 1, dtype=int)
    column_edges = np.linspace(0, image.shape[1], columns + 1, dtype=int)
    cells = []
    for row in range(rows):
        for column in range(columns):
            cell = image[
                row_edges[row] : row_edges[row + 1],
                column_edges[column] : column_edges[column + 1],
            ]
            cells.append(_crop_white_pixels(cell))
    return _pack_image_grid(cells, rows=rows, columns=columns)


def inflated_montage_image(
    *,
    geometry: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    window_size: tuple[int, int] = (2200, 1420),
) -> np.ndarray:
    """Render two lateral and two medial views using PyVista smooth shading."""
    return _render_inflated_view_grid(
        geometry=geometry,
        scores=scores,
        cmap=cmap,
        norm=norm,
        views=(("lh", -1), ("rh", 1), ("lh", 1), ("rh", -1)),
        rows=2,
        columns=2,
        window_size=window_size,
    )


def inflated_lateral_pair_image(
    *,
    geometry: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    window_size: tuple[int, int] = (2200, 720),
) -> np.ndarray:
    """Render a compact left/right lateral pair for layer-wise comparison."""

    return _render_inflated_view_grid(
        geometry=geometry,
        scores=scores,
        cmap=cmap,
        norm=norm,
        views=(("lh", -1), ("rh", 1)),
        rows=1,
        columns=2,
        window_size=window_size,
    )


def inflated_four_view_row_image(
    *,
    geometry: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    window_size: tuple[int, int] = (2400, 620),
) -> np.ndarray:
    """Render medial/lateral views of both hemispheres in one compact row."""

    return _render_inflated_view_grid(
        geometry=geometry,
        scores=scores,
        cmap=cmap,
        norm=norm,
        views=(("lh", 1), ("lh", -1), ("rh", 1), ("rh", -1)),
        rows=1,
        columns=4,
        window_size=window_size,
    )


def _flat_face_mask(geometry: Mapping[str, np.ndarray], hemisphere: str) -> np.ndarray:
    faces = np.asarray(geometry[f"{hemisphere}_faces"])
    if f"{hemisphere}_flat_face" in geometry:
        mask = np.asarray(geometry[f"{hemisphere}_flat_face"], dtype=bool)
    else:
        inclusion = np.asarray(geometry[f"{hemisphere}_flat_inclusion"], dtype=bool)
        mask = inclusion[faces].all(axis=1)
    if mask.shape != (len(faces),) or not mask.any():
        raise RuntimeError(f"Invalid flat-patch face mask for {hemisphere}")
    return mask


def draw_flat_surface(
    ax: plt.Axes,
    *,
    geometry: Mapping[str, np.ndarray],
    hemisphere: str,
    scores: np.ndarray | None,
    cmap: mpl.colors.Colormap | None = None,
    norm: mpl.colors.Normalize | None = None,
    vertex_rgba: np.ndarray | None = None,
) -> None:
    coordinates = np.asarray(geometry[f"{hemisphere}_flat_coordinates"], dtype=np.float32)
    faces = np.asarray(geometry[f"{hemisphere}_faces"], dtype=np.int64)
    sulc = np.asarray(geometry[f"{hemisphere}_sulc"], dtype=np.float32)
    face_mask = _flat_face_mask(geometry, hemisphere)
    selected_faces = faces[face_mask]

    # FreeSurfer patch convention, matching the standard pycortex import transform.
    projected = np.column_stack((coordinates[:, 1], -coordinates[:, 0]))
    polygons = projected[selected_faces]
    face_sulc = np.mean(sulc[selected_faces], axis=1)
    low, high = np.quantile(face_sulc, [0.05, 0.95])
    scaled = np.clip((face_sulc - low) / max(high - low, 1e-8), 0.0, 1.0)
    gray_level = 0.23 + 0.23 * scaled
    background_colors = plt.get_cmap("gray")(gray_level)
    background = PolyCollection(
        polygons,
        facecolors=background_colors,
        edgecolors="none",
        linewidths=0,
        antialiaseds=False,
        rasterized=True,
        zorder=1,
    )
    ax.add_collection(background)

    if vertex_rgba is not None:
        rgba = np.asarray(vertex_rgba, dtype=np.float32)
        if rgba.shape != (len(coordinates), 4):
            raise RuntimeError("Flat preferred-depth colors do not align with geometry")
        valid = np.isfinite(rgba[selected_faces]).all(axis=(1, 2))
        face_colors = np.mean(rgba[selected_faces[valid]], axis=1)
    elif scores is not None:
        if cmap is None or norm is None:
            raise RuntimeError("A colormap and normalization are required for flat scores")
        values = np.asarray(scores, dtype=np.float32)
        if values.shape != (len(coordinates),):
            raise RuntimeError("Flat scores do not align with geometry")
        valid = np.isfinite(values[selected_faces]).all(axis=1)
        face_values = np.mean(values[selected_faces[valid]], axis=1)
        face_colors = cmap(norm(face_values))
    else:
        valid = np.zeros(len(selected_faces), dtype=bool)
        face_colors = np.empty((0, 4), dtype=np.float32)

    if valid.any():
        overlay = PolyCollection(
            polygons[valid],
            facecolors=face_colors,
            edgecolors="none",
            linewidths=0,
            antialiaseds=False,
            rasterized=True,
            zorder=2,
        )
        ax.add_collection(overlay)

    finite = np.isfinite(projected).all(axis=1)
    ax.set_xlim(float(projected[finite, 0].min()), float(projected[finite, 0].max()))
    ax.set_ylim(float(projected[finite, 1].min()), float(projected[finite, 1].max()))
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0)
    ax.set_axis_off()


def add_scalar_colorbar(
    figure: plt.Figure,
    *,
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    label: str,
    ticks: Sequence[float],
    bounds: tuple[float, float, float, float],
) -> None:
    axis = figure.add_axes(list(bounds))
    colorbar = figure.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=axis,
        orientation="horizontal",
    )
    colorbar.set_ticks([float(item) for item in ticks])
    colorbar.set_label(label, labelpad=5)
    colorbar.outline.set_linewidth(0.6)
    colorbar.outline.set_edgecolor("#7B8087")


def save_figure(
    figure: plt.Figure,
    *,
    output_root: Path,
    stem: str,
    title: str,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    for suffix in formats:
        suffix = str(suffix).lower()
        path = output_root / f"{stem}.{suffix}"
        figure.savefig(
            path,
            format=suffix,
            dpi=dpi if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.02,
            metadata={"Title": title, "Author": "Paper 1 figure-material renderer"},
        )
        outputs[suffix] = path
    plt.close(figure)
    return outputs


def render_inflated_panel(
    *,
    geometry: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    title: str,
    subtitle: str,
    colorbar_label: str,
    colorbar_ticks: Sequence[float],
    output_root: Path,
    stem: str,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
) -> dict[str, Path]:
    configure_matplotlib()
    _ = subtitle  # Retained for call-site compatibility; subtitles are not drawn.
    montage = inflated_montage_image(
        geometry=geometry, scores=scores, cmap=cmap, norm=norm
    )
    figure_width = 7.2
    image_width = 6.88
    image_height = image_width / (montage.shape[1] / montage.shape[0])
    figure_height = image_height + 1.03
    figure = plt.figure(figsize=(figure_width, figure_height))
    image_bottom = 0.56 / figure_height
    image_axis = figure.add_axes(
        [0.25 / figure_width, image_bottom, image_width / figure_width, image_height / figure_height]
    )
    image_axis.imshow(montage)
    image_axis.set_axis_off()
    figure.suptitle(title, fontsize=12, fontweight="bold", y=0.992)
    figure.text(
        0.012,
        image_bottom + 0.75 * image_height / figure_height,
        "Lateral",
        rotation=90,
        ha="center",
        va="center",
        color=MUTED,
    )
    figure.text(
        0.012,
        image_bottom + 0.25 * image_height / figure_height,
        "Medial",
        rotation=90,
        ha="center",
        va="center",
        color=MUTED,
    )
    add_scalar_colorbar(
        figure,
        cmap=cmap,
        norm=norm,
        label=colorbar_label,
        ticks=colorbar_ticks,
        bounds=(0.19, 0.045, 0.62, 0.032),
    )
    return save_figure(
        figure,
        output_root=output_root,
        stem=stem,
        title=title,
        formats=formats,
        dpi=dpi,
    )


def render_combined_accuracy_panel(
    *,
    geometry: Mapping[str, np.ndarray],
    scores: Mapping[str, np.ndarray],
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
    title: str,
    subtitle: str,
    colorbar_label: str,
    colorbar_ticks: Sequence[float],
    output_root: Path,
    stem: str,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
) -> dict[str, Path]:
    """Place four small 3D views above two large FreeSurfer flat patches."""

    configure_matplotlib()
    _ = subtitle  # Retained for call-site compatibility; subtitles are not drawn.
    montage = inflated_four_view_row_image(
        geometry=geometry,
        scores=scores,
        cmap=cmap,
        norm=norm,
    )
    figure_width = 7.2
    inflated_width = 6.95
    inflated_height = inflated_width / (montage.shape[1] / montage.shape[0])
    flat_height = 2.18
    figure_height = inflated_height + flat_height + 1.12
    figure = plt.figure(figsize=(figure_width, figure_height))
    flat_bottom = 0.55 / figure_height
    inflated_bottom = (0.55 + flat_height + 0.04) / figure_height
    inflated_axis = figure.add_axes(
        [
            0.125 / figure_width,
            inflated_bottom,
            inflated_width / figure_width,
            inflated_height / figure_height,
        ]
    )
    inflated_axis.imshow(montage)
    inflated_axis.set_axis_off()
    flat_left = figure.add_axes(
        [0.05 / figure_width, flat_bottom, 3.54 / figure_width, flat_height / figure_height]
    )
    flat_right = figure.add_axes(
        [3.61 / figure_width, flat_bottom, 3.54 / figure_width, flat_height / figure_height]
    )
    for axis, hemisphere in ((flat_left, "lh"), (flat_right, "rh")):
        draw_flat_surface(
            axis,
            geometry=geometry,
            hemisphere=hemisphere,
            scores=np.asarray(scores[hemisphere]),
            cmap=cmap,
            norm=norm,
        )
    figure.suptitle(title, fontsize=12, fontweight="bold", y=0.992)
    add_scalar_colorbar(
        figure,
        cmap=cmap,
        norm=norm,
        label=colorbar_label,
        ticks=colorbar_ticks,
        bounds=(0.19, 0.035, 0.62, 0.028),
    )
    return save_figure(
        figure,
        output_root=output_root,
        stem=stem,
        title=title,
        formats=formats,
        dpi=dpi,
    )


def preferred_depth_rgba(
    layer_scores: Sequence[np.ndarray],
    *,
    minimum_accuracy: float,
    maximum_accuracy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.stack([np.asarray(values, dtype=np.float32) for values in layer_scores], axis=0)
    common = np.isfinite(matrix).all(axis=0)
    winner = np.full(matrix.shape[1], -1, dtype=np.int16)
    winning_score = np.full(matrix.shape[1], np.nan, dtype=np.float32)
    if common.any():
        winner[common] = np.argmax(matrix[:, common], axis=0).astype(np.int16)
        winning_score[common] = np.max(matrix[:, common], axis=0)
    rgba = np.full((matrix.shape[1], 4), np.nan, dtype=np.float32)
    palette = np.asarray([mpl.colors.to_rgb(color) for color in DEPTH_COLORS], dtype=np.float32)
    strength = np.clip(
        (winning_score - float(minimum_accuracy))
        / max(float(maximum_accuracy) - float(minimum_accuracy), 1e-8),
        0.0,
        1.0,
    )
    base_gray = np.array([0.27, 0.27, 0.27], dtype=np.float32)
    for index in range(len(DEPTH_COLORS)):
        selected = common & (winner == index)
        mix = (0.42 + 0.58 * strength[selected])[:, None]
        rgba[selected, :3] = base_gray + mix * (palette[index] - base_gray)
        rgba[selected, 3] = 1.0
    return rgba, winner, winning_score


def render_preferred_depth_panel(
    *,
    geometry: Mapping[str, np.ndarray],
    layer_scores: Mapping[str, Sequence[np.ndarray]],
    depth_labels: Sequence[str],
    minimum_accuracy: float,
    maximum_accuracy: float,
    title: str,
    subtitle: str,
    output_root: Path,
    stem: str,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
) -> tuple[dict[str, Path], dict[str, Any]]:
    configure_matplotlib()
    _ = subtitle  # Retained for call-site compatibility; subtitles are not drawn.
    figure = plt.figure(figsize=(9.4, 4.7))
    axes = (
        figure.add_axes([0.02, 0.17, 0.475, 0.72]),
        figure.add_axes([0.505, 0.17, 0.475, 0.72]),
    )
    audit: dict[str, Any] = {"hemispheres": {}}
    for axis, hemisphere in zip(axes, ("lh", "rh"), strict=True):
        rgba, winner, winning_score = preferred_depth_rgba(
            layer_scores[hemisphere],
            minimum_accuracy=minimum_accuracy,
            maximum_accuracy=maximum_accuracy,
        )
        draw_flat_surface(
            axis,
            geometry=geometry,
            hemisphere=hemisphere,
            scores=None,
            vertex_rgba=rgba,
        )
        common = winner >= 0
        audit["hemispheres"][hemisphere] = {
            "common_scored_vertices": int(common.sum()),
            "winning_depth_counts": [int(np.sum(winner == i)) for i in range(len(depth_labels))],
            "winning_accuracy_minimum": float(np.nanmin(winning_score)),
            "winning_accuracy_maximum": float(np.nanmax(winning_score)),
        }
    figure.suptitle(title, fontsize=12, fontweight="bold", y=0.987)
    handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for color, label in zip(DEPTH_COLORS, depth_labels, strict=True)
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=len(handles),
        frameon=False,
        fontsize=8,
        title="DINOv2 depth with highest held-out prediction accuracy",
        title_fontsize=8,
    )
    outputs = save_figure(
        figure,
        output_root=output_root,
        stem=stem,
        title=title,
        formats=formats,
        dpi=dpi,
    )
    return outputs, audit
