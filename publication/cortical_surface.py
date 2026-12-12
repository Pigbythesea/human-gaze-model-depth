"""Cortical surface rendering."""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib as mpl

import matplotlib.pyplot as plt

from matplotlib.collections import PolyCollection

import numpy as np

DEPTH_COLORS = ("#2468B4", "#25A6A1", "#F0B83E", "#D64A3A")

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
