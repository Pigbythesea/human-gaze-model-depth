"""Shared figure constants and data transformations."""

from __future__ import annotations

import hashlib

import json

import os

from pathlib import Path

from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle

import numpy as np

import pandas as pd

from scipy.ndimage import gaussian_filter

FREEVIEW = "#177E89"

SEARCH = "#D95F02"

NEURAL = "#6A51A3"

DINOV2 = "#1F4E79"

DINOV3 = "#2A9D8F"

RESNET = "#A23B3B"

GRID = "#D7DBE0"

TEXT = "#20242A"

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

def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(io_path(path), **kwargs)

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
