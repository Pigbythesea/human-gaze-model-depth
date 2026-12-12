"""Export a deterministic low-level RGB/edge/Gabor spatial control artifact."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel
from scipy.signal import fftconvolve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hma.external.artifacts import ExternalArtifactWriter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = resolve(args.manifest)
    image_root = resolve(args.image_root)
    rows = read_unique_images(manifest_path, split=args.split)
    source_digest = sha256(Path(__file__).resolve())
    writer = ExternalArtifactWriter(
        resolve(args.output),
        model_id="paper1_fixed_gabor",
        provenance={
            "model_id": "paper1_fixed_gabor",
            "repository": "local:hma",
            "repository_commit": source_digest,
            "environment_hash": hashlib.sha256(
                (platform.python_version() + np.__version__).encode("utf-8")
            ).hexdigest(),
            "checkpoint_hash": "analytic_fixed_filters_no_checkpoint",
            "seed": int(args.seed),
            "hardware": platform.platform(),
            "preprocessing": {
                "profile": "canonical_letterbox_14x14",
                "canvas": [224, 224],
                "feature_grid": [14, 14],
                "normalization": "rgb_0_1_then_fixed_filters",
            },
            "control_role": "low_level_fixed_spatial_baseline",
        },
    )
    batch_size = int(args.batch_size)
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        features = np.stack(
            [
                fixed_spatial_features(
                    Image.open(resolve_image(row["image_path"], image_root)).convert("RGB")
                )
                for row in batch
            ],
            axis=0,
        )
        writer.write_batch(
            image_ids=[row["image_id"] for row in batch],
            features={"fixed_gabor.spatial": features},
        )
        print(f"[progress] fixed_gabor images={min(start + batch_size, len(rows))}/{len(rows)}")
    writer.set_efficiency(
        {
            "model_parameters": 0,
            "learned_parameters": 0,
            "feature_channels": int(features.shape[1]),
            "analytic_control": True,
        }
    )
    path = writer.finalize()
    print("PAPER1_FIXED_SPATIAL_BASELINE_EXPORT_PASS")
    print(path.relative_to(PROJECT_ROOT))
    return 0


def fixed_spatial_features(image: Image.Image) -> np.ndarray:
    canvas = canonical_letterbox(image, size=224)
    rgb = np.asarray(canvas, dtype=np.float32) / 255.0
    gray = (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    )
    channels = [rgb[..., index] for index in range(3)]
    channels.extend(gaussian_filter(gray, sigma=sigma) for sigma in (1.0, 2.0, 4.0))
    sx = sobel(gray, axis=1)
    sy = sobel(gray, axis=0)
    channels.extend([gray, sx, sy, np.hypot(sx, sy)])
    for kernel in gabor_filter_bank():
        channels.append(reflect_fft_convolve(gray, kernel))
    reduced = [
        np.asarray(
            Image.fromarray(channel.astype(np.float32), mode="F").resize(
                (14, 14), Image.BILINEAR
            ),
            dtype=np.float32,
        )
        for channel in channels
    ]
    return np.stack(reduced, axis=0)


@lru_cache(maxsize=1)
def gabor_filter_bank() -> tuple[np.ndarray, ...]:
    """Build the fixed filters once instead of once per image."""
    kernels: list[np.ndarray] = []
    for wavelength in (8.0, 16.0, 32.0):
        sigma = wavelength * 0.5
        for theta in np.linspace(0.0, np.pi, 4, endpoint=False):
            kernels.extend(
                gabor_kernels(
                    wavelength=wavelength,
                    sigma=sigma,
                    theta=float(theta),
                )
            )
    return tuple(kernels)


def reflect_fft_convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Match ndimage ``mode='reflect'`` using fast FFT convolution.

    NumPy's ``symmetric`` padding is the half-sample-symmetric boundary used
    by SciPy's reflect mode. Both fixed Gabor kernels have odd dimensions, so
    valid convolution of the padded image returns the original image shape.
    """
    radius_y = kernel.shape[0] // 2
    radius_x = kernel.shape[1] // 2
    padded = np.pad(
        np.asarray(image, dtype=np.float32),
        ((radius_y, radius_y), (radius_x, radius_x)),
        mode="symmetric",
    )
    result = fftconvolve(padded, kernel, mode="valid")
    if result.shape != image.shape:
        raise RuntimeError(
            f"FFT convolution shape mismatch: {result.shape} != {image.shape}"
        )
    return np.asarray(result, dtype=np.float32)


def gabor_kernels(
    *, wavelength: float, sigma: float, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    rotated_x = x * np.cos(theta) + y * np.sin(theta)
    rotated_y = -x * np.sin(theta) + y * np.cos(theta)
    envelope = np.exp(
        -0.5 * (rotated_x**2 + rotated_y**2) / float(sigma**2)
    )
    phase = 2.0 * np.pi * rotated_x / float(wavelength)
    real = envelope * np.cos(phase)
    imaginary = envelope * np.sin(phase)
    real -= real.mean()
    imaginary -= imaginary.mean()
    real /= max(float(np.abs(real).sum()), 1.0e-12)
    imaginary /= max(float(np.abs(imaginary).sum()), 1.0e-12)
    return real.astype(np.float32), imaginary.astype(np.float32)


def canonical_letterbox(image: Image.Image, *, size: int) -> Image.Image:
    width, height = image.size
    scale = min(size / float(width), size / float(height))
    resized = image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.BILINEAR,
    )
    mean = tuple(int(value) for value in np.asarray(image).mean(axis=(0, 1)))
    canvas = Image.new("RGB", (size, size), mean)
    left = (size - resized.width) // 2
    top = (size - resized.height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def read_unique_images(path: Path, *, split: str | None) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    selected: dict[str, dict[str, str]] = {}
    for row in rows:
        row_split = row.get("split") or row.get("outer_role") or ""
        if split and row_split != split:
            continue
        key = str(row["image_id"])
        previous = selected.get(key)
        if previous is not None and previous["image_path"] != row["image_path"]:
            raise ValueError(f"Image ID {key} maps to multiple paths")
        selected[key] = row
    if not selected:
        raise ValueError(f"No image rows selected from {path}")
    return [selected[key] for key in sorted(selected)]


def resolve_image(path: str, root: Path) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


def resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
