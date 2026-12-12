#!/usr/bin/env python3
"""Fetch and validate the official FreeSurfer fsaverage display geometry."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
import uuid

import nibabel.freesurfer.io as fsio
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "hma.paper1.fsaverage_surface_asset.v1"


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def download_file(url: str, destination: Path, maximum_bytes: int) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "ftp.nmr.mgh.harvard.edu":
        raise RuntimeError(f"Refusing unexpected surface-asset URL: {url}")
    request = Request(url, headers={"User-Agent": "HMA-Paper1-display-asset/1.0"})
    total = 0
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        declared = response.headers.get("Content-Length")
        if declared is not None and int(declared) > maximum_bytes:
            raise RuntimeError(f"Surface asset exceeds size limit: {url}")
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            total += len(block)
            if total > maximum_bytes:
                raise RuntimeError(f"Surface asset exceeds size limit: {url}")
            output.write(block)
    if total == 0:
        raise RuntimeError(f"Downloaded empty surface asset: {url}")


def validate_geometry(
    source_dir: Path,
    *,
    expected_vertices: int,
    expected_faces: int,
    require_identical_topology: bool,
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for hemisphere in ("lh", "rh"):
        surfaces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for surface_name in ("inflated", "pial"):
            coordinates, faces = fsio.read_geometry(source_dir / f"{hemisphere}.{surface_name}")
            coordinates = np.asarray(coordinates, dtype=np.float32)
            faces = np.asarray(faces, dtype=np.int32)
            if coordinates.shape != (expected_vertices, 3):
                raise RuntimeError(
                    f"Unexpected {hemisphere}.{surface_name} coordinate shape: {coordinates.shape}"
                )
            if faces.shape != (expected_faces, 3):
                raise RuntimeError(
                    f"Unexpected {hemisphere}.{surface_name} face shape: {faces.shape}"
                )
            if not np.isfinite(coordinates).all():
                raise RuntimeError(f"Non-finite coordinates in {hemisphere}.{surface_name}")
            if faces.min() < 0 or faces.max() >= expected_vertices:
                raise RuntimeError(f"Out-of-range face index in {hemisphere}.{surface_name}")
            surfaces[surface_name] = (coordinates, faces)
        if require_identical_topology and not np.array_equal(
            surfaces["inflated"][1], surfaces["pial"][1]
        ):
            raise RuntimeError(f"Inflated and pial topology differs for {hemisphere}")
        sulc = np.asarray(fsio.read_morph_data(source_dir / f"{hemisphere}.sulc"), dtype=np.float32)
        if sulc.shape != (expected_vertices,) or not np.isfinite(sulc).all():
            raise RuntimeError(f"Unexpected {hemisphere}.sulc data")
        arrays[f"{hemisphere}_inflated_coordinates"] = surfaces["inflated"][0]
        arrays[f"{hemisphere}_pial_coordinates"] = surfaces["pial"][0]
        arrays[f"{hemisphere}_faces"] = surfaces["inflated"][1]
        arrays[f"{hemisphere}_sulc"] = sulc
    return arrays


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/paper1_fsaverage_surface_v1.yaml"),
    )
    args = parser.parse_args(argv)
    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if str(config.get("schema_version")) != SCHEMA_VERSION:
        raise RuntimeError("Unexpected fsaverage surface config schema")

    output_root = resolve(config["output_root"])
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite fsaverage surface asset: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_root.parent / f".{output_root.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        source_dir = temporary / "source"
        source_dir.mkdir()
        source = config["source"]
        maximum_bytes = int(config["validation"]["maximum_download_bytes_per_file"])
        for filename in source["files"]:
            filename = str(filename)
            if Path(filename).name != filename:
                raise RuntimeError(f"Unsafe surface filename: {filename}")
            download_file(
                urljoin(str(source["directory_url"]), filename),
                source_dir / filename,
                maximum_bytes,
            )

        expected_vertices = int(config["validation"]["expected_vertices_per_hemisphere"])
        expected_faces = int(config["validation"]["expected_faces_per_hemisphere"])
        arrays = validate_geometry(
            source_dir,
            expected_vertices=expected_vertices,
            expected_faces=expected_faces,
            require_identical_topology=bool(
                config["validation"]["require_identical_topology_across_surface_types"]
            ),
        )
        normalized_path = temporary / "fsaverage_geometry.npz"
        np.savez_compressed(normalized_path, **arrays)
        shutil.copyfile(config_path, temporary / "config.yaml")
        readme = "\n".join(
            [
                "# FreeSurfer fsaverage display geometry",
                "",
                "This directory contains the standard FreeSurfer fsaverage geometry used only",
                "to draw Paper 1 cortical maps. It contains no model predictions, fMRI values,",
                "or fitted parameters.",
                "",
                f"Source documentation: {source['documentation_url']}",
                f"Source directory: {source['directory_url']}",
                "",
                f"Both hemispheres were verified to contain {expected_vertices:,} vertices and",
                f"{expected_faces:,} triangular faces. Inflated and pial surfaces have identical",
                "within-hemisphere topology, and the sulcal arrays contain one finite value per",
                "vertex.",
                "",
                "`fsaverage_geometry.npz` is a normalized local copy used by the renderer.",
                "The original FreeSurfer files are retained under `source/` for provenance.",
                "",
            ]
        )
        (temporary / "README.md").write_text(readme, encoding="utf-8")

        records = [
            file_record(temporary, temporary / "config.yaml"),
            file_record(temporary, temporary / "README.md"),
            file_record(temporary, normalized_path),
        ]
        records.extend(file_record(temporary, source_dir / str(name)) for name in source["files"])
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "version": str(config["version"]),
            "status": "complete",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "asset_role": "standard_anatomical_display_geometry_only",
            "scientific_measurement_changed": False,
            "source": dict(source),
            "validation": {
                "vertices_per_hemisphere": expected_vertices,
                "faces_per_hemisphere": expected_faces,
                "finite_coordinates": True,
                "finite_sulcal_values": True,
                "identical_inflated_pial_topology_within_hemisphere": True,
            },
            "outputs": records,
        }
        write_json(temporary / "manifest.json", manifest)
        os.replace(temporary, output_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(f"PAPER1_FSAVERAGE_SURFACE_ASSET_PASS {output_root}")
    print(f"vertices_per_hemisphere={expected_vertices}")
    print(f"faces_per_hemisphere={expected_faces}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
