#!/usr/bin/env python3
"""Add official FreeSurfer flat-patch coordinates to the existing display mesh.

This updates the existing display-only geometry asset in place.  It does not
create a parallel output directory and it never touches the frozen Paper 1
analysis bundle.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Mapping, Sequence
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIRECTORY_URL = (
    "https://ftp.nmr.mgh.harvard.edu/pub/dist/freesurfer/"
    "tutorial_packages_centos6/OSX/freesurfer/subjects/fsaverage/surf/"
)
PATCH_FILES = (
    "lh.cortex.patch.3d",
    "lh.cortex.patch.flat",
    "rh.cortex.patch.3d",
    "rh.cortex.patch.flat",
)


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, destination: Path, maximum_bytes: int) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "ftp.nmr.mgh.harvard.edu":
        raise RuntimeError(f"Refusing unexpected flat-patch URL: {url}")
    request = Request(url, headers={"User-Agent": "HMA-Paper1-flat-display/1.0"})
    total = 0
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        declared = response.headers.get("Content-Length")
        if declared is not None and int(declared) > maximum_bytes:
            raise RuntimeError(f"Flat-patch asset exceeds size limit: {url}")
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            total += len(block)
            if total > maximum_bytes:
                raise RuntimeError(f"Flat-patch asset exceeds size limit: {url}")
            output.write(block)
    if total == 0:
        raise RuntimeError(f"Downloaded empty flat-patch asset: {url}")


def parse_patch(path: Path, expected_vertices: int) -> dict[str, np.ndarray]:
    """Read the documented FreeSurfer binary patch representation."""

    with path.open("rb") as handle:
        header_bytes = handle.read(8)
        if len(header_bytes) != 8:
            raise RuntimeError(f"Truncated FreeSurfer patch header: {path}")
        header, count = struct.unpack(">2i", header_bytes)
        if header != -1 or count <= 0 or count > expected_vertices:
            raise RuntimeError(f"Unexpected FreeSurfer patch header in {path}")
        payload = handle.read()
    dtype = np.dtype(
        [("vertex", ">i4"), ("x", ">f4"), ("y", ">f4"), ("z", ">f4")]
    )
    if len(payload) != count * dtype.itemsize:
        raise RuntimeError(f"FreeSurfer patch byte count changed: {path}")
    records = np.frombuffer(payload, dtype=dtype, count=count)
    raw = records["vertex"].astype(np.int64)
    if np.any(raw == 0):
        raise RuntimeError(f"Zero vertex identifier in FreeSurfer patch: {path}")
    indices = np.abs(raw) - 1
    if indices.min() < 0 or indices.max() >= expected_vertices:
        raise RuntimeError(f"Out-of-range vertex identifier in FreeSurfer patch: {path}")
    if np.unique(indices).size != indices.size:
        raise RuntimeError(f"Duplicate vertex identifier in FreeSurfer patch: {path}")
    coordinates = np.column_stack(
        [records[axis].astype(np.float32) for axis in ("x", "y", "z")]
    )
    if not np.isfinite(coordinates).all():
        raise RuntimeError(f"Non-finite coordinates in FreeSurfer patch: {path}")
    return {
        "indices": indices.astype(np.int32),
        "coordinates": coordinates,
        "border": (raw < 0),
        "raw_vertex": raw.astype(np.int32),
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        type=Path,
        default=Path("data/raw/nsd_algonauts/fsaverage_display_geometry.npz"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/nsd_algonauts/fsaverage_display_geometry_manifest.json"),
    )
    parser.add_argument("--maximum-download-bytes", type=int, default=8_000_000)
    args = parser.parse_args(argv)

    geometry_path = resolve(args.geometry)
    manifest_path = resolve(args.manifest)
    if not geometry_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("The existing fsaverage display asset is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Existing fsaverage display geometry is not complete")
    recorded = manifest["normalized_geometry"]
    if int(recorded["bytes"]) != int(geometry_path.stat().st_size):
        raise RuntimeError("Existing fsaverage geometry byte count changed")
    if str(recorded["sha256"]) != sha256_file(geometry_path):
        raise RuntimeError("Existing fsaverage geometry SHA-256 changed")

    with np.load(geometry_path) as loaded:
        arrays = {key: np.asarray(loaded[key]).copy() for key in loaded.files}
    expected_vertices = int(manifest["validation"]["vertices_per_hemisphere"])
    expected_faces = int(manifest["validation"]["faces_per_hemisphere"])
    if all(f"{hemi}_flat_coordinates" in arrays for hemi in ("lh", "rh")):
        print(f"PAPER1_FSAVERAGE_FLAT_GEOMETRY_ALREADY_PRESENT {geometry_path}")
        return 0

    with tempfile.TemporaryDirectory(prefix="paper1_fsaverage_flat_") as temporary_name:
        temporary = Path(temporary_name)
        downloaded: dict[str, Path] = {}
        for filename in PATCH_FILES:
            destination = temporary / filename
            download_file(
                urljoin(DIRECTORY_URL, filename),
                destination,
                int(args.maximum_download_bytes),
            )
            downloaded[filename] = destination

        patch_records: list[dict[str, Any]] = []
        for hemisphere in ("lh", "rh"):
            patch_3d = parse_patch(downloaded[f"{hemisphere}.cortex.patch.3d"], expected_vertices)
            patch_flat = parse_patch(
                downloaded[f"{hemisphere}.cortex.patch.flat"], expected_vertices
            )
            if not np.array_equal(patch_3d["indices"], patch_flat["indices"]):
                raise RuntimeError(f"3D and flat patch vertex orders differ for {hemisphere}")
            if not np.array_equal(patch_3d["border"], patch_flat["border"]):
                raise RuntimeError(f"3D and flat patch borders differ for {hemisphere}")

            full_coordinates = np.full((expected_vertices, 3), np.nan, dtype=np.float32)
            full_inclusion = np.zeros(expected_vertices, dtype=bool)
            full_border = np.zeros(expected_vertices, dtype=bool)
            indices = patch_flat["indices"].astype(np.int64)
            full_coordinates[indices] = patch_flat["coordinates"]
            full_inclusion[indices] = True
            full_border[indices] = patch_flat["border"]
            arrays[f"{hemisphere}_flat_coordinates"] = full_coordinates
            arrays[f"{hemisphere}_flat_inclusion"] = full_inclusion
            arrays[f"{hemisphere}_flat_border"] = full_border

            faces = np.asarray(arrays[f"{hemisphere}_faces"])
            if faces.shape != (expected_faces, 3):
                raise RuntimeError(f"Existing face topology changed for {hemisphere}")
            retained_faces = np.all(full_inclusion[faces], axis=1)
            if int(retained_faces.sum()) <= 0:
                raise RuntimeError(f"Flat patch retained no faces for {hemisphere}")
            arrays[f"{hemisphere}_flat_face"] = retained_faces

        for filename, path in downloaded.items():
            patch_records.append(
                {
                    "path": f"source/{filename}",
                    "url": urljoin(DIRECTORY_URL, filename),
                    "bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )

    token = hashlib.sha256(os.urandom(32)).hexdigest()[:16]
    geometry_temp = geometry_path.parent / f".{geometry_path.name}.{token}.tmp"
    manifest_temp = manifest_path.parent / f".{manifest_path.name}.{token}.tmp"
    try:
        with geometry_temp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["asset_role"] = "standard_anatomical_display_geometry_only"
        manifest["scientific_measurement_changed"] = False
        manifest["flat_patch_source_file_records"] = patch_records
        manifest["validation"]["flat_patch_vertex_identity_verified"] = True
        manifest["validation"]["flat_patch_topology_from_existing_fsaverage_faces"] = True
        manifest["validation"]["flat_patch_vertices_per_hemisphere"] = {
            hemi: int(np.asarray(arrays[f"{hemi}_flat_inclusion"]).sum())
            for hemi in ("lh", "rh")
        }
        manifest["validation"]["flat_patch_faces_per_hemisphere"] = {
            hemi: int(np.asarray(arrays[f"{hemi}_flat_face"]).sum())
            for hemi in ("lh", "rh")
        }
        manifest["normalized_geometry"] = {
            "path": str(geometry_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "bytes": int(geometry_temp.stat().st_size),
            "sha256": sha256_file(geometry_temp),
        }
        write_json(manifest_temp, manifest)
        os.replace(geometry_temp, geometry_path)
        os.replace(manifest_temp, manifest_path)
    finally:
        geometry_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)

    print(f"PAPER1_FSAVERAGE_FLAT_GEOMETRY_PASS {geometry_path}")
    for hemisphere in ("lh", "rh"):
        print(
            f"{hemisphere}_flat_vertices={int(arrays[f'{hemisphere}_flat_inclusion'].sum())} "
            f"flat_faces={int(arrays[f'{hemisphere}_flat_face'].sum())}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
