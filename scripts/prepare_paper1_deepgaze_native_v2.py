#!/usr/bin/env python3
"""Create the fixation-free image manifest for source-native DeepGaze IIE."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "hma.paper1.deepgaze_native_v2.image_manifest.v1"


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def map_id(dataset: str, image_id: str, image_path: str) -> str:
    identity = f"{dataset}\0{image_id}\0{image_path}".encode("utf-8")
    return hashlib.sha256(identity).hexdigest()[:24]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper1_deepgaze_native_v2.yaml"))
    parser.add_argument("--skip-image-hashes", action="store_true", help="Diagnostic-only shortcut.")
    return parser.parse_args()


def load_rows(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, dataset_config in config["datasets"].items():
        source_manifest_path = resolve(dataset_config["image_manifest"])
        source = pd.read_csv(source_manifest_path, dtype=str, keep_default_na=False)
        if dataset == "coco":
            source = source[source["outer_role"] == dataset_config["required_outer_role"]].copy()
        if len(source) != int(dataset_config["expected_images"]):
            raise ValueError(f"{dataset} image count {len(source)} != {dataset_config['expected_images']}")
        image_root = resolve(dataset_config["image_root"])
        for _, item in source.sort_values(["image_id", "image_path"]).iterrows():
            relative_path = Path(str(item["image_path"])).as_posix()
            image_path = image_root / Path(relative_path)
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as image:
                width, height = image.size
            declared_width = int(item["width"])
            declared_height = int(item["height"])
            if (width, height) != (declared_width, declared_height):
                raise ValueError(
                    f"Image geometry mismatch for {dataset}/{item['image_id']}: "
                    f"manifest={(declared_width, declared_height)}, file={(width, height)}"
                )
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "dataset": dataset,
                    "image_id": str(item["image_id"]),
                    "image_path": relative_path,
                    "image_root": str(Path(dataset_config["image_root"]).as_posix()),
                    "map_id": map_id(dataset, str(item["image_id"]), relative_path),
                    "width": width,
                    "height": height,
                    "target_category": str(item.get("category", "")),
                    "outer_role": str(item.get("outer_role", "fold_partitioned")),
                    "source_image_bytes": image_path.stat().st_size,
                    "source_image_sha256": "",
                }
            )
    if len(rows) != int(config["fail_closed"]["expected_total_images"]):
        raise ValueError("Combined DeepGaze image grid is incomplete")
    identity = [(row["dataset"], row["image_id"]) for row in rows]
    if len(set(identity)) != len(identity):
        raise ValueError("DeepGaze image identities are not unique within dataset")
    if len({row["map_id"] for row in rows}) != len(rows):
        raise ValueError("DeepGaze map IDs collide")
    return rows


def main() -> int:
    args = parse_args()
    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rows = load_rows(config)
    if not args.skip_image_hashes:
        for index, row in enumerate(rows, start=1):
            image_path = resolve(row["image_root"]) / Path(row["image_path"])
            row["source_image_sha256"] = sha256_file(image_path)
            if index % 100 == 0 or index == len(rows):
                print(f"IMAGE_HASH {index}/{len(rows)}", flush=True)

    output_path = resolve(config["image_manifest"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values(["dataset", "image_id"]).reset_index(drop=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, output_path)
    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if not args.skip_image_hashes else "diagnostic_no_image_hashes",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "image_manifest": str(output_path),
        "image_manifest_sha256": sha256_file(output_path),
        "rows": len(frame),
        "dataset_rows": {key: int(value) for key, value in frame.groupby("dataset").size().items()},
        "all_source_images_hashed": bool((frame["source_image_sha256"].str.len() == 64).all()),
        "source_manifests": {
            dataset: {
                "path": str(resolve(dataset_config["image_manifest"])),
                "sha256": sha256_file(resolve(dataset_config["image_manifest"])),
            }
            for dataset, dataset_config in config["datasets"].items()
        },
    }
    sidecar_path = output_path.with_suffix(".manifest.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PAPER1_DEEPGAZE_NATIVE_V2_IMAGE_MANIFEST_PASS")
    print(f"manifest={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
