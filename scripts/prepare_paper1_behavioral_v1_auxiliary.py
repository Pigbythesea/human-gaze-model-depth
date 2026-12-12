"""Prepare real point-level CAT2000 and SALICON v1 manifests.

CAT2000 is frozen as five category-stratified outer folds.  SALICON preserves
its official validation set as the outer test set and creates a deterministic
image-level inner validation subset from the official training set. CAT2000's
distributed fixLocs masks pool observers; SALICON retains anonymous
within-image observer arrays from the distributed gaze structures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hma.datasets.fixation_parsers import (  # noqa: E402
    load_cat2000_observer_fixations,
    load_salicon_observer_fixations,
)

from prepare_paper1_behavioral_v1_data import (  # noqa: E402
    OBSERVATION_FIELDS,
    compact_json,
    display,
    file_digest,
    resolve,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cat-manifest", default="data/manifests/cat2000_manifest.csv")
    parser.add_argument("--cat-root", default="data/raw/CAT2000")
    parser.add_argument("--salicon-manifest", default="data/manifests/salicon_manifest.csv")
    parser.add_argument("--salicon-root", default="data/raw/SALICON")
    parser.add_argument("--output-dir", default="data/manifests/paper1_behavioral_v1")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = resolve(args.output_dir)
    paths = [
        output_dir / f"cat2000_fold_{fold}_observations.csv" for fold in range(5)
    ] + [
        output_dir / "cat2000_images.csv",
        output_dir / "salicon_observations.csv",
        output_dir / "auxiliary_inventory.json",
    ]
    if args.check_only:
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Auxiliary v1 manifest missing: {path}")
        print("PAPER1_BEHAVIORAL_V1_AUXILIARY_PASS")
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    cat_outputs, cat_counts = prepare_cat2000(
        manifest=resolve(args.cat_manifest),
        root=resolve(args.cat_root),
        output_dir=output_dir,
        seed=int(args.seed),
        validation_fraction=float(args.validation_fraction),
    )
    salicon_output, salicon_counts = prepare_salicon(
        manifest=resolve(args.salicon_manifest),
        root=resolve(args.salicon_root),
        output_dir=output_dir,
        seed=int(args.seed),
        validation_fraction=float(args.validation_fraction),
    )
    generated = cat_outputs + [salicon_output]
    inventory = {
        "schema_version": "hma.paper1.behavioral_v1.auxiliary_inventory.v1",
        "seed": int(args.seed),
        "validation_fraction": float(args.validation_fraction),
        "cat2000": cat_counts,
        "salicon": salicon_counts,
        "generated_sha256": {
            path.name: file_digest(path, "sha256") for path in generated
        },
        "identity_contract": {
            "cat2000": {
                "point_source": "distributed pooled fixLocs mask",
                "observer_identity_available": False,
                "leave_one_observer_out_gold_available": False,
            },
            "salicon": {
                "point_source": "distributed gaze[*].fixations arrays",
                "observer_identity_scope": "anonymous within image",
                "leave_one_observer_out_gold_available": True,
            },
        },
        "note": (
            "All coordinates come from real distributed fixation-point files. "
            "No density-map sampling or synthetic observers are used. The "
            "singleton CAT2000 subject bucket is pooled and must not be "
            "interpreted as a real observer identity."
        ),
    }
    inventory_path = output_dir / "auxiliary_inventory.json"
    inventory_path.write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("PAPER1_BEHAVIORAL_V1_AUXILIARY_PASS")
    for path in generated + [inventory_path]:
        print(display(path))
    return 0


def prepare_cat2000(
    *,
    manifest: Path,
    root: Path,
    output_dir: Path,
    seed: int,
    validation_fraction: float,
) -> tuple[list[Path], dict[str, Any]]:
    base_rows = read_csv(manifest)
    if len(base_rows) != 2000:
        raise ValueError(f"CAT2000 manifest must contain 2,000 images, found {len(base_rows)}")
    by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in base_rows:
        by_category[row["category"]].append(row)
    if len(by_category) != 20 or set(map(len, by_category.values())) != {100}:
        raise ValueError("CAT2000 must contain 20 categories with 100 images each")
    fold_by_image: dict[str, int] = {}
    for category, rows in sorted(by_category.items()):
        ranked = sorted(
            rows,
            key=lambda row: stable_rank(seed, category, row["image_id"]),
        )
        for index, row in enumerate(ranked):
            fold_by_image[cat_image_id(row)] = index % 5
    observer_payload: dict[str, list[Any]] = {}
    for index, row in enumerate(base_rows, start=1):
        unique_image_id = cat_image_id(row)
        point_path = resolve_from_root(row.get("fixation_points_path", ""), root)
        if not point_path.is_file():
            raise FileNotFoundError(f"CAT2000 observer fixation file missing: {point_path}")
        pooled_point_sets = load_cat2000_observer_fixations(point_path)
        if len(pooled_point_sets) != 1:
            raise ValueError(
                "CAT2000 fixLocs must decode to exactly one pooled point set: "
                f"{point_path}"
            )
        observer_payload[unique_image_id] = pooled_point_sets
        if index % 200 == 0:
            print(f"[progress] CAT2000 pooled fixation files={index}/2000")
    outputs = []
    counts: dict[str, Any] = {}
    for fold in range(5):
        validation_images: set[str] = set()
        for category, category_rows in sorted(by_category.items()):
            eligible = [
                row
                for row in category_rows
                if fold_by_image[cat_image_id(row)] != fold
            ]
            ranked = sorted(
                eligible,
                key=lambda row: stable_rank(
                    seed + fold, category, row["image_id"], "inner_validation"
                ),
            )
            validation_count = int(round(validation_fraction * len(ranked)))
            validation_images.update(
                cat_image_id(row) for row in ranked[:validation_count]
            )
        records: list[dict[str, Any]] = []
        for row in base_rows:
            image_key = cat_image_id(row)
            if fold_by_image[image_key] == fold:
                role = "test"
            else:
                role = "validation" if image_key in validation_images else "train"
            for subject_index, points in enumerate(observer_payload[image_key]):
                values = [[float(x), float(y)] for x, y in points]
                records.append(
                    observation(
                        dataset="cat2000",
                        row=row,
                        root=root,
                        role=role,
                        subject_id=f"cat_observer_{subject_index:03d}",
                        trial_id=f"cat:{fold}:{image_key}:{subject_index}",
                        target_category=row["category"],
                        points=values,
                    )
                )
        output = output_dir / f"cat2000_fold_{fold}_observations.csv"
        write_csv(output, records, OBSERVATION_FIELDS)
        outputs.append(output)
        counts[str(fold)] = {
            "observations": len(records),
            "images": len({row["image_id"] for row in records}),
            "roles": dict(Counter(row["outer_role"] for row in records)),
            "categories": len({row["target_category"] for row in records}),
        }
    image_manifest = output_dir / "cat2000_images.csv"
    write_csv(
        image_manifest,
        [
            {
                "image_id": cat_image_id(row),
                "image_path": row["image_path"],
                "split": "all",
                "width": row["width"],
                "height": row["height"],
                "category": row["category"],
            }
            for row in base_rows
        ],
        ["image_id", "image_path", "split", "width", "height", "category"],
    )
    outputs.append(image_manifest)
    return outputs, counts


def prepare_salicon(
    *,
    manifest: Path,
    root: Path,
    output_dir: Path,
    seed: int,
    validation_fraction: float,
) -> tuple[Path, dict[str, Any]]:
    base_rows = read_csv(manifest)
    split_counts = Counter(row["split"] for row in base_rows)
    if split_counts != {"train": 10000, "val": 5000}:
        raise ValueError(f"Unexpected SALICON split counts: {dict(split_counts)}")
    records: list[dict[str, Any]] = []
    for index, row in enumerate(base_rows, start=1):
        point_path = resolve_from_root(row.get("fixation_points_path", ""), root)
        if not point_path.is_file():
            raise FileNotFoundError(f"SALICON observer fixation file missing: {point_path}")
        observers = load_salicon_observer_fixations(point_path)
        if not observers:
            raise ValueError(f"No SALICON observers in {point_path}")
        role = (
            "test"
            if row["split"] == "val"
            else (
                "validation"
                if stable_unit(seed, row["image_id"]) < validation_fraction
                else "train"
            )
        )
        for subject_index, points in enumerate(observers):
            values = [[float(x), float(y)] for x, y in points]
            records.append(
                observation(
                    dataset="salicon",
                    row=row,
                    root=root,
                    role=role,
                    subject_id=f"salicon_observer_{subject_index:03d}",
                    trial_id=f"salicon:{row['image_id']}:{subject_index}",
                    target_category="",
                    points=values,
                )
            )
        if index % 500 == 0:
            print(f"[progress] SALICON observer files={index}/15000")
    output = output_dir / "salicon_observations.csv"
    write_csv(output, records, OBSERVATION_FIELDS)
    return output, {
        "observations": len(records),
        "images": len({row["image_id"] for row in records}),
        "roles": dict(Counter(row["outer_role"] for row in records)),
    }


def observation(
    *,
    dataset: str,
    row: dict[str, str],
    root: Path,
    role: str,
    subject_id: str,
    trial_id: str,
    target_category: str,
    points: list[list[float]],
) -> dict[str, Any]:
    image_path = resolve_from_root(row["image_path"], root)
    return {
        "dataset": dataset,
        "image_id": cat_image_id(row) if dataset == "cat2000" else row["image_id"],
        "image_path": image_path.relative_to(root).as_posix(),
        "map_key": row["image_id"],
        "source_split": row["split"],
        "outer_role": role,
        "subject_id": subject_id,
        "trial_id": trial_id,
        "target_category": target_category,
        "task_regime": "freeview",
        "target_status": "freeview",
        "fixation_points": compact_json(points),
        "fixation_durations": compact_json([1.0] * len(points)),
        "width": int(row["width"]),
        "height": int(row["height"]),
        "correct": "",
        "fix_on_target": "",
        "bbox": "[]",
        "source_file": row.get("fixation_points_path", ""),
    }


def resolve_from_root(path: str, root: Path) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def stable_rank(seed: int, *values: str) -> bytes:
    return hashlib.sha256(
        (str(seed) + ":" + ":".join(map(str, values))).encode("utf-8")
    ).digest()


def stable_unit(seed: int, *values: str) -> float:
    digest = stable_rank(seed, *values)
    return int.from_bytes(digest[:8], "big") / float(2**64)


def cat_image_id(row: dict[str, str]) -> str:
    return f"cat2000:{row['category']}:{row['image_id']}"


if __name__ == "__main__":
    sys.exit(main())
