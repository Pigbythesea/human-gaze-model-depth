"""Freeze the real COCO-FreeView/COCO-Search18 data contract for Paper 1 v1.

This script never fabricates trials.  It validates the official FreeView JSON
against its published MD5, reads the official Search18 TP/TA files, resolves
the real COCO images already distributed with COCO-Search18, and writes the
shared image split plus observer-level manifests used by the final pipeline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_FREEVIEW_MD5 = "c7f2fbc92afbe55d4dedc445ac2063d3"
OFFICIAL_FREEVIEW_BYTES = 50_110_884
SCHEMA_VERSION = "hma.paper1.behavioral_v1.data_inventory.v2"
OBSERVATION_FIELDS = [
    "dataset",
    "image_id",
    "image_path",
    "map_key",
    "source_split",
    "outer_role",
    "subject_id",
    "trial_id",
    "target_category",
    "task_regime",
    "target_status",
    "fixation_points",
    "fixation_durations",
    "width",
    "height",
    "correct",
    "fix_on_target",
    "bbox",
    "source_file",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeview-json",
        default="data/raw/COCO-FreeView/COCOFreeView_fixations_trainval.json",
    )
    parser.add_argument("--search-root", default="data/raw/COCO-Search18")
    parser.add_argument(
        "--output-dir", default="data/manifests/paper1_behavioral_v1"
    )
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--verify-images", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Validate the official FreeView byte count and MD5, then stop.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.source_only:
        validate_freeview_source(resolve(args.freeview_json))
        print("PAPER1_BEHAVIORAL_V1_FREEVIEW_SOURCE_PASS")
        return 0
    result = prepare(
        freeview_json=resolve(args.freeview_json),
        search_root=resolve(args.search_root),
        output_dir=resolve(args.output_dir),
        validation_fraction=float(args.validation_fraction),
        seed=int(args.seed),
        verify_images=bool(args.verify_images),
        check_only=bool(args.check_only),
    )
    print("PAPER1_BEHAVIORAL_V1_DATA_PASS")
    for key in (
        "freeview_observations",
        "search_observations",
        "shared_images",
        "shared_splits",
        "inventory",
    ):
        print(f"{key.upper()}={result[key]}")
    return 0


def prepare(
    *,
    freeview_json: Path,
    search_root: Path,
    output_dir: Path,
    validation_fraction: float,
    seed: int,
    verify_images: bool,
    check_only: bool,
) -> dict[str, str]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between zero and 0.5")
    validate_freeview_source(freeview_json)
    search_primary_files = official_search_primary_files(search_root)
    search_alternative_files = official_search_alternative_files(search_root)
    search_files = search_primary_files + search_alternative_files
    for path in search_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required COCO-Search18 source is missing: {path}")

    image_index, duplicate_index = index_images(search_root)
    free_raw = load_json_list(freeview_json)
    search_raw: list[tuple[Path, dict[str, Any]]] = []
    for path in search_primary_files:
        search_raw.extend((path, row) for row in load_json_list(path))
    if len(free_raw) != 43_048:
        raise ValueError(
            f"Official COCO-FreeView row count mismatch: {len(free_raw)} != 43048"
        )
    if len(search_raw) != 49_766:
        raise ValueError(
            "Selected COCO-Search18 split1/target-absent row count mismatch: "
            f"{len(search_raw)} != 49766"
        )

    source_splits_by_image: dict[str, set[str]] = defaultdict(set)
    freeview_source_split_by_image: dict[str, str] = {}
    search_source_splits_by_image: dict[str, set[str]] = defaultdict(set)
    for row in free_raw:
        key = image_id(row["name"])
        register_unique_source_split(
            freeview_source_split_by_image,
            key,
            row["split"],
            dataset="COCO-FreeView",
        )
        register_source_split(source_splits_by_image, key, row["split"])
    for _, row in search_raw:
        key = image_id(row["name"])
        register_source_split(search_source_splits_by_image, key, row["split"])
        register_source_split(source_splits_by_image, key, row["split"])

    freeview_images = set(freeview_source_split_by_image)
    search_images = set(search_source_splits_by_image)
    if freeview_images != search_images:
        raise ValueError(
            "COCO-FreeView and COCO-Search18 do not have the same public image "
            f"universe: freeview_only={len(freeview_images - search_images)}, "
            f"search_only={len(search_images - freeview_images)}"
        )
    outer_roles = {
        key: outer_role(
            source_split=splits,
            image_id_value=key,
            validation_fraction=validation_fraction,
            seed=seed,
        )
        for key, splits in source_splits_by_image.items()
    }

    image_meta: dict[str, dict[str, Any]] = {}
    for key in sorted(source_splits_by_image):
        filename = f"{key}.jpg"
        candidates = image_index.get(filename.lower(), [])
        if not candidates:
            raise FileNotFoundError(
                f"COCO image {filename} referenced by official annotations is missing"
            )
        chosen = choose_duplicate_image(candidates)
        width, height = image_dimensions(chosen) if verify_images else (1680, 1050)
        image_meta[key] = {
            "absolute_path": chosen,
            "image_path": chosen.relative_to(search_root).as_posix(),
            "width": width,
            "height": height,
        }

    free_rows = convert_freeview(
        free_raw,
        image_meta=image_meta,
        outer_roles=outer_roles,
        source_file=freeview_json.name,
    )
    search_rows = convert_search(
        search_raw,
        image_meta=image_meta,
        outer_roles=outer_roles,
    )
    validate_rows(free_rows, dataset="coco_freeview")
    validate_rows(search_rows, dataset="coco_search18")
    validate_regime_coverage(search_rows)

    paths = {
        "freeview_observations": output_dir / "coco_freeview_observations.csv",
        "search_observations": output_dir / "coco_search18_observations.csv",
        "shared_images": output_dir / "coco_shared_images.csv",
        "shared_splits": output_dir / "shared_split_manifest.csv",
        "inventory": output_dir / "dataset_inventory.json",
    }
    if check_only:
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Prepared v1 data artifact is missing: {path}")
        inventory = json.loads(paths["inventory"].read_text(encoding="utf-8"))
        if inventory.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Prepared v1 data inventory schema mismatch")
        expected = inventory.get("generated_artifact_sha256", {})
        for key, path in paths.items():
            if key == "inventory":
                continue
            if expected.get(path.name) != sha256(path):
                raise ValueError(f"Prepared v1 artifact digest mismatch: {path}")
        return {key: display(path) for key, path in paths.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(paths["freeview_observations"], free_rows, OBSERVATION_FIELDS)
    write_csv(paths["search_observations"], search_rows, OBSERVATION_FIELDS)

    shared_rows = []
    split_rows = []
    regimes_by_image: dict[str, set[str]] = defaultdict(set)
    for row in free_rows + search_rows:
        regimes_by_image[row["image_id"]].add(
            "freeview" if row["dataset"] == "coco_freeview" else row["target_status"]
        )
    for key in sorted(image_meta):
        meta = image_meta[key]
        source_splits = join_source_splits(source_splits_by_image[key])
        freeview_source_split = freeview_source_split_by_image[key]
        search_source_splits = join_source_splits(search_source_splits_by_image[key])
        official_split_conflict = int(len(source_splits_by_image[key]) > 1)
        record = {
            "image_id": key,
            "image_path": meta["image_path"],
            "split": outer_roles[key],
            "source_split": source_splits,
            "source_splits": source_splits,
            "freeview_source_split": freeview_source_split,
            "search_source_splits": search_source_splits,
            "official_split_conflict": official_split_conflict,
            "outer_role": outer_roles[key],
            "width": meta["width"],
            "height": meta["height"],
            "regimes": "|".join(sorted(regimes_by_image[key])),
        }
        shared_rows.append(record)
        split_rows.append(
            {
                "image_id": key,
                "source_split": source_splits,
                "source_splits": source_splits,
                "freeview_source_split": freeview_source_split,
                "search_source_splits": search_source_splits,
                "official_split_conflict": official_split_conflict,
                "outer_role": outer_roles[key],
                "split_seed": seed,
                "validation_fraction": validation_fraction,
            }
        )
    write_csv(
        paths["shared_images"],
        shared_rows,
        [
            "image_id",
            "image_path",
            "split",
            "source_split",
            "source_splits",
            "freeview_source_split",
            "search_source_splits",
            "official_split_conflict",
            "outer_role",
            "width",
            "height",
            "regimes",
        ],
    )
    write_csv(
        paths["shared_splits"],
        split_rows,
        [
            "image_id",
            "source_split",
            "source_splits",
            "freeview_source_split",
            "search_source_splits",
            "official_split_conflict",
            "outer_role",
            "split_seed",
            "validation_fraction",
        ],
    )

    inventory = {
        "schema_version": SCHEMA_VERSION,
        "sources": {
            freeview_json.name: {
                "path": display(freeview_json),
                "bytes": freeview_json.stat().st_size,
                "md5": md5(freeview_json),
                "sha256": sha256(freeview_json),
                "official_md5": OFFICIAL_FREEVIEW_MD5,
            },
            **{
                path.name: {
                    "path": display(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "analysis_role": "primary",
                }
                for path in search_primary_files
            },
            **{
                path.name: {
                    "path": display(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "analysis_role": "authenticated_alternative_not_loaded",
                }
                for path in search_alternative_files
            },
        },
        "split_contract": {
            "official_valid_union_role": "test",
            "official_valid_union_rule": (
                "any valid designation in COCO-FreeView or any COCO-Search18 "
                "condition makes the image test in every condition"
            ),
            "search_primary_partition": (
                "split1 (the partition used in the COCO-Search18 paper)"
            ),
            "search_split2_role": (
                "authenticated alternative partition; not loaded or pooled "
                "with primary observations"
            ),
            "all_sources_train_roles": ["train", "validation"],
            "validation_fraction": validation_fraction,
            "seed": seed,
            "unit": "coco_image_id",
            "shared_across_freeview_and_search": True,
            "source_observation_split_preserved": True,
        },
        "counts": {
            "freeview": summarize(free_rows),
            "search": summarize(search_rows),
            "shared_images": len(shared_rows),
            "duplicate_image_names_resolved": len(duplicate_index),
            "outer_roles": dict(Counter(outer_roles.values())),
            "freeview_official_valid_images": sum(
                split == "valid"
                for split in freeview_source_split_by_image.values()
            ),
            "search_official_valid_images": sum(
                "valid" in splits for splits in search_source_splits_by_image.values()
            ),
            "official_valid_union_images": sum(
                "valid" in splits for splits in source_splits_by_image.values()
            ),
            "official_split_conflict_images": sum(
                len(splits) > 1 for splits in source_splits_by_image.values()
            ),
            "official_split_patterns": dict(
                Counter(
                    (
                        f"freeview={freeview_source_split_by_image[key]};"
                        f"search={join_source_splits(search_source_splits_by_image[key])}"
                    )
                    for key in source_splits_by_image
                )
            ),
        },
        "behavioral_contract": {
            "observer_rows_preserved": True,
            "initial_center_fixation_stored": True,
            "initial_center_fixation_excluded_during_analysis": True,
            "search_regimes": ["target_present", "target_absent"],
            "search_conditioning": ["target_category", "target_status"],
            "full_scanpath_primary": True,
            "first_nine_fixations_sensitivity": True,
        },
    }
    inventory["generated_artifact_sha256"] = {
        path.name: sha256(path)
        for key, path in paths.items()
        if key != "inventory"
    }
    paths["inventory"].write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {key: display(path) for key, path in paths.items()}


def validate_freeview_source(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            "Official COCO-FreeView annotations are missing. Expected "
            f"{path}. Do not substitute another fixation file."
        )
    if path.stat().st_size != OFFICIAL_FREEVIEW_BYTES:
        raise ValueError(
            f"COCO-FreeView byte count mismatch: expected {OFFICIAL_FREEVIEW_BYTES}, "
            f"found {path.stat().st_size}"
        )
    digest = md5(path)
    if digest != OFFICIAL_FREEVIEW_MD5:
        raise ValueError(
            f"COCO-FreeView MD5 mismatch: expected {OFFICIAL_FREEVIEW_MD5}, found {digest}"
        )


def official_search_primary_files(root: Path) -> list[Path]:
    fixations = root / "fixations"
    return [
        fixations / "coco_search18_fixations_TP_train_split1.json",
        fixations / "coco_search18_fixations_TP_validation_split1.json",
        fixations / "coco_search18_fixations_TA_trainval.json",
    ]


def official_search_alternative_files(root: Path) -> list[Path]:
    fixations = root / "fixations"
    return [
        fixations / "coco_search18_fixations_TP_train_split2.json",
        fixations / "coco_search18_fixations_TP_validation_split2.json",
    ]


def index_images(root: Path) -> tuple[dict[str, list[Path]], dict[str, list[str]]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for directory in (root / "images", root / "coco_search18_images_TA"):
        if not directory.is_dir():
            continue
        for path in directory.rglob("*.jpg"):
            index[path.name.lower()].append(path.resolve())
    duplicates = {
        key: [display(path) for path in values]
        for key, values in index.items()
        if len(values) > 1
    }
    return dict(index), duplicates


def choose_duplicate_image(paths: list[Path]) -> Path:
    if len(paths) == 1:
        return paths[0]
    digests = {sha256(path) for path in paths}
    if len(digests) != 1:
        raise ValueError(
            "A COCO image ID resolves to non-identical image files: "
            + ", ".join(display(path) for path in paths)
        )
    return sorted(paths, key=lambda path: path.as_posix())[0]


def convert_freeview(
    records: list[dict[str, Any]],
    *,
    image_meta: dict[str, dict[str, Any]],
    outer_roles: dict[str, str],
    source_file: str,
) -> list[dict[str, Any]]:
    rows = []
    for index, record in enumerate(records):
        key = image_id(record["name"])
        points, durations = fixation_payload(record)
        meta = image_meta[key]
        rows.append(
            observation(
                dataset="coco_freeview",
                image_id_value=key,
                meta=meta,
                source_split=normalize_source_split(record["split"]),
                outer_role_value=outer_roles[key],
                subject_id=str(record["subject"]),
                trial_id=f"freeview:{key}:{record['subject']}:{index}",
                target_category="",
                task_regime="freeview",
                target_status="freeview",
                points=points,
                durations=durations,
                correct="",
                fix_on_target="",
                bbox=[],
                source_file=source_file,
            )
        )
    return rows


def convert_search(
    records: list[tuple[Path, dict[str, Any]]],
    *,
    image_meta: dict[str, dict[str, Any]],
    outer_roles: dict[str, str],
) -> list[dict[str, Any]]:
    rows = []
    for index, (source, record) in enumerate(records):
        key = image_id(record["name"])
        points, durations = fixation_payload(record)
        condition = str(record["condition"]).strip().lower()
        status = {
            "present": "target_present",
            "absent": "target_absent",
        }.get(condition)
        if status is None:
            raise ValueError(f"Unsupported COCO-Search18 condition: {condition}")
        meta = image_meta[key]
        rows.append(
            observation(
                dataset="coco_search18",
                image_id_value=key,
                meta=meta,
                source_split=normalize_source_split(record["split"]),
                outer_role_value=outer_roles[key],
                subject_id=str(record["subject"]),
                trial_id=(
                    f"search:{status}:{record['task']}:{key}:"
                    f"{record['subject']}:{index}"
                ),
                target_category=str(record["task"]),
                task_regime="visual_search",
                target_status=status,
                points=points,
                durations=durations,
                correct=record.get("correct", ""),
                fix_on_target=record.get("fixOnTarget", ""),
                bbox=record.get("bbox", []),
                source_file=source.name,
            )
        )
    return rows


def observation(
    *,
    dataset: str,
    image_id_value: str,
    meta: dict[str, Any],
    source_split: str,
    outer_role_value: str,
    subject_id: str,
    trial_id: str,
    target_category: str,
    task_regime: str,
    target_status: str,
    points: list[list[float]],
    durations: list[float],
    correct: Any,
    fix_on_target: Any,
    bbox: Any,
    source_file: str,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "image_id": image_id_value,
        "image_path": meta["image_path"],
        "map_key": image_id_value,
        "source_split": source_split,
        "outer_role": outer_role_value,
        "subject_id": subject_id,
        "trial_id": trial_id,
        "target_category": target_category,
        "task_regime": task_regime,
        "target_status": target_status,
        "fixation_points": compact_json(points),
        "fixation_durations": compact_json(durations),
        "width": meta["width"],
        "height": meta["height"],
        "correct": correct,
        "fix_on_target": fix_on_target,
        "bbox": compact_json(bbox),
        "source_file": source_file,
    }


def fixation_payload(record: dict[str, Any]) -> tuple[list[list[float]], list[float]]:
    length = int(record["length"])
    x = [float(value) for value in record["X"][:length]]
    y = [float(value) for value in record["Y"][:length]]
    t = [float(value) for value in record["T"][:length]]
    if not (len(x) == len(y) == len(t) == length):
        raise ValueError("Fixation X/Y/T arrays do not match the declared length")
    return [[x_value, y_value] for x_value, y_value in zip(x, y)], t


def validate_rows(rows: list[dict[str, Any]], *, dataset: str) -> None:
    if not rows:
        raise ValueError(f"No rows were produced for {dataset}")
    if {row["dataset"] for row in rows} != {dataset}:
        raise ValueError(f"Dataset identity mismatch in {dataset}")
    trial_ids = [row["trial_id"] for row in rows]
    if len(set(trial_ids)) != len(trial_ids):
        raise ValueError(f"Trial IDs are not unique in {dataset}")
    for row in rows:
        points = json.loads(row["fixation_points"])
        durations = json.loads(row["fixation_durations"])
        if len(points) != len(durations):
            raise ValueError(f"Fixation/duration mismatch for {row['trial_id']}")
        if row["outer_role"] not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid outer role: {row['outer_role']}")


def validate_regime_coverage(rows: list[dict[str, Any]]) -> None:
    statuses = {row["target_status"] for row in rows}
    if statuses != {"target_present", "target_absent"}:
        raise ValueError(f"Search regime coverage mismatch: {sorted(statuses)}")
    targets = {row["target_category"] for row in rows}
    if len(targets) != 18:
        raise ValueError(f"Expected 18 Search18 target categories, found {len(targets)}")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "observations": len(rows),
        "images": len({row["image_id"] for row in rows}),
        "subjects": len({row["subject_id"] for row in rows}),
        "fixations_including_initial_center": sum(
            len(json.loads(row["fixation_points"])) for row in rows
        ),
        "outer_roles": dict(Counter(row["outer_role"] for row in rows)),
        "target_status": dict(Counter(row["target_status"] for row in rows)),
    }


def outer_role(
    *,
    source_split: str | Iterable[Any],
    image_id_value: str,
    validation_fraction: float,
    seed: int,
) -> str:
    normalized = normalize_source_splits(source_split)
    if "valid" in normalized:
        return "test"
    token = hashlib.sha256(f"{seed}:{image_id_value}".encode("utf-8")).digest()
    unit = int.from_bytes(token[:8], "big") / float(2**64)
    return "validation" if unit < validation_fraction else "train"


def register_source_split(
    target: dict[str, set[str]], key: str, value: Any
) -> None:
    target[key].add(normalize_source_split(value))


def register_unique_source_split(
    target: dict[str, str],
    key: str,
    value: Any,
    *,
    dataset: str,
) -> None:
    split = normalize_source_split(value)
    previous = target.get(key)
    if previous is not None and previous != split:
        raise ValueError(
            f"{dataset} image {key} crosses official train/valid boundaries: "
            f"{previous}, {split}"
        )
    target[key] = split


def normalize_source_splits(value: str | Iterable[Any]) -> set[str]:
    values: Iterable[Any]
    if isinstance(value, str):
        values = value.split("|")
    else:
        values = value
    normalized = {normalize_source_split(item) for item in values}
    if not normalized:
        raise ValueError("At least one official source split is required")
    return normalized


def join_source_splits(values: Iterable[Any]) -> str:
    normalized = normalize_source_splits(values)
    return "|".join(split for split in ("train", "valid") if split in normalized)


def normalize_source_split(value: Any) -> str:
    normalized = str(value).strip().lower()
    if normalized in {"val", "validation"}:
        normalized = "valid"
    if normalized not in {"train", "valid"}:
        raise ValueError(f"Unsupported official split: {value}")
    return normalized


def image_id(value: Any) -> str:
    stem = Path(str(value)).stem
    if not stem.isdigit():
        raise ValueError(f"Unexpected COCO image filename: {value}")
    return stem.zfill(12)


def image_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return tuple(int(value) for value in image.size)


def load_json_list(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise TypeError(f"Expected a JSON list of objects: {path}")
    return payload


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def md5(path: Path) -> str:
    return file_digest(path, "md5")


def sha256(path: Path) -> str:
    return file_digest(path, "sha256")


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)


def resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def display(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


if __name__ == "__main__":
    sys.exit(main())
