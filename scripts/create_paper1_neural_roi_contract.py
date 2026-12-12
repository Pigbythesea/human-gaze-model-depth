"""Build the Paper 1 V0 neural ROI/subject contract from local Algonauts files."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hma.utils.paths import resolve_path  # noqa: E402

try:  # noqa: E402
    from create_algonauts_manifest import (
        FLOC_COMPOSITE_LABELS,
        MANIFEST_COLUMNS,
        PRF_VISUAL_ROIS,
        create_algonauts_manifest,
        resolve_prf_visual_roi_labels,
    )
    from create_nsd_noise_ceiling_manifest import create_nsd_noise_ceiling_manifest
    from validate_neural_manifest import validate_neural_manifest
except ImportError:  # pragma: no cover - import path used when loaded as package
    from scripts.create_algonauts_manifest import (
        FLOC_COMPOSITE_LABELS,
        MANIFEST_COLUMNS,
        PRF_VISUAL_ROIS,
        create_algonauts_manifest,
        resolve_prf_visual_roi_labels,
    )
    from scripts.create_nsd_noise_ceiling_manifest import create_nsd_noise_ceiling_manifest
    from scripts.validate_neural_manifest import validate_neural_manifest


PUBLICATION_ROOT = resolve_path("outputs/paper1_publication_v0")
ROI_ROOT = PUBLICATION_ROOT / "roi_stream"
PREFLIGHT_ROOT = PUBLICATION_ROOT / "preflight"
NSD_ROOT = resolve_path("data/raw/nsd_algonauts")
NSD_FULL_ROOT = resolve_path("data/raw/nsd_full")
MANIFEST_ROOT = resolve_path("data/manifests")
SUBJECTS = ["subj01", "subj02", "subj03", "subj04"]
STREAM_ROIS = [
    "early",
    "midventral",
    "midlateral",
    "midparietal",
    "ventral",
    "lateral",
    "parietal",
]
CATEGORY_ROIS = ["face", "place", "body", "word"]
ROI_GROUPS = {
    "early_retinotopic": ["V1", "V2", "V3", "hV4", "early"],
    "ventral_semantic": ["midventral", "ventral"],
    "lateral_object": ["midlateral", "lateral"],
    "dorsal_parietal_spatial_selection": ["midparietal", "parietal"],
}
STREAM_BY_ROI = {
    roi: stream
    for stream, rois in ROI_GROUPS.items()
    for roi in rois
}
CATEGORY_CLASSES = {
    "face": "floc-faces",
    "place": "floc-places",
    "body": "floc-bodies",
    "word": "floc-words",
}
COMBINED_MANIFESTS = {
    "prf_visualrois": "data/manifests/nsd_algonauts_subj01-04_prf_visualrois_full_manifest.csv",
    "streams": "data/manifests/nsd_algonauts_subj01-04_streams_full_manifest.csv",
    "floc_category": "data/manifests/nsd_algonauts_subj01-04_floc_category_full_manifest.csv",
}


@dataclass(frozen=True)
class RoiDef:
    roi: str
    roi_family: str
    roi_class: str
    stream: str
    category_family: str = ""


ROI_DEFS = [
    *[
        RoiDef(roi=roi, roi_family="prf_visualrois", roi_class="prf-visualrois", stream="early_retinotopic")
        for roi in PRF_VISUAL_ROIS
    ],
    *[
        RoiDef(roi=roi, roi_family="streams", roi_class="streams", stream=STREAM_BY_ROI[roi])
        for roi in STREAM_ROIS
    ],
    *[
        RoiDef(
            roi=roi,
            roi_family="floc_category",
            roi_class=CATEGORY_CLASSES[roi],
            stream="floc_category",
            category_family=roi,
        )
        for roi in CATEGORY_ROIS
    ],
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw/nsd_algonauts")
    parser.add_argument("--validate-max-items", type=int, default=1)
    parser.add_argument("--overwrite-responses", action="store_true")
    parser.add_argument(
        "--no-generate-manifests",
        action="store_true",
        help="Inspect and write contract artifacts without creating missing response manifests.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = build_neural_roi_contract(
        root=args.root,
        validate_max_items=args.validate_max_items,
        overwrite_responses=args.overwrite_responses,
        generate_manifests=not args.no_generate_manifests,
        write_outputs=True,
    )
    print(f"roi_source_inventory={relative(result['source_inventory_path'])}")
    print(f"subject_roi_availability={relative(result['subject_roi_availability_path'])}")
    print(f"stream_roi_grouping_spec={relative(result['stream_roi_grouping_path'])}")
    print(f"category_roi_grouping_spec={relative(result['category_roi_grouping_path'])}")
    print(f"neural_roi_contract={relative(result['contract_markdown_path'])}")
    print(f"neural_roi_expansion_verification={relative(result['verification_path'])}")
    return 0


def build_neural_roi_contract(
    *,
    root: str | Path = "data/raw/nsd_algonauts",
    validate_max_items: int = 0,
    overwrite_responses: bool = False,
    generate_manifests: bool = True,
    write_outputs: bool = True,
) -> dict[str, Any]:
    root_path = resolve_path(root)
    ROI_ROOT.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_ROOT.mkdir(parents=True, exist_ok=True)

    inventory_rows = source_inventory_rows(root_path)
    manifest_paths = ensure_required_manifests(
        root_path=root_path,
        inventory_rows=inventory_rows,
        overwrite_responses=overwrite_responses,
        generate_manifests=generate_manifests,
    )
    manifest_rows = manifest_audit_rows(manifest_paths)
    availability_rows = subject_roi_availability_rows(inventory_rows, manifest_paths)
    stream_rows = stream_grouping_rows(availability_rows)
    category_rows = category_grouping_rows(availability_rows)
    verification_rows = verification_rows_for_contract(
        inventory_rows=inventory_rows,
        manifest_rows=manifest_rows,
        availability_rows=availability_rows,
        validate_max_items=validate_max_items,
        root_path=root_path,
    )

    paths = {
        "source_inventory_path": ROI_ROOT / "roi_source_inventory.csv",
        "subject_roi_availability_path": ROI_ROOT / "subject_roi_availability.csv",
        "stream_roi_grouping_path": ROI_ROOT / "stream_roi_grouping_spec.csv",
        "category_roi_grouping_path": ROI_ROOT / "category_roi_grouping_spec.csv",
        "roi_manifest_audit_path": ROI_ROOT / "roi_manifest_audit.csv",
        "contract_markdown_path": ROI_ROOT / "neural_roi_contract.md",
        "verification_path": PREFLIGHT_ROOT / "neural_roi_expansion_verification.csv",
    }
    if write_outputs:
        write_csv(paths["source_inventory_path"], inventory_rows)
        write_csv(paths["subject_roi_availability_path"], availability_rows)
        write_csv(paths["stream_roi_grouping_path"], stream_rows)
        write_csv(paths["category_roi_grouping_path"], category_rows)
        write_csv(paths["roi_manifest_audit_path"], manifest_rows)
        write_csv(paths["verification_path"], verification_rows)
        write_contract_markdown(
            paths["contract_markdown_path"],
            inventory_rows=inventory_rows,
            manifest_rows=manifest_rows,
            availability_rows=availability_rows,
            verification_rows=verification_rows,
        )
    return {
        **paths,
        "source_inventory_rows": inventory_rows,
        "manifest_rows": manifest_rows,
        "availability_rows": availability_rows,
        "stream_rows": stream_rows,
        "category_rows": category_rows,
        "verification_rows": verification_rows,
        "manifest_paths": manifest_paths,
    }


def source_inventory_rows(root_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for subject in SUBJECTS:
        subject_dir = root_path / subject
        image_count = len(sorted((subject_dir / "training_split" / "training_images").glob("train-*_nsd-*.png")))
        fmri_shapes = {
            hemi: array_shape(subject_dir / "training_split" / "training_fmri" / f"{hemi}_training_fmri.npy")
            for hemi in ("lh", "rh")
        }
        for roi_def in ROI_DEFS:
            mask_dir = subject_dir / "roi_masks"
            mapping_path = mask_dir / f"mapping_{roi_def.roi_class}.npy"
            label_names = labels_for_roi(roi_def.roi_class, roi_def.roi)
            label_values: list[int] = []
            mapping_exists = mapping_path.is_file()
            missing_labels: list[str] = []
            if mapping_exists:
                label_to_value = load_label_to_value(mapping_path)
                missing_labels = [label for label in label_names if label not in label_to_value]
                label_values = [label_to_value[label] for label in label_names if label in label_to_value]
            hemi_dims = {}
            mask_paths = {}
            mask_exists = {}
            for hemi in ("lh", "rh"):
                mask_path = mask_dir / f"{hemi}.{roi_def.roi_class}_challenge_space.npy"
                mask_paths[hemi] = mask_path
                mask_exists[hemi] = mask_path.is_file()
                hemi_dims[hemi] = selected_target_count(mask_path, label_values) if label_values else 0
            response_dim = int(sum(hemi_dims.values()))
            source_ok = (
                image_count > 0
                and all(shape and shape[0] == image_count for shape in fmri_shapes.values())
                and mapping_exists
                and not missing_labels
                and all(mask_exists.values())
                and response_dim > 0
            )
            rows.append(
                {
                    "subject_id": subject,
                    "roi": roi_def.roi,
                    "roi_family": roi_def.roi_family,
                    "roi_class": roi_def.roi_class,
                    "stream": roi_def.stream,
                    "category_family": roi_def.category_family,
                    "composite_labels": "|".join(label_names),
                    "label_values": "|".join(str(value) for value in label_values),
                    "root": relative(root_path),
                    "subject_dir": relative(subject_dir),
                    "mapping_path": relative(mapping_path),
                    "mapping_exists": yesno(mapping_exists),
                    "lh_mask_path": relative(mask_paths["lh"]),
                    "lh_mask_exists": yesno(mask_exists["lh"]),
                    "lh_selected_targets": str(hemi_dims["lh"]),
                    "rh_mask_path": relative(mask_paths["rh"]),
                    "rh_mask_exists": yesno(mask_exists["rh"]),
                    "rh_selected_targets": str(hemi_dims["rh"]),
                    "response_dim": str(response_dim),
                    "image_count": str(image_count),
                    "lh_fmri_shape": shape_text(fmri_shapes["lh"]),
                    "rh_fmri_shape": shape_text(fmri_shapes["rh"]),
                    "missing_labels": "|".join(missing_labels),
                    "source_status": "available" if source_ok else "unavailable",
                    "unavailable_reason": "" if source_ok else unavailable_reason(
                        image_count=image_count,
                        fmri_shapes=fmri_shapes,
                        mapping_exists=mapping_exists,
                        missing_labels=missing_labels,
                        mask_exists=mask_exists,
                        response_dim=response_dim,
                    ),
                }
            )
    return rows


def ensure_required_manifests(
    *,
    root_path: Path,
    inventory_rows: list[dict[str, str]],
    overwrite_responses: bool,
    generate_manifests: bool,
) -> dict[str, list[str] | str]:
    subject_manifests: dict[str, list[str]] = defaultdict(list)
    by_subject_class: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for row in inventory_rows:
        if row["source_status"] != "available":
            continue
        by_subject_class[(row["subject_id"], row["roi_family"], row["roi_class"])].append(row["roi"])

    for (subject, roi_family, roi_class), rois in sorted(by_subject_class.items()):
        path = subject_class_manifest_path(subject, roi_family, roi_class)
        if generate_manifests and not manifest_covers(
            path,
            subject=subject,
            rois=rois,
            require_metadata=True,
        ):
            create_algonauts_manifest(
                root=root_path,
                subject=subject,
                hemispheres=["lh", "rh"],
                roi_class=roi_class,
                roi_names=rois,
                combine_hemispheres=True,
                output_manifest=path,
                overwrite_responses=overwrite_responses,
                attach_noise_ceilings=False,
            )
        if generate_manifests and not manifest_covers(
            path,
            subject=subject,
            rois=rois,
            require_metadata=True,
            require_noise_ceiling=True,
        ):
            create_nsd_noise_ceiling_manifest(
                algonauts_root=root_path,
                nsd_full_root=NSD_FULL_ROOT,
                subject=subject,
                manifest_path=path,
                output_manifest=path,
                roi_class=roi_class,
                roi_names=sorted(rois),
                n_trials=3,
            )
        if generate_manifests and not manifest_covers(
            path,
            subject=subject,
            rois=rois,
            require_metadata=True,
            require_noise_ceiling=True,
        ):
            raise ValueError(
                f"Manifest {path} does not have complete valid noise-ceiling metadata"
            )
        subject_manifests[roi_family].append(path)

    combined: dict[str, list[str] | str] = {}
    for roi_family, paths in sorted(subject_manifests.items()):
        combined_path = Path(COMBINED_MANIFESTS[roi_family])
        expected_rois = sorted({row["roi"] for row in inventory_rows if row["roi_family"] == roi_family and row["source_status"] == "available"})
        if generate_manifests and not manifest_covers(
            combined_path,
            subject=None,
            rois=expected_rois,
            require_metadata=True,
            require_noise_ceiling=True,
            expected_subjects=SUBJECTS,
        ):
            combine_manifests(paths, combined_path)
        if generate_manifests and not manifest_covers(
            combined_path,
            subject=None,
            rois=expected_rois,
            require_metadata=True,
            require_noise_ceiling=True,
            expected_subjects=SUBJECTS,
        ):
            raise ValueError(
                f"Combined manifest {combined_path} does not have complete noise-ceiling metadata"
            )
        combined[roi_family] = str(combined_path)
        combined[f"{roi_family}_subject_manifests"] = [str(path) for path in paths]
    return combined


def subject_class_manifest_path(subject: str, roi_family: str, roi_class: str) -> Path:
    if roi_family == "prf_visualrois":
        suffix = "prf_visualrois"
    elif roi_family == "streams":
        suffix = "streams"
    else:
        suffix = roi_class.replace("-", "_")
    return MANIFEST_ROOT / f"nsd_algonauts_{subject}_{suffix}_full_manifest.csv"


def manifest_covers(
    path: str | Path,
    *,
    subject: str | None,
    rois: Iterable[str],
    require_metadata: bool = False,
    require_noise_ceiling: bool = False,
    expected_subjects: Iterable[str] | None = None,
) -> bool:
    manifest = resolve_path(path)
    if not manifest.is_file():
        return False
    rois = sorted(str(roi) for roi in rois)
    expected_subjects = sorted(str(value) for value in expected_subjects or ([] if subject is None else [subject]))
    counts: Counter[tuple[str, str]] = Counter()
    ceiling_counts: Counter[tuple[str, str]] = Counter()
    fieldnames: list[str] = []
    try:
        with manifest.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            for record in reader:
                row_subject = str(record.get("subject_id", ""))
                row_roi = str(record.get("roi", ""))
                if row_roi in rois and (subject is None or row_subject == subject):
                    counts[(row_subject, row_roi)] += 1
                    if str(record.get("noise_ceiling_path", "")).strip():
                        ceiling_counts[(row_subject, row_roi)] += 1
    except csv.Error:
        return False
    if require_metadata and any(column not in fieldnames for column in ("roi_class", "roi_family", "response_dim")):
        return False
    if require_noise_ceiling and any(column not in fieldnames for column in ("noise_ceiling_path", "noise_ceiling_source")):
        return False
    if not counts:
        return False
    subjects = expected_subjects or sorted({item[0] for item in counts})
    for item_subject in subjects:
        subject_counts = [counts.get((item_subject, roi), 0) for roi in rois]
        if not subject_counts or any(count == 0 for count in subject_counts):
            return False
        if len(set(subject_counts)) != 1:
            return False
        if require_noise_ceiling:
            subject_ceiling_counts = [ceiling_counts.get((item_subject, roi), 0) for roi in rois]
            if subject_ceiling_counts != subject_counts:
                return False
    return True


def combine_manifests(paths: Iterable[str | Path], output_path: str | Path) -> Path:
    output = resolve_path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for path in paths:
        resolved = resolve_path(path)
        if not resolved.is_file():
            continue
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(dict(row) for row in csv.DictReader(handle))
    rows.sort(key=lambda row: (row.get("subject_id", ""), row.get("roi", ""), row.get("image_id", "")))
    write_csv(output, rows, fieldnames=MANIFEST_COLUMNS)
    return output


def manifest_audit_rows(manifest_paths: dict[str, list[str] | str]) -> list[dict[str, str]]:
    paths: list[str] = []
    for value in manifest_paths.values():
        if isinstance(value, list):
            paths.extend(value)
        else:
            paths.append(value)
    rows = []
    for item in sorted(set(paths)):
        path = resolve_path(item)
        subjects: set[str] = set()
        rois: set[str] = set()
        families: set[str] = set()
        count = 0
        noise_count = 0
        if path.is_file():
            with path.open("r", encoding="utf-8", newline="") as handle:
                for record in csv.DictReader(handle):
                    count += 1
                    if str(record.get("noise_ceiling_path", "")).strip():
                        noise_count += 1
                    subjects.add(str(record.get("subject_id", "")))
                    rois.add(str(record.get("roi", "")))
                    families.add(str(record.get("roi_family", "")))
        ready = path.is_file() and count and noise_count == count
        rows.append(
            {
                "manifest_path": relative(path),
                "exists": yesno(path.is_file()),
                "row_count": str(count),
                "noise_ceiling_row_count": str(noise_count),
                "subjects": pipe_join(sorted(subjects)),
                "rois": pipe_join(sorted(rois)),
                "roi_families": pipe_join(sorted(families)),
                "status": "ready" if ready else "blocked_missing_empty_or_incomplete_noise_ceiling",
            }
        )
    return rows


def subject_roi_availability_rows(
    inventory_rows: list[dict[str, str]],
    manifest_paths: dict[str, list[str] | str],
) -> list[dict[str, str]]:
    combined_paths = {
        family: str(path)
        for family, path in manifest_paths.items()
        if not family.endswith("_subject_manifests") and isinstance(path, str)
    }
    manifest_counts: Counter[tuple[str, str]] = Counter()
    ceiling_counts: Counter[tuple[str, str]] = Counter()
    examples: dict[tuple[str, str], str] = {}
    manifest_by_key: dict[tuple[str, str], str] = {}
    response_dims: dict[tuple[str, str], str] = {}
    for family, manifest in combined_paths.items():
        path = resolve_path(manifest)
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            for record in csv.DictReader(handle):
                key = (str(record.get("subject_id", "")), str(record.get("roi", "")))
                if not all(key):
                    continue
                manifest_counts[key] += 1
                if str(record.get("noise_ceiling_path", "")).strip():
                    ceiling_counts[key] += 1
                examples.setdefault(key, str(record.get("roi_response_path", "")))
                manifest_by_key.setdefault(key, manifest)
                response_dims.setdefault(key, str(record.get("response_dim", "")))
    rows = []
    for row in inventory_rows:
        key = (row["subject_id"], row["roi"])
        row_count = manifest_counts.get(key, 0)
        ceiling_count = ceiling_counts.get(key, 0)
        available = (
            row["source_status"] == "available"
            and row_count > 0
            and ceiling_count == row_count
        )
        if available:
            exclusion_reason = ""
        elif row["unavailable_reason"]:
            exclusion_reason = row["unavailable_reason"]
        elif row_count == 0:
            exclusion_reason = "manifest row absent"
        else:
            exclusion_reason = "noise ceiling metadata incomplete"
        rows.append(
            {
                "subject_id": row["subject_id"],
                "roi": row["roi"],
                "roi_family": row["roi_family"],
                "roi_class": row["roi_class"],
                "stream": row["stream"],
                "category_family": row["category_family"],
                "available": yesno(available),
                "row_count": str(row_count),
                "noise_ceiling_row_count": str(ceiling_count),
                "response_dim": response_dims.get(key) or row["response_dim"],
                "manifest_path": manifest_by_key.get(key, ""),
                "example_response_path": examples.get(key, ""),
                "evidence_role": evidence_role(row["roi_family"], available),
                "exclusion_reason_if_unavailable": exclusion_reason,
            }
        )
    return rows


def stream_grouping_rows(availability_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rows = []
    for roi_def in [item for item in ROI_DEFS if item.roi_family in {"prf_visualrois", "streams"}]:
        matches = [row for row in availability_rows if row["roi"] == roi_def.roi and row["available"] == "yes"]
        rows.append(
            {
                "stream": roi_def.stream,
                "roi": roi_def.roi,
                "roi_family": roi_def.roi_family,
                "roi_class": roi_def.roi_class,
                "category_family": "",
                "available_subjects": pipe_join(sorted(row["subject_id"] for row in matches)),
                "primary_manifest": COMBINED_MANIFESTS[roi_def.roi_family],
                "availability_status": "available" if matches else "unavailable",
                "evidence_role": evidence_role(roi_def.roi_family, bool(matches)),
                "exclusion_reason_if_unavailable": "" if matches else "no available manifest-backed subject rows",
            }
        )
    return rows


def category_grouping_rows(availability_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rows = []
    for roi_def in [item for item in ROI_DEFS if item.roi_family == "floc_category"]:
        matches = [row for row in availability_rows if row["roi"] == roi_def.roi and row["available"] == "yes"]
        rows.append(
            {
                "category_family": roi_def.category_family,
                "roi": roi_def.roi,
                "roi_family": roi_def.roi_family,
                "roi_class": roi_def.roi_class,
                "composite_labels": "|".join(labels_for_roi(roi_def.roi_class, roi_def.roi)),
                "available_subjects": pipe_join(sorted(row["subject_id"] for row in matches)),
                "primary_manifest": COMBINED_MANIFESTS["floc_category"],
                "availability_status": "available" if matches else "unavailable",
                "evidence_role": evidence_role(roi_def.roi_family, bool(matches)),
                "exclusion_reason_if_unavailable": "" if matches else "no available manifest-backed subject rows",
            }
        )
    return rows


def verification_rows_for_contract(
    *,
    inventory_rows: list[dict[str, str]],
    manifest_rows: list[dict[str, str]],
    availability_rows: list[dict[str, str]],
    validate_max_items: int,
    root_path: Path,
) -> list[dict[str, str]]:
    rows = []
    rows.append(check_row(
        "roi_sources_present",
        all(row["source_status"] == "available" for row in inventory_rows),
        "all required subject x ROI mask/mapping/fMRI/image sources are present and nonzero",
        "outputs/paper1_publication_v0/roi_stream/roi_source_inventory.csv",
    ))
    for family in ("prf_visualrois", "streams", "floc_category"):
        expected = {
            (row["subject_id"], row["roi"])
            for row in availability_rows
            if row["roi_family"] == family
        }
        available = {
            (row["subject_id"], row["roi"])
            for row in availability_rows
            if row["roi_family"] == family and row["available"] == "yes"
        }
        rows.append(check_row(
            f"{family}_subject_roi_coverage",
            expected == available,
            f"available={len(available)} expected={len(expected)}",
            "outputs/paper1_publication_v0/roi_stream/subject_roi_availability.csv",
        ))
    for manifest in manifest_rows:
        rows.append(check_row(
            f"manifest_ready::{Path(manifest['manifest_path']).name}",
            manifest["status"] == "ready",
            f"rows={manifest['row_count']} subjects={manifest['subjects']} rois={manifest['rois']}",
            manifest["manifest_path"],
        ))
    if validate_max_items > 0:
        for row in availability_rows:
            if row["available"] != "yes":
                continue
            try:
                summary = validate_neural_manifest(
                    row["manifest_path"],
                    root=root_path,
                    split="train",
                    subject_id=row["subject_id"],
                    roi=row["roi"],
                    max_items=validate_max_items,
                    require_noise_ceiling=True,
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(check_row(
                    f"response_vector_validation::{row['subject_id']}::{row['roi']}",
                    False,
                    f"{type(exc).__name__}: {exc}",
                    row["manifest_path"],
                ))
                continue
            rows.append(check_row(
                f"response_vector_validation::{row['subject_id']}::{row['roi']}",
                True,
                f"selected_rows={summary['selected_rows']} response_shape={summary['response_shape']} "
                f"noise_ceiling_shape={summary['noise_ceiling_shape']}",
                row["manifest_path"],
            ))
    return rows


def write_contract_markdown(
    path: Path,
    *,
    inventory_rows: list[dict[str, str]],
    manifest_rows: list[dict[str, str]],
    availability_rows: list[dict[str, str]],
    verification_rows: list[dict[str, str]],
) -> None:
    available_by_family = Counter(row["roi_family"] for row in availability_rows if row["available"] == "yes")
    total_by_family = Counter(row["roi_family"] for row in availability_rows)
    failed = [row for row in verification_rows if row["status"] != "pass"]
    lines = [
        "# Neural ROI Contract",
        "",
        "## Source Scope",
        "",
        "- Subjects: subj01, subj02, subj03, subj04",
        "- PRF ROIs: V1, V2, V3, hV4",
        "- Stream ROIs: early, midventral, midlateral, midparietal, ventral, lateral, parietal",
        "- fLOC category composites: face, place, body, word",
        "",
        "## Availability",
        "",
        "| roi_family | available_pairs | total_pairs |",
        "| --- | ---: | ---: |",
    ]
    for family in sorted(total_by_family):
        lines.append(f"| {family} | {available_by_family[family]} | {total_by_family[family]} |")
    lines.extend(
        [
            "",
            "## Manifests",
            "",
            "| manifest | rows | subjects | rois | status |",
            "| --- | ---: | --- | --- | --- |",
        ]
    )
    for row in manifest_rows:
        lines.append(
            f"| `{row['manifest_path']}` | {row['row_count']} | {row['subjects']} | {row['rois']} | {row['status']} |"
        )
    lines.extend(
        [
            "",
            "## Verification",
            "",
            f"- Status: {'blocked' if failed else 'pass'}",
            f"- Checks: {len(verification_rows)}",
            f"- Failed checks: {len(failed)}",
            "",
            "The clean neural and geometry runners consume `subject_roi_availability.csv`; unavailable rows remain explicit instead of being silently dropped.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_row(check_id: str, passed: bool, detail: str, path: str) -> dict[str, str]:
    return {
        "check_id": check_id,
        "status": "pass" if passed else "fail",
        "detail": detail,
        "path": path,
        "next_action": "none" if passed else "inspect source inventory and regenerate ROI manifests",
    }


def labels_for_roi(roi_class: str, roi: str) -> list[str]:
    if roi_class == "prf-visualrois":
        return sorted(resolve_prf_visual_roi_labels(roi))
    composite = FLOC_COMPOSITE_LABELS.get(roi_class, {})
    if roi in composite:
        return list(composite[roi])
    return [roi]


def load_label_to_value(mapping_path: Path) -> dict[str, int]:
    mapping = np.load(mapping_path, allow_pickle=True).item()
    return {str(label): int(value) for value, label in mapping.items() if int(value) != 0}


def selected_target_count(mask_path: Path, label_values: list[int]) -> int:
    if not mask_path.is_file():
        return 0
    mask = np.asarray(np.load(mask_path), dtype=np.int64)
    return int(np.isin(mask, label_values).sum())


def array_shape(path: Path) -> tuple[int, ...] | None:
    if not path.is_file():
        return None
    return tuple(int(dim) for dim in np.load(path, mmap_mode="r").shape)


def shape_text(shape: tuple[int, ...] | None) -> str:
    return "" if shape is None else "x".join(str(dim) for dim in shape)


def unavailable_reason(
    *,
    image_count: int,
    fmri_shapes: dict[str, tuple[int, ...] | None],
    mapping_exists: bool,
    missing_labels: list[str],
    mask_exists: dict[str, bool],
    response_dim: int,
) -> str:
    reasons = []
    if image_count <= 0:
        reasons.append("training images missing")
    for hemi, shape in fmri_shapes.items():
        if shape is None:
            reasons.append(f"{hemi} training fMRI missing")
        elif shape[0] != image_count:
            reasons.append(f"{hemi} fMRI rows do not match images")
    if not mapping_exists:
        reasons.append("mapping file missing")
    if missing_labels:
        reasons.append("missing labels=" + "|".join(missing_labels))
    for hemi, exists in mask_exists.items():
        if not exists:
            reasons.append(f"{hemi} mask missing")
    if response_dim <= 0:
        reasons.append("zero selected targets")
    return "; ".join(reasons) if reasons else "unknown unavailable source state"


def evidence_role(roi_family: str, available: bool) -> str:
    if not available:
        return "unavailable_explicitly_recorded"
    if roi_family == "prf_visualrois":
        return "primary_early_retinotopic"
    if roi_family == "streams":
        return "primary_stream_scope"
    if roi_family == "floc_category":
        return "category_selective_scope"
    return "available"


def _stream_for_roi(roi: str) -> str:
    for stream, rois in ROI_GROUPS.items():
        if roi in rois:
            return stream
    return "unassigned"


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> Path:
    output = resolve_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output


def yesno(value: bool) -> str:
    return "yes" if value else "no"


def pipe_join(values: Iterable[str]) -> str:
    kept = [str(value) for value in values if str(value)]
    return "|".join(kept) if kept else "none"


def relative(path: str | Path) -> str:
    resolved = resolve_path(path)
    try:
        return str(resolved.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(resolved).replace("\\", "/")


if __name__ == "__main__":
    raise SystemExit(main())
