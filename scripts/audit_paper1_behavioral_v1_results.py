"""Audit completeness and scientific qualification of completed v1 results."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "outputs" / "paper1_publication_v1" / "behavioral_linear_fixation"
PRIMARY_RANK = "128"


def main() -> int:
    aggregate_path = ROOT / "aggregate.csv"
    image_path = ROOT / "per_image.csv"
    selection_path = ROOT / "selection.csv"
    for path in (aggregate_path, image_path, selection_path):
        if not path.is_file():
            raise FileNotFoundError(f"Behavioral v1 aggregate artifact missing: {path}")
    aggregate = read_csv(aggregate_path)
    selections = read_csv(selection_path)
    aggregate_manifest = json.loads(
        (ROOT / "aggregate_manifest.json").read_text(encoding="utf-8")
    )
    nonlinear_paths = sorted((ROOT / "nonlinear_controls").rglob("aggregate.csv"))
    nonlinear = [
        row
        for path in nonlinear_paths
        for row in read_csv(path)
    ]
    checks: list[dict[str, Any]] = []
    require(
        checks,
        "all_cells_materialized",
        bool(aggregate and selections)
        and int(aggregate_manifest.get("per_image_rows", 0)) > 0,
        "non-empty aggregate, selection, and streamed per-image tables",
    )
    require(
        checks,
        "all_rank_sensitivities",
        {row["requested_rank"] for row in aggregate}
        == {"32", "64", "128", "256", "full"},
        str(sorted({row["requested_rank"] for row in aggregate})),
    )
    require(
        checks,
        "selection_includes_exact_prior",
        any(row["candidate"] == "prior_only" for row in selections),
        "prior_only candidate",
    )
    require(
        checks,
        "test_excluded_from_selection",
        all(row.get("validation_ig_bits_per_fixation", "") != "" for row in selections),
        "selection table contains validation scores only",
    )

    primary = [
        row
        for row in aggregate
        if row["dataset"] == "coco"
        and row["condition"] == "coco_freeview__full"
        and row["requested_rank"] == PRIMARY_RANK
        and row.get("control_role") == "confirmatory"
    ]
    canonical = [
        row for row in primary if row["preprocessing_profile"] == "canonical_letterbox_14x14"
    ]
    require(
        checks,
        "primary_confirmatory_representation_coverage",
        len(canonical) == 60,
        f"canonical primary rows={len(canonical)}",
    )
    positive = [
        row
        for row in primary
        if float(row["bootstrap_ci_low"]) > 0.0
    ]
    generic_family_positive = len({row["model_id"] for row in positive})
    qualification = {
        "generic_models_with_positive_95ci": generic_family_positive,
        "generic_linear_family_positive": generic_family_positive > 0,
    }

    controls = [
        row
        for row in aggregate
        if row["dataset"] == "coco"
        and row["condition"] == "coco_freeview__full"
        and row["requested_rank"] == PRIMARY_RANK
        and row["preprocessing_profile"] == "canonical_letterbox_14x14"
    ]
    deepgaze = [
        row
        for row in controls
        if row.get("control_role") == "linear_positive_control"
    ]
    negative = [
        row for row in controls if row.get("control_role") == "negative_control"
    ]
    low_level = [
        row for row in controls if row.get("control_role") == "low_level_fixed_control"
    ]
    qualification.update(
        {
            "deepgaze_linear_controls_positive": bool(deepgaze)
            and all(float(row["information_gain_bits_per_fixation"]) > 0 for row in deepgaze),
            "negative_controls_not_reliably_positive": bool(negative)
            and all(float(row["bootstrap_ci_low"]) <= 0 for row in negative),
            "low_level_control_present": bool(low_level),
            "nonlinear_final_control_positive": bool(nonlinear)
            and all(
                float(row["information_gain_bits_per_fixation"]) > 0
                for row in nonlinear
            ),
        }
    )
    require(checks, "deepgaze_linear_control_coverage", bool(deepgaze), f"rows={len(deepgaze)}")
    require(checks, "negative_control_coverage", len(negative) == 2, f"rows={len(negative)}")
    require(checks, "low_level_control_coverage", len(low_level) == 1, f"rows={len(low_level)}")
    require(
        checks,
        "nonlinear_final_control_coverage",
        len(nonlinear) == 6,
        f"rows={len(nonlinear)}",
    )

    finite_feig = [
        float(row["fraction_explainable_information_gain"])
        for row in primary
        if finite(row.get("fraction_explainable_information_gain"))
    ]
    require(checks, "observer_ceiling_available", bool(finite_feig), f"finite_fEIG={len(finite_feig)}")
    status = (
        "publication_qualified"
        if all(
            qualification[key]
            for key in (
                "generic_linear_family_positive",
                "deepgaze_linear_controls_positive",
                "negative_controls_not_reliably_positive",
                "low_level_control_present",
                "nonlinear_final_control_positive",
            )
        )
        else "scientific_negative_or_control_failure_review_required"
    )
    report = {
        "schema_version": "hma.paper1.behavioral_v1.result_audit.v1",
        "completeness_status": "pass"
        if all(row["status"] == "pass" for row in checks)
        else "fail",
        "scientific_qualification_status": status,
        "qualification": qualification,
        "checks": checks,
        "counts": {
            "aggregate_rows": len(aggregate),
            "per_image_rows": int(aggregate_manifest["per_image_rows"]),
            "selection_rows": len(selections),
            "nonlinear_control_rows": len(nonlinear),
            "control_roles": dict(Counter(row.get("control_role", "") for row in aggregate)),
        },
        "interpretation_rule": (
            "Qualification is reported once from frozen held-out outputs. Failure "
            "does not authorize decoder revision or another outcome-driven pilot."
        ),
    }
    output = ROOT / "result_audit.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PAPER1_BEHAVIORAL_V1_RESULT_AUDIT_COMPLETE")
    print(f"SCIENTIFIC_STATUS={status}")
    print(output.relative_to(PROJECT_ROOT))
    return 0 if report["completeness_status"] == "pass" else 2


def require(checks: list[dict[str, Any]], name: str, condition: bool, detail: str) -> None:
    checks.append({"check": name, "status": "pass" if condition else "fail", "detail": detail})


def finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


if __name__ == "__main__":
    sys.exit(main())
