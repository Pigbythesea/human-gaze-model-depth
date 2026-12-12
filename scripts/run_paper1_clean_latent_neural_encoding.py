"""Validate or run the Paper 1 clean latent neural encoding lane."""

from __future__ import annotations

import argparse
import time
from typing import Any

from paper1_clean_rerun_common import (
    PROJECT_ROOT,
    CleanRerunValidationError,
    audit_row,
    dry_run_report_path,
    eligible_model_rows,
    load_clean_config,
    model_identity,
    output_paths_from_config,
    pipe_join,
    read_csv,
    reject_forbidden_path,
    run_with_failure_log,
    validate_contract,
    validate_execution_enabled,
    validate_input_path,
    write_csv,
    write_dry_run_report,
    write_lane_audit,
)


LANE = "latent_neural_encoding"
OUTPUT_KEYS = ["encoding_scores", "audit", "failure_log"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper1_latent_neural_matrix.yaml")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_with_failure_log(LANE, lambda: run(args.config, dry_run=args.dry_run))


def run(config_path: str, *, dry_run: bool) -> int:
    started = time.perf_counter()
    config = load_clean_config(config_path, lane=LANE)
    validate_contract(config, require_authorized=not dry_run)
    validate_execution_enabled(config, dry_run=dry_run)
    outputs = output_paths_from_config(config, OUTPUT_KEYS)
    subject_roi_rows = available_subject_roi_rows(config)
    model_rows = eligible_model_rows("latent_neural_encoding")
    layer_map = model_layer_map(config)
    planned_rows = build_planned_rows(model_rows, subject_roi_rows, layer_map)
    _print_progress(
        "latent_neural_materialize plan "
        f"dry_run={dry_run} models={len(model_rows)} subject_roi={len(subject_roi_rows)} "
        f"planned_rows={len(planned_rows)}"
    )
    audit_rows = [
        audit_row(
            lane=LANE,
            check_id="publication_paths",
            status="pass",
            artifact="neural_outputs",
            path=pipe_join(str(path.relative_to(PROJECT_ROOT)) for path in outputs.values()),
            detail="configured neural outputs are under outputs/paper1_publication_v0",
        ),
        audit_row(
            lane=LANE,
            check_id="roi_stream_scope",
            status="pass",
            artifact="subject_roi_availability",
            path=config["roi_stream"]["subject_roi_availability"],
            detail=f"available_subject_roi_pairs={len(subject_roi_rows)}",
        ),
        audit_row(
            lane=LANE,
            check_id="planned_encoding_rows",
            status="pass",
            artifact="neural_plan",
            path=dry_run_report_path(LANE).relative_to(PROJECT_ROOT),
            detail=f"planned_model_subject_roi_layer_rows={len(planned_rows)}",
        ),
    ]
    audit_path = write_lane_audit(outputs["audit"], audit_rows)
    if dry_run:
        report = write_dry_run_report(
            lane=LANE,
            config_path=config_path,
            expected_outputs=outputs,
            planned_rows=planned_rows,
            audit_path=audit_path,
            extra={
                "models": [row["model_id"] for row in model_rows],
                "subject_roi_pairs": len(subject_roi_rows),
            },
        )
        print(f"dry_run_passed={report.relative_to(PROJECT_ROOT)}")
        return 0
    cell_files = clean_cell_score_files(outputs["encoding_scores"].parent / "cells")
    _print_progress(f"latent_neural_materialize cells_found={len(cell_files)}")
    rows = materialize_encoding_scores(
        cell_files,
        model_rows=model_rows,
        subject_roi_rows=subject_roi_rows,
    )
    _print_progress(f"latent_neural_materialize rows_built={len(rows)}")
    write_csv(outputs["encoding_scores"], rows)
    audit_rows.append(
        audit_row(
            lane=LANE,
            check_id="encoding_scores_written",
            status="pass",
            artifact="encoding_scores",
            path=outputs["encoding_scores"].relative_to(PROJECT_ROOT),
            detail=f"source_cell_files={len(cell_files)}; rows={len(rows)}",
        )
    )
    write_lane_audit(outputs["audit"], audit_rows)
    print(outputs["encoding_scores"].relative_to(PROJECT_ROOT))
    _print_progress(
        "latent_neural_materialize done "
        f"output={outputs['encoding_scores'].relative_to(PROJECT_ROOT)} "
        f"elapsed_seconds={time.perf_counter() - started:.3f}"
    )
    return 0


def clean_cell_score_files(root: Any) -> list[Any]:
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(root.rglob("encoding_scores.csv")):
        reject_forbidden_path(path, "neural_encoding.cell_score")
        files.append(path)
    if not files:
        raise CleanRerunValidationError(
            "No clean neural encoding cell scores found under "
            f"{root.relative_to(PROJECT_ROOT)}. Generate clean neural cell jobs first."
        )
    return files


def materialize_encoding_scores(
    cell_files: list[Any],
    *,
    model_rows: list[dict[str, str]],
    subject_roi_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    identity = {row["model_id"]: model_identity(row) for row in model_rows}
    roi_scope = {
        (row.get("subject_id", ""), row.get("roi", "")): row
        for row in subject_roi_rows
    }
    output_rows: list[dict[str, Any]] = []
    interval = max(1, len(cell_files) // 20) if cell_files else 1
    for file_index, path in enumerate(cell_files, start=1):
        for row in read_csv(path):
            model_id = str(row.get("model") or row.get("model_id") or "")
            subject_id = str(row.get("subject_id", ""))
            roi = str(row.get("roi", ""))
            scope = roi_scope.get((subject_id, roi), {})
            enriched = {
                **identity.get(model_id, {"model_id": model_id}),
                **row,
                "model_id": model_id,
                "subject_id": subject_id,
                "roi": roi,
                "stream": scope.get("stream", row.get("stream", "")),
                "roi_class": scope.get("roi_class", row.get("roi_class", "")),
                "source_cell_score": str(path.relative_to(PROJECT_ROOT)),
                "evidence_status": "clean_publication_rerun",
            }
            output_rows.append(enriched)
        if file_index == len(cell_files) or file_index % interval == 0:
            _print_progress(
                "latent_neural_materialize progress "
                f"files={file_index}/{len(cell_files)} rows={len(output_rows)}"
            )
    if not output_rows:
        raise CleanRerunValidationError("Clean neural encoding cell files contained no rows")
    return output_rows


def available_subject_roi_rows(config: dict[str, Any]) -> list[dict[str, str]]:
    roi_config = dict(config.get("roi_stream", {}))
    availability_path = validate_input_path(
        roi_config.get(
            "subject_roi_availability",
            "outputs/paper1_publication_v0/roi_stream/subject_roi_availability.csv",
        ),
        "roi_stream.subject_roi_availability",
    )
    rows = [
        row
        for row in read_csv(availability_path)
        if row.get("available") == "yes"
    ]
    if not rows:
        raise CleanRerunValidationError("No available subject/ROI rows for neural encoding")
    return rows


def _print_progress(message: str) -> None:
    print(f"[progress] {message}", flush=True)


def model_layer_map(config: dict[str, Any]) -> dict[str, list[str]]:
    model_config = dict(config.get("models", {}))
    layers: dict[str, list[str]] = {}
    for section in ("image_only", "conditioned"):
        entries = dict(model_config.get(section, {}))
        for model_id, value in entries.items():
            if isinstance(value, dict):
                layer_values = value.get("layers", [])
            else:
                layer_values = value
            layers[str(model_id)] = [str(layer) for layer in layer_values]
    if not layers:
        raise CleanRerunValidationError("Latent neural config has no model layers")
    return layers


def build_planned_rows(
    models: list[dict[str, str]],
    subject_rois: list[dict[str, str]],
    layers: dict[str, list[str]],
) -> list[dict[str, Any]]:
    rows = []
    for model in models:
        model_id = model["model_id"]
        model_layers = layers.get(model_id) or [
            value for value in str(model.get("latent_tensor_layers", "")).split("|") if value
        ]
        if not model_layers:
            raise CleanRerunValidationError(f"No layers available for model {model_id}")
        for subject_roi in subject_rois:
            for layer in model_layers:
                rows.append(
                    {
                        **model_identity(model),
                        "subject_id": subject_roi.get("subject_id", ""),
                        "roi": subject_roi.get("roi", ""),
                        "stream": subject_roi.get("stream", ""),
                        "roi_class": subject_roi.get("roi_class", ""),
                        "manifest_path": subject_roi.get("manifest_path", ""),
                        "layer": layer,
                        "evidence_type": "latent_feature_neural_encoding",
                        "score_status": "planned_clean_publication_rerun",
                    }
                )
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
