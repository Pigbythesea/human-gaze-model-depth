"""Frozen Paper 1 representation identities and semantic validation.

This module is intentionally model-runtime independent.  It validates the
publication design and creates immutable row metadata without importing torch
or executing a model, so it is safe to use in pre-cluster generation gates.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from hma.utils.config import load_yaml
from hma.utils.paths import resolve_path


REPRESENTATION_SCHEMA = "hma.paper1.representation_contract.v1"
DEFAULT_CONTRACT = "configs/representations.yaml"
PRIMARY_PROFILE = "canonical_letterbox_14x14"
NATIVE_PROFILE = "checkpoint_native"
REQUIRED_CONFIRMATORY_MODELS = {
    "resnet50",
    "convnext_tiny",
    "vit_base_patch16_224",
    "deit_small_static",
    "vit_small_patch14_dinov2",
    "dinov3_small_patch16",
    "vit_base_patch16_clip_224",
    "siglip_base_patch16",
    "mambavision_t",
    "hiera_tiny",
    "swin_tiny_patch4_window7_224",
    "swinv2_tiny_window8_256",
    "dynamicvit_deit_small_keep_0_7",
    "tome_deit_small_r13",
    "adaptivenn_deit_small",
}
REQUIRED_CONTROL_MODELS = {
    "deepgaze_iie",
    "deepgaze_iii",
    "hat",
    "scandiff_freeview",
}
PUBLICATION_MODELS = REQUIRED_CONFIRMATORY_MODELS | {"deepgaze_iie", "deepgaze_iii"}
FORBIDDEN_PAPER1_MODELS = {"deepgaze_msdb"}
FORBIDDEN_CONFIRMATORY_KEYS = {
    "selected_layer",
    "best_layer",
    "layer_and_alpha_selection",
    "independent_layer_selection",
}


class RepresentationContractError(ValueError):
    """Raised when a Paper 1 representation contract is scientifically invalid."""


def load_representation_contract(
    path: str | Path = DEFAULT_CONTRACT,
    *,
    validate: bool = True,
) -> dict[str, Any]:
    """Load and, by default, fully validate the frozen representation contract."""
    resolved = resolve_path(path)
    payload = load_yaml(resolved)
    if validate:
        validate_representation_contract(payload, path=resolved)
    return payload


def representation_contract_digest(contract: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 over the semantic YAML payload."""
    canonical = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_representation_contract(
    contract: Mapping[str, Any],
    *,
    path: str | Path | None = None,
) -> None:
    """Fail closed on matrix, identity, topology, and regime inconsistencies."""
    label = str(path or DEFAULT_CONTRACT)
    if contract.get("schema_version") != REPRESENTATION_SCHEMA:
        raise RepresentationContractError(
            f"Unsupported representation contract schema in {label}"
        )
    if contract.get("primary_profile") != PRIMARY_PROFILE:
        raise RepresentationContractError(
            f"Primary profile must be {PRIMARY_PROFILE}"
        )
    if contract.get("required_sensitivity_profile") != NATIVE_PROFILE:
        raise RepresentationContractError(
            f"Required sensitivity profile must be {NATIVE_PROFILE}"
        )
    runtime = _mapping(contract.get("runtime"), "runtime")
    if str(runtime.get("reference_timm_version")) != "1.0.27":
        raise RepresentationContractError(
            "Paper 1 reference timm backbones require exact timm==1.0.27"
        )
    if runtime.get("environment_policy") != "exact_per_model_implementation_runtime":
        raise RepresentationContractError(
            "Paper 1 must record the exact implementation runtime per model"
        )
    models = _mapping(contract.get("models"), "models")
    forbidden = FORBIDDEN_PAPER1_MODELS.intersection(models)
    if forbidden:
        raise RepresentationContractError(
            "Archival model(s) cannot appear in Paper 1 models: "
            + ", ".join(sorted(forbidden))
        )
    exclusions = _mapping(contract.get("archival_exclusions"), "archival_exclusions")
    if not FORBIDDEN_PAPER1_MODELS.issubset(exclusions):
        raise RepresentationContractError(
            "DeepGaze MSDB must be recorded as an explicit archival exclusion"
        )

    confirmatory = {
        model_id
        for model_id, model in models.items()
        if _mapping(model, f"models.{model_id}").get("stratum") == "confirmatory"
    }
    controls = {
        model_id
        for model_id, model in models.items()
        if _mapping(model, f"models.{model_id}").get("stratum")
        == "positive_control_mechanistic"
    }
    if confirmatory != REQUIRED_CONFIRMATORY_MODELS:
        _raise_set_mismatch("confirmatory model panel", REQUIRED_CONFIRMATORY_MODELS, confirmatory)
    if controls != REQUIRED_CONTROL_MODELS:
        _raise_set_mismatch("positive-control panel", REQUIRED_CONTROL_MODELS, controls)

    seen_ids: set[str] = set()
    for model_id, raw_model in models.items():
        model = _mapping(raw_model, f"models.{model_id}")
        stratum = str(model.get("stratum", ""))
        for field in (
            "source",
            "source_revision",
            "implementation_source",
            "implementation_revision",
            "checkpoint",
            "checkpoint_lock",
            "condition_policy",
        ):
            if not str(model.get(field, "")):
                raise RepresentationContractError(
                    f"Model {model_id} is missing provenance field {field}"
                )
        axes = {str(value) for value in _sequence(model.get("axes"), f"models.{model_id}.axes")}
        if stratum == "confirmatory":
            if not {"fmri", "free_viewing"}.issubset(axes):
                raise RepresentationContractError(
                    f"Confirmatory model {model_id} must appear on fMRI and free-viewing axes"
                )
            anchors = _sequence(model.get("anchors"), f"models.{model_id}.anchors")
            if len(anchors) != 4:
                raise RepresentationContractError(
                    f"Confirmatory model {model_id} must define exactly four anchors"
                )
            anchor_names = [str(_mapping(row, "anchor").get("anchor")) for row in anchors]
            if anchor_names != ["a1", "a2", "a3", "a4"]:
                raise RepresentationContractError(
                    f"Confirmatory anchors for {model_id} must be ordered a1..a4"
                )
        else:
            anchors = _sequence(
                model.get("representations", model.get("anchors")),
                f"models.{model_id}.representations",
            )
            if not anchors:
                raise RepresentationContractError(
                    f"Publication model {model_id} defines no representations"
                )

        for raw_anchor in anchors:
            anchor = _mapping(raw_anchor, f"models.{model_id}.representation")
            representation_id = str(anchor.get("representation_id", ""))
            if not representation_id:
                raise RepresentationContractError(
                    f"Representation in {model_id} is missing representation_id"
                )
            if representation_id in seen_ids:
                raise RepresentationContractError(
                    f"Duplicate representation_id: {representation_id}"
                )
            seen_ids.add(representation_id)
            if not representation_id.startswith(f"p1.{model_id}.canonical."):
                raise RepresentationContractError(
                    f"Representation ID does not encode model and primary profile: {representation_id}"
                )
            for field in ("anchor", "extraction", "boundary", "topology", "special_tokens"):
                if field not in anchor:
                    raise RepresentationContractError(
                        f"{representation_id} is missing semantic field {field}"
                    )

    _validate_model_specific_semantics(models)


def flattened_representation_rows(
    contract: Mapping[str, Any],
    *,
    profile: str | None = None,
    axes: Iterable[str] | None = None,
    strata: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Flatten publication representations into join-ready metadata rows."""
    validate_representation_contract(contract)
    selected_profile = str(profile or contract["primary_profile"])
    if selected_profile not in contract["profiles"]:
        raise RepresentationContractError(f"Unknown preprocessing profile: {selected_profile}")
    axis_filter = {str(value) for value in axes or []}
    stratum_filter = {str(value) for value in strata or []}
    digest = representation_contract_digest(contract)
    rows: list[dict[str, Any]] = []
    for model_id, model_value in contract["models"].items():
        if model_id not in PUBLICATION_MODELS:
            continue
        model = dict(model_value)
        model_axes = [str(value) for value in model["axes"]]
        if axis_filter and not axis_filter.intersection(model_axes):
            continue
        if stratum_filter and str(model["stratum"]) not in stratum_filter:
            continue
        anchors = model.get("anchors", model.get("representations", []))
        checkpoint_digest = checkpoint_lock_digest(model)
        source_identity = {
            "architecture_source": str(model.get("source", "")),
            "architecture_revision": str(model.get("source_revision", "")),
            "implementation_source": str(model.get("implementation_source", "")),
            "implementation_revision": str(model.get("implementation_revision", "")),
        }
        source_digest = hashlib.sha256(
            json.dumps(source_identity, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        for raw_anchor in anchors:
            anchor = dict(raw_anchor)
            base_id = str(anchor["representation_id"])
            representation_id = _profile_representation_id(base_id, selected_profile)
            source_topology = str(anchor["topology"])
            is_canonical_spatial = (
                str(model["stratum"]) == "confirmatory"
                or source_topology.lower() in {"nchw", "nhwc", "bhwc"}
            )
            rows.append(
                {
                    "representation_id": representation_id,
                    "canonical_representation_id": base_id,
                    "model_id": str(model_id),
                    "runtime_model_id": str(model["runtime_model_id"]),
                    "family": str(model["family"]),
                    "model_role": str(model.get("display_name", model_id)),
                    "stratum": str(model["stratum"]),
                    "anchor": str(anchor["anchor"]),
                    "extraction_boundary": str(anchor["boundary"]),
                    "feature_key": str(anchor["extraction"]),
                    "source_tensor_topology": source_topology,
                    "native_boundary_topology": str(
                        anchor.get("native_boundary_topology", anchor["topology"])
                    ),
                    "tensor_topology": (
                        "nchw"
                        if is_canonical_spatial
                        else source_topology
                    ),
                    "special_token_policy": str(anchor["special_tokens"]),
                    "adaptive_spatialization": str(model.get("spatialization", "none")),
                    "condition": str(
                        anchor.get("condition", model["condition_policy"])
                    ),
                    "representation_construction": str(
                        anchor.get("representation_construction", "native_or_direct")
                    ),
                    "preprocessing_profile": selected_profile,
                    "native_preprocessing": json.dumps(
                        model.get("native_preprocessing", {}), sort_keys=True
                    ),
                    "canonical_spatial_shape": (
                        "14x14"
                        if is_canonical_spatial
                        else "not_spatial_native_topology"
                    ),
                    "axes": "|".join(model_axes),
                    "source": str(model.get("source", "")),
                    "source_revision": str(model.get("source_revision", "")),
                    "implementation_source": str(
                        model.get("implementation_source", "")
                    ),
                    "implementation_revision": str(
                        model.get("implementation_revision", "")
                    ),
                    "source_digest": source_digest,
                    "checkpoint": str(model.get("checkpoint", "")),
                    "checkpoint_digest": checkpoint_digest,
                    "representation_contract_digest": digest,
                }
            )
    return rows


def representation_index(
    contract: Mapping[str, Any],
    *,
    profile: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Index flattened representation rows by immutable representation_id."""
    rows = flattened_representation_rows(contract, profile=profile)
    return {str(row["representation_id"]): row for row in rows}


def model_representation_rows(
    contract: Mapping[str, Any],
    model_id: str,
    *,
    profile: str | None = None,
) -> list[dict[str, Any]]:
    return [
        row
        for row in flattened_representation_rows(contract, profile=profile)
        if row["model_id"] == model_id
    ]


def model_image_geometry(
    contract: Mapping[str, Any],
    model_id: str,
    *,
    profile: str,
) -> dict[str, Any]:
    """Return the exact image/fixation affine policy for one model profile."""

    validate_representation_contract(contract)
    models = _mapping(contract.get("models"), "models")
    if model_id not in models:
        raise RepresentationContractError(f"Unknown representation model: {model_id}")
    model = _mapping(models[model_id], f"models.{model_id}")
    if profile == PRIMARY_PROFILE:
        canvas = model.get("canonical_canvas")
        if canvas is None and model.get("stratum") == "confirmatory":
            canvas = (
                _mapping(contract.get("profiles"), "profiles")
                .get(PRIMARY_PROFILE, {})
                .get("default_confirmatory_canvas")
            )
        if canvas is None:
            canvas = _mapping(
                model.get("native_preprocessing", {}),
                f"models.{model_id}.native_preprocessing",
            ).get("canvas", [224, 224])
        return {
            "profile": profile,
            "mode": "isotropic_mean_colour_letterbox",
            "canvas": [int(canvas[0]), int(canvas[1])],
        }
    if profile != NATIVE_PROFILE:
        raise RepresentationContractError(f"Unknown preprocessing profile: {profile}")
    native = dict(
        _mapping(
            model.get("native_preprocessing", {}),
            f"models.{model_id}.native_preprocessing",
        )
    )
    canvas = native.get("canvas")
    if not isinstance(canvas, list) or len(canvas) != 2:
        raise RepresentationContractError(
            f"Checkpoint-native profile has no exact canvas for {model_id}"
        )
    direct = (
        native.get("crop") == "none"
        and str(native.get("resize", "")).startswith("direct")
    )
    if direct:
        return {
            "profile": profile,
            "mode": "direct_resize_no_crop",
            "canvas": [int(canvas[0]), int(canvas[1])],
        }
    resize_value = native.get("resize")
    if isinstance(resize_value, int):
        resize_short_side = int(resize_value)
    else:
        crop_pct = float(native.get("crop_pct", 1.0))
        if crop_pct <= 0.0 or crop_pct > 1.0:
            raise RepresentationContractError(
                f"Invalid checkpoint-native crop_pct for {model_id}"
            )
        resize_short_side = int(round(min(int(canvas[0]), int(canvas[1])) / crop_pct))
    return {
        "profile": profile,
        "mode": "resize_short_side_center_crop",
        "canvas": [int(canvas[0]), int(canvas[1])],
        "resize_short_side": resize_short_side,
    }


def expected_representation_ids(
    contract: Mapping[str, Any],
    *,
    axis: str,
    strata: Iterable[str] = ("confirmatory",),
    profile: str | None = None,
) -> set[str]:
    return {
        str(row["representation_id"])
        for row in flattened_representation_rows(
            contract,
            profile=profile,
            axes=[axis],
            strata=strata,
        )
    }


def validate_exact_axis_coverage(
    contract: Mapping[str, Any],
    *,
    neural_rows: Sequence[Mapping[str, Any]],
    behavioral_rows: Sequence[Mapping[str, Any]],
    profile: str | None = None,
) -> None:
    """Require exact confirmatory tensor identity on both primary axes."""
    expected = expected_representation_ids(
        contract,
        axis="fmri",
        strata=("confirmatory",),
        profile=profile,
    )
    neural = _row_representation_ids(neural_rows, "neural")
    behavioral = _row_representation_ids(behavioral_rows, "behavioral")
    if neural != expected:
        _raise_set_mismatch("neural representation coverage", expected, neural)
    if behavioral != expected:
        _raise_set_mismatch("free-viewing representation coverage", expected, behavioral)
    if neural != behavioral:
        _raise_set_mismatch("cross-axis representation join", neural, behavioral)


def validate_no_legacy_selection(value: Any, *, context: str = "config") -> None:
    """Reject confirmatory independent layer-selection fields anywhere in a payload."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).lower()
            if normalized in FORBIDDEN_CONFIRMATORY_KEYS:
                raise RepresentationContractError(
                    f"Legacy confirmatory selection key is forbidden in {context}: {key}"
                )
            validate_no_legacy_selection(item, context=f"{context}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            validate_no_legacy_selection(item, context=f"{context}[{index}]")


def checkpoint_lock_digest(model: Mapping[str, Any]) -> str:
    """Read the declared immutable checkpoint digest without executing a model."""
    lock_value = str(model.get("checkpoint_lock", ""))
    if not lock_value:
        raise RepresentationContractError(
            f"Model {model.get('runtime_model_id', '')} is missing checkpoint_lock"
        )
    path = resolve_path(lock_value)
    if not path.is_file():
        raise RepresentationContractError(f"Checkpoint lock is missing: {lock_value}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RepresentationContractError(
            f"Invalid checkpoint lock: {lock_value}"
        ) from exc
    digest = str(payload.get("sha256", ""))
    if len(digest) != 64:
        raise RepresentationContractError(
            f"Checkpoint lock has no SHA-256 digest: {lock_value}"
        )
    return digest


def attach_representation_metadata(
    row: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach the public identity fields and reject a conflicting producer row."""
    result = deepcopy(dict(row))
    for key in (
        "representation_id",
        "model_id",
        "stratum",
        "anchor",
        "preprocessing_profile",
        "condition",
        "representation_construction",
        "source_tensor_topology",
        "tensor_topology",
        "source_digest",
        "checkpoint_digest",
        "representation_contract_digest",
    ):
        expected = metadata.get(key, "")
        current = result.get(key, "")
        if current not in (None, "") and str(current) != str(expected):
            raise RepresentationContractError(
                f"Producer metadata disagrees for {key}: {current!r} != {expected!r}"
            )
        result[key] = expected
    if "selected_layer" in result:
        raise RepresentationContractError(
            "selected_layer is forbidden in confirmatory public result rows"
        )
    return result


def _validate_model_specific_semantics(models: Mapping[str, Any]) -> None:
    def extractions(model_id: str) -> list[str]:
        model = _mapping(models[model_id], f"models.{model_id}")
        anchors = model.get("anchors", model.get("representations", []))
        return [str(_mapping(row, "representation")["extraction"]) for row in anchors]

    expected = {
        "resnet50": ["layer1", "layer2", "layer3", "layer4"],
        "convnext_tiny": ["stages.0", "stages.1", "stages.2", "stages.3"],
        "vit_base_patch16_224": ["blocks.2", "blocks.5", "blocks.8", "blocks.11"],
        "deit_small_static": ["blocks.2", "blocks.5", "blocks.8", "blocks.11"],
        "vit_small_patch14_dinov2": ["blocks.2", "blocks.5", "blocks.8", "blocks.11"],
        "dinov3_small_patch16": ["blocks.2", "blocks.5", "blocks.8", "blocks.11"],
        "vit_base_patch16_clip_224": ["blocks.2", "blocks.5", "blocks.8", "blocks.11"],
        "siglip_base_patch16": [
            "encoder.layers.2",
            "encoder.layers.5",
            "encoder.layers.8",
            "encoder.layers.11",
        ],
        "mambavision_t": ["levels.0", "levels.1", "levels.2", "levels.3"],
        "hiera_tiny": ["blocks.0", "blocks.2", "blocks.9", "blocks.11"],
        "swin_tiny_patch4_window7_224": [
            "layers.0",
            "layers.1",
            "layers.2",
            "layers.3",
        ],
        "swinv2_tiny_window8_256": [
            "layers.0",
            "layers.1",
            "layers.2",
            "layers.3",
        ],
        "dynamicvit_deit_small_keep_0_7": ["blocks.2", "blocks.5", "blocks.8", "blocks.11"],
        "tome_deit_small_r13": ["blocks.2", "blocks.5", "blocks.8", "blocks.11"],
        "adaptivenn_deit_small": [
            "state_after_0",
            "state_after_1",
            "state_after_2",
            "state_after_4",
        ],
    }
    for model_id, keys in expected.items():
        actual = extractions(model_id)
        if actual != keys:
            raise RepresentationContractError(
                f"Source-faithful anchors disagree for {model_id}: {actual!r}"
            )
    source_topologies = {
        "vit_base_patch16_224": "bnc",
        "deit_small_static": "bnc",
        "vit_small_patch14_dinov2": "bnc",
        "dinov3_small_patch16": "bnc",
        "vit_base_patch16_clip_224": "bnc",
        "siglip_base_patch16": "bnc",
        "hiera_tiny": "nchw",
        "swin_tiny_patch4_window7_224": "bhwc",
        "swinv2_tiny_window8_256": "bhwc",
        "dynamicvit_deit_small_keep_0_7": "adaptive_bnc",
        "tome_deit_small_r13": "adaptive_bnc",
        "adaptivenn_deit_small": "bnc",
    }
    for model_id, expected_topology in source_topologies.items():
        model = _mapping(models[model_id], f"models.{model_id}")
        anchors = model.get("anchors", model.get("representations", []))
        actual = {
            str(_mapping(row, "representation").get("topology", ""))
            for row in anchors
        }
        if actual != {expected_topology}:
            raise RepresentationContractError(
                f"Source tensor topology disagrees for {model_id}: {sorted(actual)!r}"
            )
    token_policies = {
        "vit_base_patch16_224": "remove_cls_then_rasterize",
        "deit_small_static": "remove_cls",
        "vit_small_patch14_dinov2": "remove_cls",
        "dinov3_small_patch16": "remove_cls_and_4_registers",
        "vit_base_patch16_clip_224": "remove_cls",
        "siglip_base_patch16": "already_patch_only",
        "dynamicvit_deit_small_keep_0_7": "remove_cls",
        "tome_deit_small_r13": "remove_cls",
        "adaptivenn_deit_small": "already_patch_only_no_cls",
    }
    for model_id, expected_policy in token_policies.items():
        model = _mapping(models[model_id], f"models.{model_id}")
        anchors = model.get("anchors", model.get("representations", []))
        actual = {
            str(_mapping(row, "representation").get("special_tokens", ""))
            for row in anchors
        }
        if actual != {expected_policy}:
            raise RepresentationContractError(
                f"Special-token policy disagrees for {model_id}: {sorted(actual)!r}"
            )
    dynamic = str(models["dynamicvit_deit_small_keep_0_7"].get("spatialization", ""))
    if "scatter_retained_tokens_to_original_14x14" not in dynamic:
        raise RepresentationContractError("DynamicViT must scatter to original patch coordinates")
    tome = str(models["tome_deit_small_r13"].get("spatialization", ""))
    if "traced_original_patch_members" not in tome:
        raise RepresentationContractError("ToMe must reconstruct traced source assignments")
    hat_rejected = set(models["hat"].get("rejected_pseudo_latents", []))
    if not {
        "working_memory_fixation_coordinates",
        "query_state_positional_encoding",
    }.issubset(hat_rejected):
        raise RepresentationContractError("HAT pseudo-latents must be explicitly rejected")
    scan_search = models["scandiff_visual_search"]
    if scan_search.get("allowed_datasets") != ["coco_search18"]:
        raise RepresentationContractError("ScanDiff visual search is COCO-Search18 only")
    if scan_search.get("missing_target_policy") != "reject_row":
        raise RepresentationContractError("ScanDiff visual search must reject missing targets")
    if "nan_nan_nan" not in str(models["deepgaze_iii"].get("condition_policy", "")):
        raise RepresentationContractError("DeepGaze III absent history must use NaN padding")


def _profile_representation_id(base_id: str, profile: str) -> str:
    if profile == PRIMARY_PROFILE:
        return base_id
    if profile == NATIVE_PROFILE:
        return base_id.replace(".canonical.", ".native.", 1)
    safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in profile)
    return base_id.replace(".canonical.", f".{safe}.", 1)


def _row_representation_ids(
    rows: Sequence[Mapping[str, Any]],
    axis: str,
) -> set[str]:
    result: set[str] = set()
    for row in rows:
        if str(row.get("stratum", "confirmatory")) != "confirmatory":
            continue
        representation_id = str(row.get("representation_id", ""))
        if not representation_id:
            raise RepresentationContractError(
                f"{axis} confirmatory row is missing representation_id"
            )
        if "selected_layer" in row:
            raise RepresentationContractError(
                f"{axis} confirmatory row contains forbidden selected_layer"
            )
        result.add(representation_id)
    return result


def _raise_set_mismatch(label: str, expected: set[str], actual: set[str]) -> None:
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    raise RepresentationContractError(
        f"{label} mismatch; missing={missing}; unexpected={unexpected}"
    )


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RepresentationContractError(f"{field} must be a mapping")
    return value


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise RepresentationContractError(f"{field} must be a list")
    return value


__all__ = [
    "DEFAULT_CONTRACT",
    "FORBIDDEN_PAPER1_MODELS",
    "NATIVE_PROFILE",
    "PRIMARY_PROFILE",
    "REPRESENTATION_SCHEMA",
    "RepresentationContractError",
    "attach_representation_metadata",
    "checkpoint_lock_digest",
    "expected_representation_ids",
    "flattened_representation_rows",
    "load_representation_contract",
    "model_representation_rows",
    "model_image_geometry",
    "representation_contract_digest",
    "representation_index",
    "validate_exact_axis_coverage",
    "validate_no_legacy_selection",
    "validate_representation_contract",
]
