#!/usr/bin/env python3
"""Assemble the reviewed Paper 1 supplement from existing prediction results.

No fitting or alteration of the controlling analysis is performed. Derived
control summaries and participant views have descriptive roles. Existing
inferential estimates, confidence intervals, and null tests are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ANALYSIS = ROOT / "outputs/paper1_analysis_v2"
PUB = ROOT / "outputs/paper1_publication_materials/c6ff4565906b3d15_amended_v2"
REPLAY = ROOT / "outputs/paper1_preliminary_subfigures_local_v1"
DISPLAY = ROOT / "outputs/paper1_figure_panels_v3_first_principles"
OUT = ROOT / "outputs/paper1_supplement_v1"
PRIMARY = "coco__canonical__rank_128__fixation_weighted__rawr"
PROFILE = "canonical_letterbox_14x14"
BUNDLE = "c6ff4565906b3d15eb454daead97efeac54c2aa548b06817ad2dd031360abb75"
REGIONS = ["early_retinotopic", "dorsal_lateral_parietal", "ventral_semantic", "category_selective"]
REGION_LABELS = ["Early retinotopic", "Dorsal/lateral/parietal", "Ventral semantic", "Category-selective"]
REGION_SHORT = ["Early", "Dorsal/lateral/\nparietal", "Ventral", "Category-\nselective"]
ROIS = ["V1", "V2", "V3", "hV4", "early", "lateral", "midlateral", "midparietal",
        "parietal", "midventral", "ventral", "face", "place", "body", "word"]
ANCHORS = ["a1", "a2", "a3", "a4"]
LAYERS = ["blocks.2", "blocks.5", "blocks.8", "blocks.11"]
FREE, SEARCH = "#138797", "#D96500"
BLUE, MUTED, TEXT = "#285B8A", "#65717C", "#20272D"
MODEL_NAMES = {
    "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-T",
    "vit_base_patch16_224": "ViT-B/16", "deit_small_static": "DeiT-S",
    "vit_small_patch14_dinov2": "DINOv2-S/14", "dinov3_small_patch16": "DINOv3-S/16",
    "vit_base_patch16_clip_224": "OpenCLIP", "siglip_base_patch16": "SigLIP",
    "mambavision_t": "MambaVision-T", "hiera_tiny": "Hiera-T",
    "swin_tiny_patch4_window7_224": "Swin-T", "swinv2_tiny_window8_256": "SwinV2-T",
    "dynamicvit_deit_small_keep_0_7": "DynamicViT", "tome_deit_small_r13": "ToMe",
    "adaptivenn_deit_small": "AdaptiveNN",
}
INPUTS: dict[str, dict] = {}


def display_helpers():
    global panels, legacy, full
    from scripts import generate_paper1_figure_panels_v3_first_principles as panels
    from scripts import generate_paper1_preliminary_subfigures_local_v1 as legacy
    from scripts import generate_paper1_full_figures_v1 as full


def contrast_text_color(rgba):
    rgb = np.asarray(rgba[:3], dtype=float)
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([.2126, .7152, .0722]))
    return "#111111" if (luminance + .05) / .05 >= 1.05 / (luminance + .05) else "white"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path: Path, base: Path = ROOT) -> dict:
    return {"path": path.relative_to(base).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)}


def source(path: Path) -> Path:
    INPUTS[path.relative_to(ROOT).as_posix()] = record(path)
    return path


def csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(source(path), **kwargs)


def save_data(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / "data" / f"{name}.csv", index=False, lineterminator="\n")


def verify_sources() -> dict:
    freeze_path = source(ANALYSIS / "freeze/manifest.json")
    freeze = json.loads(freeze_path.read_text())
    assert freeze["analysis_bundle_id"] == BUNDLE
    records = []
    for comp in freeze["canonical_components"].values():
        records.append((ROOT / comp["root"] / "manifest.json", comp["manifest_sha256"]))
        records.extend((ROOT / comp["root"] / r["path"], r["sha256"]) for r in comp["files"])
    records.extend((ROOT / r["path"], r["sha256"]) for r in freeze["code_and_contract_files"])
    publication = json.loads(source(PUB / "manifest.json").read_text())
    records.extend((PUB / r["path"], r["sha256"]) for r in publication["outputs"])
    for path, expected in records:
        if sha(path) != expected:
            raise RuntimeError(f"Source checksum changed: {path}")
    return {"canonical_files": freeze["canonical_file_count"],
            "code_and_contract_files": len(freeze["code_and_contract_files"]),
            "publication_tables": len(publication["outputs"]), "verified_records": len(records)}


def control_name(row) -> str:
    transform = str(row.control_transform)
    if transform == "image_label_shuffle":
        return "Image-label shuffle"
    if transform == "spatial_shuffle":
        return "Spatial shuffle"
    if row.model_id == "paper1_fixed_gabor":
        return "Fixed low-level bank"
    raise ValueError(f"Unexpected supplementary control: {row.model_id}")


def retained_controls(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.control_transform.isin(["image_label_shuffle", "spatial_shuffle"]) |
                 frame.model_id.eq("paper1_fixed_gabor")].copy()


def task_order() -> list[tuple[str, str, str]]:
    return [(p, h, s) for p in [PROFILE, "checkpoint_native"]
            for s in ["target_present", "target_absent"] for h in ["full", "first9"]]


def condition_label(profile: str, horizon: str, status: str) -> str:
    return f"{'Common' if profile == PROFILE else 'Native'} / {'full' if horizon == 'full' else 'first 9'} / {'present' if status == 'target_present' else 'absent'}"


def assemble_data() -> dict:
    display_helpers()
    audit = verify_sources()
    data = {}
    data["models"] = csv(PUB / "table_01_primary_model_scores.csv")
    data["landscape"] = csv(PUB / "table_02_behavior_dataset_profile_landscape.csv")
    data["rank_stability"] = csv(PUB / "table_02b_behavior_rank_stability.csv")
    data["layers"] = csv(PUB / "table_06_primary_layer_profiles.csv")
    data["context"] = csv(PUB / "table_00_reference_and_external_benchmark.csv")
    data["context"] = data["context"][~data["context"].quantity.str.contains("DeepGaze", case=False)].copy()
    human = csv(PUB / "table_13_corrected_human_reference.csv")
    human = human[[c for c in human if not c.startswith(("old_", "correction_"))]]
    data["human"] = human
    data["associations"] = csv(ANALYSIS / "cross_axis/association_results.csv")
    joint = csv(ANALYSIS / "cross_axis/joint_bootstrap_intervals.csv")
    keys = ["analysis_id", "analysis_level", "region"]
    intervals = joint[keys + ["ci_low", "ci_high", "bootstrap_unit"]]
    assert not intervals.duplicated(keys).any()
    data["cross_extended"] = data["associations"].merge(intervals, on=keys, how="left", validate="one_to_one")
    assert len(data["cross_extended"]) == 256
    depth = data["cross_extended"].query("analysis_level == 'within_model_layer'")
    assert len(depth) == 128 and depth.estimate.gt(0).all()
    assert depth.dropna(subset=["ci_low"]).analysis_id.nunique() == 24
    data["roi"] = csv(PUB / "table_05_individual_roi_localization.csv")
    data["subjects"] = csv(PUB / "table_11_subject_cross_axis_diagnostics.csv")
    data["influence"] = csv(ANALYSIS / "cross_axis/influence_diagnostics.csv")
    data["capacity"] = csv(ANALYSIS / "cross_axis/capacity_sensitivity.csv")
    neural = csv(ANALYSIS / "neural/neural_subject_roi_v2.csv", low_memory=False)
    data["neural_all"] = neural
    n = neural[neural.stratum.eq("confirmatory") & neural.preprocessing_profile.eq(PROFILE)].copy()
    assert len(n) == 3600
    data["neural"] = n
    raw_roi = n.groupby("roi", as_index=False).mean_raw_pearson_r.mean().rename(columns={"mean_raw_pearson_r": "mean_neural_r"})
    data["roi_primary"] = data["roi"][data["roi"].analysis_id.eq(PRIMARY) & data["roi"].analysis_level.eq("within_model_layer")].merge(
        raw_roi, left_on="region", right_on="roi", validate="one_to_one")
    assert len(data["roi_primary"]) == 15
    data["task_axis"] = csv(ANALYSIS / "task_analysis/task_representation_axis.csv")
    tr = csv(PUB / "table_07_task_interactions.csv")
    data["task"] = tr[tr.task_metric.eq("raw_information_gain")].copy()
    assert len(data["task"]) == 64
    data["task_roi"] = csv(PUB / "table_12_task_individual_roi_layer_localization.csv")
    data["task_subjects"], audit["task_participant_derivation"] = legacy.derive_task_subject_roi_correspondence(
        data["task_axis"], n, data["task_roi"])
    data["task_influence_model"] = csv(ANALYSIS / "task_analysis/task_influence_diagnostics.csv")
    data["task_influence_model"]["analysis_level"] = "model"
    data["task_influence_model"]["analysis_id"] = "canonical__full__target_present__raw_ig"
    data["task_influence"] = csv(PUB / "table_10_task_layer_influence.csv")
    data["task_availability"] = csv(ANALYSIS / "task_analysis/task_axis_availability.csv")
    data["task_availability"] = data["task_availability"].query("task_metric == 'raw_information_gain'").copy()
    data["task_late"] = csv(PUB / "table_09_task_late_shift.csv")
    data["task_late"] = data["task_late"][data["task_late"].metric.eq("raw_information_gain")].copy()
    assert len(data["task_late"]) == 120
    task_all = csv(ANALYSIS / "task_analysis/task_interaction_results.csv")
    task_ci = csv(ANALYSIS / "task_analysis/task_bootstrap_intervals.csv")
    tk = ["analysis_id", "analysis_level", "result_type", "result_name"]
    task_all = task_all[task_all.task_metric.eq("raw_information_gain")]
    task_all = task_all.merge(task_ci[tk + ["ci_low", "ci_high", "bootstrap_unit"]], on=tk, validate="many_to_one")
    data["task_all_tests"] = task_all
    pair_cols = ["model_id", "representation_id", "preprocessing_profile", "horizon", "target_status", "image_id",
                 "target_category", "fixation_count_search", "fixation_count_freeview"]
    pairs = csv(ANALYSIS / "task_analysis/matched_task_pairs.csv", usecols=pair_cols, dtype={"image_id": str})
    pair_units = pairs[pairs.representation_id.str.contains("vit_small_patch14_dinov2", regex=False)].copy()
    pair_units = pair_units[pair_units.representation_id.str.endswith(".a1")]
    data["task_pairs"] = pair_units
    counts = pair_units.groupby(["preprocessing_profile", "horizon", "target_status"], as_index=False).agg(
        image_target_pairs=("image_id", "size"), distinct_images=("image_id", "nunique"),
        target_categories=("target_category", "nunique"), search_fixations=("fixation_count_search", "sum"))
    assert set(counts.query("target_status == 'target_present'").distinct_images) == {313}
    assert set(counts.query("target_status == 'target_absent'").distinct_images) == {308}
    data["task_counts"] = counts
    task_rows = data["task_axis"].copy()
    task_rows["anchor"] = task_rows.representation_id.str.extract(r"(a[1-4])$")
    raw_cols = ["model_id", "representation_id", "preprocessing_profile", "horizon", "target_status", "anchor",
                "freeview_raw_information_gain", "search_raw_information_gain"]
    task_rows = task_rows[raw_cols]
    data["task_raw"] = task_rows
    rows, profile = panels.primary_task_profiles(data["task_axis"])
    data["task_display_rows"], data["task_display"] = rows, profile
    primary_late = data["task_late"].query("preprocessing_profile == @PROFILE and horizon == 'full' and target_status == 'target_present'")
    assert len(primary_late) == 15 and (primary_late.late_shift_search_minus_freeview > 0).sum() == 13
    np.testing.assert_allclose(primary_late.late_shift_search_minus_freeview.mean(), .290756446, atol=1e-8)
    data["primary_late"] = primary_late

    # Recorded control rows retain every fold/condition and the original intervals.
    aggregate = csv(ANALYSIS / "behavioral/behavioral_aggregate_v2.csv", dtype={"requested_rank": str}, low_memory=False)
    data["behavior_aggregate"] = aggregate
    controls = retained_controls(aggregate)
    controls["control_label"] = controls.apply(control_name, axis=1)
    data["control_records"] = controls
    primary_controls = controls[controls.dataset.eq("coco") & controls.condition.eq("coco_freeview__full") &
                                controls.requested_rank.eq("128")].copy()
    primary_controls = primary_controls.rename(columns={"information_gain_bits_per_fixation": "ig",
        "fixation_weighted_bootstrap_ci_low": "ci_low", "fixation_weighted_bootstrap_ci_high": "ci_high"})
    data["controls_free"] = primary_controls[["control_label", "ig", "ci_low", "ci_high", "images", "fixations"]]
    assert len(data["controls_free"]) == 3
    # Image-level scores support matched-category controls and pooled CAT2000 points.
    score_path = source(ANALYSIS / "behavioral/primary_rank_image_scores.csv.gz")
    score_cols = ["dataset", "fold", "model_id", "representation_id", "preprocessing_profile", "layer", "condition",
                  "result_group", "control_role", "control_transform", "image_id", "target_category", "target_status",
                  "fixation_count", "information_gain_bits_per_fixation"]
    chunks = []
    for chunk in pd.read_csv(score_path, usecols=score_cols, dtype={"image_id": str, "fold": str}, chunksize=100000, low_memory=False):
        chunk = retained_controls(chunk)
        chunks.append(chunk)
    scores = pd.concat(chunks, ignore_index=True)
    scores["control_label"] = scores.apply(control_name, axis=1)
    data["control_image_scores"] = scores
    matches = pair_units.query("preprocessing_profile == @PROFILE and horizon == 'full' and target_status == 'target_present'")[
        ["image_id", "target_category"]].copy()
    assert len(matches) == 332 and not matches.duplicated().any()
    control_task_rows = []
    for label, frame in scores[scores.dataset.eq("coco")].groupby("control_label"):
        fv = frame[frame.condition.eq("coco_freeview__full")]
        se = frame[frame.condition.eq("coco_search__full") & frame.target_status.eq("target_present")]
        se = matches.merge(se, on=["image_id", "target_category"], validate="one_to_one")
        fv = matches.merge(fv.drop(columns=["target_category"]), on="image_id", validate="many_to_one")
        assert len(fv) == len(se) == 332
        row = {"control_label": label, "image_target_pairs": 332, "distinct_images": 313,
               "categories": 18, "role": "descriptive_matched_control_summary"}
        for task, frame in [("freeview", fv), ("search", se)]:
            frame = frame.copy()
            frame["numerator"] = frame.information_gain_bits_per_fixation * frame.fixation_count
            grouped = frame.groupby("target_category")[["numerator", "fixation_count"]].sum()
            row[task + "_ig"] = float((grouped.numerator / grouped.fixation_count).mean())
        control_task_rows.append(row)
    data["controls_task"] = pd.DataFrame(control_task_rows)
    pooled_controls = []
    for (dataset, condition, label), frame in scores.groupby(["dataset", "condition", "control_label"]):
        weights = frame.fixation_count.to_numpy(float)
        pooled_controls.append({"dataset": dataset, "condition": condition, "control_label": label,
            "image_target_units": len(frame), "distinct_images": frame.image_id.nunique(),
            "fixations": float(weights.sum()), "pooled_raw_ig": float(np.average(
                frame.information_gain_bits_per_fixation, weights=weights)),
            "interval_role": "point_summary; condition/fold intervals are in control_records"})
    data["controls_pooled"] = pd.DataFrame(pooled_controls)
    # Full model/anchor specification is generated from the representation contract.
    contract_path = source(ROOT / "configs/paper1_representation_contract.yaml")
    contract = yaml.safe_load(contract_path.read_text())
    spec_rows = []
    for model_id, spec in contract["models"].items():
        if spec.get("stratum") != "confirmatory":
            continue
        lock = spec.get("checkpoint_lock")
        if lock:
            source(ROOT / lock)
        for anchor in spec["anchors"]:
            row = {"model_id": model_id, "model_label": MODEL_NAMES[model_id], "family": spec["family"],
                "checkpoint": spec["checkpoint"], "source_revision": spec.get("source_revision", ""),
                "implementation_revision": spec.get("implementation_revision", ""),
                "checkpoint_lock": lock, "native_preprocessing": json.dumps(spec.get("native_preprocessing", {}), sort_keys=True),
                "condition_policy": spec.get("condition_policy", ""),
                "spatialization": spec.get("spatialization", ""),
                "canonical_canvas": json.dumps(spec.get("canonical_canvas", [224, 224])),
                "adaptive_spatialization": json.dumps(spec.get("adaptive_spatialization", {}), sort_keys=True)}
            row.update(anchor)
            spec_rows.append(row)
    data["model_specification"] = pd.DataFrame(spec_rows)
    assert len(spec_rows) == 60
    data["neural_scope"] = n.groupby(["subject_id", "roi"], as_index=False).agg(
        original_targets=("original_num_targets", "first"), scored_targets=("num_targets", "first"),
        train_images=("n_train", "first"), validation_images=("n_validation", "first"),
        test_images=("n_test", "first"), valid_ceiling_fraction=("valid_noise_ceiling_fraction", "first"),
        split_id=("split_id", "first"), split_digest=("split_digest", "first"))
    for rel in ["configs/paper1_behavioral_linear_fixation_v1.yaml", "configs/paper1_analysis_v2.yaml",
                "configs/paper1_cross_axis_v2.yaml", "configs/paper1_task_analysis_v2.yaml",
                "configs/paper1_latent_neural_matrix.yaml", "src/hma/behavioral/linear_fixation.py",
                "src/hma/representations.py", "src/hma/preprocessing.py",
                "data/manifests/paper1_behavioral_v1/dataset_inventory.json",
                "data/manifests/paper1_behavioral_v1/auxiliary_inventory.json"]:
        source(ROOT / rel)
    selected_path = ROOT / "outputs/paper1_behavioral_v1_import/2018487/outputs/paper1_publication_v1/behavioral_linear_fixation/selection.csv"
    selection = csv(selected_path, low_memory=False)
    selection = selection[~selection.model_id.str.contains("deepgaze", case=False, na=False)].copy()
    # Keep actual fitting decisions, excluding local paths or runtime logs.
    keep = [c for c in selection if not any(word in c.lower() for word in ["path", "hostname", "device"])]
    data["behavioral_selection"] = selection[keep]
    calibration = csv(ANALYSIS / "neural/neural_target_calibration_v2.csv")
    calibration = calibration[~calibration.representation_id.isna()]
    data["neural_calibration"] = calibration[[c for c in calibration if c != "target_file"]]
    neural_cols = ["model_id", "representation_id", "stratum", "preprocessing_profile", "anchor", "layer", "subject_id", "roi",
                  "mean_raw_pearson_r", "median_raw_pearson_r", "mean_noise_normalized_score", "num_targets",
                  "valid_noise_ceiling_targets", "pca_rank", "ridge_alpha", "split_id"]
    data["neural_scores"] = neural[neural_cols].copy()
    # Complete companion numerical coverage, with display inputs traceable by name.
    names = ["models", "landscape", "rank_stability", "layers", "context", "human", "cross_extended",
             "roi", "roi_primary", "subjects", "influence", "capacity", "task", "task_roi", "task_subjects",
             "task_all_tests", "task_influence", "task_influence_model", "task_availability", "task_late", "task_counts", "task_raw",
             "task_display", "task_display_rows", "control_records", "controls_free", "controls_task", "controls_pooled",
             "model_specification", "neural_scope", "neural_scores", "neural_calibration", "behavioral_selection"]
    for name in names:
        frame = data[name].copy()
        if name == "control_records":
            frame = frame[[c for c in frame if not any(s in c for s in ["fraction_explainable", "gold_", "bootstrap_scheme_id"])]]
        save_data(frame, name)
    scores.to_csv(OUT / "data/control_image_scores.csv.gz", index=False, compression="gzip", lineterminator="\n")
    save_data(pair_units, "matched_task_unit_inventory")
    save_data(data["primary_late"], "primary_task_late_shift")
    with (OUT / "data/source_verification.json").open("w") as f:
        json.dump(audit, f, indent=2)
    data["audit"] = audit
    return data


def configure():
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.labelsize": 11, "axes.titlesize": 11.5, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "legend.fontsize": 9.5, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": TEXT, "text.color": TEXT, "axes.edgecolor": "#AEB7C0",
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def clean(ax, axis="x"):
    ax.grid(axis=axis, color="#E0E5E9", linewidth=.7, zorder=0)
    ax.set_axisbelow(True)


def letter(ax, label, title=""):
    ax.set_title((label + "  " + title).strip(), loc="left", fontweight="bold", pad=12)


def save_figure(fig, number: int, stem: str):
    stem = f"figure_S{number}_{stem}"
    fig.savefig(OUT / "figures" / f"{stem}.pdf", bbox_inches="tight", pad_inches=.07,
                metadata={"Title": f"Paper 1 supplementary Figure S{number}", "Author": ""})
    fig.savefig(OUT / "figures" / f"{stem}.png", bbox_inches="tight", pad_inches=.07, dpi=300)
    plt.close(fig)
    print(f"Figure S{number} complete", flush=True)


def figure_generalization(d):
    landscape = d["landscape"].copy()
    order = d["models"].sort_values("behavior_rank").model_id.tolist()
    ids = []
    labels = []
    for dataset, label in [("coco", "COCO"), ("cat2000", "CAT2000"), ("salicon", "SALICON")]:
        for profile in ["canonical", "native"]:
            frame = landscape[landscape.dataset.eq(dataset) & landscape.profile.eq(profile)]
            if len(frame) != 15:
                raise RuntimeError(f"Dataset/profile landscape incomplete: {dataset}, {profile}")
            ids.append(frame.analysis_id.iloc[0])
            labels.append(label + "\n" + ("common" if profile == "canonical" else "native"))
    rank = landscape.pivot(index="model_id", columns="analysis_id", values="behavior_rank").loc[order, ids]
    scores = landscape.pivot(index="model_id", columns="analysis_id", values="behavior_score").loc[order, ids]
    correlations = scores.corr(method="spearman")
    save_data(rank.reset_index(), "figure_S1_model_ranks")
    save_data(correlations.reset_index(), "figure_S1_rank_correlations")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 5.5), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1.]})
    a, b = axes
    im = a.imshow(rank.to_numpy(), cmap="Blues_r", vmin=1, vmax=15, aspect="auto")
    a.set_yticks(range(15), [MODEL_NAMES[m] for m in order])
    a.set_xticks(range(6), labels, rotation=65, ha="right", fontsize=9.2)
    for i in range(15):
        for j in range(6):
            value = rank.iloc[i, j]
            a.text(j, i, str(int(value)), ha="center", va="center", fontsize=11.5,
                   color="white" if value < 6 else TEXT)
    letter(a, "A", "Model ranks")
    b.imshow(correlations, cmap="viridis", vmin=.7, vmax=1, aspect="equal")
    b.set_xticks(range(6), labels, rotation=65, ha="right", fontsize=9.2)
    b.set_yticks(range(6), labels, fontsize=9.2)
    for i in range(6):
        for j in range(6):
            value = correlations.iloc[i, j]
            b.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=11.5,
                   color=contrast_text_color(mpl.colormaps["viridis"]((value-.7)/.3)))
    letter(b, "B", "Rank correspondence")
    for ax in axes:
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save_figure(fig, 1, "behavioral_generalization")


def setting_label(analysis_id):
    dataset, profile, rank, weight, neural = analysis_id.split("__")
    return " | ".join([{"coco": "COCO", "cat2000": "CAT2000", "salicon": "SALICON"}[dataset],
        "C" if profile == "canonical" else "N", "fix" if weight == "fixation_weighted" else "image",
        "raw" if neural == "rawr" else "norm", rank.replace("rank_", "")])


def figure_depth_sensitivity(d):
    x = d["cross_extended"].query("analysis_level == 'within_model_layer'")
    ids = []
    for ds in ["coco", "cat2000", "salicon"]:
        for profile in ["canonical", "native"]:
            for weight in ["fixation_weighted", "equal_image"]:
                for neural in ["rawr", "noise_norm"]:
                    ids.append(f"{ds}__{profile}__rank_128__{weight}__{neural}")
    for profile in ["canonical", "native"]:
        for rank in ["32", "64", "256", "full"]:
            ids.append(f"coco__{profile}__rank_{rank}__fixation_weighted__rawr")
    matrix = x.pivot(index="analysis_id", columns="region", values="estimate").loc[ids, REGIONS]
    save_data(matrix.reset_index(), "figure_S2_sensitivity_matrix")
    fig, ax = plt.subplots(figsize=(7.4, 8.8), layout="constrained")
    ax.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(32), [setting_label(i) + ("  *" if i == PRIMARY else "") for i in ids], fontsize=10.2)
    ax.set_xticks(range(4), REGION_SHORT, fontsize=10.3)
    ax.xaxis.tick_top()
    for i in range(32):
        for j in range(4):
            v = matrix.iloc[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=11.5,
                    color=contrast_text_color(mpl.colormaps["viridis"](v)))
    for y in [7.5, 15.5, 23.5, 27.5]:
        ax.axhline(y, color="white", lw=2.2)
    ax.set_title("Within-model depth correspondence (Spearman rho)", fontsize=12, pad=35)
    ax.set_xlabel("C: common; N: native.  fix/image: behavioral weighting.\nraw/norm: neural score.  Final number: PCA rank.  * Primary.", fontsize=10.2, labelpad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, 2, "depth_sensitivity")


def figure_task_conditions(d):
    order = task_order()
    x = d["task"].query("result_type == 'stream_change'").copy()
    matrix = x.pivot(index=["preprocessing_profile", "horizon", "target_status"],
                     columns="result_name", values="estimate").loc[order, REGIONS]
    assert np.isfinite(matrix.to_numpy()).all() and np.abs(matrix.to_numpy()).max() <= .4
    save_data(matrix.reset_index(), "figure_S3_task_condition_changes")
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    fig.subplots_adjust(left=.32, right=.99, top=.86, bottom=.24)
    norm = TwoSlopeNorm(vmin=-.4, vcenter=0, vmax=.4)
    cmap = mpl.colormaps["RdBu_r"]
    im = ax.imshow(matrix.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(4), REGION_SHORT, fontsize=11.2)
    ax.xaxis.tick_top()
    labels = [condition_label(*cond) + (" *" if i == 0 else "") for i, cond in enumerate(order)]
    ax.set_yticks(range(8), labels, fontsize=10.8)
    for i in range(8):
        for j in range(4):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:+.3f}", ha="center", va="center", fontsize=12,
                    color=contrast_text_color(cmap(norm(value))))
    ax.axhline(3.5, color="white", lw=2.5)
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_axes([.40, .105, .51, .035]), orientation="horizontal",
                      ticks=[-.4, -.2, 0, .2, .4])
    cb.set_label("Search minus free depth correspondence ($\\Delta\\rho$)", fontsize=11)
    save_figure(fig, 3, "task_conditions")


def figure_task_participants(d):
    subjects = d["task_subjects"]
    matrices = [subjects[subjects.task.eq(task)].pivot(index="subject_id", columns="roi", values="spearman_rho").loc[:, ROIS]
                for task in ["freeview", "search"]]
    matrices.append(matrices[1]-matrices[0])
    fig = plt.figure(figsize=(7.8, 4.45))
    grid = fig.add_gridspec(3, 2, width_ratios=[1, .018], left=.045, right=.93,
                           top=.93, bottom=.20, hspace=.38, wspace=.025)
    axes = [fig.add_subplot(grid[k, 0]) for k in range(3)]
    for k, (ax, matrix) in enumerate(zip(axes, matrices)):
        norm = Normalize(-.1, 1) if k < 2 else TwoSlopeNorm(vmin=-.4, vcenter=0, vmax=.4)
        cmap = mpl.colormaps["viridis" if k < 2 else "RdBu_r"]
        im = ax.imshow(matrix.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
        ax.set_yticks(range(4), ["P1", "P2", "P3", "P4"])
        ax.set_xticks(range(15))
        if k == 2:
            ax.set_xticklabels(ROIS, rotation=55, ha="right", fontsize=11.1)
        else:
            ax.set_xticklabels([])
        for i in range(4):
            for j in range(15):
                v = matrix.iloc[i, j]
                ax.text(j, i, f"{v:.2f}".replace("0.", "."), fontsize=11.7, ha="center", va="center",
                        color=contrast_text_color(cmap(norm(v))))
        for xx in [4.5, 8.5, 10.5]:
            ax.axvline(xx, color="white", lw=1.8)
        letter(ax, "ABC"[k], ["Free viewing", "Target search", "Search minus free"][k])
        if k == 1:
            fig.colorbar(im, cax=fig.add_subplot(grid[:2, 1]), label="Depth rho", ticks=[0, .5, 1])
        elif k == 2:
            fig.colorbar(im, cax=fig.add_subplot(grid[2, 1]), label="Delta rho", ticks=[-.4, 0, .4])
        ax.tick_params(length=0)
    save_data(matrices[2].reset_index(), "figure_S4_participant_changes")
    save_figure(fig, 4, "task_participants")


def example_axes(fig, grid, material, arrays, score, tasks, title):
    image = np.asarray(material["image"])
    idx = int(material["panel_index"])
    human_extent = (0., float(image.shape[1]), float(image.shape[0]), 0.)
    model_extent = legacy.inverse_letterbox_density_extent(image)
    human = {task: np.asarray(material["free_density" if task == "free" else "search_density"]) for task in tasks}
    model = {(task, a): np.asarray(arrays[legacy.behavioral_claim_array_key(
        idx, layer, "coco_freeview__full" if task == "free" else "coco_search__full")])
        for task in tasks for a, layer in zip(ANCHORS, LAYERS)}
    human_peak = max(v.max() for v in human.values())
    model_peak = max(v.max() for v in model.values())
    gs = grid.subgridspec(len(tasks), 5, wspace=.025, hspace=.035)
    axes = np.empty((len(tasks), 5), dtype=object)
    for i, task in enumerate(tasks):
        for j in range(5):
            ax = fig.add_subplot(gs[i, j])
            axes[i, j] = ax
            density = human[task] if j == 0 else model[task, ANCHORS[j-1]]
            panels.draw_density_cell(ax, image=image, density=density, peak=human_peak if j == 0 else model_peak,
                extent=human_extent if j == 0 else model_extent,
                bbox=material["bbox"] if task == "search" and j == 0 else None)
            if j:
                ig = score["freeview_four_depth_ig" if task == "free" else "search_four_depth_ig"][j-1]
                ax.text(.025, .035, f"{ig:.3f}", transform=ax.transAxes, fontsize=9.5, fontweight="bold",
                        bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none", "pad": 1})
            if i == 0:
                ax.set_title("Human" if j == 0 else ANCHORS[j-1], fontsize=10.5, pad=3,
                             color=TEXT if j == 0 else full.ANCHOR_COLORS[ANCHORS[j-1]])
            if j == 0:
                ax.text(-.075, .5, "Free" if task == "free" else "Search", transform=ax.transAxes,
                        rotation=90, va="center", ha="right", fontsize=10.5, fontweight="bold",
                        color=FREE if task == "free" else SEARCH)
            for text in ax.texts:
                if text.get_text() == "search target":
                    text.set_visible(False)
    axes[0, 0].text(0, 1.35, title, transform=axes[0, 0].transAxes, fontsize=11.2,
                    fontweight="bold", ha="left", va="bottom")
    return axes


def load_examples():
    display_helpers()
    config = yaml.safe_load(source(ROOT / "configs/paper1_preliminary_figures_local_v1.yaml").read_text())
    metadata_path = source(REPLAY / "paper1_behavioral_claim_examples.json")
    arrays_path = source(REPLAY / "paper1_behavioral_claim_examples.npz")
    metadata = json.loads(metadata_path.read_text())
    assert metadata["analysis_bundle_id"] == BUNDLE and len(metadata["selected_images"]) == 10
    with np.load(arrays_path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    materials = legacy.load_claim_example_materials(config, metadata["selected_images"])
    for item in materials:
        source(Path(item["image_path"]))
    selection = {"display_only": True, "selection": metadata["selection"],
                 "selected_images": metadata["selected_images"]}
    (OUT / "data/qualitative_selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    return materials, arrays, metadata


def figure_fixation_examples(examples):
    materials, arrays, metadata = examples
    fig = plt.figure(figsize=(7.8, 7.0))
    grid = fig.add_gridspec(3, 1, height_ratios=[1, 2, 2], left=.065, right=.995, top=.94, bottom=.035, hspace=.5)
    for slot, index, tasks, prefix in [(0, 7, ["free"], "A"), (1, 2, ["free", "search"], "B"), (2, 3, ["free", "search"], "C")]:
        mat = panels.select_material(materials, index)
        spec = panels.selected_example_spec(metadata, index)
        title = f"{prefix}  " + ("Free-viewing depth sequence" if slot == 0 else f"Target: {mat['target_category']}")
        example_axes(fig, grid[slot], mat, arrays, spec, tasks, title)
    save_figure(fig, 5, "fixation_examples")


def gallery(examples):
    materials, arrays, metadata = examples
    output = OUT / "companion/qualitative_gallery.pdf"
    with PdfPages(output, metadata={"Title": "Supplementary fixation-density gallery", "Author": ""}) as pdf:
        for mat in materials:
            idx = int(mat["panel_index"])
            spec = panels.selected_example_spec(metadata, idx)
            fig = plt.figure(figsize=(8.3, 6.1))
            grid = fig.add_gridspec(1, 1, left=.065, right=.99, top=.81, bottom=.25)
            example_axes(fig, grid[0], mat, arrays, spec, ["free", "search"],
                         f"Example {idx}: {mat['target_category']}  |  COCO {mat['image_id']}")
            fig.suptitle("Supplementary fixation-density gallery", fontsize=15, x=.065, ha="left", y=.97)
            fig.text(.065, .12,
                f"DINOv2 blocks 2, 5, 8, 11. Model labels: held-out IG in bits/fixation.\n"
                f"Free: {spec['freeview_fixations']} fixations; search: {spec['search_fixations']}; 10 observers per regime.\n"
                "Post-hoc profile-selected illustration. Human and model densities each share a scale within this scene.\n"
                "Examples did not affect fitting or aggregate estimates; this gallery is not a prevalence sample.",
                fontsize=10.2, va="bottom", linespacing=1.45)
            fig.text(.95, .035, str(idx), ha="right", fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)
    print("Ten-example gallery complete", flush=True)


def figure_absolute_cortical_maps():
    display_helpers()
    from publication.loaders import surface_inputs
    geometry, surfaces, audit = surface_inputs()
    values = np.concatenate([x[np.isfinite(x)] for v in surfaces.values() for x in v.values()])
    norm = Normalize(min(0., np.floor(values.min()*10)/10), min(1., np.ceil(values.max()*10)/10))
    cmap = mpl.colormaps["magma"]
    fig, axes = plt.subplots(2, 4, figsize=(7.8, 3.25))
    fig.subplots_adjust(left=.035, right=.995, top=.89, bottom=.18, hspace=.025, wspace=.015)
    for j, anchor in enumerate(ANCHORS):
        for i, hemisphere in enumerate(["lh", "rh"]):
            full.draw_flat_surface(axes[i, j], geometry=geometry, hemisphere=hemisphere,
                                   scores=surfaces[anchor][hemisphere], cmap=cmap, norm=norm)
        axes[0, j].set_title(f"{anchor}: block {LAYERS[j].split('.')[-1]}", fontsize=11,
                            fontweight="bold", color=full.ANCHOR_COLORS[anchor])
    for i, label in enumerate(["LH", "RH"]):
        axes[i, 0].text(-.07, .5, label, transform=axes[i, 0].transAxes, rotation=90,
                       ha="right", va="center", fontsize=11, fontweight="bold")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=fig.add_axes([.30, .105, .53, .03]), orientation="horizontal")
    cb.set_label("Absolute held-out cortical prediction (Pearson r)", fontsize=11)
    np.savez_compressed(OUT / "data/cortical_absolute_display_scores.npz",
                        **{a+"_"+h: x for a, v in surfaces.items() for h, x in v.items()})
    (OUT / "data/cortical_surface_source.json").write_text(json.dumps(audit, indent=2)+"\n")
    save_figure(fig, 6, "absolute_cortical_maps")


def load_data():
    data = {p.stem: pd.read_csv(p, low_memory=False) for p in (OUT / "data").glob("*.csv")}
    data["primary_late"] = data["primary_task_late_shift"]
    data["task_axis"] = data["task_raw"]
    data["associations"] = data["cross_extended"]
    return data


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-data", action="store_true")
    parser.add_argument("--figures", default="1,2,3,4,5,6")
    parser.add_argument("--gallery", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_root.resolve()
    for sub in ["figures", "tables", "data", "companion", "review"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    configure()
    data = load_data() if args.reuse_data else assemble_data()
    numbers = [int(n) for n in args.figures.split(",") if n]
    builders = {1: figure_generalization, 2: figure_depth_sensitivity,
                3: figure_task_conditions, 4: figure_task_participants}
    if any(n not in range(1, 7) for n in numbers):
        raise ValueError("The reviewed supplement has figures 1 through 6.")
    for number in numbers:
        if number in builders:
            builders[number](data)
    if 5 in numbers or args.gallery:
        examples = load_examples()
        if 5 in numbers:
            figure_fixation_examples(examples)
        if args.gallery:
            gallery(examples)
    if 6 in numbers:
        figure_absolute_cortical_maps()
    (OUT / "review" / ("inputs_" + args.figures.replace(",", "_") + ".json")).write_text(
        json.dumps(INPUTS, indent=2) + "\n")


if __name__ == "__main__":
    main()
