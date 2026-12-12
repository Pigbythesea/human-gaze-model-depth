#!/usr/bin/env python3
"""Typeset the reviewed supplementary tables from their numerical companions."""
from __future__ import annotations
import json
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_paper1_supplement_v1 import (
    OUT, PUB, PRIMARY, PROFILE, ROIS, REGIONS, REGION_LABELS, ANCHORS,
    MODEL_NAMES, load_data, save_data, task_order,
)


def f(x, digits=3, signed=False):
    if pd.isna(x):
        return "---"
    if abs(float(x)) < .5 * 10**-digits:
        x = 0.
    return (f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}").replace("-", "$-$")


def q(x):
    return "$<0.001$" if x < .001 else f(x)


def ci(lo, hi):
    return "[" + f(lo) + ", " + f(hi) + "]"


def row(*cells):
    return " & ".join(str(c) for c in cells) + r" \\" + "\n"


def write(number, text):
    (OUT / "tables" / f"table_S{number}.tex").write_text(text, encoding="utf-8")


def table(number, title, body, note="", size="small"):
    return (r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n" +
            "\\caption{" + title + "}\n\\label{tab:s" + str(number) + "}\n" +
            "\\" + size + "\n\\setlength{\\tabcolsep}{4.5pt}\n" + body +
            ("\n\\par\\vspace{5pt}\\begin{minipage}{\\linewidth}\\footnotesize " + note +
             "\\end{minipage}\n" if note else "") + "\\end{table}\n")


def table1(d):
    body = r"""\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.23\linewidth}>{\raggedright\arraybackslash}p{.31\linewidth}>{\raggedright\arraybackslash}p{.39\linewidth}@{}}
\toprule
Behavioral data & Train / validation / test images & Evaluation scope \\
\midrule
COCO-FreeView & 2,966 / 728 / 623 & 623 images; 89,737 fixations \\
\addlinespace
COCO-Search18 & Shared COCO image split & Present: 332 pairs / 313 images. Absent: 336 pairs / 308 images. \\
\addlinespace
CAT2000 & 1,280 / 320 / 400 per fold & 2,000 images across five folds \\
\addlinespace
SALICON & 8,044 / 1,956 / 5,000 & 5,000 mouse-contingent maps \\
\bottomrule
\end{tabular}
\par\vspace{10pt}
\begin{tabular}{@{}lrrrr@{}}
\toprule
NSD participant & Response-bearing images & Outer train & Inner validation & Outer test \\
\midrule
"""
    scope = d["neural_scope"].groupby("subject_id").first()
    for i, (_, s) in enumerate(scope.iterrows()):
        body += row(f"P{i+1}", f"{s.train_images+s.test_images:,}", f"{s.train_images:,}",
                    f"{s.validation_images:,}", f"{s.test_images:,}")
    body += r"""\bottomrule
\end{tabular}
\par\vspace{10pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.30\linewidth}>{\raggedright\arraybackslash}p{.64\linewidth}@{}}
\toprule
Cortical composite & Equally weighted constituent ROIs \\
\midrule
Early retinotopic & V1, V2, V3, hV4, early \\
Dorsal/lateral/parietal & lateral, midlateral, midparietal, parietal \\
Ventral semantic & midventral, ventral \\
Category-selective & face, place, body, word \\
\bottomrule
\end{tabular}
"""
    write(1, table(1, "Evaluation scope and cortical composites.", body,
        "COCO counts exclude the initial fixation and retain correct search trials. "
        "Neural inner validation is a subset of outer training. "
        "The companion supplies fixation horizons, target counts and split identities."))


def table2(d):
    descriptions = {
        "resnet50": ("ImageNet-1k, A1 recipe", "Residual stages 1--4"),
        "convnext_tiny": ("ImageNet-12k; ImageNet-1k fine-tuning", "Stages 0--3"),
        "vit_base_patch16_224": ("AugReg; ImageNet-21k/1k", "Blocks 2, 5, 8, 11"),
        "deit_small_static": ("DeiT ImageNet-1k", "Blocks 2, 5, 8, 11"),
        "vit_small_patch14_dinov2": ("Self-supervised LVD-142M", "Blocks 2, 5, 8, 11"),
        "dinov3_small_patch16": ("Self-supervised LVD-1689M", "Blocks 2, 5, 8, 11"),
        "vit_base_patch16_clip_224": ("LAION initialization; ImageNet-12k/1k fine-tuning", "Blocks 2, 5, 8, 11"),
        "siglip_base_patch16": ("SigLIP vision--language checkpoint", "Encoder layers 2, 5, 8, 11"),
        "mambavision_t": ("ImageNet-1k", "Levels 0--3"),
        "hiera_tiny": ("MAE on ImageNet-1k; supervised fine-tuning", "Blocks 0, 2, 9, 11"),
        "swin_tiny_patch4_window7_224": ("ImageNet-1k", "Stages 0--3"),
        "swinv2_tiny_window8_256": ("ImageNet-1k", "Stages 0--3"),
        "dynamicvit_deit_small_keep_0_7": ("DeiT-S; learned pruning, keep ratio 0.7", "Blocks 2, 5, 8, 11"),
        "tome_deit_small_r13": ("DeiT-S; token merging, reduction rate 13", "Blocks 2, 5, 8, 11"),
        "adaptivenn_deit_small": ("DeiT-S; four-glimpse policy", "States after 0, 1, 2, 4 updates"),
    }
    body = r"""\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}p{.32\linewidth}>{\raggedright\arraybackslash}p{.27\linewidth}r@{}}
\toprule
System & Checkpoint / training identity & Ordered anchors a1--a4 & C / N \\
\midrule
"""
    spec = d["model_specification"].groupby("model_id", sort=False).first()
    for m, s in spec.iterrows():
        c = json.loads(s.canonical_canvas)[0]
        n = json.loads(s.native_preprocessing)["canvas"][0]
        desc, anchors = descriptions[m]
        body += row(MODEL_NAMES[m], desc, anchors, f"{c} / {n}") + "\\addlinespace[4pt]\n"
    body += "\\bottomrule\n\\end{tabular}\n"
    write(2, table(2, "Systems and representation anchors.", body,
        "C / N: input-canvas width in pixels under common / checkpoint-native preprocessing. "
        "Indices are zero-based; a1--a4 follow computation order. Exact extraction boundaries "
        "and spatialization policies are provided in the companion specification."))


def table3(d):
    body = r"""\begin{tabular}{@{}lrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Fixation accessibility} & \multicolumn{4}{c}{Cortical prediction: Pearson $r$} \\
\cmidrule(lr){2-3}\cmidrule(l){4-7}
System & IG & 95\% CI & Early & DLP & Ventral & Category \\
\midrule
"""
    for s in d["models"].sort_values("behavior_rank").itertuples():
        body += row(MODEL_NAMES[s.model_id], f(s.behavior_score),
                    ci(s.behavior_bootstrap_ci_low, s.behavior_bootstrap_ci_high),
                    *(f(getattr(s, "neural_" + r)) for r in REGIONS))
    body += "\\bottomrule\n\\end{tabular}\n"
    write(3, table(3, "Complete primary model means.", body,
        "Four-anchor means under the primary COCO-FreeView condition. IG: bits per fixation "
        "above the spatial prior, with image-bootstrap 95\\% intervals. "
        "DLP: dorsal/lateral/parietal. Cortical scores use equal ROI and participant weighting."))


def table4(d):
    body = r"""\begin{tabular}{@{}lrrrr@{}}
\toprule
ROI & Mean neural $r$ & Depth $\rho$ & Joint 95\% CI & Anchor-permutation $q$ \\
\midrule
"""
    for s in d["roi_primary"].set_index("roi").loc[ROIS].reset_index().itertuples():
        body += row(s.roi, f(s.mean_neural_r), f(s.estimate), ci(s.ci_low,s.ci_high), q(s.q_value_bh))
    body += r"""\bottomrule
\end{tabular}
\par\vspace{12pt}
\begin{tabular}{@{}lrrrr@{}}
\toprule
& \multicolumn{3}{c}{Between-model association} & Depth sensitivity \\
\cmidrule(lr){2-4}
Composite & $\rho$ & Joint 95\% CI & Group-restricted $q$ & $\rho$ range (32 settings) \\
\midrule
"""
    model = d["cross_extended"].query("analysis_id == @PRIMARY and analysis_level == 'model'").set_index("region")
    ranges = d["cross_extended"].query("analysis_level == 'within_model_layer'").groupby("region").estimate.agg(["min","max"])
    for region, label in zip(REGIONS, ["Early retinotopic","Dorsal/lateral/parietal","Ventral semantic","Category-selective"]):
        s=model.loc[region]; r=ranges.loc[region]
        body+=row(label, f(s.estimate), ci(s.ci_low,s.ci_high), q(s.q_value_bh), f(r["min"])+"--"+f(r["max"]))
    body+="\\bottomrule\n\\end{tabular}\n"
    write(4, table(4, "Absolute cortical prediction and shared depth organization.",body,
        "Neural $r$ averages 60 representations and four participants; depth $\\rho$ uses the "
        "60 within-model-centered pairs. ROI $q$ controls fifteen tests. The lower block compares "
        "fifteen model means, with group-restricted $q$ across four composites. "
        "Intervals jointly resample images and participants; sensitivity ranges summarize the 32 settings in Figure~\\ref{fig:s2}."))


def table5(d):
    body = r"""\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Condition & Composite & Free $\rho$ & Search $\rho$ & $\Delta\rho$ & Joint 95\% CI & $q_{\rm model}$ & $q_{\rm group}$ \\
\midrule
"""
    tests=d["task"].query("result_type == 'stream_change'")
    for idx, cond in enumerate(task_order()):
        p,h,s=cond
        x=tests[tests.preprocessing_profile.eq(p)&tests.horizon.eq(h)&tests.target_status.eq(s)].set_index("result_name")
        label=("C" if p==PROFILE else "N")+"/"+("F" if h=="full" else "9")+"/"+("P" if s=="target_present" else "A")
        for i,(reg,lab) in enumerate(zip(REGIONS,["Early","DLP","Ventral","Category"])):
            r=x.loc[reg]
            body+=row(("\\textbf{"+label+"}" if idx==0 else label) if i==0 else "",lab,
                      f(r.freeview_spearman_rho),f(r.search_spearman_rho),f(r.estimate, signed=True),
                      ci(r.ci_low,r.ci_high),q(r.paired_model_q),q(r.block_synchronized_q))
        body+="\\addlinespace[4pt]\n"
    body+="\\bottomrule\n\\end{tabular}\n"
    note1=r"""C/N: common/native; F/9: full/first-nine horizon; P/A: target present/absent; bold: primary.
DLP: dorsal/lateral/parietal. Intervals jointly resample paired image--target units and participants.
The $q$ columns use model and dependence-group sign flips, correcting each condition's four composite changes separately."""
    first=table(5,"Task-dependent depth correspondence across all eight conditions.",body,note1)
    body=r"""\begin{tabular}{@{}llrrrrrr@{}}
\toprule
\multicolumn{2}{l}{Region / contrast} & Free $\rho$ & Search $\rho$ & Change & Joint 95\% CI & $q_{\rm model}$ & $q_{\rm group}$ \\
\midrule
\multicolumn{8}{@{}l}{\textit{Primary fifteen-ROI localization}}\\
\addlinespace
"""
    for r in d["task_roi"].set_index("roi").loc[ROIS].reset_index().itertuples():
        body+=row("\\multicolumn{2}{@{}l}{"+r.roi+"}",f(r.freeview_spearman_rho),f(r.search_spearman_rho),
                  f(r.change_spearman_rho,signed=True),ci(r.change_bootstrap_ci_low,r.change_bootstrap_ci_high),
                  q(r.primary_bh_q_value),q(r.lineage_sensitivity_bh_q_value))
    body+=r"""\midrule
\multicolumn{8}{@{}l}{\textit{Primary composite interaction and planned contrasts}}\\
\addlinespace
"""
    primary=d["task"].query("preprocessing_profile == @PROFILE and horizon == 'full' and target_status == 'target_present'").set_index("result_name")
    labels=[("regime_x_stream","Omnibus$^{*}$"),("early_vs_mean_higher","Early $-$ mean higher"),
            ("dorsal_vs_ventral","DLP $-$ ventral"),("dorsal_vs_category","DLP $-$ category")]
    for key,lab in labels:
        r=primary.loc[key]
        body+=row("\\multicolumn{2}{@{}l}{"+lab+"}","---","---",f(r.estimate,signed=key!="regime_x_stream"),ci(r.ci_low,r.ci_high),
                  q(r.paired_model_p if key=="regime_x_stream" else r.paired_model_q),
                  q(r.block_synchronized_p if key=="regime_x_stream" else r.block_synchronized_q))
    body+="\\bottomrule\n\\end{tabular}\n"
    note2=r"""ROI correlations use participant-averaged neural scores and the same neural reference in both tasks.
The fifteen ROI changes and three planned contrasts form separate correction families.
$^{*}$Omnibus: sum of squared composite changes about their mean; its last two entries are unadjusted $p$ values."""
    second=table(5,"Primary ROI localization and composite contrasts.",body,note2).replace(
        "\\caption{Primary ROI localization and composite contrasts.}\n\\label{tab:s5}",
        "\\parbox{\\linewidth}{Table~\\ref{tab:s5} (continued): Primary ROI localization and composite contrasts.}\\par\\vspace{8pt}")
    write(5,(first+second).replace("\\setlength{\\tabcolsep}{4.5pt}","\\setlength{\\tabcolsep}{4pt}"))


def table6(d):
    raw=d["task_raw"].query("preprocessing_profile == @PROFILE and horizon == 'full' and target_status == 'target_present'")
    late=d["primary_late"].set_index("model_id")
    order=d["models"].sort_values("behavior_rank").model_id.tolist()
    body=r"""\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
System & Task & a1 & a2 & a3 & a4 & Mean & $a4-a1$ & Task change & Peak \\
\midrule
"""
    for m in order:
        r=raw[raw.model_id.eq(m)].set_index("anchor").loc[ANCHORS]
        l=late.loc[m]
        for task,lab in [("freeview","Free"),("search","Search")]:
            v=r[task+"_raw_information_gain"]
            body+=row(MODEL_NAMES[m] if task=="freeview" else "",lab,*(f(x) for x in v),
                      f(v.mean()),f(l[task+"_a4_minus_a1"],signed=True),
                      f(l.late_shift_search_minus_freeview,signed=True) if task=="search" else "---",l[task+"_peak_anchor"])
        body+="\\addlinespace[3pt]\n"
    body+="\\midrule\n"
    for task,lab in [("freeview","Free"),("search","Search")]:
        v=raw.groupby("anchor")[task+"_raw_information_gain"].mean().loc[ANCHORS]
        body+=row("Panel mean" if task=="freeview" else "",lab,*(f(x) for x in v),f(v.mean()),
                  f(late[task+"_a4_minus_a1"].mean(),signed=True),
                  f(late.late_shift_search_minus_freeview.mean(),signed=True) if task=="search" else "---",v.idxmax())
    body+="\\bottomrule\n\\end{tabular}\n"
    write(6,table(6,"Raw task information and model-specific depth contrasts.",body,
        "Primary matched target-present condition. Scores and contrasts are raw IG in bits per fixation. "
        "Task change: $(a4-a1)_{\\rm search}-(a4-a1)_{\\rm free}$. Peak: maximum-IG anchor; "
        "panel rows use the mean raw profile. Contrasts are calculated before rounding.", size="footnotesize").replace(
            "\\setlength{\\tabcolsep}{4.5pt}", "\\setlength{\\tabcolsep}{3.3pt}"))


def extra_summaries(d):
    rows=[]
    for cond in task_order():
        p,h,s=cond
        x=d["task_late"]
        x=x[x.preprocessing_profile.eq(p)&x.horizon.eq(h)&x.target_status.eq(s)]
        free=x.freeview_peak_anchor.str[-1].astype(int)
        search=x.search_peak_anchor.str[-1].astype(int)
        rows.append(dict(preprocessing_profile=p,horizon=h,target_status=s,
            freeview_mean_a4_minus_a1=x.freeview_a4_minus_a1.mean(),
            search_mean_a4_minus_a1=x.search_a4_minus_a1.mean(),
            mean_task_change=x.late_shift_search_minus_freeview.mean(),
            models_positive_change=int(x.late_shift_search_minus_freeview.gt(0).sum()),
            peaks_later=int((search>free).sum()),peaks_same=int((search==free).sum()),peaks_earlier=int((search<free).sum())))
    save_data(pd.DataFrame(rows),"task_late_condition_summary")
    raw=d["task_raw"].copy()
    keys=["model_id","preprocessing_profile","horizon","target_status"]
    means=raw.groupby(keys,as_index=False)[["freeview_raw_information_gain","search_raw_information_gain"]].mean().rename(
        columns={"freeview_raw_information_gain":"freeview_mean_raw_ig","search_raw_information_gain":"search_mean_raw_ig"})
    save_data(means.merge(d["task_late"],on=keys,validate="one_to_one"),"task_model_means_and_contrasts")
    depth=d["cross_extended"].query("analysis_level == 'within_model_layer'")
    save_data(depth.groupby("region",as_index=False).agg(min_depth_rho=("estimate","min"),max_depth_rho=("estimate","max"),
        settings=("analysis_id","nunique"),settings_with_joint_interval=("ci_low","count")),"depth_sensitivity_summary")
    task=d["task_influence"].query("deletion_type != 'none'")
    save_data(task.groupby(["region","deletion_type"],as_index=False).agg(min_change=("change","min"),max_change=("change","max")),
        "task_deletion_summary")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",type=Path,default=OUT)
    args=parser.parse_args()
    OUT=args.output_root.resolve()
    from scripts import generate_paper1_supplement_v1 as supplement
    supplement.OUT=OUT
    d=load_data()
    for n in range(1,7):
        globals()[f"table{n}"](d)
    extra_summaries(d)
    print("Tables S1-S6 and derived condition summaries complete.")
