"""Summarize frozen Paper 1 evidence for release v3; no model fitting."""
from pathlib import Path
import hashlib
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = {
    'neural_model_composite': ROOT / 'outputs/paper1_analysis_v2/neural/neural_model_composite_v2.csv',
    'neural_subject_roi': ROOT / 'outputs/paper1_analysis_v2/neural/neural_subject_roi_v2.csv',
    'individual_roi': ROOT / 'outputs/paper1_analysis_v2/cross_axis/individual_roi_results.csv',
}
NAMES = {
    'resnet50':'ResNet-50', 'convnext_tiny':'ConvNeXt-T',
    'vit_base_patch16_224':'ViT-B/16', 'deit_small_static':'DeiT-S',
    'vit_small_patch14_dinov2':'DINOv2-S/14', 'dinov3_small_patch16':'DINOv3-S/16',
    'vit_base_patch16_clip_224':'OpenCLIP', 'siglip_base_patch16':'SigLIP',
    'mambavision_t':'MambaVision-T', 'hiera_tiny':'Hiera-T',
    'swin_tiny_patch4_window7_224':'Swin-T', 'swinv2_tiny_window8_256':'SwinV2-T',
    'dynamicvit_deit_small_keep_0_7':'DynamicViT', 'tome_deit_small_r13':'ToMe',
    'adaptivenn_deit_small':'AdaptiveNN',
}
ORDER = ['early_retinotopic','dorsal_lateral_parietal','ventral_semantic','category_selective']
ROIS = ['V1','V2','V3','hV4','early','lateral','midlateral','midparietal','parietal','midventral','ventral','face','place','body','word']
models = pd.read_csv(SOURCES['neural_model_composite'])
models = models[models.preprocessing_profile.eq('canonical_letterbox_14x14')].copy()
assert len(models) == 60
models['percent_explainable_variance'] = 100 * models.neural_noise_normalized_score
models.to_csv(HERE/'data/neural_normalized_model_composites.csv', index=False)
wide = models.pivot(index='model_id', columns='roi_composite', values='percent_explainable_variance')[ORDER]
wide['mean_four_composites'] = wide.mean(axis=1)
wide = wide.sort_values('mean_four_composites', ascending=False)
wide.to_csv(HERE/'data/neural_normalized_model_summary.csv')
rows = [' & '.join([NAMES[m]] + [f'{v:.1f}' for v in r]) + r' \\' for m,r in wide.iterrows()]
table = r'''\begin{table*}[t]
\centering\small
\caption{Noise-ceiling-normalized cortical prediction across models.}
\label{tab:normalized-cortex}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
System & Early & DLP & Ventral & Category & Mean\\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\par\vspace{5pt}\begin{minipage}{\linewidth}\footnotesize
Values are percentages of estimated explainable response variance under the
correlation-based normalization, $100r_v^2/NC_v$. Normalization precedes
aggregation: targets are averaged within ROI, ROIs equally within composite,
and the four participants and four stages equally. The last column equally
weights the four composites. These are descriptive four-stage means under
common full-field preprocessing, rather than best-stage or whole-brain scores.
DLP: dorsal/lateral/parietal.\end{minipage}
\end{table*}
'''
(HERE/'tables/normalized_cortex.tex').write_text(table, encoding='utf-8')
roi = pd.read_csv(SOURCES['neural_subject_roi'], low_memory=False)
roi = roi[roi.preprocessing_profile.eq('canonical_letterbox_14x14') & roi.stratum.eq('confirmatory')].copy()
assert len(roi) == 3600
roi['percent_explainable_variance'] = 100 * roi.mean_noise_normalized_score
roi[['model_id','anchor','subject_id','roi','mean_raw_pearson_r','mean_noise_normalized_score','percent_explainable_variance']].to_csv(HERE/'data/neural_normalized_roi_cells.csv',index=False)
roi_summary = roi.groupby('roi')[['mean_raw_pearson_r','percent_explainable_variance']].mean().reindex(ROIS)
roi_summary.to_csv(HERE/'data/neural_normalized_roi_summary.csv')
depth = pd.read_csv(SOURCES['individual_roi'])
depth = depth[depth.analysis_level.eq('within_model_layer')].copy()
depth['profile'] = depth.analysis_id.map(lambda x: 'Common' if '__canonical__' in x else 'Native')
assert len(depth) == 30 and set(depth.profile) == {'Common','Native'}
depth.to_csv(HERE/'data/roi_native_sensitivity.csv',index=False)
q = lambda x: r'$<0.001$' if x < .001 else f'{x:.3f}'
rows=[]
for name in ROIS:
    group=depth[depth.region.eq(name)].set_index('profile')
    c,n=group.loc['Common'],group.loc['Native']
    rows.append(f'{name} & {c.estimate:.3f} & {q(c.q_value_bh)} & {n.estimate:.3f} & {q(n.q_value_bh)}'+r' \\')
table=r'''\begin{table*}[t]
\centering\small
\caption{Anatomical depth correspondence under common and native preprocessing.}
\label{tab:roi-native}
\begin{tabular}{@{}lrrrr@{}}
\toprule
&\multicolumn{2}{c}{Common full-field}&\multicolumn{2}{c}{Checkpoint-native}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
ROI & Depth $\rho$ & $q$ & Depth $\rho$ & $q$\\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule
\end{tabular}
\par\vspace{5pt}\begin{minipage}{\linewidth}\footnotesize
Both profiles use COCO-FreeView, the rank-128 fixation-weighted readout, raw
cortical Pearson $r$, and within-model-centered correlations across sixty
representations. Values come from the saved individual-ROI sensitivity
analysis. Each profile controls fifteen tests using the same within-model
anchor-permutation procedure. Native preprocessing changes magnitudes while
hV4 and midventral cortex remain the strongest correspondences.
\end{minipage}
\end{table*}
'''
(HERE/'tables/roi_native.tex').write_text(table, encoding='utf-8')
report = {
    'sources':{k:{'path':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in SOURCES.items()},
    'no_new_model_fitting':True, 'normalized_roi_cells':len(roi),
    'normalized_model_composite_cells':len(models), 'roi_sensitivity_cells':len(depth),
    'normalization':'100 * targetwise Pearson r squared / noise ceiling, then existing hierarchical aggregation',
    'model_percent_means':wide.mean_four_composites.to_dict(),
    'roi_percent_means':roi_summary.percent_explainable_variance.to_dict(),
}
(HERE/'review/revision_data_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print('Prepared normalized cortical summaries and native-ROI sensitivity from frozen evidence')
