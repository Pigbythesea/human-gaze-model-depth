"""Calculate normalized cortical summaries and regional sensitivity tables."""
from pathlib import Path
import hashlib
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = {
    'neural_model_composite': ROOT / 'results/analysis/neural/neural_model_composite.csv',
    'neural_subject_roi': ROOT / 'results/analysis/neural/neural_subject_roi.csv',
    'individual_roi': ROOT / 'results/analysis/cross_axis/individual_roi_results.csv',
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
report = {
    'sources':{k:{'path':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in SOURCES.items()},
    'no_new_model_fitting':True, 'normalized_roi_cells':len(roi),
    'normalized_model_composite_cells':len(models), 'roi_sensitivity_cells':len(depth),
    'normalization':'100 * targetwise Pearson r squared / noise ceiling, then existing hierarchical aggregation',
    'model_percent_means':wide.mean_four_composites.to_dict(),
    'roi_percent_means':roi_summary.percent_explainable_variance.to_dict(),
}
(HERE/'review/cortical_summary_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print('Prepared normalized cortical summaries and native-ROI sensitivity from frozen evidence')
