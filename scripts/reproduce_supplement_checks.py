"""Recompute shared-depth and regional-definition checks in the supplement."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algonauts-root',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'reproduced/supplement_checks')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cells=pd.read_csv(ROOT/'publication/data/neural_normalized_roi_cells.csv')
    task=pd.read_csv(ROOT/'outputs/paper1_analysis_v2/task_analysis/task_representation_axis.csv')
    task=task[(task.preprocessing_profile=='canonical_letterbox_14x14') & (task.horizon=='full') & (task.target_status=='target_present')].copy()
    task['anchor']=task.representation_id.str.rsplit('.',n=1).str[-1]
    if len(task)!=60:raise ValueError('Expected sixty primary model/depth conditions')
    regional=cells.groupby(['model_id','anchor','roi']).mean(numeric_only=True).reset_index()
    groups={'primary_early':['V1','V2','V3','hV4','early'],'early_without_stream_mask':['V1','V2','V3','hV4'],
            'V1_V2_V3':['V1','V2','V3'],'primary_ventral':['midventral','ventral'],'ventral_alone':['ventral'],
            'primary_dlp':['lateral','midlateral','midparietal','parietal'],'primary_category':['face','place','body','word']}
    sensitivity=[];depth=[]
    for name,rois in groups.items():
        neural=regional[regional.roi.isin(rois)].groupby(['model_id','anchor']).mean(numeric_only=True).reset_index()
        merged=task.merge(neural,on=['model_id','anchor'],validate='one_to_one')
        vals=[merged[c]-merged.groupby('model_id')[c].transform('mean') for c in ['freeview_raw_information_gain','search_raw_information_gain','mean_raw_pearson_r']]
        f=float(spearmanr(vals[0],vals[2]).statistic);s=float(spearmanr(vals[1],vals[2]).statistic)
        sensitivity.append(dict(analysis=name,free=f,search=s,delta=s-f))
        centered=[v-v.groupby(merged.anchor).transform('mean') for v in vals]
        ranks=[pd.Series(rankdata(v),index=merged.index) for v in vals]
        ranks=[v-v.groupby(merged.anchor).transform('mean') for v in ranks]
        if name in ['primary_early','primary_dlp','primary_ventral','primary_category']:
            depth.append(dict(composite=name,primary=s-f,remove_depth_means_then_rank=float(spearmanr(centered[1],centered[2]).statistic-spearmanr(centered[0],centered[2]).statistic),rank_then_remove_depth_means=float(pearsonr(ranks[1],ranks[2]).statistic-pearsonr(ranks[0],ranks[2]).statistic)))
    frame=pd.DataFrame(sensitivity)
    pd.testing.assert_frame_equal(frame,pd.read_csv(ROOT/'publication/data/composite_sensitivity.csv'),check_exact=False,rtol=1e-10,atol=1e-12)
    frame.to_csv(args.output/'composite_sensitivity.csv',index=False)
    frame=pd.DataFrame(depth).set_index('composite').loc[['primary_early','primary_dlp','primary_ventral','primary_category']]
    np.testing.assert_allclose(frame.to_numpy().round(3),[[-.233,-.031,-.053],[.203,.122,.016],[.143,.100,.005],[.221,.127,.016]],rtol=0,atol=1e-12)
    frame.to_csv(args.output/'shared_depth_diagnostics.csv')
    if args.algonauts_root:
        rows=[]
        for subject in range(1,5):
            base=args.algonauts_root/f'subj{subject:02d}/roi_masks'
            # These mapping files are part of the trusted original Algonauts release.
            mappings={n:np.load(base/f'mapping_{n}.npy',allow_pickle=True).item() for n in ['streams','prf-visualrois']}
            masks={}
            for name,mapping in mappings.items():
                values=np.concatenate([np.load(base/f'{h}.{name}_challenge_space.npy') for h in ['lh','rh']])
                for code,label in mapping.items():masks[label]=values==code
            masks['V1-V3 union']=np.logical_or.reduce([masks[x] for x in ['V1v','V1d','V2v','V2d','V3v','V3d']])
            for a,b in [('hV4','midventral'),('V1-V3 union','early')]:
                x,y=masks[a],masks[b]
                rows.append(dict(subject=subject,roi_a=a,roi_b=b,n_a=int(x.sum()),n_b=int(y.sum()),intersection=int((x&y).sum()),intersection_fraction_a=float((x&y).sum()/x.sum()),intersection_fraction_b=float((x&y).sum()/y.sum()),jaccard=float((x&y).sum()/(x|y).sum())))
        frame=pd.DataFrame(rows)
        pd.testing.assert_frame_equal(frame,pd.read_csv(ROOT/'publication/data/roi_overlap.csv'),check_exact=False,rtol=1e-10,atol=1e-12)
        frame.to_csv(args.output/'roi_overlap.csv',index=False)
    print('PASS: supplementary checks match the published values.')


if __name__=='__main__':main()
