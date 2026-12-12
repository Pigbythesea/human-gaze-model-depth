"""Prepare and execute individual Paper 1 feature-extraction/readout cells."""
from pathlib import Path
import argparse, csv, subprocess, sys
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['plan-behavior','prepare-neural-images','behavior-export','behavior-fit','neural-export','neural-fit'])
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    directory=ROOT/'configs/cells'
    if args.step=='plan-behavior':
        from scripts import behavioral_cell_plan as planner
        from hma.representations import flattened_representation_rows,load_representation_contract
        config=yaml.safe_load((ROOT/'configs/gaze.yaml').read_text())
        contract=load_representation_contract(ROOT/config['representation_contract'])
        profiles={p:[r for r in flattened_representation_rows(contract,profile=p) if r['stratum']=='confirmatory'] for p in ['canonical_letterbox_14x14','checkpoint_native']}
        positive=[r for r in flattened_representation_rows(contract) if r['model_id'] in config['controls']['linear_positive_controls']]
        exports,analyses,controls=planner.build_rows(config,confirmatory_by_profile=profiles,positive_controls=positive)
        directory.mkdir(exist_ok=True)
        for name,rows in [('behavior_exports',exports),('behavior_analysis',analyses),('behavior_controls',controls)]:
            planner.write_csv(directory/(name+'.csv'),rows)
            print(name,len(rows))
        return
    if args.step=='prepare-neural-images':
        rows=pd.read_csv(directory/'neural_exports.csv',keep_default_na=False)
        for target,group in rows.groupby('export_manifest'):
            row=group.iloc[0]
            frame=pd.read_csv(ROOT/row['manifest'],keep_default_na=False)
            frame=frame[frame.subject_id.eq(row.subject_id)].drop_duplicates('image_id')
            path=ROOT/target;path.parent.mkdir(parents=True,exist_ok=True)
            frame.to_csv(path,index=False)
            print(target,len(frame))
        return
    if args.step.endswith('export'):
        table=directory/('behavior_exports.csv' if args.step=='behavior-export' else 'neural_exports.csv')
        with table.open(newline='') as stream:rows=list(csv.DictReader(stream))
        row=rows[args.index]
        manifest=row['manifest'] if args.step=='behavior-export' else row['export_manifest']
        if row['model_id']=='paper1_fixed_gabor':
            cmd=['scripts/export_gabor.py','--manifest',manifest,'--image-root',row['image_root'],'--output',row['artifact_dir']]
        else:
            cmd=['scripts/extract_features.py','--model',row['runtime_model_id'],'--publication-model-id',row['model_id'],'--manifest',manifest,'--image-root',row['image_root'],'--output',row['artifact_dir'],'--preprocessing-profile',row['preprocessing_profile'],'--feature-layers',row['layers'],'--batch-size',row['batch_size'],'--seed',row['seed'],'--device',args.device,'--artifact-key','image_id','--skip-efficiency-profile']
            if args.step=='neural-export':cmd+=['--subject-id',row['subject_id']]
    elif args.step=='behavior-fit':
        cmd=['scripts/fit_gaze.py','--cell-table',str(directory/'behavior_analysis.csv'),'--cell-index',str(args.index)]
    else:
        from scripts.neural_config import expand
        rows=pd.read_csv(directory/'neural_cells.csv',keep_default_na=False)
        names=[c['name'] for c in __import__('json').loads((ROOT/'configs/neural_cells.json').read_text())]
        expand(names.index(Path(rows.iloc[args.index]['config_path']).name))
        cmd=['scripts/fit_cortical.py','--config',rows.iloc[args.index]['config_path']]
    print('Executing',args.step,'index',args.index,flush=True)
    subprocess.run([sys.executable,*cmd],cwd=ROOT,check=True)


if __name__=='__main__':main()
