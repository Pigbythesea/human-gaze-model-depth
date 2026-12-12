"""Load numerical inputs used in the final publication figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts import generate_paper1_full_figures_v1 as full

HERE=Path(__file__).resolve().parent
DATA=HERE/'data/render_inputs'

def arrays(name,nested=False):
    with np.load(DATA/(name+'.npz'),allow_pickle=False) as n:
        values={k:n[k] for k in n.files}
    if not nested:return values
    out={}
    for key,value in values.items():
        a,b=key.split('__',1);out.setdefault(a,{})[b]=value
    return out

def surface_inputs(config=None):
    metadata=json.loads((DATA/'metadata.json').read_text())
    return arrays('surface_geometry'),arrays('surface_scores',True),metadata['surface_audit']

def load_source_data(config_path=None,output_root=None):
    frames={p.stem:pd.read_csv(p,low_memory=False) for p in DATA.glob('*.csv') if p.stem not in ['task_examples','architecture_examples']}
    meta=json.loads((DATA/'metadata.json').read_text())
    return full.SourceData(config={},publication_root=HERE.parent/'outputs/paper1_publication_materials/c6ff4565906b3d15_amended_v2',
        output_root=Path(output_root or HERE/'figures'),preliminary_root=DATA,
        **frames,task_material={},task_arrays={},task_score_spec={},
        surface_geometry=arrays('surface_geometry'),surface_scores=arrays('surface_scores',True),surface_audit=meta['surface_audit'],
        task_surface_geometry=arrays('task_surface_geometry'),task_surfaces=arrays('task_surfaces',True),human_reference=meta['human_reference'])
