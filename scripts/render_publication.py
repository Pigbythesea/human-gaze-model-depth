"""Regenerate the final main and supplementary figures from released numerical inputs."""
from pathlib import Path
import argparse,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'publication'))
from publication import loaders
import render_figures as renderer
from examples import ExampleData

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--part',choices=['all','numeric','1','2','3','4','5','6','7','supp'],default='all')
    parser.add_argument('--image-root',type=Path)
    args=parser.parse_args()
    if args.image_root:os.environ['PAPER1_IMAGE_ROOT']=str(args.image_root.resolve())
    for d in ['figures','review']:(ROOT/'publication'/d).mkdir(exist_ok=True)
    renderer.full.load_source_data=loaders.load_source_data
    renderer.full.panels.load_verified_surface_inputs=loaders.surface_inputs
    data=loaders.load_source_data()
    selections=json.loads((ROOT/'publication/data/selected_examples.json').read_text())
    if args.part in ['all','numeric','1']:
        from build_study_design_compact import build
        build(data)
    if args.part in ['all','numeric','2']:renderer.figure2(data)
    if args.part in ['all','numeric','3']:renderer.figure3(data)
    if args.part in ['all','4','5','supp']:db=ExampleData()
    if args.part in ['all','4']:renderer.figure4(data,db,selections)
    if args.part in ['all','5']:renderer.figure5(db,selections)
    if args.part in ['all','supp']:renderer.supplementary(db,selections)
    if args.part in ['numeric','6']:
        from scripts import generate_paper1_supplement_v1 as supp
        frame=supp.load_data()
        supp.OUT=ROOT/'publication/review/supplement';(supp.OUT/'data').mkdir(parents=True,exist_ok=True)
        supp.display_helpers();supp.FREE=renderer.FREE;supp.SEARCH=renderer.SEARCH;supp.TEXT=renderer.INK
        supp.save_figure=lambda fig,n,stem:renderer.save(fig,f'figure_S{n}_{stem}')
        if args.part=='numeric':
            for fn in [supp.figure_generalization,supp.figure_depth_sensitivity,supp.figure_task_conditions,supp.figure_task_participants]:fn(frame)
        def absolute_save(fig,n,stem):
            for ax in fig.axes:
                title=ax.get_title()
                if ': block ' in title:ax.set_title(renderer.stage_label(['2','5','8','11'].index(title.split(': block ')[1])+1),fontsize=11)
            renderer.save(fig,f'figure_S{n}_{stem}')
        supp.save_figure=absolute_save;supp.figure_absolute_cortical_maps()
    if args.part in ['numeric','7']:renderer.supplementary_task_shifts()
    print('Publication figures written to publication/figures')

if __name__=='__main__':main()
