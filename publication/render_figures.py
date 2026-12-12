"""Render corrected v4 figures with original panel geometry and frozen scores."""
from pathlib import Path
import argparse, dataclasses, hashlib, importlib.util, json, sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Annotation
import numpy as np
import pandas as pd
from examples import ExampleData, architecture_panel, free_panel, task_panel, full
from figure_style import configure, finish, FREE, SEARCH, CORTEX, STAGES, INK, FONT
from matplotlib.transforms import Bbox
from chart_style import style as apply_chart_style, final_scale, stage_label
spec=importlib.util.spec_from_file_location('release_v3_cortical',HERE/'renderers/cortical_renderer.py')
cortical=importlib.util.module_from_spec(spec);spec.loader.exec_module(cortical)
full.configure_matplotlib();configure()
full.ANCHOR_COLORS.update(STAGES)
from scripts import paper1_cortical_rendering as cortical_style
cortical_style.DEPTH_COLORS=tuple(STAGES.values())
full.DEPTH_COLORS=tuple(STAGES.values())
full.base.FREEVIEW=FREE;full.base.SEARCH=SEARCH
full.STYLE=full.FigureStyle()
def digest(a):
    a=np.ascontiguousarray(a)
    return {'shape':list(a.shape),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}
def retain_geometry(fig,stem):
    """Keep approved physical panel sizes through the font substitution."""
    if stem.startswith('figure2_'):
        reference=json.loads((HERE/'layout/figure2_geometry.json').read_text())
        boxes=np.asarray(reference['axis_boxes_pixels'],dtype=float)
        shift=.20
        fig.set_layout_engine('none')
        for key,sub in fig._panels.items():
            for ax in sub.axes:
                i=fig.axes.index(ax)
                if key in ['b','c','d']:boxes[i,0]+=shift*fig.dpi
                if key=='d':boxes[i,2]-=shift*fig.dpi
            if key in ['b','c','d']:
                for t in sub.texts:
                    x,y=t.get_transform().transform(t.get_position())
                    t.set_transform(fig.transFigure)
                    t.set_position(((x+shift*fig.dpi)/fig.bbox.width,y/fig.bbox.height))
        for ax,(x,y,w,h) in zip(fig.axes,boxes):
            ax.set_position(Bbox.from_bounds(x,y,w,h).transformed(ax.figure.transSubfigure.inverted()),which='both')
        fig.canvas.draw()
        return {'middle_panels_shift_right_inches':shift,'panel_d_width_reduction_inches':shift,
                'panel_a_geometry_unchanged':True,'panels_b_c_dimensions_unchanged':True}
    prior=HERE/'layout'/f'{stem}_build.json'
    old=json.loads(prior.read_text())
    boxes=np.asarray(old['chart_style']['axis_boxes_after'],dtype=float)
    assert len(boxes)==len(fig.axes),(stem,len(boxes),len(fig.axes))
    fig.set_layout_engine('none')
    def position():
        for ax,(x,y,w,h) in zip(fig.axes,boxes):
            parent=ax.figure.transSubfigure
            ax.set_position(Bbox.from_bounds(x,y,w,h).transformed(parent.inverted()),which='both')
    position();fig.canvas.draw()
    changes={}
    if stem=='figure5_depth_profiles':
        # Both figures have equal image aspect. Match the gap at printed width.
        wanted=.045*(9/12)*fig.dpi
        current=boxes[0,1]-(boxes[1,1]+boxes[1,3]);delta=(current-wanted)/2
        boxes[[0,2,3,4,5,6],1]-=delta
        boxes[[1,7,8,9,10,11],1]+=delta
        position();fig.canvas.draw()
        changes['image_row_gap_printed_pt']=wanted/fig.dpi*final_scale(fig,stem)*72
    if stem=='figure4_task_redistribution':
        # Add space above the lower panels without reducing the images or brain maps.
        gap=.18
        transfer=.30
        clearance=.12
        def containers(parent):
            yield parent
            for child in parent.subfigs:yield from containers(child)
        detached=[(t,t.get_transform().transform(t.get_position())) for parent in containers(fig)
                  for t in parent.texts if t.get_text()]
        toptexts=set(fig.subfigs[0].texts)
        shiftedtexts=set(fig.subfigs[3].texts+fig.subfigs[4].texts)
        boxes[:10,1]+=gap*fig.dpi
        # Transfer a small amount of width from b/c to e. The brain maps and
        # their color bar translate left together, retaining their exact sizes.
        boxes[10:12,2]-=(transfer+clearance)*fig.dpi
        boxes[12:18,0]-=transfer*fig.dpi
        boxes[17,2]+=transfer*fig.dpi
        fig.set_size_inches(fig.get_figwidth(),fig.get_figheight()+gap,forward=True)
        for t,(x,y) in detached:
            if t in toptexts:y+=gap*fig.dpi
            if t in shiftedtexts:x-=transfer*fig.dpi
            t.set_transform(fig.transFigure);t.set_position((x/fig.bbox.width,y/fig.bbox.height))
        position();fig.canvas.draw()
        changes['added_separation_printed_pt']=gap*final_scale(fig,stem)*72
        changes['image_row_gap_printed_pt']=(boxes[0,1]-boxes[5,1]-boxes[5,3])/fig.dpi*final_scale(fig,stem)*72
        changes['width_transferred_from_bc_to_e_inches']=transfer
        changes['extra_bc_clearance_inches']=clearance
        changes['brain_map_dimensions_unchanged']=True
    return changes
def balance_figure3_gaps(fig):
    """Equalize visible whitespace around the complete middle row."""
    top,middle,bottom=fig._rows
    def containers(parent):
        yield parent
        for child in parent.subfigs:yield from containers(child)
    def row_axes(sub):return [ax for parent in containers(sub) for ax in parent.axes]
    def lower_edge(sub):
        renderer=fig.canvas.get_renderer();bounds=[]
        for ax in row_axes(sub):
            if ax.axison:bounds.append(ax.get_tightbbox(renderer))
            elif ax.collections or ax.images:bounds.append(ax.bbox)
            bounds.extend(t.get_window_extent(renderer) for t in ax.texts if t.get_visible() and t.get_text())
            legend=ax.get_legend()
            if legend:
                # Frame-free legends still have invisible border padding; use
                # only the printed swatches and text when judging whitespace.
                bounds.extend(a.get_window_extent(renderer) for a in list(legend.get_texts())+list(legend.legend_handles)
                              if a.get_visible())
        return min(b.y0 for b in bounds if b is not None)
    def title_top(sub):
        return max(a.title.get_window_extent().y1 for a in row_axes(sub) if a.title.get_text())
    def gaps():return [lower_edge(top)-title_top(middle),lower_edge(middle)-title_top(bottom)]
    before=gaps();down=(before[1]-before[0])/2
    assert 0<down<30,('Unexpected Figure 3 gap adjustment',before,down)
    detached=[(t,t.get_transform().transform(t.get_position())) for parent in containers(middle)
              for t in parent.texts if t.get_text()]
    moved=[]
    for ax in row_axes(middle):
        moved.append(fig.axes.index(ax))
        x,y,w,h=ax.bbox.bounds
        ax.set_position(Bbox.from_bounds(x,y-down,w,h).transformed(ax.figure.transSubfigure.inverted()),which='both')
    for t,(x,y) in detached:
        t.set_transform(fig.transFigure);t.set_position((x/fig.bbox.width,(y-down)/fig.bbox.height))
    fig.canvas.draw();after=gaps()
    assert abs(after[0]-after[1])<.1,(before,after)
    scale=final_scale(fig,'figure3_depth_organization')*72/fig.dpi
    return {'middle_row_shift_down_inches':down/fig.dpi,'middle_row_axis_indices':moved,
            'visible_row_gaps_before_printed_pt':[g*scale for g in before],
            'visible_row_gaps_after_printed_pt':[g*scale for g in after]}
def save(fig,stem,record=None):
    finish(fig,large=fig.get_size_inches()[0]>10);fig.canvas.draw()
    layout_changes=retain_geometry(fig,stem)
    style_record=apply_chart_style(fig,stem)
    if stem=='figure3_depth_organization':
        # Match the color bar to the adjacent best-stage swatches, preserving
        # its horizontal center and every cortical-map window.
        bar=fig.axes[12];legend=fig.axes[13].get_legend()
        renderer=fig.canvas.get_renderer()
        centers=[sum(h.get_window_extent(renderer).intervaly)/2 for h in legend.legend_handles]
        target=float(np.mean(centers));x,y,w,h=bar.bbox.bounds
        bar.set_position(Bbox.from_bounds(x+.15*w,target-h/2,.70*w,h).transformed(bar.figure.transSubfigure.inverted()),which='both')
        fig.canvas.draw()
        layout_changes.update({'colorbar_width_fraction':.70,
            'colorbar_shift_down_inches':(y+h/2-target)/fig.dpi,
            'colorbar_swatch_alignment_error_pixels':float(max(abs(bar.bbox.y0+bar.bbox.height/2-c) for c in centers))})
        layout_changes.update(balance_figure3_gaps(fig))
    if stem=='figure4_task_redistribution':
        # Align the rotated y label with the condition labels above it, without
        # moving or resizing any chart, image, or cortical-map axes.
        labels=[t for ax in fig.axes[:10] for t in [ax.yaxis.label,*ax.texts]
                if t.get_visible() and t.get_text() in ['Free','Search']]
        assert len(labels)==2,[t.get_text() for t in labels]
        renderer=fig.canvas.get_renderer()
        center=lambda t:sum(t.get_window_extent(renderer).intervalx)/2
        target=float(np.mean([center(t) for t in labels]))
        ax=fig.axes[10];label=ax.yaxis.label
        x,y=label.get_transform().transform(label.get_position())
        shift=target-center(label)
        ax.yaxis.set_label_coords((x+shift)/fig.bbox.width,y/fig.bbox.height,transform=fig.transFigure)
        fig.canvas.draw()
        layout_changes['gaze_label_shift_right_inches']=shift/fig.dpi
        layout_changes['gaze_label_alignment_error_pixels']=float(max(abs(center(label)-center(t)) for t in labels))
        assert layout_changes['gaze_label_alignment_error_pixels']<.1
    if stem=='figure2_prediction_breadth':
        for ax in fig.axes:
            labels=[t for t in ax.texts if isinstance(t,Annotation)]
            if len(labels)==15:
                positions=full.local_point_label_layout(ax,[t.xy for t in labels],[t.get_text() for t in labels],
                    priority_labels=set(),font_points=labels[0].get_fontsize())
                for t,pos in zip(labels,positions):t.set_position(pos)
    if stem=='figure5_depth_profiles':
        for _ in range(2):
            fig.canvas.draw()
            for ax in fig.axes:arrange_labels(ax)
    fig.canvas.draw()
    if stem.startswith(('figure4_','figure5_')):
        nimages=10 if stem.startswith('figure4_') else 12
        letters=['b','d','e'] if nimages==10 else ['b','c']
        image_bottom=min(a.bbox.y0 for a in fig.axes[:nimages])
        letter_top=max(t.get_window_extent().y1 for t in fig.findobj(matplotlib.text.Text) if t.get_text() in letters)
        layout_changes['image_to_lower_panel_letters_printed_pt']=(image_bottom-letter_top)/fig.dpi*final_scale(fig,stem)*72
        content_bottom=min([image_bottom]+[t.get_window_extent().y0 for a in fig.axes[:nimages]
                            for t in a.texts if t.get_visible() and t.get_text()])
        layout_changes['content_to_lower_panel_letters_printed_pt']=(content_bottom-letter_top)/fig.dpi*final_scale(fig,stem)*72
    for ext in ['pdf','png']:
        fig.savefig(HERE/'figures'/f'{stem}.{ext}',dpi=300 if ext=='pdf' else 160,bbox_inches='tight',pad_inches=.045,
                    metadata={'Author':''} if ext=='pdf' else None)
    info={'canvas_inches':list(fig.get_size_inches()),'font_family':FONT,'stage_colors':STAGES,'freeview':FREE,'search':SEARCH,
          'axis_count':len(fig.axes),'text':[t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text()]}
    info.update(record or {});info['chart_style']=style_record
    info['final_axis_boxes_pixels']=[list(a.bbox.bounds) for a in fig.axes]
    info['requested_layout_adjustments']=layout_changes
    if hasattr(fig,'_map_axes'):info['map_axes_inches']=[[a.bbox.width/fig.dpi,a.bbox.height/fig.dpi] for a in fig._map_axes]
    if stem=='figure2_prediction_breadth':
        info['panel_axis_indices']={key:fig.axes.index(sub.axes[0]) for key,sub in fig._panels.items()}
        scatter=next(a for a in fig.axes if a.get_ylabel()=='Cortical $r$')
        info['panel_b_aspect']=scatter.bbox.width/scatter.bbox.height
        bars=next(a for a in fig.axes if a.get_xlabel()=='Fixation IG (bits/fix.)')
        boxes=next(a for a in fig.axes if a.get_xlabel()=='Explainable variance\ncaptured (%)')
        info['bar_and_box_edge_rgba']=[list(bars.patches[0].get_edgecolor()),list(boxes.patches[0].get_edgecolor())]
        info['bar_and_box_linewidth_pt']=[p.get_linewidth()*final_scale(fig,stem) for p in [bars.patches[0],boxes.patches[0]]]
    (HERE/'review'/f'{stem}_build.json').write_text(json.dumps(info,indent=2)+'\n')
    plt.close(fig);print('Built',stem,flush=True)
def selected_row(table,sel):
    hit=table.image_id.eq(sel['image_id'])
    if 'target_category' in sel:hit &= table.target_category.eq(sel['target_category'])
    assert hit.sum()==1
    return table.loc[hit].iloc[0]
def normalized_roi_distributions(subfig,data,*,letter='D'):
    """Retain the original panel geometry, using frozen normalized ROI scores."""
    ax=subfig.subplots();full.panel_letter(subfig,letter)
    frame=pd.read_csv(HERE/'data/neural_normalized_roi_cells.csv')
    values=[frame.loc[frame.roi.eq(roi),'percent_explainable_variance'].to_numpy() for roi in full.base.ROI_ORDER]
    assert all(len(v)==240 for v in values)
    pos=np.arange(15)[::-1]
    box=ax.boxplot(values,positions=pos,vert=False,widths=.56,patch_artist=True,showfliers=False,manage_ticks=False)
    for patch in box['boxes']:patch.set(facecolor='#DCE6F2',edgecolor=full.base.DINOV2,linewidth=.85)
    for median in box['medians']:median.set(color=INK,linewidth=1.2)
    for item in box['whiskers']+box['caps']:item.set(color='#7F8B98',linewidth=.75)
    for boundary in [9.5,5.5,3.5]:ax.axhline(boundary,color='#C8CDD3',linewidth=.75,zorder=0)
    ax.set_yticks(pos,full.base.ROI_ORDER);ax.set_xlim(5,90);ax.set_xticks([20,40,60,80])
    ax.set_xlabel('Explainable variance\ncaptured (%)');full.clean_axis(ax,grid_axis='x')

def figure2(data):
    fig=full.make_figure(max(full.row_panel_height_inches(15)+.85,5.25))
    outer=fig.add_gridspec(2,3,width_ratios=[3.5,3.76,4.74],height_ratios=[2.2,1.0])
    a=fig.add_subfigure(outer[:,0]);b=fig.add_subfigure(outer[0,1]);c=fig.add_subfigure(outer[1,1]);d=fig.add_subfigure(outer[:,2])
    fig._panels={'a':a,'b':b,'c':c,'d':d}
    full.draw_behavior_ranking(a,data);normalized_roi_distributions(d,data)
    full.draw_rank_stability(c,data,letter='C');full.draw_model_landscape(b,data,letter='B')
    b.axes[0].set_box_aspect(1)
    finish(fig);fig.canvas.draw()
    for ax in fig.axes:
        if ax.get_xlabel()=='Fixation IG (bits/fix.)':
            for bar in ax.patches:bar.set(facecolor='#DCE6F2',edgecolor=full.base.DINOV2,linewidth=.85)
            for t in ax.texts:t.set_color(INK);t.set_fontweight('normal')
            for collection in ax.collections:collection.set_color(INK)
        if {'COCO','CAT2000','SALICON'}.issubset({t.get_text() for t in ax.texts}):
            for line in ax.lines:line.set_color(FREE);line.set_linewidth(.8/final_scale(fig,'figure2_prediction_breadth'))
            for t in ax.texts:
                t.set_fontweight('normal')
                if t.get_text() in ['COCO','CAT2000','SALICON']:
                    t.set_bbox(dict(boxstyle='square,pad=.18',facecolor='white',edgecolor='none'))
        if ax.get_ylabel()=='Cortical $r$':ax.set_ylabel('Cortical $r$',labelpad=2)
        labels=[t for t in ax.texts if isinstance(t,Annotation)]
        if len(labels)!=15:continue
        for collection in list(ax.collections[1:]):collection.remove()
        ax.collections[0].set_facecolor('#555555');ax.collections[0].set_edgecolor('white')
        for t in labels:t.set_color(INK);t.set_fontweight('normal')
        positions=full.local_point_label_layout(ax,[t.xy for t in labels],[t.get_text() for t in labels],
            priority_labels={'DINOv2','SigLIP','AdaptiveNN'},font_points=7.3)
        for t,pos in zip(labels,positions):t.set_position(pos)
    save(fig,'figure2_prediction_breadth',{'model_count':15,'source_scores_unchanged':True,'panel_d_metric':'targetwise 100*r^2/noise_ceiling, mean within ROI','panel_b_metric':'raw Pearson r'})
def figure3(data):
    fig=plt.figure(figsize=(12,9.1),layout='constrained')
    fig.set_layout_engine('constrained',w_pad=.025,h_pad=.025,wspace=.02,hspace=.04)
    grid=fig.add_gridspec(3,1,height_ratios=[2.6,2.9,3.6])
    top=fig.add_subfigure(grid[0]);middle=fig.add_subfigure(grid[1]);bottom=fig.add_subfigure(grid[2])
    fig._rows=(top,middle,bottom)
    maps=cortical.cortical_band(top,data);cortical.scatter_panel(middle,data,4)
    regional=pd.read_csv(HERE/'data/roi_primary.csv').set_index('roi').loc[full.base.ROI_ORDER].reset_index()
    gs=bottom.add_gridspec(1,2,wspace=.12);a=bottom.add_subplot(gs[0]);b=bottom.add_subplot(gs[1])
    x=np.arange(15)
    colours=[('#2868B2' if r=='V1' else FREE if r in ['hV4','midventral'] else '#9AA8B3') for r in regional.roi]
    a.scatter(x,regional.mean_neural_r,s=30,c=colours,zorder=3)
    b.errorbar(x,regional.estimate,yerr=[regional.estimate-regional.ci_low,regional.ci_high-regional.estimate],fmt='none',color='#B5BEC6',lw=1.15,capsize=2)
    b.scatter(x,regional.estimate,s=30,c=colours,zorder=3)
    for ax in [a,b]:
        ax.set_xticks(x,regional.roi,rotation=55,ha='right',rotation_mode='anchor')
        ax.set_xlim(-.6,14.6);full.clean_axis(ax,grid_axis='y')
        ax.tick_params(axis='both',labelsize=10.5)
        ax.tick_params(axis='x',length=0,pad=5)
        ax.set_xlabel('Brain region',fontsize=10.5,labelpad=4)
        for boundary in [4.5,8.5,10.5]:ax.axvline(boundary,color='#DBE0E5',lw=.8)
        for lab in ax.get_xticklabels():
            if lab.get_text() in ['V1','hV4','midventral']:lab.set_fontweight('bold')
    a.set_ylim(.30,.50);a.set_yticks([.30,.35,.40,.45,.50]);a.set_title('Prediction (r)',fontsize=11,pad=6)
    b.set_ylim(.15,1.00);b.set_yticks([.2,.4,.6,.8,1.0]);b.set_title('Correspondence (ρ)',fontsize=11,pad=6)
    bottom.text(.002,1.045,'d',fontsize=14,weight='bold',va='top');fig.canvas.draw()
    fig._map_axes=maps
    save(fig,'figure3_depth_organization',{'source_previous_figure':4,'added_panel':'Regional cortical prediction and depth correspondence',
        'regional_panel_layout':'Side-by-side transposed dot plots; both x axes label all fifteen brain regions; both plots remain panel d',
        'regional_source_sha256':hashlib.sha256((HERE/'data/roi_primary.csv').read_bytes()).hexdigest(),
        'map_axes_inches':[[a.bbox.width/fig.dpi,a.bbox.height/fig.dpi] for a in maps],
        'cortical_score_arrays':{f'{a}/{h}':digest(data.surface_scores[a][h]) for a in full.ANCHORS for h in ['lh','rh']}})
def draw_change(sub):
    df=pd.read_csv(HERE/'data/figure3E_source.csv');ax=sub.subplots();full.panel_letter(sub,'c');ys=np.arange(4)[::-1]
    for y,(_,r) in zip(ys,df.iterrows()):
        ax.errorbar(r.estimate,y,xerr=[[r.estimate-r.ci_low],[r.ci_high-r.estimate]],fmt='o',
                    color=FREE if r.estimate<0 else SEARCH,markersize=6,capsize=3,lw=1.6)
    ax.axvline(0,color='#AAB4BD',lw=.8)
    ax.set_yticks(ys,['Early retinotopic','Dorsal/lateral/\nparietal','Ventral semantic','Category-selective'])
    ax.set(xlim=(-.37,.34),ylim=(-.6,3.6),xlabel='Change with search (Δρ)');ax.set_xticks([-.3,0,.3]);full.clean_axis(ax,grid_axis='x')
def figure4(data,db,selections):
    row=selected_row(db.task,selections['figure3']);mat=db.material(row);mat['panel_index']=1;arrays={};scores={}
    for condition,assay in [('free','freeview'),('search','search')]:
        cat=row.target_category if condition=='search' else None
        for layer,density in zip(full.LAYERS,db.maps('vit_small_patch14_dinov2',row.image_id,condition,cat)):
            arrays[f'p1__{layer.replace(".","_")}__{assay}_density']=density
        scores[assay+'_four_depth_ig']=db.scores('vit_small_patch14_dinov2',row.image_id,condition,cat)[0].tolist()
    data=dataclasses.replace(data,task_material=mat,task_arrays=arrays,task_score_spec=scores)
    image_h=2*((12-.45)/5)/(mat['image'].shape[1]/mat['image'].shape[0])+.25;lower_h=max(full.row_panel_height_inches(15),4.35)
    fig=full.make_figure(image_h+lower_h)
    grid=fig.add_gridspec(3,3,height_ratios=[image_h,lower_h*.42,lower_h*.58],width_ratios=[3.7,4.6,3.7])
    a=fig.add_subfigure(grid[0,:]);b=fig.add_subfigure(grid[1,0]);c=fig.add_subfigure(grid[2,0]);d=fig.add_subfigure(grid[1:,1]);e=fig.add_subfigure(grid[1:,2])
    full.draw_task_example(a,data);full.draw_task_profile(b,data.task_summary)
    b.axes[0].set_ylabel('Relative gaze score',fontsize=10);b.axes[0].set_title('')
    for line in b.axes[0].lines:
        if line.get_linewidth()>2:line.set_linewidth(2)
    draw_change(c);full.draw_task_cortical_surface(d,data);full.draw_roi_task(e,data.task_roi)
    for sub,old,new in [(d,'C','d'),(e,'D','e')]:
        for t in sub.texts:
            if t.get_text()==old:t.set_text(new)
    finish(fig);fig.canvas.draw()
    fig._map_axes=d.axes[:4]
    save(fig,'figure4_task_redistribution',{'source_previous_figure':3,'image_id':row.image_id,'target':row.target_category,'scores':scores,
        'prediction_arrays':{k:digest(v) for k,v in arrays.items()},'map_axes_inches':[[ax.bbox.width/fig.dpi,ax.bbox.height/fig.dpi] for ax in d.axes[:4]],
        'cortical_values_unchanged':True,'brain_panel_allocation':[4.6,lower_h],'v1_brain_panel_allocation':[4.6,4.35],'original_layout_restored':True,'qualitative_example_reselected':False})
def arrange_labels(ax):
    labels=sorted([t for t in ax.texts if isinstance(t,Annotation)],key=lambda t:t.xy[1])
    if not labels:return
    gap=max(t.get_fontsize() for t in labels)*1.30*ax.figure.dpi/72;pos=np.array([ax.transData.transform(t.xy)[1] for t in labels])
    for i in range(1,len(pos)):pos[i]=max(pos[i],pos[i-1]+gap)
    if pos[-1]>ax.bbox.y1-gap/2:pos-=pos[-1]-(ax.bbox.y1-gap/2)
    for t,y in zip(labels,pos):t.set_position((t.get_position()[0],ax.transData.inverted().transform((ax.bbox.x0,y))[1]))
def figure5(db,selections):
    layers=pd.read_csv(HERE/'data/figure5_profile_source.csv');row=selected_row(db.arch,selections['figure5'])
    fig=full.make_figure(4.4);fig.set_size_inches(9,4.4)
    grid=fig.add_gridspec(2,1,height_ratios=[2.7,1.7],hspace=.035)
    top=fig.add_subfigure(grid[0]);architecture_panel(top,top.add_gridspec(1,1)[0],db,row,letter='a')
    bot=fig.add_subfigure(grid[1]);pair=bot.add_gridspec(1,2,wspace=.08);axes=[]
    for i,letter,col,lab in [(0,'b','behavior_score','Gaze prediction\n(bits/fixation)'),(1,'c','neural_mean_four_composites','Cortical prediction\n(raw r)')]:
        sub=bot.add_subfigure(pair[i]);full.draw_trajectory_panel(sub,layers,letter=letter,value_column=col,y_label=lab)
        axes.append(sub.axes[0]);axes[-1].set_yticks([.1,.3,.5] if i==0 else [.30,.35,.40,.45])
        for line in axes[-1].lines:
            if line.get_linewidth()>2:line.set_linewidth(1.7);line.set_markersize(4)
        if i==1:
            for t in axes[-1].texts:
                if isinstance(t,Annotation) and t.arrow_patch is not None:t.arrow_patch.set_visible(False)
    finish(fig)
    for _ in range(3):
        fig.canvas.draw()
        for ax in axes:arrange_labels(ax)
    save(fig,'figure5_depth_profiles',{'image_id':row.image_id,'models':15,'stages_per_model':4,
        'prediction_arrays':{m:digest(db.maps(m,row.image_id)) for m in ['resnet50','vit_small_patch14_dinov2']},'qualitative_example_reselected':False})
def supplementary(db,selections):
    from scripts import generate_paper1_supplement_v1 as supp
    data=supp.load_data();supp.OUT=HERE/'review/restored_supplement_build';(supp.OUT/'data').mkdir(exist_ok=True,parents=True)
    supp.display_helpers();supp.FREE=FREE;supp.SEARCH=SEARCH;supp.TEXT=INK
    supp.save_figure=lambda fig,n,stem:save(fig,f'figure_S{n}_{stem}');configure()
    for fn in [supp.figure_generalization,supp.figure_depth_sensitivity,supp.figure_task_conditions,supp.figure_task_participants]:fn(data)
    fig=plt.figure(figsize=(12,9),layout='constrained');grid=fig.add_gridspec(3,1,hspace=.16,height_ratios=[1.25,2.25,2.25])
    for i,sel in enumerate([selections['appendix_free']]+selections['appendix_task']):
        first=len(fig.axes);row=selected_row(db.arch if i==0 else db.task,sel)
        if i==0:free_panel(fig,grid[i],db,row)
        else:task_panel(fig,grid[i],db,row)
        fig.axes[first].text(-.13,1.18,chr(97+i),transform=fig.axes[first].transAxes,fontsize=14,weight='bold',va='bottom')
    save(fig,'figure_S5_fixation_examples',{'selected_examples_unchanged':True})
    def absolute_save(fig,n,stem):
        for ax in fig.axes:
            title=ax.get_title()
            if ': block ' in title:ax.set_title(stage_label(['2','5','8','11'].index(title.split(': block ')[1])+1),fontsize=11)
        save(fig,f'figure_S{n}_{stem}')
    supp.save_figure=absolute_save;supp.figure_absolute_cortical_maps()
    supplementary_task_shifts()

def supplementary_task_shifts():
    from scripts import generate_paper1_supplement_v1 as supp
    late=pd.read_csv(HERE/'data/primary_task_late_shift.csv').sort_values('late_shift_search_minus_freeview',ascending=False)
    fig,ax=plt.subplots(figsize=(12,3.8),layout='constrained')
    for i,r in enumerate(late.itertuples()):
        ax.plot([i,i],[r.freeview_a4_minus_a1,r.search_a4_minus_a1],color='#AAB4BD',lw=1.5)
        ax.scatter(i,r.freeview_a4_minus_a1,c=FREE,s=45,zorder=3);ax.scatter(i,r.search_a4_minus_a1,c=SEARCH,s=45,marker='s',zorder=3)
    ax.set_xticks(range(15),[supp.MODEL_NAMES[m] for m in late.model_id],rotation=35,ha='right',rotation_mode='anchor')
    ax.set_xlim(-.55,14.55);ax.set_ylim(-.45,1.07);ax.set_yticks([-.4,0,.4,.8,1.0])
    ax.tick_params(axis='both',labelsize=11)
    ax.set_ylabel('Terminal-minus-earliest IG\n(bits/fixation)',fontsize=12)
    ax.axhline(0,color='#AAB4BD',lw=.8);full.clean_axis(ax,grid_axis='y')
    ax.scatter([],[],c=FREE,label='Free viewing');ax.scatter([],[],c=SEARCH,marker='s',label='Target search');ax.legend(frameon=False,loc='upper right',fontsize=11)
    save(fig,'figure_S7_task_model_shifts',{'existing_data_only':True,'models':15,'orientation':'models on x, information gain on y'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part',default='all',choices=['all','polish','1','2','3','4','5','supp','s7']);args=p.parse_args()
    selections=json.loads((HERE/'data/selected_examples.json').read_text())
    if args.part in ['all','polish','1','2','3','4']:data=full.load_source_data(full.DEFAULT_CONFIG,HERE/'figures')
    if args.part in ['all','polish','4','5','supp']:db=ExampleData()
    if args.part in ['all','polish','1']:
        from build_study_design_compact import build
        build(data)
    if args.part in ['all','polish','2']:figure2(data)
    if args.part in ['all','polish','3']:figure3(data)
    if args.part in ['all','4']:figure4(data,db,selections)
    if args.part in ['all','5']:figure5(db,selections)
    if args.part in ['all','polish','supp']:supplementary(db,selections)
    if args.part=='s7':supplementary_task_shifts()
