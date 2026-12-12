"""Style artwork at its printed size without recomputing panel geometry."""
import re
import numpy as np
from matplotlib.text import Text, Annotation
from matplotlib.collections import PathCollection, LineCollection
from matplotlib.colors import to_hex
from figure_style import INK, FREE, SEARCH, FONT_FAMILY

PRINT_WIDTH_IN=6.875
GRID='#D9D9D9'
AXIS='#444444'

def stage_label(i):
    return rf'$\ell_{{{i}}}$'

def final_scale(fig,stem):
    fraction=.88 if stem.startswith('figure_S2_') else .92 if stem.startswith('figure_S7_') else 1.
    return PRINT_WIDTH_IN*fraction/fig.get_figwidth()

def style(fig,stem):
    """Freeze the native layout, then change only text and graphical marks."""
    if getattr(fig,'_chart_style_applied',False):return fig._chart_style_record
    fig.canvas.draw()
    boxes={ax:ax.get_position().frozen() for ax in fig.axes}
    before=np.array([ax.bbox.bounds for ax in fig.axes])
    fig.set_layout_engine('none')
    for ax,box in boxes.items():ax.set_position(box,which='both')
    scale=final_scale(fig,stem)
    pt=lambda value:value/scale
    dense=stem.startswith(('figure_S1_','figure_S2_','figure_S3_','figure_S4_'))
    ticks=set();titles=set();labels=set();legendtexts=set();dense_model_ticks=set()
    for ax in fig.axes:
        ticks.update(ax.get_xticklabels());ticks.update(ax.get_yticklabels())
        titles.add(ax.title);labels.update([ax.xaxis.label,ax.yaxis.label])
        if ax.legend_:legendtexts.update(ax.legend_.get_texts())
        tickstrings=[t.get_text() for t in ax.get_xticklabels()]
        if tickstrings==[f'Stage {i}' for i in range(1,5)] or tickstrings==[f'a{i}' for i in range(1,5)]:
            ax.set_xticks(ax.get_xticks(),[stage_label(i) for i in range(1,5)])
            ticks.update(ax.get_xticklabels())
        if stem.startswith('figure2_') and ax.get_xlabel()=='Fixation IG':ax.yaxis.labelpad=1
        if stem.startswith('figure2_') and ax.get_xlabel()=='Fixation IG (bits/fix.)':dense_model_ticks.update(ax.get_yticklabels())
        if stem.startswith('figure4_') and ax.get_ylabel()=='Relative gaze score':ax.set_ylabel('Gaze score')
        if stem.startswith('figure4_') and ax.get_xlabel()=='Change with search (Δρ)':
            ax.set_yticks(ax.get_yticks(),['Early\nretinotopic','Dorsal/lateral/\nparietal','Ventral\nsemantic','Category-\nselective'])
    for t in fig.findobj(Text):
        value=t.get_text();match=re.fullmatch(r'(?:Stage |a)([1-4])',value)
        if match:value=stage_label(match.group(1));t.set_text(value)
        if stem.startswith('figure3_'):
            value=value.replace('Brain score minus\nmodel mean (r)',r'Centered cortical $r$')
            value=value.replace('Gaze score minus model mean (bits/fixation)','Centered gaze IG (bits/fixation)')
            t.set_text(value)
        t.set_fontfamily(FONT_FAMILY)
        t.set_fontweight('normal')
        size=7.
        if t in dense_model_ticks:size=6.
        elif t in ticks:size=6.5
        elif t in labels or t in titles:size=7.
        elif t in legendtexts:size=6.5
        elif value in ['a','b','c','d','e','f']:
            size=9.;t.set_fontweight('bold')
        elif re.match(r'^[a-f]\s{2}',value):
            size=7.;t.set_fontweight('bold')
        elif value.startswith('IG '):size=6.
        elif stem.startswith('figure2_') and re.fullmatch(r'0\.\d{3}',value) and t not in ticks:size=6.
        elif isinstance(t,Annotation) and stem.startswith('figure2_'):size=6.
        elif isinstance(t,Annotation) and stem.startswith('figure5_'):
            size=6.2
            if value.startswith('Mean'):t.set_fontweight('bold')
        elif dense:size=6.2
        elif 'rho' in value or 'ρ =' in value:size=6.5
        t.set_fontsize(pt(size))
        if value in ['Free','Free viewing']:t.set_color(FREE)
        elif value in ['Search','Target search']:t.set_color(SEARCH)
        if isinstance(t,Annotation) and t.arrow_patch:
            t.arrow_patch.set_linewidth(pt(.35))

    for ax in fig.axes:
        if not ax.axison or ax.images or hasattr(ax,'_colorbar'):continue
        if stem.startswith('figure3_') and ax.get_title() in ['Early retinotopic','Dorsal / lateral / parietal','Ventral semantic','Category-selective']:
            ticklabels=ax.get_xticklabels()
            ticklabels[0].set_horizontalalignment('left')
            ticklabels[-1].set_horizontalalignment('right')
        ax.set_facecolor('white');ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_color(AXIS);spine.set_linewidth(pt(.5))
        ax.tick_params(axis='both',which='major',width=pt(.45),colors=INK)
        for grid in ax.get_xgridlines()+ax.get_ygridlines():
            grid.set_color(GRID);grid.set_linewidth(pt(.35));grid.set_alpha(1.)
        for line in ax.lines:
            marker=line.get_marker()
            has_marker=marker not in [None,'None','none','',' ']
            if len(line.get_xdata())>=4 and has_marker:width=1.
            elif len(line.get_xdata())>=4:width=.35 if stem.startswith('figure3_') else .45
            else:width=.5
            line.set_linewidth(pt(width))
            if has_marker:
                # Errorbar caps are sized independently of data markers.
                line.set_markersize(pt(3.2 if marker in ['_','|'] else 2.8))
                line.set_markeredgewidth(pt(.45 if marker in ['_','|'] else .3))
        for collection in ax.collections:
            if isinstance(collection,PathCollection) and len(collection.get_sizes()):
                collection.set_sizes([pt(2.8)**2]);collection.set_linewidths([pt(.25)])
            elif isinstance(collection,LineCollection):collection.set_linewidths([pt(.5)])
        for patch in ax.patches:
            if patch.get_linewidth()>0:patch.set_linewidth(pt(.5))
    fig.canvas.draw()
    after=np.array([ax.bbox.bounds for ax in fig.axes])
    movement=float(np.max(np.abs(after-before))) if len(before) else 0.
    assert movement<.1,(stem,'Style moved axes',movement)
    record={'printed_width_inches':PRINT_WIDTH_IN*(.88 if stem.startswith('figure_S2_') else .92 if stem.startswith('figure_S7_') else 1),
        'axis_label_points':7.,'tick_points':6.5,'panel_letter_points':9.,
        'grid_points':.35,'axis_points':.5,'primary_line_points':1.,
        'max_axis_geometry_change_pixels':movement,
        'axis_boxes_before':before.tolist(),'axis_boxes_after':after.tolist()}
    fig._chart_style_applied=True;fig._chart_style_record=record
    return record
