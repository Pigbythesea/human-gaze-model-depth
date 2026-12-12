"""Original A-C proportions with the retained prediction-space comparison in D."""
from copy import deepcopy
from pathlib import Path
import io,json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import pandas as pd
from pypdf import PdfReader,PdfWriter,Transformation
from pypdf.generic import RectangleObject, FloatObject
import pypdfium2 as pdfium
from scipy.stats import spearmanr
from figure_style import configure,FREE,SEARCH,CORTEX,STAGES,INK
from chart_style import stage_label, PRINT_WIDTH_IN
HERE=Path(__file__).resolve().parent

def build(data=None):
    configure();W,H,D=12,5.20,1.9472
    fig=plt.figure(figsize=(W,H));fig.set_layout_engine(None)
    ax=fig.add_axes([0,0,1,1],zorder=5);ax.set(xlim=(0,W),ylim=(0,H));ax.axis('off');ax.patch.set_alpha(0)
    def text(x,y,s,size=11.5,ha='left',color=INK,weight='normal',**kw):
        size=(9 if s in ['a','b','c','d'] else 7)/(PRINT_WIDTH_IN/W)
        return ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=color,weight=weight,**kw)
    def old_y(y):return D+(y-170)/100
    def arrow(x,y,xx,yy):ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=INK,lw=.9,shrinkA=0,shrinkB=0))
    for x,l in [(.24,'a'),(3.60,'b'),(7.17,'c')]:text(x,old_y(470),l,15,weight='bold')
    text(1.77,old_y(470),'Matched images',12,ha='center');text(5.30,old_y(470),'15 frozen models',12,ha='center')
    text(.98,old_y(319),'Free viewing',11.5,ha='center',color=FREE);text(2.56,old_y(319),'Target search',11.5,ha='center',color=SEARCH)
    text(1.77,old_y(288),'Independent fMRI',11.5,ha='center')
    text(8.54,old_y(469),'Readout',11.5,ha='center');text(9.69,old_y(469),'Predicted',11.5,ha='center');text(10.86,old_y(469),'Observed',11.5,ha='center')
    text(7.24,old_y(414),'Free\nviewing',11.5,color=FREE,linespacing=1.25);text(7.24,old_y(344),'Target\nsearch',11.5,color=SEARCH,linespacing=1.25)
    text(7.24,old_y(242),'fMRI',11.5,color=CORTEX)
    text(10.30,old_y(295),'Fixation prediction',11.5,ha='center');text(10.30,old_y(191),'Cortical prediction',11.5,ha='center')
    def asset_window(path,bounds,position):
        # Place a source asset through a viewport; retain its original pixels.
        x,y,w,h=position;x0,y0,x1,y1=bounds
        ia=fig.add_axes([x/W,y/H,w/W,h/H],zorder=4)
        ia.imshow(plt.imread(path));ia.set(xlim=(x0,x1),ylim=(y1,y0));ia.set_aspect('auto');ia.axis('off')
    for i,yy in enumerate([old_y(392.38),old_y(322.60),old_y(211.5)]):
        asset_window(HERE/'assets/readout_weights_matched_triptych.png',
            [(64,49,710,679),(769,49,1405,679),(1467,49,2103,679)][i],(8.23,yy,.625,.61))
        if i==2:continue
        asset_window(HERE/'assets/fixation_density_fields_blue_orange.png',
            [(139,109,800,779),(974,109,1637,779)][i],(9.395,yy-.012,.60,.60))
        hh=.573
        arrow(8.91,yy+hh/2,9.30,yy+hh/2)
        ax.annotate('',xy=(10.46,yy+hh/2),xytext=(10.03,yy+hh/2),
            arrowprops=dict(arrowstyle='<->',color=INK,lw=.9,shrinkA=0,shrinkB=0))
    text(10.245,old_y(263),r'$r$',ha='center')
    for yy in [435,365]:text(10.245,old_y(yy),'IG',ha='center')
    for i,x in enumerate([3.63,4.455,5.28,6.105]):
        col=STAGES[f'a{i+1}'];y=old_y(245);w,h,skew=.55,1.27,.35
        # Restore the ICLR projection: a gridded oblique front, with visible
        # left and top faces. Every depth edge uses the same displacement.
        xf=x+.12;dx,dy=-.12,.035
        front=[(xf,y),(xf+w,y+skew),(xf+w,y+h+skew),(xf,y+h)]
        left=[front[0],(xf+dx,y+dy),(xf+dx,y+h+dy),front[3]]
        top=[front[3],front[2],(xf+w+dx,y+h+skew+dy),(xf+dx,y+h+dy)]
        for vertices,alpha in [(left,.25),(top,.08),(front,.12)]:
            ax.add_patch(Polygon(vertices,facecolor=(*plt.matplotlib.colors.to_rgb(col),alpha),edgecolor=col,lw=.8))
        for u in [.2,.4,.6,.8]:
            ax.plot([xf+w*u,xf+w*u],[y+skew*u,y+h+skew*u],color=col,lw=.45)
            ax.plot([xf+w*u,xf+w*u+dx],[y+h+skew*u,y+h+skew*u+dy],color=col,lw=.45)
        for u in [1/7,2/7,3/7,4/7,5/7,6/7]:
            ax.plot([xf,xf+w],[y+h*u,y+h*u+skew],color=col,lw=.45)
            ax.plot([xf,xf+dx],[y+h*u,y+h*u+dy],color=col,lw=.45)
        text(x+.33,old_y(429),stage_label(i+1),11.5,ha='center',color=INK)
        if i<3:arrow(x+w+.10,old_y(334),x+.80,old_y(334))
        arrow(x+.33,old_y(240),x+.33,old_y(223))
    ax.plot([3.80,3.80,7.07],[old_y(225),old_y(220),old_y(220)],color=INK,lw=1)
    ax.plot([7.07,7.07],[old_y(220),old_y(414)],color=INK,lw=1)
    for yy in [414,344,242]:arrow(7.07,old_y(yy),7.19,old_y(yy))
    text(5.29,old_y(195),'At each depth',11.5,ha='center')
    text(.24,1.81,'d',15,weight='bold')
    ia=fig.add_axes([.027+.70/W,.025,2.35/W,1.59/H],zorder=0)
    ia.imshow(plt.imread(HERE/'assets/prediction_spaces_concept.png'));ia.axis('off')
    text(.36,1.57,'Gaze',10.5,color=FREE)
    text(.36,.82,'Cortex',10.5,color=CORTEX)
    arrow(3.44,.87,3.74,.87)
    x0,cellw,cellh=4.62,.68,.24
    rows=[(1.33,'Free',FREE),(.85,'Cortex',CORTEX),(.37,'Search',SEARCH)]
    for j in range(4):
        x=x0+(j+.5)*cellw
        text(x,1.57,stage_label(j+1),10.5,ha='center')
        for upper,lower in [(1.33,.85),(.85,.37)]:
            ax.plot([x,x],[upper-cellh/2,lower+cellh/2],color='#93969C',lw=.7,zorder=1)
    for y,label,col in rows:
        text(x0-.15,y,label,11,ha='right',color=col)
        for j in range(4):
            ax.add_patch(Rectangle((x0+j*cellw,y-cellh/2),cellw,cellh,
                facecolor=plt.matplotlib.colors.to_rgba(col,.20),edgecolor=col,lw=.75,zorder=2))
    for upper,lower,label in [(1.33,.85,r'$\rho_{\mathrm{free}}$'),(.85,.37,r'$\rho_{\mathrm{search}}$')]:
        bx=x0+4*cellw+.15
        ax.plot([bx,bx+.11,bx+.11,bx],[upper,upper,lower,lower],c=INK,lw=1)
        yy=(upper+lower)/2;arrow(bx+.13,yy,8.22,yy);text(8.36,yy,label,11.5)
    ax.plot([9.19,9.31,9.31,9.19],[1.09,1.09,.61,.61],c=INK,lw=1)
    arrow(9.33,.85,9.66,.85)
    text(9.79,.85,r'$\Delta\rho=\rho_{\mathrm{search}}-\rho_{\mathrm{free}}$',11.5)
    overlay=io.BytesIO();fig.savefig(overlay,format='pdf',transparent=True);plt.close(fig)
    owner=PdfWriter();source=owner.add_page(PdfReader(HERE/'assets/study_design_artwork.pdf').pages[0])
    stream=source.get_contents();ops=[];inside=False
    for args,op in stream.operations:
        if op==b'BT':inside=True
        elif op==b'ET':inside=False
        elif not inside:
            if op in [b'rg',b'RG'] and len(args)==3:
                rgb=tuple(round(float(v),3) for v in args)
                if rgb in [(0.071,0.498,0.557),(0.09,0.537,0.6)]:
                    args=[FloatObject(v) for v in plt.matplotlib.colors.to_rgb(FREE)]
                elif rgb in [(0.851,0.396,0.141),(0.835,0.416,0.161)]:
                    args=[FloatObject(v) for v in plt.matplotlib.colors.to_rgb(SEARCH)]
            ops.append((args,op))
    stream.operations=ops;source.replace_contents(stream)
    writer=PdfWriter();page=writer.add_blank_page(W*72,H*72)
    for bounds in [[0,170,350,495.28],[1050,280,1200,495.28],[1050,210,1125,280],[890,210,1000,280],[1000,210,1050,280]]:
        p=deepcopy(source);p.mediabox=RectangleObject(bounds);p.cropbox=RectangleObject(bounds)
        page.merge_transformed_page(p,Transformation().scale(.72).translate(0,D*72-170*.72))
    page.merge_page(PdfReader(overlay).pages[0]);out=HERE/'figures/figure1_study_design.pdf';writer.write(out)
    doc=pdfium.PdfDocument(str(out));doc[0].render(scale=2).to_pil().save(out.with_suffix('.png'));doc.close()
    (HERE/'review/figure1_study_design_build.json').write_text(json.dumps({'canvas_inches':[W,H],'original_AC_artwork_and_positions_restored':True,
        'B_oblique_field_geometry_restored':True,'B_visible_faces':['front','left','top'],
        'B_geometry_reference':'revision_2026-09-26_v19/figures/figure1_study_design.pdf',
        'conceptual_manifolds_retained':True,'unexplained_paths_removed':True,'redundant_brain_icon_removed':True,'ICLR_colored_score_strips_restored':True,'model_example_removed':True,'conceptual_pairs':60,
        'depth_labels':'ell_1 through ell_4','printed_label_points':7,'printed_panel_letter_points':9,'font_family':'PT Serif',
        'removed_labels':['60 model-stage pairs','Centered scores'],'spaces_shift_inches':.70,
        'readout_blocks':'One jointly generated blue/orange/purple asset; matching 5x5 front-face geometry',
        'predicted_fields':'Smooth conceptual fields recolored from original reference; no empirical data changed',
        'observed_examples':'Original ICLR artwork retained without regeneration',
        'task_colors':{'free':FREE,'search':SEARCH}},indent=2))
    print('Built figure1_study_design',flush=True)

if __name__=='__main__':build()
