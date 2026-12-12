"""Approved Figure 4 with a shorter color bar; preserves frozen data and cortical windows."""
from pathlib import Path
import sys
import json
import os
import argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Patch
from matplotlib.collections import PolyCollection
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scripts import generate_paper1_full_figures_v1 as full
from scripts.paper1_cortical_rendering import _flat_face_mask

OUT = HERE / "proposals"
REVIEW = HERE / "review"
for name in ["PT_Serif-Web-Regular.ttf", "PT_Serif-Web-Bold.ttf"]:
    font_manager.fontManager.addfont(str(HERE/"fonts"/name))
mpl.rcParams.update({"font.family":"PT Serif", "font.size":11, "mathtext.fontset":"custom",
    "mathtext.rm":"PT Serif", "mathtext.it":"PT Serif", "mathtext.bf":"PT Serif:weight=bold",
    "mathtext.cal":"Cambria", "mathtext.fallback":None, "pdf.fonttype":42, "axes.unicode_minus":False})

def crop_surface(ax,data,h,view,scores=None,rgba=None,norm=None):
    geometry=data.surface_geometry
    xy=np.asarray(geometry[f"{h}_flat_coordinates"],dtype=np.float32)
    xy=np.column_stack((xy[:,1],-xy[:,0]))
    faces=np.asarray(geometry[f"{h}_faces"],dtype=np.int64)[_flat_face_mask(geometry,h)]
    polygons=xy[faces]
    sulc=np.asarray(geometry[f"{h}_sulc"],dtype=np.float32)[faces].mean(axis=1)
    low,high=np.quantile(sulc,[.05,.95])
    gray=.23+.23*np.clip((sulc-low)/max(high-low,1e-8),0,1)
    # Geometric clipping only; preserve every triangle crossing the approved window.
    keep=((polygons.max(axis=1)>=np.asarray(view["low"])).all(axis=1)&
          (polygons.min(axis=1)<=np.asarray(view["high"])).all(axis=1))
    ax.add_collection(PolyCollection(polygons[keep],facecolors=mpl.colormaps["gray"](gray[keep]),
        edgecolors="none",linewidths=0,antialiaseds=False,rasterized=True))
    if rgba is not None:
        values=np.asarray(rgba,dtype=np.float32)
        valid=keep & np.isfinite(values[faces]).all(axis=(1,2))
        colors=values[faces[valid]].mean(axis=1)
    else:
        values=np.asarray(scores,dtype=np.float32)
        valid=keep & np.isfinite(values[faces]).all(axis=1)
        colors=mpl.colormaps["RdBu_r"](norm(values[faces[valid]].mean(axis=1)))
    ax.add_collection(PolyCollection(polygons[valid],facecolors=colors,edgecolors="none",linewidths=0,
        antialiaseds=False,rasterized=True))
    ax.set_xlim(view["low"][0],view["high"][0]);ax.set_ylim(view["low"][1],view["high"][1])
    ax.set_aspect("equal");ax.axis("off")

def stage_legend(ax):
    """Use the same physical color swatches, label size, and spacing in B and C."""
    return ax.legend(handles=[Patch(color=full.ANCHOR_COLORS[a], label=rf'$\ell_{{{i}}}$') for i,a in enumerate(full.ANCHORS,1)],
        ncol=4, loc="center", frameon=False, fontsize=9,
        handlelength=.8, handletextpad=.3, columnspacing=.65)


def cortical_band(sub, data):
    centered, bound = full.centered_cortical_surfaces(data.surface_scores)
    norm = mpl.colors.TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    viewports = json.loads((HERE/'layout/cortical_viewports.json').read_text())
    # Pack equal-aspect windows using their physical aspect, not wide subplot cells.
    width,height=12.,2.6
    aspect=(viewports["lh"]["high"][0]-viewports["lh"]["low"][0])/(viewports["lh"]["high"][1]-viewports["lh"]["low"][1])
    locator_width=.70
    pair_gap=.11
    inside_gap=.035
    map_width=(width-locator_width-4*pair_gap-5*inside_gap-.10)/10
    map_height=map_width/aspect
    map_bottom=.49
    detail_axes = []
    for hi,h in enumerate(["lh","rh"]):
        ax = sub.add_axes([.012,(map_bottom+map_height*(.60 if hi==0 else .12))/height,.045,.17])
        full.draw_flat_surface(ax, geometry=data.surface_geometry, hemisphere=h, scores=None)
        view = viewports[h]
        ax.add_patch(Rectangle(view["low"],*(np.asarray(view["high"])-view["low"]),fill=False,edgecolor="#D5A92A",lw=1.2))
        lo=np.minimum([ax.get_xlim()[0],ax.get_ylim()[0]],view["low"])
        high=np.maximum([ax.get_xlim()[1],ax.get_ylim()[1]],view["high"])
        ax.set_xlim(lo[0],high[0]);ax.set_ylim(lo[1],high[1])
        ax.set_title(h.upper(), fontsize=9, pad=1)
    for group in range(5):
        for hi,h in enumerate(["lh","rh"]):
            left=locator_width+group*(2*map_width+inside_gap+pair_gap)+hi*(map_width+inside_gap)
            ax = sub.add_axes([left/width,map_bottom/height,map_width/width,map_height/height])
            if group < 4:
                crop_surface(ax,data,h,viewports[h],scores=centered[full.ANCHORS[group]][h],norm=norm)
            else:
                rgba,_,_ = full.preferred_depth_rgba([np.asarray(data.surface_scores[a][h]) for a in full.ANCHORS],
                    minimum_accuracy=0., maximum_accuracy=full.panels.surface_source.SCORE_MAX)
                crop_surface(ax,data,h,viewports[h],rgba=rgba)
            view=viewports[h]
            ax.set_xlim(view["low"][0],view["high"][0]);ax.set_ylim(view["low"][1],view["high"][1])
            ax.set_title(h.upper(), fontsize=9, pad=1)
            detail_axes.append(ax)
        first=detail_axes[-2]
        label = rf"$\ell_{{{group+1}}}$" if group < 4 else "Best depth"
        first.text(1.02,1.16,label,transform=first.transAxes,ha="center",va="bottom",fontsize=11.3,
            color="#242931",weight="bold")
    # Color keys occupy the strip beneath their own anatomical panels.
    cax = sub.add_axes([.34,.122,.20,.045])
    cb=sub.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap="RdBu_r"),cax=cax,orientation="horizontal")
    cb.set_ticks([-bound,0,bound]);cb.set_ticklabels([f"{-bound:.2f}","0",f"+{bound:.2f}"])
    cb.ax.tick_params(labelsize=9,length=2,pad=2)
    cb.set_label("Centered brain score (r)",fontsize=10,labelpad=2)
    key = sub.add_axes([.818,.065,.176,.115]); key.axis("off")
    stage_legend(key)
    sub.text(.002,1.,"A",fontsize=14,weight="bold",ha="left",va="top")
    sub.text(.808,1.,"B",fontsize=14,weight="bold",ha="left",va="top")
    return detail_axes

def scatter_panel(sub, data, ncols):
    centered,stats=full.panels.centered_depth_data(data.layers,data.associations)
    xcol="behavior_centered_within_model"
    ys=[f"{full.base.SYSTEM_COLUMNS[s]}_centered" for s in full.SYSTEM_ORDER]
    xb=float(np.abs(centered[xcol]).max())*1.08
    yb=float(np.abs(centered[ys].to_numpy()).max())*1.08
    grid=sub.add_gridspec(3,1,height_ratios=[1,.06,.09],hspace=.02)
    plot=sub.add_subfigure(grid[0])
    axes=np.asarray(plot.subplots(4//ncols,ncols,sharex=True,sharey=True,squeeze=False))
    labels=["Early retinotopic","Dorsal / lateral / parietal","Ventral semantic","Category-selective"]
    for j,(ax,s,label) in enumerate(zip(axes.flat,full.SYSTEM_ORDER,labels)):
        yc=f"{full.base.SYSTEM_COLUMNS[s]}_centered"
        for _,model in centered.groupby("model_id",sort=False):
            ordered=model.sort_values("anchor_number")
            ax.plot(ordered[xcol],ordered[yc],color="#AEB5BC",alpha=.50,lw=.8,zorder=1)
        for anchor in full.ANCHORS:
            part=centered.loc[centered.anchor.eq(anchor)]
            ax.scatter(part[xcol],part[yc],s=28 if ncols==4 else 35,c=full.ANCHOR_COLORS[anchor],alpha=.88,
                edgecolors="white",linewidths=.4,zorder=3)
        est=float(stats.loc[stats.region.eq(s),"estimate"].iloc[0])
        ax.text(.035,.96,rf"$\mathcal{{\rho}}$ = {est:.2f}",transform=ax.transAxes,ha="left",va="top",fontsize=10,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":1})
        ax.axhline(0,color="#C4C9CF",lw=.7);ax.axvline(0,color="#C4C9CF",lw=.7)
        ax.set(xlim=(-xb,xb),ylim=(-yb,yb))
        ax.set_title(label,fontsize=10.3,pad=4)
        ax.set_box_aspect(.68)
        ax.set_xticks([-.3,0,.3]);ax.set_yticks([-.05,0,.05]);ax.tick_params(labelsize=9.5,pad=2)
        full.clean_axis(ax)
        ax.set_axisbelow(True)
        ax.grid(axis='both',color='#D8DDE2',linewidth=.65,zorder=0)
    plot.supylabel("Brain score minus\nmodel mean (r)",fontsize=11)
    labelax=sub.add_subplot(grid[1]);labelax.axis("off")
    labelax.text(.5,.5,"Gaze score minus model mean (bits/fixation)",ha="center",va="center",fontsize=11)
    legendax=sub.add_subplot(grid[2]);legendax.axis("off")
    stage_legend(legendax)
    plot.text(.002,.99,"C",fontsize=14,weight="bold",va="top")
    centered.to_csv(HERE/"review/figure4_centered_source.csv",index=False)
    return axes

def build(data,ncols):
    height=5.5 if ncols==4 else 10.2
    fig=plt.figure(figsize=(12,height),layout="constrained")
    fig.set_layout_engine("constrained",w_pad=.025,h_pad=.025,wspace=.02,hspace=.04)
    grid=fig.add_gridspec(2,1,height_ratios=[2.6,height-2.6])
    band=fig.add_subfigure(grid[0]); bottom=fig.add_subfigure(grid[1])
    maps=cortical_band(band,data);axes=scatter_panel(bottom,data,ncols)
    fig.canvas.draw()
    geometry={"canvas_inches":list(fig.get_size_inches()),"layout":f"{4//ncols}x{ncols}",
        "scatter_axes_inches":[[ax.bbox.width/fig.dpi,ax.bbox.height/fig.dpi] for ax in axes.flat],
        "map_axes_inches":[[ax.bbox.width/fig.dpi,ax.bbox.height/fig.dpi] for ax in maps],
        "all_scatter_points":60,"same_viewports_as_approved_v2":True,"all_four_anchors":True}
    stem=f"figure4_approved_{4//ncols}x{ncols}_short_bar"
    fig.savefig(OUT/(stem+".pdf"),dpi=250,bbox_inches="tight",pad_inches=.025)
    fig.savefig(OUT/(stem+".png"),dpi=200,bbox_inches="tight",pad_inches=.025)
    (REVIEW/(stem+"_geometry.json")).write_text(json.dumps(geometry,indent=2)+"\n")
    plt.close(fig)
    print(stem,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--columns",type=int,choices=[2,4]);args=parser.parse_args()
    data=full.load_source_data(full.DEFAULT_CONFIG,OUT)
    for cols in ([args.columns] if args.columns else [4,2]):build(data,cols)
