from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from PIL import Image
from scripts import generate_paper1_full_figures_v1 as full

HERE=Path(__file__).resolve().parent
DATA=HERE/'data/render_inputs'

class ExampleData:
    def __init__(self):
        self.task=pd.read_csv(DATA/'task_examples.csv',dtype={'image_id':str})
        self.arch=pd.read_csv(DATA/'architecture_examples.csv',dtype={'image_id':str})
        self.info={r['image_id']:r for r in json.loads((DATA/'examples.json').read_text())}
        with np.load(DATA/'example_predictions.npz',allow_pickle=False) as n:
            self.arrays={k:n[k] for k in n.files}
    def material(self,row):
        iid=str(row.image_id);info=self.info[iid]
        image_root=Path(os.environ.get('PAPER1_IMAGE_ROOT',HERE.parent/'data/raw/COCO-Search18'))
        path=image_root/info['image_path']
        if not path.is_file():
            raise FileNotFoundError(f'Original image required: {path}. Set PAPER1_IMAGE_ROOT to the official COCO-Search18 image directory. See docs/data.md.')
        image=np.asarray(Image.open(path).convert('RGB'))
        if list(image.shape)!=info['image_shape']:raise ValueError(f'Image geometry mismatch: {path}')
        material={'image_id':iid,'image':image,'free_density':self.arrays[f'{iid}__human__free_density']}
        if info['target_category']:
            material.update(target_category=info['target_category'],bbox=info['bbox'],search_density=self.arrays[f'{iid}__human__search_density'])
        return material
    def maps(self,model,image_id,condition='free',category=None):
        return self.arrays[f'{image_id}__{model}__{condition}__density']
    def scores(self,model,image_id,condition='free',category=None):
        prefix=f'{image_id}__{model}__{condition}'
        return self.arrays[prefix+'__ig'],self.arrays[prefix+'__ig_error']


def cell(ax,material,density,peak,human=False,bbox=False):
    image=material["image"]
    extent=(0.,float(image.shape[1]),float(image.shape[0]),0.) if human else full.legacy.inverse_letterbox_density_extent(image)
    full.panels.draw_density_cell(ax,image=image,density=density,peak=float(peak),extent=extent,
        bbox=material.get("bbox") if bbox else None)
    for text in ax.texts:
        if text.get_text()=="search target":text.set_text(material.get("target_category","target"))

def task_panel(fig,slot,db,row,letter=None):
    mat=db.material(row)
    model={task:db.maps("vit_small_patch14_dinov2",row.image_id,task,row.target_category if task=="search" else None)
           for task in ["free","search"]}
    model_peak=max(x.max() for x in model.values())
    human_peak=max(mat[t+"_density"].max() for t in ["free","search"])
    axes=np.empty((2,5),object)
    grid=slot.subgridspec(2,5,wspace=.025,hspace=.025)
    for i,task in enumerate(["free","search"]):
        for j in range(5):
            ax=fig.add_subplot(grid[i,j]);axes[i,j]=ax
            cell(ax,mat,mat[task+"_density"] if j==0 else model[task][j-1],human_peak if j==0 else model_peak,human=j==0,bbox=(j==0 and i==1))
            if i==0:ax.set_title("Human" if j==0 else f"a{j}",fontsize=11,pad=3,color="#22262d" if j==0 else full.ANCHOR_COLORS[f"a{j}"])
            if j:
                ig=float(db.scores("vit_small_patch14_dinov2",row.image_id,task,row.target_category if task=="search" else None)[0][j-1])
                ax.text(.025,.04,f"IG {ig:.3f}",transform=ax.transAxes,fontsize=9,ha="left",va="bottom",
                    bbox={"facecolor":"white","edgecolor":"none","alpha":.87,"pad":1.5})
            else:ax.text(-.07,.5,"Free" if task=="free" else "Search",rotation=90,transform=ax.transAxes,
                ha="right",va="center",weight="bold",fontsize=11,color="#16828d" if task=="free" else "#bf6334")
    if letter:axes[0,0].text(-.13,1.18,letter,transform=axes[0,0].transAxes,fontsize=14,weight="bold")
    return axes

def architecture_panel(fig,slot,db,row,letter="C"):
    mat=db.material(row)
    maps={model:db.maps(model,row.image_id) for model in ["resnet50","vit_small_patch14_dinov2"]}
    peak=max(x.max() for x in maps.values())
    grid=slot.subgridspec(2,6,width_ratios=[1,.13,1,1,1,1],wspace=.025,hspace=.05)
    raw=fig.add_subplot(grid[0,0]);raw.imshow(mat["image"]);raw.axis("off");raw.set_title("Scene",fontsize=11,pad=3)
    human=fig.add_subplot(grid[1,0]);cell(human,mat,mat["free_density"],mat["free_density"].max(),human=True)
    human.text(.5,-.05,"Human free viewing",ha="center",va="top",transform=human.transAxes,fontsize=10)
    for i,(model,label,prefix) in enumerate([("resnet50","ResNet-50","resnet"),("vit_small_patch14_dinov2","DINOv2","dino")]):
        lab=fig.add_subplot(grid[i,1]);lab.axis("off")
        lab.text(.5,.5,label,rotation=90,ha="center",va="center",fontsize=10,weight="bold")
        for j in range(4):
            ax=fig.add_subplot(grid[i,j+2]);cell(ax,mat,maps[model][j],peak)
            if i==0:ax.set_title(f"a{j+1}",fontsize=11,pad=3,color=full.ANCHOR_COLORS[f"a{j+1}"])
            ig=float(db.scores(model,row.image_id)[0][j])
            ax.text(.025,.04,f"IG {ig:.3f}",transform=ax.transAxes,fontsize=9,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.87,"pad":1.5})
    if letter:raw.text(-.13,1.18,letter,transform=raw.transAxes,fontsize=14,weight="bold")

def free_panel(fig,slot,db,row):
    mat=db.material(row);maps=db.maps("vit_small_patch14_dinov2",row.image_id)
    grid=slot.subgridspec(1,5,wspace=.025)
    for j in range(5):
        ax=fig.add_subplot(grid[j])
        cell(ax,mat,mat["free_density"] if j==0 else maps[j-1],
             mat["free_density"].max() if j==0 else maps.max(),human=j==0)
        ax.set_title("Human" if j==0 else f"a{j}",fontsize=11,pad=3,
            color="#22262d" if j==0 else full.ANCHOR_COLORS[f"a{j}"])
        if j:
            ig=db.scores("vit_small_patch14_dinov2",row.image_id)[0][j-1]
            ax.text(.025,.04,f"IG {ig:.3f}",transform=ax.transAxes,fontsize=9,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.87,"pad":1.5})
