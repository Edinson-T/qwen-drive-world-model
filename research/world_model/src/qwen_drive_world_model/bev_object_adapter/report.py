"""Active-route report, English input/GT/forecast figures and factual summary."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from .data import load_data
from ..object_metrics import atomic_json,rasterize


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/bev_object_adapter'))
    args=p.parse_args();root=args.root
    verification=json.loads((root/'verified_comparison.json').read_text());selected=verification['selected']
    rows=load_data(root,load_features=False,splits={'holdout'});results=verification['runs']
    os.environ.setdefault('MPLCONFIGDIR',str(Path('outputs/world_model/runtime/mpl').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    figures=root/'comparisons';figures.mkdir(exist_ok=True)
    colors=['#f28e2b','#e15759','#59a14f']
    def draw(ax,boxes,category,pose):
        c,s=np.cos(pose[2]),np.sin(pose[2])
        for box,label in zip(boxes,category):
            center=(box[:2]-pose[:2])@np.array([[c,-s],[s,c]])
            dx,dy=box[2:4];yaw=box[4]-pose[2];c2,s2=np.cos(yaw),np.sin(yaw)
            corner=np.array([[dx,dy],[dx,-dy],[-dx,-dy],[-dx,dy]])/2
            xy=corner@np.array([[c2,s2],[-s2,c2]])+center
            ax.add_patch(Polygon(xy[:,[1,0]],facecolor=colors[int(label)],edgecolor=colors[int(label)],alpha=.55,lw=.6))
        ax.set(xlim=(15,-15),ylim=(-30,30));ax.set_aspect('equal');ax.grid(alpha=.15)
        ax.scatter([0],[0],c='black',marker='^',s=20);ax.tick_params(labelsize=8)
    threshold=results[selected]['training_selection']['threshold']
    for number,index in enumerate(np.linspace(0,len(rows)-1,5).round().astype(int),1):
        row=rows[index]
        with np.load(root/'runs'/selected/'predictions'/(row['scene']+'.npz')) as z:pred={k:z[k] for k in z.files}
        fig=plt.figure(figsize=(14,13),layout='constrained');grid=fig.add_gridspec(3,4,height_ratios=[.8,2,2])
        for h,i in enumerate((0,5,10,15)):
            ax=fig.add_subplot(grid[0,h]);path=Path(row['entry']['history'][i]['path'])/'images/FRONT.jpg'
            ax.imshow(Image.open(path));ax.axis('off');ax.set_title(f'Input {[-1.5,-1,-.5,0][h]:g}s | FRONT shown',fontsize=9)
        for h,t in enumerate((1,2,3,5)):
            gt=row['full_future'][h];classes=row['full_category'][h];pose=row['future_poses'][h]
            ax=fig.add_subplot(grid[1,h]);draw(ax,gt,classes,pose);ax.set_title(f'True future GT | +{t}s',fontsize=10)
            if h==0:ax.set_ylabel('Forward x (m)')
            keep=pred['score'][:,h]>=threshold;boxes=pred['boxes'][keep,h];category=pred['category'][keep]
            target=rasterize(gt,classes,pose,np.ones(len(gt),bool)).any(0)
            occupied=rasterize(boxes,category,pose,np.ones(len(boxes),bool)).any(0)
            iou=float((occupied&target).sum()/max((occupied|target).sum(),1))
            ax=fig.add_subplot(grid[2,h]);draw(ax,boxes,category,pose);ax.set_title(f'Visual object-latent WM | +{t}s\nIoU={iou:.3f}',fontsize=10);ax.set_xlabel('Left y (m)')
            if h==0:ax.set_ylabel('Forward x (m)')
        fig.suptitle(f"Shared BEV -> object-query adapter -> pretrained latent WM\n{row['scene']} | 5 cameras used; only FRONT shown above",fontsize=12)
        fig.savefig(figures/f'scene_{number:02d}.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for name,r in results.items():
        curve=json.loads((root/'runs'/name/'curve.json').read_text())
        axes[0].plot([x['step'] for x in curve],[max(x['development'][t]['mean_iou'] for t in x['development']) for x in curve],label=name.replace('aligned_queries_',''))
        axes[1].plot([1,2,3,5],[r['holdout']['horizons'][str(h)]['iou'] for h in (1,2,3,5)],'-o',label=name.replace('aligned_queries_',''))
    axes[0].axvline(1000,color='grey',linestyle='--',label='WM unfreezes')
    axes[0].set(xlabel='Updates',ylabel='Development full-population IoU',title='Correct reference + visible history')
    axes[1].plot([1,2,3,5],[results[selected]['holdout']['same_query_cv'][str(h)]['iou'] for h in (1,2,3,5)],'--o',label='Same-query / same-gate CV')
    axes[1].set(xlabel='Forecast horizon (s)',ylabel='Held-out footprint IoU',title='8 held-out scenes; not voxel IoU or RFS',xticks=[1,2,3,5])
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(root/'training_summary.png',dpi=180);fig.savefig(root/'training_summary.pdf');plt.close(fig)
    summary=dict(selected=selected,results={n:dict(step=r['training_selection']['selected_step'],
        development=r['training_selection']['development_best'],holdout_mean_iou=r['holdout']['mean_iou'],
        same_query_cv=r['holdout']['same_query_cv_mean_iou']) for n,r in results.items()},
        note='Pipeline trained, but high predictive accuracy and RFS gain not established. Historical box-route reference used different training data/budget.')
    atomic_json(root/'summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
