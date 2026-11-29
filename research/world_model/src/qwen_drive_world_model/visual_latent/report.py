"""Compact bilingual-report data and English input/GT/A/B/C figures."""
import argparse,json,os,shutil
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .data import Dataset
from .metrics import matching,in_roi,footprint
from ..object_metrics import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/visual_latent'));p.add_argument('--suffix',default='_seed43');p.add_argument('--tag',default='');args=p.parse_args();root=args.root
    os.environ.setdefault('MPLCONFIGDIR',str(Path('outputs/world_model/runtime/mpl').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    codecs=torch.load(root/'feature_codecs.pt',weights_only=True);data=Dataset(root,codecs['C'],'cpu');rows=[r for r in data.rows if r['split']=='holdout']
    results={'A':json.loads((root/'diagnostics/baseline_errors.json').read_text())['results']['holdout']}
    for mode in ('B','C'):results[mode]=json.loads((root/f'runs/{mode}{args.suffix}/metrics.json').read_text())['holdout']
    dest=Path('research/world_model/results/visual_latent')/args.tag;dest.mkdir(parents=True,exist_ok=True)
    atomic_json(dest/'comparison.json',dict(results=results,scope='A existing 64-window pretrained baseline; B/C matched 640 training windows, same predictor budget. This does not isolate architecture from A data/budget. P/R class-aware centers<2m inside ROI; box footprints, not volumetric occupancy.'))
    for path in (root/'diagnostics').glob('*.json'):shutil.copy2(path,dest/path.name)
    shutil.copy2(root/'feature_codec_fit.json',dest/'feature_codec_fit.json')
    for mode in ('B','C'):
        for f in ('metrics.json','protocol.json'):shutil.copy2(root/f'runs/{mode}{args.suffix}'/f,dest/f'{mode}_{f}')
    common_counts={mode:np.zeros((4,3),np.int64) for mode in ('A','B','C')};common_total=0
    for row in rows:
        prediction={};matches={};thresholds={}
        gt=row['current'].numpy();gc=row['category'].numpy();gmask=in_roi(gt,np.zeros(3))
        for mode in ('A','B','C'):
            if mode=='A':
                path=Path('outputs/world_model/bev_object_adapter/runs/active_seed44/predictions')/(row['scene']+'.npz');threshold=.5
                with np.load(path) as z:pred={k:z[k] for k in ('current','category','score','boxes')}
                # Current class confidence is needed for consistent current selection.
                baseline_scores=Path('outputs/world_model/visual_latent/diagnostics/current_scores')/(row['scene']+'.npz')
                with np.load(baseline_scores) as z:current_score=z['score']
                pred['future']=pred.pop('boxes')
            else:
                run=root/f'runs/{mode}{args.suffix}';threshold=json.loads((run/'metrics.json').read_text())['threshold']
                with np.load(run/'predictions'/(row['window']+'.npz')) as z:pred={k:z[k] for k in z.files}
                current_score=pred['current_score']
            keep=(current_score>=threshold)&in_roi(pred['current'],np.zeros(3))
            a,b=matching(pred['current'][keep],pred['category'][keep],gt[gmask],gc[gmask])
            matches[mode]={int(j):int(i) for i,j in zip(np.flatnonzero(keep)[a],np.flatnonzero(gmask)[b])};prediction[mode]=pred;thresholds[mode]=threshold
        shared=sorted(set(matches['A'])&set(matches['B'])&set(matches['C']));common_total+=len(shared)
        for mode,pred in prediction.items():
            ids=np.array([matches[mode][j] for j in shared],int);gi=np.array(shared,int)
            for h in range(4):
                valid=row['future_mask'][gi,h].numpy();keep=(pred['score'][ids,h]>=thresholds[mode])&valid
                common_counts[mode][h]+=footprint(pred['future'][ids[keep],h],pred['category'][ids[keep]],row['future'][gi[valid],h].numpy(),gc[gi[valid]],row['future_poses'][h])
    atomic_json(dest/'common_matched.json',dict(current_actors=common_total,results={mode:{str(t):float(c[0]/max(c.sum(),1)) for t,c in zip((1,2,3,5),counts)} for mode,counts in common_counts.items()},note='Intersection of all models current matched objects, fixed before future evaluation; tiny subset, report count.'))
    figures=root/'figures'/args.tag;figures.mkdir(parents=True,exist_ok=True);colors=['#e69f00','#cc79a7','#009e73']
    def draw(ax,boxes,classes,pose):
        c,s=np.cos(pose[2]),np.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
        for box,k in zip(boxes,classes):
            xy=(box[:2]-pose[:2])@rot;dx,dy=box[2:4];yaw=box[4]-pose[2]
            cs,sn=np.cos(yaw),np.sin(yaw);corners=np.array([[dx,dy],[dx,-dy],[-dx,-dy],[-dx,dy]])/2
            corners=corners@np.array([[cs,sn],[-sn,cs]])+xy
            ax.add_patch(Polygon(corners[:,[1,0]],color=colors[int(k)],alpha=.65,lw=.5))
        ax.set(xlim=(15,-15),ylim=(-30,30));ax.set_aspect('equal');ax.grid(alpha=.12);ax.scatter(0,0,c='black',marker='^',s=15);ax.tick_params(labelsize=7)
    for n,i in enumerate(np.linspace(0,len(rows)-1,5).round().astype(int),1):
        row=rows[i];fig=plt.figure(figsize=(14,20),layout='constrained');grid=fig.add_gridspec(5,4,height_ratios=[.65,1.5,1.5,1.5,1.5])
        for h,record in enumerate(row['entry']['history']):
            ax=fig.add_subplot(grid[0,h]);ax.imshow(Image.open(Path(record['path'])/'images/FRONT.jpg'));ax.axis('off');ax.set_title(f'Input {[-1.5,-1,-.5,0][h]:g}s | FRONT shown',fontsize=9)
        for h,t in enumerate((1,2,3,5)):
            pose=row['future_poses'][h];ax=fig.add_subplot(grid[1,h]);draw(ax,row['full_future'][h],row['full_category'][h],pose);ax.set_title(f'True future GT | +{t}s',fontsize=10)
        for j,mode in enumerate(('A','B','C'),2):
            if mode=='A':
                path=Path('outputs/world_model/bev_object_adapter/runs/active_seed44/predictions')/(row['scene']+'.npz');threshold=.5
                with np.load(path) as z:boxes=z['boxes'];score=z['score'];category=z['category']
            else:
                run=root/f'runs/{mode}{args.suffix}';threshold=json.loads((run/'metrics.json').read_text())['threshold']
                with np.load(run/'predictions'/(row['window']+'.npz')) as z:boxes=z['future'];score=z['score'];category=z['category']
            for h,t in enumerate((1,2,3,5)):
                ax=fig.add_subplot(grid[j,h]);keep=score[:,h]>=threshold;draw(ax,boxes[keep,h],category[keep],row['future_poses'][h]);ax.set_title(f'{mode}: '+{'A':'Geometry latent','B':'Visual feature AE','C':'Direct visual tokens'}[mode]+f' | +{t}s',fontsize=9)
                if j==4:ax.set_xlabel('Left y (m)')
                if h==0:ax.set_ylabel('Forward x (m)')
        fig.suptitle(row['scene']+'\nFive cameras used; future images are targets only. Poses used for evaluation coordinates.',fontsize=11)
        fig.savefig(figures/f'comparison_{n:02d}.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for mode,r in results.items():ax.plot([1,2,3,5],[r['future'][str(h)]['iou'] for h in (1,2,3,5)],'-o',label=mode)
    ax.set(xlabel='Forecast horizon (s)',ylabel='Held-out full-population footprint IoU',xticks=[1,2,3,5]);ax.grid(alpha=.2);ax.legend();fig.savefig(figures/'summary.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
