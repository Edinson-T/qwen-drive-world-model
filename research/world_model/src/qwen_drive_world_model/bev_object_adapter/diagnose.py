"""Development-only decomposition of visual query geometry, filtering and motion."""
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from .data import load_data
from .inference import BEVObjectWorldModel
from ..object_metrics import atomic_json

@torch.inference_mode()
def main():
    torch.set_num_threads(4);root=Path('outputs/world_model/bev_object_adapter')
    api=BEVObjectWorldModel(root/'runs/active_seed44/best.pt','cuda:0')
    rows=load_data(root,'cuda:0',splits={'development'})
    totals={};scenes=[]
    for row in rows:
        out=api.model(row['feature'][None]);current=out['current'][0].cpu().numpy();gt=row['current'].cpu().numpy()
        probability=out['category_logits'][0].softmax(-1);score=probability[:,:3].max(-1).values.cpu().numpy()
        record={'scene':row['scene'],'gt':len(gt)}
        for name,keep in [('all',np.ones(len(current),bool)),('score015',score>=.15),('score050',score>=.5)]:
            boxes=current[keep];distance=np.linalg.norm(boxes[:,None,:2]-gt[None,:,:2],axis=-1)
            qi,ti=linear_sum_assignment(distance) if distance.size else (np.array([],int),np.array([],int))
            hits=(distance[qi,ti]<2) if distance.size else np.zeros(0,bool)
            values=dict(predictions=len(boxes),gt=len(gt),matches2m=int(hits.sum()))
            totals.setdefault(name,dict(predictions=0,gt=0,matches2m=0))
            for k,v in values.items():totals[name][k]+=v
            record[name]=values
        distance=np.linalg.norm(current[:,None,:2]-gt[None,:,:2],axis=-1)
        qi,ti=linear_sum_assignment(distance)
        ok=distance[qi,ti]<2;qi=qi[ok];ti=ti[ok]
        for h,t in enumerate((1,2,3,5)):
            valid=row['future_mask'][ti,h].cpu().numpy();prediction=out['future'][0,qi,h,:2].cpu().numpy()
            target=row['future'][ti,h,:2].cpu().numpy()
            record[f'paired_center_error_{t}s']=float(np.linalg.norm(prediction[valid]-target[valid],axis=-1).mean()) if valid.any() else None
        scenes.append(record)
    for values in totals.values():
        p=values['matches2m']/max(values['predictions'],1);r=values['matches2m']/max(values['gt'],1)
        values.update(precision2m=p,recall2m=r,f1_2m=2*p*r/max(p+r,1e-9))
    result=dict(split='development only; class-agnostic one-to-one center matching',totals=totals,scenes=scenes,
        note='All-query matches are oracle diagnostics, not deployment scores. Current scores omit future-presence gates.')
    atomic_json(root/'development_diagnosis.json',result);print(totals,flush=True)
if __name__=='__main__':main()
