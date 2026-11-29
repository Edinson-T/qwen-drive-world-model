"""Separate attention correspondence errors from geometry readout of mixed tokens."""
import json
import numpy as np
import torch
from .stages import OUT
from .stages_temporal import load_probe
from .stages_association import PastData,HistoryAttention
from ..object_metrics import atomic_json

@torch.inference_mode()
def main():
    torch.set_num_threads(4);device='cuda:0';_,codec,probe=load_probe(device);data=PastData('development',codec,probe,device);report={}
    for run in ('stage2_association','stage2_association_identity'):
        saved=torch.load(OUT/run/'best.pt',map_location=device,weights_only=True);model=HistoryAttention(initialize=False).to(device).eval();model.load_state_dict(saved['association'])
        result=dict(total=0,argmax_correct=0,reference_average_correct=0,decoded_correct=0);mass=[];reference_error=[];decoded_error=[]
        for i,row in enumerate(data.rows):
            zs=data.get(i)
            for h,pair in enumerate(data.pairs[i]):
                if not pair['current']:continue
                z,weights=model(zs[3],zs[h],return_weights=True);boxes,_,_=probe(z);past_boxes,_,_=probe(zs[h])
                a=torch.tensor(pair['current'],device=device);gt=row['targets'][h]['current'].to(device);gi=torch.tensor(pair['gt'],device=device);truth=gt[gi]
                probability=weights.mean(1)[0,a];probability/=probability.sum(-1,keepdim=True)
                chosen=past_boxes[0,probability.argmax(-1),:2];reference=probability@(zs[h][0,:,-2:]*51.2);decoded=boxes[0,a,:2]
                distance=torch.cdist(past_boxes[0,:,:2],gt[:,:2]);identity=distance.argmin(-1);near=distance.min(-1).values<2
                positive=(identity[None]==gi[:,None])&near[None];mass.extend((probability*positive).sum(-1).cpu().tolist())
                for name,pred in [('argmax',chosen),('reference_average',reference),('decoded',decoded)]:
                    good=(torch.cdist(pred,gt[:,:2]).argmin(-1)==gi)&((pred-truth[:,:2]).norm(dim=-1)<2);result[name+'_correct']+=int(good.sum())
                reference_error.extend((reference-truth[:,:2]).norm(dim=-1).cpu().tolist());decoded_error.extend((decoded-truth[:,:2]).norm(dim=-1).cpu().tolist());result['total']+=len(a)
        report[run]=dict(**result,correct_object_attention_mass=float(np.mean(mass)),reference_error_m=float(np.mean(reference_error)),decoded_error_m=float(np.mean(decoded_error)))
    atomic_json(OUT/'stage2_attention_error_split.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
