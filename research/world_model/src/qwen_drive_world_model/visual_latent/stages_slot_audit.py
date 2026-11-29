"""Do not confuse Hungarian query-index equality with actual object identity."""
import json
import numpy as np
import torch
from .stages import OUT
from .stages_temporal import load_probe
from .stages_association import PastData
from ..object_metrics import atomic_json

@torch.inference_mode()
def main():
    torch.set_num_threads(4);device='cuda:0';_,codec,probe=load_probe(device);data=PastData('development',codec,probe,device)
    same=correct=total=0;errors=[];dynamic=[0,0];static=[0,0]
    for i,row in enumerate(data.rows):
        zs=data.get(i)
        for h,pair in enumerate(data.pairs[i]):
            if not pair['current']:continue
            a=torch.tensor(pair['current'],device=device);gi=torch.tensor(pair['gt'],device=device)
            boxes,_,_=probe(zs[h]);pred=boxes[0,a,:2];gt=row['targets'][h]['current'].to(device);truth=gt[gi]
            good=(torch.cdist(pred,gt[:,:2]).argmin(-1)==gi)&((pred-truth[:,:2]).norm(dim=-1)<2)
            correct+=int(good.sum());same+=int((np.asarray(pair['current'])==np.asarray(pair['past'])).sum());total+=len(a);errors.extend((pred-truth[:,:2]).norm(dim=-1).cpu().tolist())
            for j,identifier in enumerate(pair['ids']):
                k=int(np.flatnonzero(row['targets'][3]['ids']==identifier)[0]);d=float((row['targets'][3]['current'][k,:2]-truth[j,:2].cpu()).norm())
                group=dynamic if d>1 else static if d<.25 else None
                if group is not None:group[0]+=int(good[j]);group[1]+=1
    result=dict(pairs=total,hungarian_exact_query_index_equality=same/max(total,1),actual_same_slot_identity_within2m=correct/max(total,1),center_error_m=float(np.mean(errors)),dynamic=dict(correct=dynamic[0],pairs=dynamic[1]),static=dict(correct=static[0],pairs=static[1]),
        interpretation='Exact Hungarian index equality is not identity accuracy: duplicate native queries can cover the same object. Actual same-slot errors use GT identity and center<2m without reassigning predictions.')
    atomic_json(OUT/'stage2_slot_identity_audit.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
