"""Uniform GT-speed groups for stage2 teacher/student motion diagnostics, no WM."""
import json
import numpy as np
import torch
from .stages import OUT
from .stages_native import GeometryProbe
from .stages_temporal import load_probe
from .stages_association import PastData,HistoryAttention
from ..object_metrics import atomic_json

@torch.inference_mode()
def main():
    torch.set_num_threads(4);device='cuda:0';_,codec,probe=load_probe(device);data=PastData('development',codec,probe,device)
    modules={'same_slot':None};probes={'same_slot':probe}
    for name in ['stage2_association','stage2_association_identity','stage2_association_joint']:
        saved=torch.load(OUT/name/'best.pt',map_location=device,weights_only=True);m=HistoryAttention(initialize=False).to(device).eval();m.load_state_dict(saved['association']);modules[name]=m
        if saved.get('probe') is not None:
            own=GeometryProbe().to(device).eval();own.load_state_dict(saved['probe']);probes[name]=own
        else:probes[name]=probe
    reports={name:{tag:dict(count=0,correct=0,teacher_delta=[],predicted_delta=[],center_error=[]) for tag in ['dynamic','static','intermediate']} for name in modules}
    for i,row in enumerate(data.rows):
        zs=data.get(i)
        for h,pair in enumerate(data.pairs[i]):
            if not pair['current']:continue
            a=torch.tensor(pair['current'],device=device);b=torch.tensor(pair['past'],device=device);gi=torch.tensor(pair['gt'],device=device)
            current=zs[3][0,a];teacher=zs[h][0,b];truth=row['targets'][h]['current'][gi.cpu()].to(device);gt=row['targets'][h]['current'].to(device)
            dt=(row['targets'][3]['record']['timestamp']-row['targets'][h]['record']['timestamp'])/1e6
            tags=[]
            for j,identifier in enumerate(pair['ids']):
                now=int(np.flatnonzero(row['targets'][3]['ids']==identifier)[0]);speed=float((row['targets'][3]['current'][now,:2]-truth[j,:2].cpu()).norm())/dt
                tags.append('dynamic' if speed>1 else 'static' if speed<.25 else 'intermediate')
            for name,module in modules.items():
                z=zs[h] if module is None else module(zs[3],zs[h]);boxes,_,_=probes[name](z);pred=z[0,a];xy=boxes[0,a,:2];error=(xy-truth[:,:2]).norm(dim=-1)
                correct=(torch.cdist(xy,gt[:,:2]).argmin(-1)==gi)&(error<2)
                for j,tag in enumerate(tags):
                    r=reports[name][tag];r['count']+=1;r['correct']+=int(correct[j]);r['teacher_delta'].append(float((teacher[j]-current[j]).square().mean().sqrt()));r['predicted_delta'].append(float((pred[j]-current[j]).square().mean().sqrt()));r['center_error'].append(float(error[j]))
    result={name:{tag:dict(count=r['count'],identity_correct=r['correct'],identity_accuracy=r['correct']/max(r['count'],1),teacher_delta_rms=float(np.mean(r['teacher_delta'])) if r['count'] else None,predicted_delta_rms=float(np.mean(r['predicted_delta'])) if r['count'] else None,center_error_m=float(np.mean(r['center_error'])) if r['count'] else None) for tag,r in group.items()} for name,group in reports.items()}
    atomic_json(OUT/'stage2_motion_audit.json',dict(results=result,group_rule='GT center displacement / measured timestamp delta; dynamic>1m/s, static<.25m/s. Diagnostic GT pairing only; no GT velocity fed to models.',scope='Past reconstruction only; predicted token means object-attention historical extraction, NOT WM future prediction. Each candidate uses its own geometry readout; fixed GT-pairing population remains shared.'))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
