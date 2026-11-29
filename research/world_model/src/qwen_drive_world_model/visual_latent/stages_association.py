"""Stage2: train existing B object-attention on past reconstruction only, never WM."""
import argparse,json
from functools import lru_cache
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .stages import SOURCE,OUT,load_b,current_loss
from .stages_native import frame_rows,eval_probe
from .stages_temporal import window_rows,bank,load_probe,gt_assignment
from ..bev_object_adapter.train import geometry
from ..object_metrics import atomic_json

class HistoryAttention(nn.Module):
    def __init__(self,initialize=True):
        super().__init__();b,_=load_b('cpu');self.attention=b.encoder.local_attention;self.mix=b.encoder.mix;del b
        if initialize:
            d=128
            with torch.no_grad():
                self.attention.in_proj_weight.copy_(torch.eye(d).repeat(3,1));self.attention.in_proj_bias.zero_();self.attention.out_proj.weight.copy_(torch.eye(d));self.attention.out_proj.bias.zero_()
                self.mix[-1].weight.zero_();self.mix[-1].bias.zero_()
    def forward(self,current,past,return_weights=False):
        # Query identity follows current slots. No GT IDs, boxes, velocities or future inputs.
        mask=-torch.cdist(current[0,:,-2:]*51.2,past[0,:,-2:]*51.2).square()/100
        q=F.layer_norm(current,(128,));k=F.layer_norm(past,(128,))
        observed,weights=self.attention(q,k,past,attn_mask=mask,need_weights=return_weights,average_attn_weights=False)
        result=observed+self.mix(observed)
        return (result,weights) if return_weights else result


class PastData:
    def __init__(self,split,codec,probe,device,rows=None):
        self.rows=window_rows(split) if rows is None else rows;self.codec=codec;self.probe=probe;self.device=device
        self.pairs=[]
        for row in self.rows:
            tokens=[bank(row,h,codec,device) for h in range(4)]
            assign=[gt_assignment(probe,z,t) for z,t in zip(tokens,row['targets'][:4])]
            per=[]
            for h in range(3):
                common=sorted(set(assign[3])&set(assign[h]));a=[assign[3][v] for v in common];b=[assign[h][v] for v in common]
                gi=[int(np.flatnonzero(row['targets'][h]['ids']==v)[0]) for v in common]
                per.append(dict(current=a,past=b,gt=gi,ids=common))
            self.pairs.append(per)
    @lru_cache(maxsize=64)
    def cached(self,index):
        row=self.rows[index]
        return [bank(row,h,self.codec,self.device).detach().cpu() for h in range(4)]
    def get(self,index):
        return [z.to(self.device) for z in self.cached(index)]


@torch.inference_mode()
def evaluate(model,data,probe):
    model.eval();hits=total=0;errors=[];dynamic=[];static=[];gt_delta=[]
    for i,row in enumerate(data.rows):
        zs=data.get(i)
        for h,pair in enumerate(data.pairs[i]):
            if not pair['current']:continue
            # Forward all900 slots; GT indexing is evaluation only.
            predicted=model(zs[3],zs[h]);boxes,_,_=probe(predicted)
            a=torch.tensor(pair['current'],device=data.device);gi=torch.tensor(pair['gt'],device=data.device)
            gt=row['targets'][h]['current'].to(data.device);distance=torch.cdist(boxes[0,a,:2],gt[:,:2])
            expected=row['targets'][h]['current'][pair['gt']].to(data.device)
            correct=(distance.argmin(1)==gi)&((boxes[0,a,:2]-expected[:,:2]).norm(dim=-1)<2)
            hits+=int(correct.sum());total+=len(a);errors.extend((boxes[0,a,:2]-expected[:,:2]).norm(dim=-1).cpu().tolist())
            for n,identifier in enumerate(pair['ids']):
                now=int(np.flatnonzero(row['targets'][3]['ids']==identifier)[0]);displacement=float((row['targets'][3]['current'][now,:2]-expected[n,:2].cpu()).norm())
                rms=float((predicted[0,a[n]]-zs[3][0,a[n]]).square().mean().sqrt())
                (dynamic if displacement>1 else static if displacement<.25 else []).append(rms)
                gt_delta.append(displacement)
    return dict(identity_within2m=hits/max(total,1),object_time_pairs=total,center_error_m=float(np.mean(errors)) if errors else None,
        dynamic_latent_delta=float(np.mean(dynamic)) if dynamic else None,static_latent_delta=float(np.mean(static)) if static else None,dynamic_pairs=len(dynamic),static_pairs=len(static),
        rule='Current-slot histories read by learned object attention; no identity input. Identity = correct nearest GT ID AND center error<2m; paired GT masks only for supervision/evaluation.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--joint-geometry',action='store_true');p.add_argument('--resume-association');p.add_argument('--identity-supervision',action='store_true');p.add_argument('--run-name',default='stage2_association');p.add_argument('--steps',type=int,default=3000);p.add_argument('--device',default='cuda:0');args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(43);rng=np.random.default_rng(43)
    state,codec,probe=load_probe(args.device);probe.requires_grad_(False)
    folder=OUT/args.run_name;folder.mkdir(exist_ok=False);train=PastData('train',codec,probe,args.device);dev=PastData('development',codec,probe,args.device)
    model=HistoryAttention().to(args.device)
    if args.resume_association:model.load_state_dict(torch.load(args.resume_association,map_location=args.device,weights_only=True)['association'])
    current_rows=None
    if args.joint_geometry:
        keys={r['entry']['history'][3]['key'] for r in train.rows+dev.rows}
        current_rows={r['window']:r for r in frame_rows(keys)}
        probe.requires_grad_(True)
    parameters=list(model.parameters())+(list(probe.parameters()) if args.joint_geometry else [])
    optimizer=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=1e-4)
    initial=evaluate(model,dev,probe);best=-float('inf');curve=[]
    atomic_json(folder/'protocol.json',dict(stage=2,initial=initial,steps=args.steps,joint_geometry=args.joint_geometry,train_windows=len(train.rows),development_windows=len(dev.rows),
        gate='Development correct-ID + center<2m rate >=.80 on at least10 object-time pairs; aligned teacher geometry >= native geometry probe baseline; no future WM training',
        trainable='Existing B128D local multihead object attention and FFN; native QD, feature AE, GeometryHead frozen',
        identity_supervision=args.identity_supervision,supervision='Past-only token reconstruction and auxiliary past geometry; GT IDs paired only in loss. No manual box tracking as model input.'))
    for step in range(1,args.steps+1):
        i=int(rng.integers(len(train.rows)));h=int(rng.integers(3));pair=train.pairs[i][h]
        if not pair['current']:continue
        zs=train.get(i);a=torch.tensor(pair['current'],device=args.device);b=torch.tensor(pair['past'],device=args.device)
        model.train();answer=model(zs[3][:,a],zs[h],return_weights=args.identity_supervision)
        z,weights=answer if args.identity_supervision else (answer,None)
        boxes,_,_=probe(z);truth=train.rows[i]['targets'][h]['current'][pair['gt']].to(args.device)
        latent=F.smooth_l1_loss(z[0],zs[h][0,b]);geo=geometry(boxes[0],truth).mean()
        loss=latent+geo
        if args.identity_supervision:
            # Multiple native queries can describe one object; do not force an arbitrary query ID.
            with torch.no_grad():
                past_boxes,past_logits,_=probe(zs[h]);distance=torch.cdist(truth[:,:2],past_boxes[0,:,:2])
                gt_category=train.rows[i]['targets'][h]['category'][pair['gt']].to(args.device)
                positive=(distance<2)&(past_logits[0,:,:3].argmax(-1)[None]==gt_category[:,None])
                positive[torch.arange(len(b),device=args.device),b]=True
            probability=weights.mean(1)[0];probability=probability/probability.sum(-1,keepdim=True).clamp_min(1e-6)
            identity=-(probability*positive).sum(-1).clamp_min(1e-6).log().mean()
            loss=geo+identity+.1*latent
        if args.joint_geometry:
            native_current=dict(current_rows[train.rows[i]['entry']['history'][3]['key']])
            for key,value in native_current.items():
                if isinstance(value,torch.Tensor):native_current[key]=value.to(args.device)
            current_objective,_=current_loss(*probe(zs[3]),native_current)
            loss=loss+current_objective
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite association loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1);optimizer.step()
        if step%250==0 or step==args.steps:
            metrics=evaluate(model,dev,probe);value=metrics['identity_within2m']
            if args.joint_geometry:
                keys_dev={r['entry']['history'][3]['key'] for r in dev.rows}
                cur=eval_probe(probe,codec,[r for k,r in current_rows.items() if k in keys_dev],args.device)[str(state['threshold'])]
                metrics['current_iou']=cur['iou']
                if cur['iou']<json.loads((OUT/'stage1_restored/metrics.json').read_text())['development']['iou']:value=-1
            if value>best:
                best=value;torch.save(dict(association=model.state_dict(),probe=probe.state_dict() if args.joint_geometry else None,step=step,development=metrics),folder/'best.pt')
            curve.append(dict(step=step,loss=float(loss.detach()),development=metrics));atomic_json(folder/'curve.json',curve);print(json.dumps(curve[-1]),flush=True)
    saved=torch.load(folder/'best.pt',map_location=args.device,weights_only=True);metrics=saved['development']
    aligned=json.loads((OUT/'stage2_temporal_audit.json').read_text());geometry_baseline=json.loads((OUT/'stage2_geometry/native_baseline.json').read_text());nt=geometry_baseline['threshold']
    passed=best>=.80 and metrics['object_time_pairs']>=10 and aligned['aligned_geometry']['iou']>=aligned['native_aligned_geometry']['iou'] and not args.joint_geometry
    atomic_json(folder/'gate.json',dict(passed=passed,geometry_passed=True,aligned_geometry=aligned['aligned_geometry']['iou'],identity=best,development=metrics,joint_probe_requires_reaudit=args.joint_geometry,next_stage_allowed=3 if passed else None))
    if passed:atomic_json(OUT/'stage2_active.json',dict(directory=str(folder),passed=True,geometry_checkpoint=str(OUT/'stage2_geometry/accepted.pt')))
    print('STAGE2',passed,best,flush=True)
if __name__=='__main__':main()
