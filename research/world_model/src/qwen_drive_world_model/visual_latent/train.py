"""Matched B/C training with fixed visual teachers and auxiliary label supervision."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from qwen_drive_perception_finetune.data import visibility
from .data import Dataset
from .model import VisualLatentWM
from .metrics import Metrics
from ..bev_object_adapter.train import geometry
from ..object_metrics import atomic_json

def losses(model,out,row):
    current=out['current'][0];logits=out['category_logits'][0];gt=row['current'];device=current.device
    # Visibility defines which unmatched queries have reliable background labels.
    xyz=torch.cat((current[:,:2],torch.zeros_like(current[:,:1])),1).detach().cpu().numpy()
    vis=visibility(xyz,**dict(projections=row['calibration']['projections'],image_shapes=row['calibration']['image_shapes'],valid_pixels=row['calibration']['valid_pixels']))
    labels=torch.full((len(current),),-100,device=device,dtype=torch.long);labels[torch.tensor(vis,device=device)]=3
    if len(row['ignored_current']):
        ignored=row['ignored_current'];d=torch.cdist(current[:,:2].detach(),ignored[:,:2]);labels[(d<(ignored[:,2:4].norm(dim=-1)/2+2)[None]).any(1)]=-100
    # Matching is training-only; global cost can match beyond a local correction radius.
    if len(gt):
        cost=torch.cdist(current[:,:2]/10,gt[:,:2]/10,p=1)+.25*torch.cdist(current[:,2:4].log(),gt[:,2:4].log(),p=1)-.5*logits.softmax(-1)[:,row['category']]
        a,b=linear_sum_assignment(cost.detach().cpu().numpy());a=torch.as_tensor(a,device=device);b=torch.as_tensor(b,device=device);labels[a]=row['category'][b]
    else:a=b=torch.zeros(0,device=device,dtype=torch.long)
    cls=F.cross_entropy(logits,labels,weight=logits.new_tensor([1,1,1,.2]),ignore_index=-100) if (labels>=0).any() else logits.sum()*0
    presence_target=torch.zeros_like(out['presence'][0]);presence_mask=(labels>=0)[:,None].expand(-1,8).clone()
    if len(a):presence_target[a]=row['teacher_mask'][b].float();presence_mask[a]=True
    presence=F.binary_cross_entropy_with_logits(out['presence'][0][presence_mask],presence_target[presence_mask]) if presence_mask.any() else logits.sum()*0
    geo=latent=logits.sum()*0
    if len(a):
        mask=row['teacher_mask'][b];boxes=torch.cat((out['history'][0,a],out['future'][0,a]),1);truth=torch.cat((row['history'][b],row['future'][b]),1)
        geo=(geometry(boxes,truth)*mask).sum()/mask.sum().clamp_min(1)
        # Fixed population calibration preserves raw feature amplitude; no per-vector LN.
        predicted=torch.cat((out['history_latent'][0,a],out['future_latent'][0,a]),1)
        e=F.smooth_l1_loss(predicted,row['teacher'][b],reduction='none').mean(-1)
        weights=row['visual_mask'][b].float()*e.new_tensor([.25,.25,.25,.25,1,1,1,1])[None]
        latent=(e*weights).sum()/weights.sum().clamp_min(1)
    total=latent+geo+cls+.2*presence
    return total,{k:float(v.detach()) for k,v in dict(latent=latent,geometry=geo,classification=cls,presence=presence).items()}

@torch.inference_mode()
def evaluate(model,data,indices,thresholds=(.15,.3,.5),save=None):
    model.eval();stats={str(t):Metrics() for t in thresholds};pred_std=[];target_std=[];temporal_std=[];target_temporal_std=[];identity=[0,0];times=[]
    for index in indices:
        row=data.get(index);torch.cuda.synchronize();start=time.perf_counter();out=model(row['feature'][None]);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
        p=out['category_logits'][0].softmax(-1);score,category=p[:,:3].max(-1);presence=out['presence'][0].sigmoid()
        obj=dict(current=out['current'][0].cpu().numpy(),category=category.cpu().numpy(),current_score=(score*presence[:,3]).cpu().numpy(),
            future=out['future'][0].cpu().numpy(),score=(score[:,None]*presence[:,4:]).cpu().numpy(),history=out['history'][0].cpu().numpy())
        for threshold,m in stats.items():m.update(row,obj,float(threshold))
        pred_std.append(out['future_latent'][0].flatten(0,1).cpu());target_std.append(row['teacher'][:,4:][row['visual_mask'][:,4:]].cpu())
        temporal_std.append(float(out['future_latent'][0].std(1).mean()))
        valid_all=row['visual_mask'][:,4:].all(1)
        if valid_all.any():target_temporal_std.append(float(row['teacher'][valid_all,4:].std(1).mean()))
        from .metrics import matching
        qi,gi=matching(obj['current'],obj['category'],row['current'].cpu().numpy(),row['category'].cpu().numpy())
        for h in range(3):
            valid=row['history_mask'][gi,h].cpu().numpy()
            if valid.any():
                pred=out['history'][0,qi[valid],h,:2];gt=row['history'][:,h,:2]
                distance=torch.cdist(pred,gt).masked_fill(~row['history_mask'][:,h][None],float('inf'))
                identity[0]+=int((distance.argmin(1)==torch.as_tensor(gi[valid],device=gt.device)).sum());identity[1]+=int(valid.sum())
        if save:
            save.mkdir(exist_ok=True);np.savez_compressed(save/(row['window']+'.npz'),**obj)
    predicted=torch.cat(pred_std);target=torch.cat(target_std)
    result={t:m.result() for t,m in stats.items()}
    for r in result.values():r.update(predicted_channel_std_mean=float(predicted.std(0).mean()),teacher_channel_std_mean=float(target.std(0).mean()),predicted_effective_rank=float(torch.linalg.svdvals(predicted-predicted.mean(0)).sum().square()/torch.linalg.svdvals(predicted-predicted.mean(0)).square().sum().clamp_min(1e-6)),
        predicted_temporal_std_mean=float(np.mean(temporal_std)),teacher_temporal_std_mean=float(np.mean(target_temporal_std)) if target_temporal_std else None,temporal_identity_consistency=float(identity[0]/max(identity[1],1)),latency_ms_median=float(np.median(times[1:] or times)),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/visual_latent'));p.add_argument('--spatial-teacher',action='store_true');p.add_argument('--mode',choices=['B','C'],required=True);p.add_argument('--steps',type=int,default=3000);p.add_argument('--seed',type=int,default=43);p.add_argument('--device',default='cuda:0');p.add_argument('--eval-every',type=int,default=250);p.add_argument('--run-name')
    args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    codec=torch.load(args.root/'feature_codecs.pt',weights_only=True)[args.mode];data=Dataset(args.root,codec,args.device,spatial_teacher=args.spatial_teacher)
    groups={s:[i for i,r in enumerate(data.rows) if r['split']==s] for s in ('train','development','holdout')}
    output=args.root/'runs'/(args.run_name or args.mode+'_seed'+str(args.seed));output.mkdir(parents=True,exist_ok=False)
    model=VisualLatentWM(codec).to(args.device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    atomic_json(output/'protocol.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},windows={k:len(v) for k,v in groups.items()},
        architecture='192 recurrent per-frame object slots; 40x40 context + full200x200 local cross-attention; 128D; temporal encoder2/causal decoder2, heads4, spatial scene attention; no geometry inputs or CV',
        teacher='Frozen original QD, GT ROI sampling for labels only. Fixed B PCA feature AE or C random visual projection. No future features enter forward.',
        loss='Future visual SmoothL1 plus quarter-weight history representation; auxiliary geometry + class CE + .2 presence BCE; valid GT masks; no per-vector LayerNorm loss',
        budget='Same seed, data, 3000 updates, batch1, AdamW1e-4; single streaming train-only codec fit; no hyperparameter search',selection='Development future mean IoU only, thresholds .15/.3/.5; held-out evaluated once after selection'))
    best=-1.;curve=[];start=time.perf_counter()
    for step in range(1,args.steps+1):
        row=data.get(int(rng.choice(groups['train'])));model.train();out=model(row['feature'][None]);loss,terms=losses(model,out,row)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        if step==1:
            assert model.wm.output.weight.grad is not None and float(model.encoder.local_attention.in_proj_weight.grad.abs().sum())>0
        if step%args.eval_every==0 or step==args.steps:
            dev=evaluate(model,data,groups['development']);threshold=max(dev,key=lambda k:dev[k]['mean_future_iou']);value=dev[threshold]['mean_future_iou']
            trace=dict(step=step,loss=float(loss.detach()),terms=terms,development=dev,elapsed=time.perf_counter()-start);curve.append(trace);atomic_json(output/'curve.json',curve)
            print(json.dumps(dict(step=step,loss=trace['loss'],dev=value,threshold=threshold,seconds=trace['elapsed'])),flush=True)
            if value>best:
                best=value;torch.save(dict(model=model.state_dict(),codec=codec,step=step,threshold=float(threshold),mode=args.mode,seed=args.seed,spatial_teacher=args.spatial_teacher,development=dev[threshold]),output/'best.pt')
    saved=torch.load(output/'best.pt',map_location=args.device,weights_only=True);model.load_state_dict(saved['model'])
    torch.cuda.reset_peak_memory_stats();hold=evaluate(model,data,groups['holdout'],(saved['threshold'],),output/'predictions')[str(saved['threshold'])]
    atomic_json(output/'metrics.json',dict(step=saved['step'],threshold=saved['threshold'],development=saved['development'],holdout=hold,seconds=time.perf_counter()-start,scope='Frozen image/BEV cache, not shared encoder fine-tuning; no RFS claims'))
    print('Complete',args.mode,hold['mean_future_iou'],flush=True)
if __name__=='__main__':main()
