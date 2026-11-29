"""Conservative final-decoder-branch fine-tuning; frozen VLM/BEV/semantic heads."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

KNOWN = [0,2,4]


class Branches(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.cls=copy.deepcopy(original['cls']).float()
        self.reg=copy.deepcopy(original['reg']).float()
        self.pc_range=original['pc_range']

    def forward(self, sample):
        q=sample['query']
        cls=sample['cls']+(self.cls(q)-sample['initial_cls'])
        delta=self.reg(q)-sample['initial_reg']
        # Infer the exact last-layer reference from cached decoded coordinates.
        # Zero delta is exactly identity, including numeric precision effects.
        box=sample['box'].clone()
        for index,low,high in [(0,self.pc_range[0],self.pc_range[3]),
                                (1,self.pc_range[1],self.pc_range[4]),
                                (4,self.pc_range[2],self.pc_range[5])]:
            normalized=((box[:,index]-low)/(high-low)).clamp(1e-5,1-1e-5)
            reference_logit=torch.logit(normalized)
            baseline_probability=torch.sigmoid(reference_logit)
            shifted=torch.sigmoid(reference_logit+delta[:,index])
            # A stable identity form, without replacing exact cached coordinates.
            box[:,index]=box[:,index]+(shifted-baseline_probability)*(high-low)
        for index in [2,3,5,6,7,8,9]: box[:,index]=box[:,index]+delta[:,index]
        return cls,box


def target_encoding(boxes):
    return torch.stack((boxes[:,0],boxes[:,1],boxes[:,3].clamp_min(.05).log(),
        boxes[:,4].clamp_min(.05).log(),boxes[:,2],boxes[:,5].clamp_min(.05).log(),
        boxes[:,6].sin(),boxes[:,6].cos()),-1)


def supervised(cls,box,s):
    positive=s['positive'].bool().clone()
    xyz=s['boxes'][:,:3]
    positive &= (xyz[:,0].abs()<51.2)&(xyz[:,1].abs()<51.2)&(xyz[:,2]>-5)&(xyz[:,2]<5.4)
    gt=s['boxes'][positive]; labels=s['labels'][positive].long()
    query_visible=s['query_visible'].bool()
    candidate=torch.where(query_visible)[0]
    if not len(gt) or not len(candidate): return cls.sum()*0,dict(positives=len(gt))
    target=target_encoding(gt)
    scale=box.new_tensor([10,10,1,1,3,1,1,1])
    geometry=torch.cdist(box[candidate,:8]/scale,target/scale,p=1)
    cost=geometry.detach()-2*cls[candidate].sigmoid()[:,labels].detach()
    qi,gi=linear_sum_assignment(cost.cpu().numpy())
    qi=candidate[torch.as_tensor(qi,device=box.device)]; gi=torch.as_tensor(gi,device=box.device)
    desired=torch.zeros_like(cls[:,KNOWN])
    for k,label in enumerate(KNOWN): desired[qi,k]=(labels[gi]==label).float()
    valid=query_visible.clone()
    ignored=s['boxes'][~positive]
    if len(ignored):
        # Do not turn unlabeled classes, invisible objects, or out-of-range GT
        # into hard negatives. Conservative radius covers their box extent.
        distance=torch.cdist(box[:,:2].detach(),ignored[:,:2])
        radius=ignored[:,3:5].norm(dim=1)/2+2
        valid &= ~(distance<radius[None]).any(1)
    valid[qi]=True
    p=cls[:,KNOWN].sigmoid()
    bce=F.binary_cross_entropy_with_logits(cls[:,KNOWN],desired,reduction='none')
    pt=p*desired+(1-p)*(1-desired)
    alpha=.25*desired+.75*(1-desired)
    focal=(bce*(1-pt).square()*alpha*valid[:,None]).sum()/max(len(qi),1)
    regression=F.smooth_l1_loss(box[qi,:8]/scale,target[gi]/scale)
    # Velocity labels are deliberately not trained: metadata speed is in world
    # coordinates, whereas QD's predicted velocities are ego-frame.
    return focal+5*regression,dict(positives=len(gt),focal=float(focal.detach()),box=float(regression.detach()))


def replay_loss(cls,box,s):
    # Teacher consistency, not an eight-camera accuracy label.
    target=s['cls'].sigmoid()
    kl=F.binary_cross_entropy_with_logits(cls,target)-F.binary_cross_entropy_with_logits(s['cls'],target)
    scale=box.new_tensor([10,10,1,1,3,1,1,1,10,10])
    confidence=s['cls'].sigmoid().amax(-1)
    reg=(F.smooth_l1_loss(box/scale,s['box']/scale,reduction='none').mean(-1)*confidence).sum()/confidence.sum().clamp_min(1)
    return kl+reg


def load_samples(root,device):
    manifest=json.loads((root/'query_manifest.json').read_text())
    groups={}
    for row in manifest['entries']:
        with np.load(root/'queries'/f"{row['token']}.npz") as z:
            s={k:torch.as_tensor(z[k].copy(),device=device) for k in z.files if k not in ('valid_pixels','projections','image_shapes')}
        groups.setdefault((row['cameras'],row['split']),[]).append(s)
    return groups


@torch.no_grad()
def evaluate(model,samples,base=False):
    tp=fp=fn=0; errors=[]; box_drift=[]; kl=[]
    supervised_losses=[]
    for s in samples:
        cls,box=(s['cls'],s['box']) if base else model(s)
        if 'positive' not in s:
            box_drift.extend((box[:,[0,1]]-s['box'][:,[0,1]]).norm(dim=-1).cpu().tolist())
            kl.append(float(replay_loss(cls,box,s)))
            continue
        supervised_losses.append(float(supervised(cls,box,s)[0]))
        scores,k=cls[:,KNOWN].sigmoid().max(-1)
        predicted_label=torch.tensor(KNOWN,device=cls.device)[k]
        ids=torch.where((scores>=.3)&s['query_visible'].bool())[0]
        ids=ids[scores[ids].argsort(descending=True)[:300]]
        # Ignore prediction neighborhoods around invisible/unsupported GT.
        ignored=s['boxes'][~s['positive'].bool()]
        if len(ignored) and len(ids):
            distance=torch.cdist(box[ids,:2],ignored[:,:2]); radius=ignored[:,3:5].norm(dim=1)/2+2
            ids=ids[~(distance<radius[None]).any(1)]
        keep=s['positive'].bool() & (s['boxes'][:,0].abs()<51.2)&(s['boxes'][:,1].abs()<51.2)
        gt=s['boxes'][keep]; labels=s['labels'][keep]
        matched=0
        for label in KNOWN:
            a=ids[predicted_label[ids]==label]; b=torch.where(labels==label)[0]
            if not len(a) or not len(b): continue
            d=torch.cdist(box[a,:2],gt[b,:2])
            ai,bi=linear_sum_assignment(d.cpu().numpy())
            vals=d[ai,bi]; good=vals<2
            matched+=int(good.sum()); errors.extend(vals[good].cpu().tolist())
        tp+=matched; fp+=len(ids)-matched; fn+=len(gt)-matched
    if supervised_losses:
        return dict(f1_2m=2*tp/max(2*tp+fp+fn,1),precision_2m=tp/max(tp+fp,1),
                    recall_2m=tp/max(tp+fn,1),tp=tp,fp=fp,fn=fn,
                    matched_center_error_m=float(np.mean(errors)) if errors else None,
                    loss=float(np.mean(supervised_losses)),frames=len(samples),score_threshold=.3,
                    metric='Class-matched 2m center F1; diagnostic only, NOT official Waymo mAP or RFS')
    return dict(mean_xy_drift_m=float(np.mean(box_drift)),p95_xy_drift_m=float(np.percentile(box_drift,95)),
                consistency_loss=float(np.mean(kl)),frames=len(samples),metric='Frozen-eight-camera-teacher consistency; NOT ground truth accuracy')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('outputs/perception_finetune'))
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--replay-weight',type=float,default=10.)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--selection',choices=['protected-five','shared-replay-guard'],default='protected-five')
    p.add_argument('--run-name',help='Separate output directory name for a matched-budget experiment')
    args=p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(43); np.random.seed(43)
    original=torch.load(args.output/'branches.pt',weights_only=False,map_location='cpu')
    model=Branches(original).to(args.device)
    assert json.loads((args.output/'manifest.json').read_text())['box_schema_version']==2, 'Rebuild incompatible box-dimension cache'
    groups=load_samples(args.output,args.device)
    with torch.no_grad():
        for samples in groups.values():
            for s in samples:
                s['initial_cls']=model.cls(s['query']).detach()
                s['initial_reg']=model.reg(s['query']).detach()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    if args.run_name and (args.run_name in ('.','..') or Path(args.run_name).name!=args.run_name):
        raise ValueError('run-name must be a single directory name')
    run=args.output/(args.run_name or f'run_lr{args.lr:g}_replay{args.replay_weight:g}_{args.selection}')
    run.mkdir(exist_ok=True)
    results=dict(baseline={f'{cam}_{split}':evaluate(model,samples,base=True) for (cam,split),samples in groups.items()},
                 protocol=vars(args).copy())
    results['protocol']['output']=str(args.output)
    # Select only with development data. Holdout is evaluated once afterwards.
    best=results['baseline']['5_development']['f1_2m']; best_step=0
    torch.save(dict(state_dict=model.state_dict(),pc_range=model.pc_range,step=0,base_checkpoint=original['base_checkpoint'],camera_policy='adapted 5 cameras; ORIGINAL 8 cameras'),run/'best.pt')
    log=[]
    for step in range(1,args.steps+1):
        model.train(); optimizer.zero_grad()
        s=groups[5,'train'][np.random.randint(len(groups[5,'train']))]
        r=groups[8,'train'][np.random.randint(len(groups[8,'train']))]
        loss,parts=supervised(*model(s),s)
        regularizer=replay_loss(*model(r),r)
        objective=loss+args.replay_weight*regularizer
        objective.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
        if step%50==0:
            model.eval()
            dev=evaluate(model,groups[5,'development'])
            replay=evaluate(model,groups[8,'development'])
            # Replay guard applies to a hypothetical shared-head deployment.
            # Actual default deployment bypasses adapted branches for 8 cameras.
            score=dev['f1_2m'] if (args.selection=='protected-five' or replay['mean_xy_drift_m']<.10) else -float('inf')
            row=dict(step=step,train_loss=float(loss.detach()),replay_loss=float(regularizer.detach()),dev=dev,replay_dev=replay)
            log.append(row); print(json.dumps(row),flush=True)
            if score>best:
                best=score; best_step=step
                torch.save(dict(state_dict=model.state_dict(),pc_range=model.pc_range,step=step,
                    base_checkpoint=original['base_checkpoint'],camera_policy='adapted 5 cameras; ORIGINAL 8 cameras',
                    trainable='last detection cls/reg branches only'),run/'best.pt')
            (run/'log.json').write_text(json.dumps(log,indent=2))
    ckpt=run/'best.pt'
    if not ckpt.exists(): raise RuntimeError('No checkpoint passed development replay guard; base remains active')
    model.load_state_dict(torch.load(ckpt,weights_only=False,map_location=args.device)['state_dict'])
    results['selected_step']=best_step
    results['adapted']={f'{cam}_{split}':evaluate(model,samples) for (cam,split),samples in groups.items()}
    results['deployment']='Experimental 5-camera branch only; 8-camera route uses original parameters. No default QD weights overwritten.'
    (run/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
