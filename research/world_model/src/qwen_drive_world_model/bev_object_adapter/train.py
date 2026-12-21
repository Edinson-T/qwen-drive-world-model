"""Align visual queries to Motion latents, then fine-tune future-latent prediction."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from .data import load_data
from qwen_drive_perception_finetune.data import visibility
from .model import VisualObjectWM
from ..object_latent_motion import box_state
from ..object_metrics import atomic_json,rasterize


def geometry(pred,target):
    scale=target[...,2:4].clamp_min(1.)
    center=F.smooth_l1_loss(pred[...,:2]/scale,target[...,:2]/scale,reduction='none').mean(-1)
    size=F.smooth_l1_loss(pred[...,2:4].clamp_min(.1).log(),target[...,2:4].clamp_min(.1).log(),reduction='none').mean(-1)*.25
    angle=(1-(2*(pred[...,4]-target[...,4])).cos())*.25
    return center+size+angle


def loss_terms(model,out,rows,joint):
    losses=[];details=[]
    for b,row in enumerate(rows):
        current=out['current'][b];logits=out['category_logits'][b];gt=row['current']
        if model.proposal_init:
            calibrated=row['calibration']
            visible=visibility(out['reference_xyz'][b].detach().cpu().numpy(),calibrated['projections'],calibrated['image_shapes'],calibrated['valid_pixels'])
            ids=torch.as_tensor(np.flatnonzero(visible),device=current.device)
        else:ids=torch.where(row['query_visible'])[0]
        labels=torch.full((model.queries,),-100,device=current.device,dtype=torch.long)
        labels[ids]=3
        if len(row['ignored_current']):
            ignored=row['ignored_current']
            positions=out['reference_xyz'][b,:,:2].detach() if model.proposal_init else model.anchors
            distance=torch.cdist(positions,ignored[:,:2])
            labels[(distance<(ignored[:,2:4].norm(dim=1)/2+2)[None]).any(1)]=-100
        if len(gt) and len(ids):
            cost=torch.cdist(current[ids,:2]/10,gt[:,:2]/10,p=1)
            cost+=.5*torch.cdist(current[ids,2:4].log(),gt[:,2:4].log(),p=1)
            cost-=logits[ids].softmax(-1)[:,row['category']]
            qi,ti=linear_sum_assignment(cost.detach().cpu().numpy())
            qi=ids[torch.as_tensor(qi,device=current.device)];ti=torch.as_tensor(ti,device=current.device)
            labels[qi]=row['category'][ti]
        else:qi=ids[:0];ti=ids[:0]
        if (labels>=0).any():
            if getattr(model,'class_loss','ce')=='focal':
                keep=labels>=0;target=labels[keep]
                ce=F.cross_entropy(logits[keep],target,reduction='none')
                pt=logits[keep].softmax(-1).gather(1,target[:,None]).squeeze(1)
                weights=torch.where(target==3,.2,1.)
                cls=(ce*(1-pt).square()*weights).sum()/max(len(qi),1)
            else:
                cls=F.cross_entropy(logits,labels,weight=logits.new_tensor([1,1,1,.2]),ignore_index=-100,
                    reduction='sum' if getattr(model,'classification_normalization','queries')=='objects' else 'mean')
                if getattr(model,'classification_normalization','queries')=='objects':cls=cls/max(len(qi),1)
        else:cls=logits.sum()*0
        if not len(qi):losses.append(cls);continue
        target_current=gt[ti];valid=row['history_mask'][ti]
        hist_target=row['history'][ti];future_target=row['future'][ti];future_valid=row['future_mask'][ti]
        # Teacher and prediction must share the SAME body-frame origin, scale
        # and heading. GT-current reference would conflict with decoded geometry.
        reference=current[qi].detach()[:,None].expand(-1,4,-1)
        with torch.no_grad():
            z_history=model.ae.encoder(box_state(hist_target,reference))
            z_future=model.ae.encoder(box_state(future_target,reference))
        z_error=F.smooth_l1_loss(F.layer_norm(out['history_latent'][b,qi],(16,)),F.layer_norm(z_history,(16,)),reduction='none').mean(-1)
        z_hist=(z_error*valid).sum()/valid.sum().clamp_min(1)
        current_loss=geometry(current[qi],target_current).mean()
        history_loss=(geometry(out['history_boxes'][b,qi],hist_target)*valid).sum()/valid.sum().clamp_min(1)
        mask_loss=F.binary_cross_entropy_with_logits(out['history_valid'][b,qi],valid.float())
        future_loss=(geometry(out['future'][b,qi],future_target)*future_valid).sum()/future_valid.sum().clamp_min(1)
        z_error=F.smooth_l1_loss(F.layer_norm(out['future_latent'][b,qi],(16,)),F.layer_norm(z_future,(16,)),reduction='none').mean(-1)
        z_future_loss=(z_error*future_valid).sum()/future_valid.sum().clamp_min(1)
        loss=cls+2*current_loss+history_loss+.5*z_hist+.1*mask_loss
        if joint:loss=loss+future_loss+.5*z_future_loss
        losses.append(loss)
        details.append(dict(classification=float(cls.detach()),current_geometry=float(current_loss.detach()),history_geometry=float(history_loss.detach()),history_latent=float(z_hist.detach()),future_geometry=float(future_loss.detach()),future_latent=float(z_future_loss.detach())))
    return torch.stack(losses).mean(),details


@torch.inference_mode()
def evaluate(model,rows,thresholds=(.15,.3,.5),predictions=False):
    model.eval();counts=np.zeros((len(thresholds),4,3),np.int64);cv_counts=np.zeros_like(counts);per_scene={str(t):{} for t in thresholds};cv_scene={str(t):{} for t in thresholds};outputs=[]
    for row in rows:
        out=model(row['feature'][None]);probs=out['category_logits'][0].softmax(-1)
        score,category=probs[:,:3].max(-1)
        score=(score[:,None]*out['future_presence'][0].sigmoid()).cpu().numpy()
        category=category.cpu().numpy();boxes=out['future'][0].cpu().numpy();cv=out['history_cv'][0].cpu().numpy()
        if predictions:outputs.append(dict(scene=row['scene'],boxes=boxes,score=score,category=category,current=out['current'][0].cpu().numpy(),history_cv=cv))
        for k,threshold in enumerate(thresholds):
            scene_counts=[];baseline_counts=[]
            for h in range(4):
                truth=row['full_future'][h];labels=row['full_category'][h];pose=row['future_poses'][h]
                target=rasterize(truth,labels,pose,np.ones(len(truth),bool)).any(0)
                pred=rasterize(boxes[:,h],category,pose,score[:,h]>=threshold).any(0)
                n=np.array([(pred&target).sum(),(pred&~target).sum(),(~pred&target).sum()]);counts[k,h]+=n;scene_counts.append(n.tolist())
                baseline=rasterize(cv[:,h],category,pose,score[:,h]>=threshold).any(0)
                n=np.array([(baseline&target).sum(),(baseline&~target).sum(),(~baseline&target).sum()]);cv_counts[k,h]+=n;baseline_counts.append(n.tolist())
            per_scene[str(threshold)][row['scene']]=scene_counts
            cv_scene[str(threshold)][row['scene']]=baseline_counts
    result={str(t):dict(mean_iou=float((counts[k,:,0]/counts[k].sum(-1).clip(1)).mean()),
        horizons={str(h):dict(iou=float(counts[k,j,0]/max(counts[k,j].sum(),1)),counts=counts[k,j].tolist()) for j,h in enumerate((1,2,3,5))},
        per_scene_counts=per_scene[str(t)],same_query_cv_mean_iou=float((cv_counts[k,:,0]/cv_counts[k].sum(-1).clip(1)).mean()),
        same_query_cv={str(h):dict(iou=float(cv_counts[k,j,0]/max(cv_counts[k,j].sum(),1)),counts=cv_counts[k,j].tolist()) for j,h in enumerate((1,2,3,5))},same_query_cv_scene_counts=cv_scene[str(t)]) for k,t in enumerate(thresholds)}
    return (result,outputs) if predictions else result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/bev_object_adapter'))
    p.add_argument('--resume',type=Path);p.add_argument('--classification-normalization',choices=['queries','objects'],default='queries')
    p.add_argument('--adapter-lr',type=float,default=1e-4);p.add_argument('--wm-lr',type=float,default=1e-5)
    p.add_argument('--checkpoint',type=Path,default=Path('outputs/world_model/transformer_latent_multi_horizon/best.pt'))
    p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=43)
    p.add_argument('--warm-steps',type=int,default=1000);p.add_argument('--joint-steps',type=int,default=1500)
    p.add_argument('--class-loss',choices=['ce','focal'],default='ce');p.add_argument('--proposal-init',action='store_true');p.add_argument('--run-name');p.add_argument('--eval-every',type=int,default=100);p.add_argument('--batch-size',type=int,default=2)
    args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    rows=load_data(args.root,args.device);groups={s:[r for r in rows if r['split']==s] for s in ('train','development','holdout')}
    name=args.run_name or f'seed{args.seed}'
    if name in ('.','..') or Path(name).name!=name:raise ValueError('Invalid run name')
    output=args.root/'runs'/name;output.mkdir(parents=True,exist_ok=False)
    model=VisualObjectWM(args.checkpoint,proposal_init=args.proposal_init).to(args.device)
    if args.resume:
        saved_resume=torch.load(args.resume,map_location=args.device,weights_only=True)
        model.load_state_dict(saved_resume['model'])
    model.class_loss=args.class_loss
    model.classification_normalization=args.classification_normalization
    model.wm.requires_grad_(False)
    optimizer=torch.optim.AdamW([dict(params=[v for n,v in model.named_parameters() if not n.startswith(('wm.','ae.','extractor.'))],lr=args.adapter_lr),
        dict(params=model.wm.parameters(),lr=args.wm_lr)],weight_decay=1e-4)
    atomic_json(output/'protocol.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source='Shared QD BEV before output decoding, four historical feature maps',
        alignment_reference='Detached predicted current query geometry, shared by teacher and decoder',
        history_mask='Past GT states supervised only when camera-visible; future GT physical labels',
        unknown_labels='Current dynamic boxes with zero LiDAR points or invisible metadata ignored, not background',
        forward_inputs='BEV features only; no GT queries, detected boxes, object IDs or future features',
        adapter=f'{model.queries} unfiltered object queries; historical cross-attention and fine current-BEV sampling',
        pretrained='Frozen Motion MLP AE; Motion Transformer frozen in alignment, then fine-tuned at 1e-5',
        supervision='Visible current true boxes, true-ID past/future states, teacher Motion-AE latents',
        selection='Development full-population footprint IoU; predeclared score thresholds .15/.3/.5',
        windows={s:len(r) for s,r in groups.items()},camera_timestamps={s:4*len(r) for s,r in groups.items()},scope='Pilot. Adapter learns its own geometry; not guaranteed perception-free prediction.'))
    best=-1.;curve=[]
    for step in range(1,args.warm_steps+args.joint_steps+1):
        joint=step>args.warm_steps
        if step==args.warm_steps+1:model.wm.requires_grad_(True);model.wm.presence_head.requires_grad_(False)
        model.train()
        if args.proposal_init:model.extractor.eval()
        batch=[groups['train'][i] for i in rng.choice(len(groups['train']),args.batch_size)]
        out=model(torch.stack([r['feature'] for r in batch]));loss,details=loss_terms(model,out,batch,joint)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite adapter loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if step%args.eval_every==0 or step==args.warm_steps+args.joint_steps:
            dev=evaluate(model,groups['development']);threshold=max(dev,key=lambda t:dev[t]['mean_iou']);score=dev[threshold]['mean_iou']
            if score>best:
                best=score;torch.save(dict(model=model.state_dict(),seed=args.seed,step=step,threshold=float(threshold),
                    source_checkpoint=str(args.checkpoint),data_contract='visible history; unknown current labels ignored; teacher and decoder share predicted query reference',queries=model.queries,width=128,proposal_init=args.proposal_init,horizons=[1,2,3,5]),output/'best.pt')
            row=dict(step=step,joint=joint,loss=float(loss.detach()),terms=details,development=dev,best=best)
            curve.append(row);atomic_json(output/'curve.json',curve)
            print(json.dumps(dict(step=step,joint=joint,loss=float(loss.detach()),dev=score,best=best,threshold=threshold)),flush=True)
    saved=torch.load(output/'best.pt',map_location=args.device,weights_only=True);model.load_state_dict(saved['model'])
    holdout,preds=evaluate(model,groups['holdout'],thresholds=(saved['threshold'],),predictions=True)
    for r in preds:
        (output/'predictions').mkdir(exist_ok=True);np.savez_compressed(output/'predictions'/(r['scene']+'.npz'),**r)
    atomic_json(output/'metrics.json',dict(selected_step=saved['step'],threshold=saved['threshold'],development_best=best,
        holdout=holdout[str(saved['threshold'])],note='True future boxes, whole-population footprint IoU. Not official AP/RFS.'))
    print(json.dumps(dict(seed=args.seed,step=saved['step'],metrics=holdout)),flush=True)

if __name__=='__main__':main()
