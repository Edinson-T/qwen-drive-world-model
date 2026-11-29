"""Gated repairs of existing B. No new WM/AE architecture; no future training in stages1/2."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from qwen_drive_perception_finetune.data import visibility
from .model import VisualLatentWM
from .data import Dataset
from .metrics import footprint,matching,in_roi
from ..bev_object_adapter.train import geometry
from ..bev_object_adapter.proposals import PretrainedQueries
from ..object_metrics import atomic_json

SOURCE=Path('outputs/world_model/visual_latent')
OUT=Path('outputs/world_model/staged_latent')
THRESHOLDS=(.15,.3,.5)


def stage_gate(stage):
    pointer=OUT/f'stage{stage}_active.json'
    path=Path(json.loads(pointer.read_text())['directory'])/'gate.json' if pointer.exists() else OUT/f'stage{stage}'/'gate.json'
    if not path.exists() or not json.loads(path.read_text()).get('passed',False):
        raise RuntimeError(f'Stage {stage} has not passed; downstream execution forbidden')


def encode_current(model,feature,native_memory=None):
    """Exact current-frame branch of existing TemporalObjectEncoder, no WM call."""
    e=model.encoder;b,c,h,w=feature.shape
    if (h,w)!=(200,200):raise ValueError('Native 200x200 BEV is required')
    coarse=F.adaptive_avg_pool2d(feature.float(),(40,40)).flatten(2).transpose(1,2)
    memory=e.codec.encode(coarse)
    coord=(torch.arange(40,device=feature.device)+.5)/40*2-1
    yy,xx=torch.meshgrid(coord,coord,indexing='ij');pos=e.position(torch.stack((xx,yy),-1).reshape(1600,2))
    q=e.query[None].expand(b,-1,-1)+e.position(e.anchors/51.2)[None]
    context=memory+pos[None]
    if native_memory is not None:
        native,reference=native_memory
        # Internal last-layer attention references, not decoded boxes or kinematics.
        context=torch.cat((context,e.norm(e.codec.encode(native))+e.position(reference[...,:2]*2-1)),1)
    q=e.global_attention(q+e.time(q.new_zeros((1,1,1))),context)
    location=e.anchors[None]+51.2*e.offset(q).tanh()
    sample=F.grid_sample(feature.float(),(location[:,:,None]+e.offsets[None,None])/51.2,align_corners=False).permute(0,2,3,1)
    local=e.codec.encode(sample).reshape(b*e.queries,9,e.width)
    observation=e.local_attention(q.reshape(b*e.queries,1,e.width),local,local,need_weights=False)[0].reshape(b,e.queries,e.width)
    q=q+observation;q=q+e.mix(q)
    return e.norm(q)


def readout(model,z):
    boxes=model.decode(z[:,:,None])[:,:,0]
    return boxes,model.category(z),model.presence(z).squeeze(-1)


def current_sample(data,index,device):
    row=dict(data.rows[index]);record=row['entry']['history'][3]
    # Identity native current grid: never resample before QD's decoder.
    feature=torch.as_tensor(np.load(data.root/'features'/(record['key']+'.npy')),device=device)[None]
    for k,v in row.items():
        if isinstance(v,torch.Tensor):row[k]=v.to(device)
    return row,feature


def current_loss(boxes,logits,presence,row):
    box=boxes[0];logit=logits[0];gt=row['current'];cal=row['calibration']
    # A 2D head has no reliable z. Multi-height support avoids a z=0-only false-negative mask.
    xyz=torch.cat((box[:,:2].detach().repeat_interleave(3,0),box.new_tensor([-1.,.5,2.]).repeat(len(box))[:,None]),1)
    vis=visibility(xyz.cpu().numpy(),cal['projections'],cal['image_shapes'],cal['valid_pixels']).reshape(-1,3).any(1)
    labels=torch.full((len(box),),-100,device=box.device,dtype=torch.long);labels[torch.as_tensor(vis,device=box.device)]=3
    if len(row['ignored_current']):
        ignored=row['ignored_current'];d=torch.cdist(box[:,:2].detach(),ignored[:,:2]);labels[(d<(ignored[:,2:4].norm(dim=-1)/2+2)[None]).any(1)]=-100
    if len(gt):
        cost=torch.cdist(box[:,:2]/10,gt[:,:2]/10,p=1)+.25*torch.cdist(box[:,2:4].log(),gt[:,2:4].log(),p=1)-.5*logit.softmax(-1)[:,row['category']]
        a,b=linear_sum_assignment(cost.detach().cpu().numpy());a=torch.as_tensor(a,device=box.device);b=torch.as_tensor(b,device=box.device);labels[a]=row['category'][b]
        geo=geometry(box[a],gt[b]).mean()
    else:a=b=torch.zeros(0,device=box.device,dtype=torch.long);geo=box.sum()*0
    cls=F.cross_entropy(logit,labels,weight=logit.new_tensor([1,1,1,.2]),ignore_index=-100) if (labels>=0).any() else logit.sum()*0
    valid=labels>=0;target=presence.new_zeros(len(box));target[a]=1
    pr=F.binary_cross_entropy_with_logits(presence[0,valid],target[valid]) if valid.any() else presence.sum()*0
    return geo+cls+.2*pr,dict(geometry=float(geo.detach()),classification=float(cls.detach()),presence=float(pr.detach()),matched=len(a))


def current_metrics(records,threshold):
    counts=np.zeros(3,np.int64);objects=np.zeros(3,np.int64);per_scene={};errors=[];all_coverage=[];duplicates=[]
    for row,boxes,score,category in records:
        gt=row['current'].cpu().numpy();gc=row['category'].cpu().numpy();keep=score>=threshold
        c=footprint(boxes[keep],category[keep],gt,gc,np.zeros(3));counts+=c
        p_roi=keep&in_roi(boxes,np.zeros(3));g_roi=in_roi(gt,np.zeros(3));a,b=matching(boxes[p_roi],category[p_roi],gt[g_roi],gc[g_roi])
        objects+=[len(a),int(p_roi.sum())-len(a),int(g_roi.sum())-len(b)]
        if len(a):errors.extend(np.linalg.norm(boxes[p_roi][a,:2]-gt[g_roi][b,:2],axis=-1).tolist())
        per_scene[row['window']]=c.tolist()
        if len(gt):
            dist=np.linalg.norm(boxes[:,None,:2]-gt[None,:,:2],axis=-1)
            all_coverage.append(float((dist.min(0)<2).mean()));hits=(dist<2).sum(0)
            duplicates.append(float(np.maximum(hits-1,0).sum()/max(hits.sum(),1)))
    tp,fp,fn=objects
    return dict(iou=float(counts[0]/max(counts.sum(),1)),precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),counts=counts.tolist(),objects=objects.tolist(),
        center_error_m=float(np.mean(errors)) if errors else None,unfiltered_coverage2m=float(np.mean(all_coverage)) if all_coverage else None,
        redundant_near_gt_hits=float(np.mean(duplicates)) if duplicates else None,per_window_counts=per_scene,threshold=threshold)


@torch.inference_mode()
def evaluate_current(model,data,indices,device,native=False,native_memory=False):
    model.eval();records=[]
    for i in indices:
        row,feature=current_sample(data,i,device)
        if native:
            _,boxes,logits,_=model(feature);boxes=boxes[0];logits=logits[0]
        else:
            z=encode_current(model,feature,load_memory(row,device) if native_memory else None);boxes,logits,_=readout(model,z);boxes=boxes[0];logits=logits[0]
        score,category=logits.softmax(-1)[:,:3].max(-1)
        records.append((row,boxes.cpu().numpy(),score.cpu().numpy(),category.cpu().numpy()))
    return {str(t):current_metrics(records,t) for t in THRESHOLDS}


def load_b(device):
    saved=torch.load(SOURCE/'runs/B_seed43/best.pt',map_location='cpu',weights_only=True)
    model=VisualLatentWM(saved['codec']).to(device);model.load_state_dict(saved['model'])
    return model,saved['codec']


def stage1(args):
    if args.native_memory and not (OUT/'native_memory/protocol.json').exists():raise RuntimeError('Native object feature cache incomplete')
    folder=OUT/args.run_name;folder.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(43);rng=np.random.default_rng(43);model,codec=load_b(args.device);data=Dataset(SOURCE,codec,device=args.device)
    groups={s:[i for i,r in enumerate(data.rows) if r['split']==s] for s in ('train','development','holdout')}
    native=PretrainedQueries().to(args.device).eval()
    native_dev=evaluate_current(native,data,groups['development'],args.device,native=True)
    nt=max(native_dev,key=lambda t:native_dev[t]['iou']);baseline=native_dev[nt]
    native_hold=evaluate_current(native,data,groups['holdout'],args.device,native=True)[nt]
    atomic_json(folder/'native_baseline.json',dict(development=native_dev,selected_threshold=float(nt),holdout=native_hold,
        definition='Native QD full200 BEV + original detection decoder + existing five-camera last-branch adapter; common3-class softmax and same thresholds/ROI for gate. Released sigmoid/topK policy differs and is not labeled official mAP.'))
    del native
    model.wm.requires_grad_(False);initial_wm={k:v.detach().cpu().clone() for k,v in model.wm.state_dict().items()}
    initial=evaluate_current(model,data,groups['development'],args.device,native_memory=args.native_memory)
    trainable=[p for n,p in model.named_parameters() if not n.startswith('wm.')]
    optimizer=torch.optim.AdamW(trainable,lr=1e-4,weight_decay=1e-4)
    atomic_json(folder/'protocol.json',dict(stage=1,source='Existing B_seed43/best.pt; unchanged AE/WM architecture',steps=args.steps,native_memory=args.native_memory,
        data=groups and {s:len(v) for s,v in groups.items()},trainable='Existing ObjectTokenEncoder, geometry/class/presence heads only; QD image/BEV encoder frozen cache',
        perception='Native200 current grid, no warp/downsample before decoder; global40 + native200 local sampling in B',
        loss='Current frame only: geometry + classCE +.2presence; multiheight negative visibility; no future images/latent/prediction loss',
        confidence='Current class probability only; presence calibrated separately, not multiplied into current detection confidence',
        gate=dict(development_iou_at_least=baseline['iou'],threshold_selection='Both models choose from .15/.3/.5 on same development current IoU',holdout='Reported only; never used to pick checkpoints'),
        initial_development=initial))
    best=-1.;curve=[];start=time.perf_counter()
    for step in range(1,args.steps+1):
        model.train();model.wm.eval();row,feature=current_sample(data,int(rng.choice(groups['train'])),args.device)
        z=encode_current(model,feature,load_memory(row,args.device) if args.native_memory else None);loss,parts=current_loss(*readout(model,z),row)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite stage1 loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1);optimizer.step()
        if step%250==0 or step==args.steps:
            dev=evaluate_current(model,data,groups['development'],args.device,native_memory=args.native_memory);t=max(dev,key=lambda t:dev[t]['iou']);score=dev[t]['iou']
            if score>best:
                best=score;torch.save(dict(model=model.state_dict(),codec=codec,step=step,threshold=float(t),stage=1,native_memory=args.native_memory,development=dev[t]),folder/'best.pt')
            curve.append(dict(step=step,loss=float(loss.detach()),terms=parts,development=dev,best=best));atomic_json(folder/'curve.json',curve)
            print(json.dumps(dict(stage=1,step=step,dev=score,best=best,native=baseline['iou'],seconds=time.perf_counter()-start)),flush=True)
    saved=torch.load(folder/'best.pt',weights_only=True,map_location=args.device);model.load_state_dict(saved['model'])
    assert all(torch.equal(initial_wm[k],v.detach().cpu()) for k,v in model.wm.state_dict().items()),'WM was modified in stage1'
    hold=evaluate_current(model,data,groups['holdout'],args.device,native_memory=args.native_memory)[str(saved['threshold'])]
    passed=best>=baseline['iou']
    atomic_json(folder/'metrics.json',dict(development=saved['development'],holdout=hold,native_development=baseline,native_holdout=native_hold,selected_step=saved['step'],wm_unchanged=True))
    atomic_json(folder/'gate.json',dict(passed=passed,criterion='Development current IoU >= native200 baseline under identical metric/threshold candidates',candidate=best,baseline=baseline['iou'],next_stage_allowed=2 if passed else None))
    if passed:atomic_json(OUT/'stage1_active.json',dict(directory=str(folder),passed=True))
    print('STAGE1',passed,best,baseline['iou'],hold['iou'],flush=True)


@torch.inference_mode()
def cache_native(args):
    model=PretrainedQueries().to(args.device).eval();folder=OUT/'native_memory';folder.mkdir(exist_ok=True)
    entries=json.loads((SOURCE/'manifest.json').read_text())['frames']
    for i,row in enumerate(entries):
        path=folder/(row['key']+'.npz')
        if path.exists():continue
        feature=torch.as_tensor(np.load(SOURCE/'features'/(row['key']+'.npy')),device=args.device)[None]
        b,c,h,w=feature.shape
        if (h,w)!=(200,200):raise ValueError('Native decoder must see200x200')
        feature=feature.to(model.query_embedding.weight.dtype)
        position,query=model.query_embedding.weight.split(256,-1)
        position=position[None];query=query[None];reference=model.reference_points(position).sigmoid()
        states,refs=model.decoder(query=query.transpose(0,1),key=None,value=feature.flatten(2).permute(2,0,1),query_pos=position.transpose(0,1),reference_points=reference,
            reg_branches=model.reg,cls_branches=None,spatial_shapes=torch.tensor([[h,w]],device=args.device),level_start_index=torch.zeros(1,dtype=torch.long,device=args.device))
        native=states[-1].transpose(0,1)
        # The reference used by the last attention layer; do not decode its output boxes.
        previous=refs[-2] if len(refs)>1 else reference
        np.savez_compressed(path,token=native[0].float().cpu().numpy().astype(np.float16),reference=previous[0].float().cpu().numpy())
        if i%100==0:print('native tokens',i,len(entries),flush=True)
    atomic_json(folder/'protocol.json',dict(frames=len(entries),resolution=[200,200],forward='Frozen native detection attention, all900 latent queries; previous attention reference, no final decoded box/score/ID as input'))


def load_memory(row,device,record=None):
    key=(record or row['entry']['history'][3])['key']
    with np.load(OUT/'native_memory'/(key+'.npz')) as z:
        return tuple(torch.as_tensor(z[k].copy(),device=device).float()[None] for k in ('token','reference'))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['1','cache']);p.add_argument('--native-memory',action='store_true');p.add_argument('--run-name',default='stage1');p.add_argument('--steps',type=int,default=6000);p.add_argument('--device',default='cuda:0');args=p.parse_args();torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    if args.stage=='cache':cache_native(args)
    else:stage1(args)
if __name__=='__main__':main()
