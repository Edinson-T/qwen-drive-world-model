"""Native-object extraction repair and gated geometry probes. No WM/AE redesign."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .stages import SOURCE,OUT,THRESHOLDS,stage_gate,load_memory,current_metrics,current_loss
from .model import FeatureCodec
from .data import Dataset
from ..bev_object_adapter.data import to_anchor
from ..bev_object_adapter.proposals import PretrainedQueries
from ..object_metrics import atomic_json


def frame_rows(keys=None,with_calibration=True,source=SOURCE):
    rows=[]
    for record in json.loads((source/'manifest.json').read_text())['frames']:
        if keys is not None and record['key'] not in keys:continue
        with np.load(record['labels']) as z:labels={k:z[k] for k in z.files}
        boxes=to_anchor(labels['boxes'],np.eye(4))
        with np.load(Path(record['path'])/'gt.npz') as z:
            cal={k:z[k].copy() for k in ('projections','image_shapes','valid_pixels')} if with_calibration else None
            visible=z['boxes'][z['positive']][:,:3]
            view=(np.linalg.norm(labels['boxes'][:,None,:3]-visible[None],axis=-1).min(1)<1e-4) if len(visible) else np.zeros(len(boxes),bool)
            ignored=to_anchor(z['boxes'][(~z['positive'])&np.isin(z['labels'],[0,2,4])],np.eye(4))
        good=view&(abs(boxes[:,:2])<=[50,30]).all(1)
        rows.append(dict(scene=record['scene'],window=record['key'],split=record['split'],record=record,calibration=cal,
            current=torch.from_numpy(boxes[good]),boxes3d=torch.from_numpy(labels['boxes'][good]),category=torch.from_numpy(labels['category'][good]).long(),ids=labels['ids'][good],
            ignored_current=torch.from_numpy(np.concatenate((boxes[~good],ignored))),pose=labels['pose']))
    return rows


def restored(args):
    folder=OUT/'stage1_restored';folder.mkdir(exist_ok=False)
    # The native encoder and native auxiliary detection head are restored together.
    native=PretrainedQueries().to(args.device).eval();codec=torch.load(SOURCE/'feature_codecs.pt',weights_only=True)['B']
    data=Dataset(SOURCE,codec,device=args.device)
    from .stages import evaluate_current
    dev=[i for i,r in enumerate(data.rows) if r['split']=='development'];hold=[i for i,r in enumerate(data.rows) if r['split']=='holdout']
    development=evaluate_current(native,data,dev,args.device,native=True)
    reference=json.loads((OUT/'stage1/native_baseline.json').read_text());threshold=reference['selected_threshold']
    selected=development[str(threshold)];held=evaluate_current(native,data,hold,args.device,native=True)[str(threshold)]
    passed=selected['iou']+1e-10>=reference['development'][str(threshold)]['iou']
    atomic_json(folder/'metrics.json',dict(development=selected,holdout=held,
        restored='Native200 BEV -> pretrained native deformable object-query decoder, all900 queries; original native auxiliary readout, no192-slot re-extraction',
        input='Visual query and internal attention references retained before any score filtering; no final decoded boxes enter future WM',
        warning='Identity restoration, not learned gain. 128D visual geometry probe remains unaccepted until Stage2.'))
    atomic_json(folder/'gate.json',dict(passed=passed,candidate=selected['iou'],baseline=reference['development'][str(threshold)]['iou'],next_stage_allowed=2 if passed else None,meaning='Native perception extraction restored, not proof that128D tokens preserve it'))
    if passed:atomic_json(OUT/'stage1_active.json',dict(directory=str(folder),passed=True))
    print('RESTORED',passed,selected['iou'],held['iou'],flush=True)


class GeometryProbe(nn.Module):
    """Existing geometry readout with an explicit historical checkpoint convention."""
    def __init__(self,directed_heading=False):
        super().__init__();self.box_head=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,6));self.category=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,4));self.presence=nn.Linear(128,1)
        nn.init.zeros_(self.box_head[-1].weight);nn.init.zeros_(self.box_head[-1].bias);self.category[-1].bias.data[3]=2.
        self.directed_heading=directed_heading
    def heading_vector(self,z):
        raw=self.box_head(z)[...,4:6]
        return raw+raw.new_tensor([0.,1.])
    def forward(self,z):
        raw=self.box_head(z);xy=z[...,-2:]*51.2+raw[...,:2]*10
        size=raw.new_tensor([4.,2.])*raw[...,2:4].clamp(-3,2).exp();yaw=torch.atan2(raw[...,4],1+raw[...,5])
        if not self.directed_heading:yaw=yaw*.5
        return torch.cat((xy,size,yaw[...,None]),-1),self.category(z),self.presence(z).squeeze(-1)


def fit_native_codec(rows):
    """Refit the existing rank128 linear visual AE on native visual queries, not boxes."""
    path=OUT/'native_feature_codec.pt'
    if path.exists():return torch.load(path,weights_only=True)
    total=torch.zeros(256,dtype=torch.float64);outer=torch.zeros(256,256,dtype=torch.float64);n=0
    for row in rows:
        if row['split']!='train':continue
        with np.load(OUT/'native_memory'/(row['window']+'.npz')) as z:q=torch.as_tensor(z['token'][::3].copy()).double()
        total+=q.sum(0);outer+=q.T@q;n+=len(q)
    mean=total/n;cov=outer/n-mean[:,None]*mean[None];value,vec=torch.linalg.eigh(cov);w=vec[:,-128:].flip(1).T;scale=(torch.diag(w@cov@w.T).clamp_min(1e-4)).sqrt()
    state=dict(mode='B',mean=mean.float(),weight=w.float(),scale=scale.float());torch.save(state,path)
    atomic_json(OUT/'native_feature_codec.json',dict(architecture='Same rank128 linear visual feature AE, refit on train-only native query features; no box reconstruction',vectors=n,variance_retained=float(value[-128:].sum()/value.sum()),
        spatial_contract='Object token has126 leading visual PCs +2 normalized native attention-position tags. These are internal query positions, not decoded output boxes. Kept position tags are needed by native DETR too; no speed/CV.',
        reconstruction='AE itself remains128D; object-token position tags replace its last two, lowest-variance visual components. No new AE/WM architecture.'))
    return state


def token_from_row(row,codec,device):
    with np.load(OUT/'native_memory'/(row['window']+'.npz')) as z:
        native=torch.as_tensor(z['token'].copy(),device=device).float();ref=torch.as_tensor(z['reference'].copy(),device=device).float()
    visual=codec.encode(native);token=torch.cat((visual[...,:126],ref[...,:2]*2-1),-1)
    return token[None]


@torch.inference_mode()
def eval_probe(probe,codec,rows,device,refiner=None):
    probe.eval()
    if refiner is not None:refiner.eval()
    records=[]
    for row in rows:
        z=token_from_row(row,codec,device)
        if refiner is not None:z=torch.cat(((z+refiner(z))[...,:126],z[...,-2:]),-1)
        box,logit,_=probe(z);score,category=logit[0].softmax(-1)[:,:3].max(-1)
        records.append((row,box[0].cpu().numpy(),score.cpu().numpy(),category.cpu().numpy()))
    return {str(t):current_metrics(records,t) for t in THRESHOLDS}


@torch.inference_mode()
def eval_native(rows,device):
    model=PretrainedQueries().to(device).eval();records=[]
    for row in rows:
        feature=torch.as_tensor(np.load(SOURCE/'features'/(row['window']+'.npy')),device=device)[None]
        _,box,logit,_=model(feature);score,category=logit[0].softmax(-1)[:,:3].max(-1)
        records.append((row,box[0].cpu().numpy(),score.cpu().numpy(),category.cpu().numpy()))
    return {str(t):current_metrics(records,t) for t in THRESHOLDS}


def stage2(args):
    stage_gate(1);folder=OUT/args.run_name;folder.mkdir(exist_ok=False)
    torch.manual_seed(43);rows=frame_rows();groups={s:[r for r in rows if r['split']==s] for s in ('train','development','holdout')}
    state=fit_native_codec(rows);codec=FeatureCodec(state).to(args.device);probe=GeometryProbe().to(args.device)
    baseline=eval_native(groups['development'],args.device);nt=max(baseline,key=lambda t:baseline[t]['iou'])
    atomic_json(folder/'native_baseline.json',dict(development=baseline,threshold=nt))
    torch.manual_seed(43);rng=np.random.default_rng(43);optimizer=torch.optim.AdamW(probe.parameters(),lr=1e-4,weight_decay=1e-4)
    # Optionally reuse B's existing per-token FFN only AFTER the frozen probe fails.
    refiner=None;best=-1.;curve=[]
    atomic_json(folder/'protocol.json',dict(stage=2,phase='Frozen native visual extractor and frozen B feature AE; only geometry/class/presence readout trained',
        frames={s:len(v) for s,v in groups.items()},warm_steps=args.steps,joint_steps=args.joint_steps,
        gate='Development geometry IoU over all32 real historical/current/future images >= same native baseline; AND original4 current anchors >= Stage1 native baseline',
        no_wm='No WM is constructed, called or optimized. Native cache is detached; no shared BEV encoder fine-tuning claimed.'))
    current_keys={e['history'][3]['key'] for e in json.loads((SOURCE/'manifest.json').read_text())['entries'] if e['split']=='development'}
    current_dev=[r for r in groups['development'] if r['window'] in current_keys];current_baseline=json.loads((OUT/'stage1_restored/metrics.json').read_text())['development']['iou']
    for phase,steps in [('frozen',args.steps),('joint',args.joint_steps)]:
        if phase=='joint':
            import shutil
            shutil.copy2(folder/'best.pt',folder/'frozen_best.pt')
            selected=torch.load(folder/'best.pt',map_location=args.device,weights_only=True);probe.load_state_dict(selected['probe'])
            from .stages import load_b
            b,_=load_b(args.device);refiner=b.encoder.mix;del b
            # Start as identity; this reuses an existing B FFN, not a new encoder architecture.
            nn.init.zeros_(refiner[-1].weight);nn.init.zeros_(refiner[-1].bias)
            optimizer=torch.optim.AdamW(list(probe.parameters())+list(refiner.parameters()),lr=1e-4,weight_decay=1e-4)
        for step in range(1,steps+1):
            row=dict(groups['train'][int(rng.integers(len(groups['train'])))])
            for k,v in row.items():
                if isinstance(v,torch.Tensor):row[k]=v.to(args.device)
            probe.train();z=token_from_row(row,codec,args.device)
            if refiner is not None:refiner.train();z=torch.cat(((z+refiner(z))[...,:126],z[...,-2:]),-1)
            loss,terms=current_loss(*probe(z),row);optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters() if refiner is None else list(probe.parameters())+list(refiner.parameters()),1);optimizer.step()
            if step%250==0 or step==steps:
                dev=eval_probe(probe,codec,groups['development'],args.device,refiner);t=max(dev,key=lambda t:dev[t]['iou']);score=dev[t]['iou']
                current=eval_probe(probe,codec,current_dev,args.device,refiner)[t]
                passed=score>=baseline[nt]['iou'] and current['iou']>=current_baseline
                if score>best:
                    best=score;torch.save(dict(probe=probe.state_dict(),codec=state,refiner=refiner.state_dict() if refiner is not None else None,phase=phase,step=step,threshold=float(t),development=dev[t],current_development=current,passed=passed),folder/'best.pt')
                curve.append(dict(phase=phase,step=step,dev=score,current=current['iou'],best=best,native=baseline[nt]['iou'],passed=passed,terms=terms));atomic_json(folder/'curve.json',curve)
                print(json.dumps(curve[-1]),flush=True)
                if passed:
                    torch.save(dict(probe=probe.state_dict(),codec=state,refiner=refiner.state_dict() if refiner is not None else None,phase=phase,step=step,threshold=float(t),development=dev[t],current_development=current,passed=True),folder/'accepted.pt')
                    atomic_json(folder/'geometry_gate.json',dict(passed=True,phase=phase,candidate=score,baseline=baseline[nt]['iou'],current=current['iou'],current_baseline=current_baseline,next_stage_allowed='Stage2 teacher correspondence/time-information audit; Stage3 still forbidden until audit'))
                    print('GEOMETRY_PROBE_PASSED; temporal audit still required',flush=True);return
        selected=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        atomic_json(folder/f'{phase}_summary.json',dict(best=selected['development'],current=selected['current_development'],passed=False))
    atomic_json(folder/'gate.json',dict(passed=False,best=best,baseline=baseline[nt]['iou'],reason='Visual geometry probe failed; no WM/persistence/future training authorized',next_stage_allowed=None))
    print('STAGE2_FAILED',best,baseline[nt]['iou'],flush=True)


@torch.inference_mode()
def verify_geometry(args):
    stage_gate(1);saved=torch.load(OUT/'stage2_geometry/accepted.pt',map_location=args.device,weights_only=True)
    if saved['refiner'] is not None:raise RuntimeError('This verifier expects the accepted frozen-encoder probe')
    codec=FeatureCodec(saved['codec']).to(args.device);probe=GeometryProbe().to(args.device).eval();probe.load_state_dict(saved['probe'])
    entries=json.loads((SOURCE/'manifest.json').read_text())['entries'];held=[e for e in entries if e['split']=='holdout']
    keys={r['key'] for e in held for r in e['history']+e['future']};current_keys={e['history'][3]['key'] for e in held}
    rows=frame_rows(keys,with_calibration=False);current=[r for r in rows if r['window'] in current_keys];t=str(saved['threshold'])
    report=dict(current_holdout=eval_probe(probe,codec,current,args.device)[t],actual_image_geometry_holdout=eval_probe(probe,codec,rows,args.device)[t],native_current_holdout=eval_native(current,args.device)[t],native_actual_image_geometry_holdout=eval_native(rows,args.device)[t],
        warning='Actual future images reconstruct geometry. These are NOT WM future prediction scores. Holdout is reported only, not used for checkpoint selection.')
    atomic_json(OUT/'stage2_geometry/holdout_verification.json',report);print(json.dumps({k:v['iou'] for k,v in report.items() if isinstance(v,dict)}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['restore','2','verify']);p.add_argument('--device',default='cuda:0');p.add_argument('--steps',type=int,default=4000);p.add_argument('--joint-steps',type=int,default=4000);p.add_argument('--run-name',default='stage2_geometry');args=p.parse_args();torch.set_num_threads(4)
    if args.stage=='restore':restored(args)
    elif args.stage=='verify':verify_geometry(args)
    else:stage2(args)
if __name__=='__main__':main()
