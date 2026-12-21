"""Stage2 spatial/temporal audit and existing object-attention association. WM forbidden."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .stages import SOURCE,OUT,stage_gate,current_metrics,load_b
from .stages_native import GeometryProbe,frame_rows,FeatureCodec
from .metrics import matching
from ..bev_object_adapter.data import align_features,to_anchor
from ..bev_object_adapter.proposals import PretrainedQueries
from ..bev_object_adapter.train import geometry
from ..object_metrics import atomic_json


def require_geometry():
    stage_gate(1)
    path=OUT/'stage2_geometry/accepted.pt'
    if not path.exists():raise RuntimeError('Stage2 geometry reconstruction not accepted')
    return path


def window_rows(split=None,source=SOURCE,limit=None):
    entries=json.loads((source/'manifest.json').read_text())['entries']
    entries=[e for e in entries if split is None or e['split']==split]
    if limit is not None:
        entries=list({e["scene"]: e for e in reversed(entries)}.values())[::-1][:limit]
    keys={r['key'] for e in entries for r in e['history']+e['future']}
    frames={r['window']:r for r in frame_rows(keys,with_calibration=False,source=source)};rows=[]
    for entry in entries:
        if split is not None and entry['split']!=split:continue
        parts=[frames[r['key']] for r in entry['history']+entry['future']];pose=parts[3]['pose'];inv=np.linalg.inv(pose);targets=[]
        for part in parts:
            transform=inv@part['pose'];boxes=part['current'].numpy().copy()
            # 2D boxes are readouts; convert GT centers/yaw using measured rigid pose.
            seven=part['boxes3d'].numpy()
            current=to_anchor(seven,transform);good=(abs(current[:,:2])<=[50,30]).all(1)
            targets.append(dict(current=torch.from_numpy(current[good]),category=part['category'][good],ids=part['ids'][good],
                scene=entry['scene'],window=entry['window']+f'-h{len(targets)}',split=entry['split'],record=part['record'],pose=part['pose'],current_to_frame=np.linalg.inv(part['pose'])@pose,
                transform=transform))
        rows.append(dict(entry=entry,targets=targets,window=entry['window'],split=entry['split']))
    return rows


@torch.inference_mode()
def extract(model,feature):
    feature=feature.to(model.query_embedding.weight.dtype);b,c,h,w=feature.shape
    position,query=model.query_embedding.weight.split(256,-1);position=position[None];query=query[None];reference=model.reference_points(position).sigmoid()
    states,refs=model.decoder(query=query.transpose(0,1),key=None,value=feature.flatten(2).permute(2,0,1),query_pos=position.transpose(0,1),reference_points=reference,
        reg_branches=model.reg,cls_branches=None,spatial_shapes=torch.tensor([[h,w]],device=feature.device),level_start_index=torch.zeros(1,dtype=torch.long,device=feature.device))
    return states[-1].transpose(0,1)[0].float().cpu().numpy().astype(np.float16),(refs[-2] if len(refs)>1 else reference)[0].float().cpu().numpy()


def bank_path(row,h):
    if h==3:return OUT/'native_memory'/(row['targets'][h]['record']['key']+'.npz')
    return OUT/'aligned_native_memory'/(row['window']+f'-h{h}.npz')


def cache(args):
    require_geometry();folder=OUT/'aligned_native_memory';folder.mkdir(exist_ok=True);rows=window_rows(args.split);model=PretrainedQueries().to(args.device).eval()
    for i,row in enumerate(rows):
        for h,target in enumerate(row['targets']):
            if args.history_only and h>=4:continue
            path=bank_path(row,h)
            if path.exists():continue
            raw=torch.as_tensor(np.load(SOURCE/'features'/(target['record']['key']+'.npy')),device=args.device)[None]
            feature=align_features(raw,torch.as_tensor(target['current_to_frame'],device=args.device,dtype=torch.float32)[None]).half()
            token,ref=extract(model,feature);np.savez_compressed(path,token=token,reference=ref)
        if i%50==0:print('aligned windows',i,len(rows),flush=True)
    atomic_json(folder/f'{args.split or "all"}_complete.json',dict(windows=len(rows),resolution=[200,200],rule='Measured ego alignment before native attention, no resolution reduction, current identity bypassed'))


def bank(row,h,codec,device):
    with np.load(bank_path(row,h)) as z:
        native=torch.as_tensor(z['token'].copy(),device=device).float();reference=torch.as_tensor(z['reference'].copy(),device=device).float()
    code=codec.encode(native)
    return torch.cat((code[:,:126],reference[:,:2]*2-1),-1)[None]


def load_probe(device, checkpoint=None):
    original = require_geometry()
    state = torch.load(checkpoint or original, map_location=device, weights_only=True)
    codec = FeatureCodec(state['codec']).to(device)
    probe = GeometryProbe(directed_heading=state.get('heading_encoding') == 'single_angle').to(device).eval()
    probe.load_state_dict(state['probe'], strict=True)
    return state,codec,probe


def gt_assignment(probe,z,target):
    with torch.no_grad():
        boxes,logits,_=probe(z);category=logits[0,:,:3].argmax(-1).cpu().numpy()
        # Training/diagnostic label pairing only. No GT is used by attention forward.
        a,b=matching(boxes[0].detach().cpu().numpy(),category,target['current'].numpy(),target['category'].numpy())
    return {str(target['ids'][j]):int(i) for i,j in zip(a,b)}


@torch.inference_mode()
def audit(args):
    state,codec,probe=load_probe(args.device);rows=window_rows('development');records=[];native_records=[];native=PretrainedQueries().to(args.device).eval();group={'dynamic':[],'static':[]};counts={'dynamic':0,'static':0};identity=[0,0]
    for row in rows:
        banks=[bank(row,h,codec,args.device) for h in range(8)];assign=[gt_assignment(probe,z,t) for z,t in zip(banks,row['targets'])]
        for h,(z,target) in enumerate(zip(banks,row['targets'])):
            boxes,logits,_=probe(z);score,category=logits[0].softmax(-1)[:,:3].max(-1)
            records.append((target,boxes[0].cpu().numpy(),score.cpu().numpy(),category.cpu().numpy()))
            from qwen_drive_perception.layers import inverse_sigmoid
            with np.load(bank_path(row,h)) as raw:
                nq=torch.as_tensor(raw['token'].copy(),device=args.device).to(native.query_embedding.weight.dtype)[None]
                nr=torch.as_tensor(raw['reference'].copy(),device=args.device).to(nq.dtype)[None]
            reg=native.reg[-1](nq);previous=inverse_sigmoid(nr)
            xy=(reg[...,:2]+previous[...,:2]).sigmoid()*102.4-51.2
            nb=torch.cat((xy,reg[...,2:4].exp().clamp(.2,30.),torch.atan2(reg[...,6],reg[...,7])[...,None]),-1)
            nl=native.cls(nq);nl=torch.cat((nl[...,[0,4,2]],torch.zeros_like(nl[...,:1])),-1).float();ns,nc=nl[0].softmax(-1)[:,:3].max(-1)
            native_records.append((target,nb[0].float().cpu().numpy(),ns.cpu().numpy(),nc.cpu().numpy()))
        common=set(assign[3])&set(assign[4])
        for identifier in common:
            i=np.flatnonzero(row['targets'][3]['ids']==identifier)[0];j=np.flatnonzero(row['targets'][4]['ids']==identifier)[0]
            displacement=float((row['targets'][4]['current'][j,:2]-row['targets'][3]['current'][i,:2]).norm())
            tag='dynamic' if displacement>1 else ('static' if displacement<.25 else None)
            if tag:
                a=banks[3][0,assign[3][identifier]];b=banks[4][0,assign[4][identifier]]
                group[tag].append(float((b-a).square().mean().sqrt()));counts[tag]+=1
            for h in (0,1,2,4,5,6,7):
                if identifier in assign[h]:identity[0]+=int(assign[h][identifier]==assign[3][identifier]);identity[1]+=1
    metrics=current_metrics(records,float(state['threshold']))
    # Native query index is NOT a track ID. Audit does not promote the temporal gate.
    report=dict(aligned_geometry=metrics,native_aligned_geometry=current_metrics(native_records,float(state['threshold'])),raw_same_query_identity_rate=identity[0]/max(identity[1],1),latent_delta_rms={k:float(np.mean(v)) if v else None for k,v in group.items()},actors=counts,
        status='Geometry and fixed-teacher variation measured; object identity association must be learned before Stage3',
        coordinates='All native attention sees200x200 grids aligned to current ego, future pose target-only; GT IDs diagnostic/training-only')
    atomic_json(OUT/'stage2_temporal_audit.json',report);print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cache','audit']);p.add_argument('--history-only',action='store_true');p.add_argument('--split',choices=['train','development','holdout']);p.add_argument('--device',default='cuda:0');args=p.parse_args();torch.set_num_threads(4)
    globals()[args.mode](args)
if __name__=='__main__':main()
