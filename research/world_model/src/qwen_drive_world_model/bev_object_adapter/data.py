"""Shared BEV inputs and true object-ID targets; no detected-box dependencies."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from qwen_drive_perception_finetune.data import visibility


def to_anchor(boxes,transform):
    boxes=np.asarray(boxes);xyz=np.column_stack((boxes[:,:3],np.ones(len(boxes))))@transform.T
    direction=np.column_stack((np.cos(boxes[:,6]),np.sin(boxes[:,6]),np.zeros(len(boxes))))@transform[:3,:3].T
    return np.column_stack((xyz[:,:2],boxes[:,3:5],np.arctan2(direction[:,1],direction[:,0]))).astype(np.float32)


def anchors(count=64):
    side=int(np.sqrt(count))
    if side*side!=count:raise ValueError('Query count must be square')
    x,y=np.meshgrid(np.linspace(-48,48,side),np.linspace(-28,28,side),indexing='ij')
    return np.stack((x.flatten(),y.flatten()),-1).astype(np.float32)


def align_features(feature,current_to_past,extent=51.2):
    """Metric cell-center sampling, rows=y/cols=x, current ego -> past ego."""
    n,c,h,w=feature.shape
    x=(torch.arange(w,device=feature.device)+.5)/w*(2*extent)-extent
    y=(torch.arange(h,device=feature.device)+.5)/h*(2*extent)-extent
    yy,xx=torch.meshgrid(y,x,indexing='ij')
    points=torch.stack((xx,yy,torch.zeros_like(xx),torch.ones_like(xx)),-1)
    source=torch.einsum('nij,hwj->nhwi',current_to_past.float(),points)
    grid=source[...,:2]/extent
    return F.grid_sample(feature.float(),grid,mode='bilinear',padding_mode='zeros',align_corners=False)


def load_data(root,device='cpu',queries=64,load_features=True,splits=None):
    root=Path(root);manifest=json.loads((root/'source/manifest.json').read_text());rows=[]
    anchor_xy=anchors(queries)
    for entry in manifest['entries']:
        if splits is not None and entry['split'] not in splits:continue
        selected=[entry['history'][i] for i in (0,5,10,15)]
        records=selected+entry['future'];labels=[]
        for r in records:
            with np.load(r['labels']) as z:labels.append({k:z[k] for k in z.files})
        feature=None
        if load_features:
            features=[]
            for r in selected:
                with np.load(root/'features'/(r['key']+'.npz')) as z:features.append(z['feature'])
            pose=labels[3]['pose']
            transforms=np.array([np.linalg.inv(l['pose'])@pose for l in labels[:4]],np.float32)
            feature=align_features(torch.as_tensor(np.stack(features)),torch.tensor(transforms)).half().to(device)
        pose=labels[3]['pose'];inverse=np.linalg.inv(pose)
        current=to_anchor(labels[3]['boxes'],np.eye(4))
        with np.load(Path(selected[-1]['path'])/'gt.npz') as z:
            calibration={k:z[k].copy() for k in ('projections','image_shapes','valid_pixels')}
            ignored_extra=to_anchor(z['boxes'][(~z['positive']) & np.isin(z['labels'],[0,2,4])],np.eye(4))
            visible=z['boxes'][z['positive']][:,:3]
            in_view=(np.linalg.norm(labels[3]['boxes'][:,None,:3]-visible[None],axis=-1).min(1)<1e-4) if len(visible) else np.zeros(len(current),bool)
            points=np.column_stack((np.repeat(anchor_xy,3,axis=0),np.tile([-1.,.5,2.],queries)))
            query_visible=visibility(points,z['projections'],z['image_shapes'],z['valid_pixels']).reshape(queries,3).any(1)
        good=in_view&(np.abs(current[:,:2])<=[50,30]).all(1)
        gt_current=current[good];category=labels[3]['category'][good];ids=labels[3]['ids'][good]
        history_visible=[]
        for h,r in enumerate(selected):
            with np.load(Path(r['path'])/'gt.npz') as z:
                visible_xyz=z['boxes'][z['positive']][:,:3]
            raw_xyz=labels[h]['boxes'][:,:3]
            history_visible.append((np.linalg.norm(raw_xyz[:,None]-visible_xyz[None],axis=-1).min(1)<1e-4) if len(visible_xyz) else np.zeros(len(raw_xyz),bool))
        history=np.repeat(gt_current[:,None],4,axis=1);history_mask=np.zeros((len(ids),4),bool)
        future=np.repeat(gt_current[:,None],4,axis=1);future_mask=np.zeros((len(ids),4),bool)
        full_future=[];full_category=[];future_poses=[]
        for h,l in enumerate(labels):
            transform=inverse@l['pose'];boxes=to_anchor(l['boxes'],transform)
            for i,identifier in enumerate(ids):
                idx=np.flatnonzero(l['ids']==identifier)
                if len(idx)==1:
                    if h<4:history[i,h]=boxes[idx[0]];history_mask[i,h]=history_visible[h][idx[0]]
                    else:future[i,h-4]=boxes[idx[0]];future_mask[i,h-4]=True
            if h>=4:
                full_future.append(boxes);full_category.append(l['category'])
                future_poses.append([transform[0,3],transform[1,3],np.arctan2(transform[1,0],transform[0,0])])
        tensor=lambda x:torch.as_tensor(x,device=device)
        rows.append(dict(calibration=calibration,scene=entry['scene'],split=entry['split'],feature=feature,
            ignored_current=tensor(np.concatenate((current[~good],ignored_extra))),current=tensor(gt_current),category=tensor(category).long(),history=tensor(history),
            history_mask=tensor(history_mask),future=tensor(future),future_mask=tensor(future_mask),
            query_visible=tensor(query_visible),full_future=full_future,full_category=full_category,
            future_poses=np.asarray(future_poses),entry=entry))
    return rows
