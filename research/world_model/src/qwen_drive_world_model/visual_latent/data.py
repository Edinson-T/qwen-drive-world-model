"""Lazy past-only feature loading and training-only ID-aligned teacher targets."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from qwen_drive_perception_finetune.data import visibility
from ..bev_object_adapter.data import to_anchor,align_features

class Dataset:
    def __init__(self,root,codec,device='cuda:0',entries=None,spatial_teacher=False):
        self.root=Path(root);self.device=device;self.codec=codec;self.spatial_teacher=spatial_teacher;self.entries=entries if entries is not None else json.loads((self.root/'manifest.json').read_text())['entries']
        self.rows=[self.metadata(e) for e in self.entries]
    @lru_cache(maxsize=128)
    def label(self,path):
        with np.load(path) as z:return {k:z[k] for k in z.files}
    @lru_cache(maxsize=128)
    def target(self,key):
        with np.load(self.root/'features'/(key+'_targets.npz')) as z:return {k:z[k] for k in ('roi','ids')}
    def metadata(self,e):
        records=e['history']+e['future'];labels=[self.label(r['labels']) for r in records]
        current=to_anchor(labels[3]['boxes'],np.eye(4));pose=labels[3]['pose'];inverse=np.linalg.inv(pose)
        with np.load(Path(records[3]['path'])/'gt.npz') as z:
            calibration={k:z[k].copy() for k in ('projections','image_shapes','valid_pixels')}
            visible=z['boxes'][z['positive']][:,:3]
            in_view=(np.linalg.norm(labels[3]['boxes'][:,None,:3]-visible[None],axis=-1).min(1)<1e-4) if len(visible) else np.zeros(len(current),bool)
            ignored=to_anchor(z['boxes'][(~z['positive'])&np.isin(z['labels'],[0,2,4])],np.eye(4))
        good=in_view&(abs(current[:,:2])<=[50,30]).all(1);ids=labels[3]['ids'][good];gc=labels[3]['category'][good]
        hist=np.repeat(current[good,None],4,1);fut=hist.copy();mask=np.zeros((len(ids),8),bool);visual_mask=mask.copy();visual=np.zeros((len(ids),8,256),np.float32)
        full_future=[];full_category=[];future_poses=[]
        for h,(r,label) in enumerate(zip(records,labels)):
            transform=inverse@label['pose'];boxes=to_anchor(label['boxes'],transform);cache=self.target(r['key'])
            indexed={v:i for i,v in enumerate(label['ids'])};cache_index={v:i for i,v in enumerate(cache['ids'])}
            with np.load(Path(r['path'])/'gt.npz') as z:
                xyz=z['boxes'][z['positive']][:,:3]
                visible_h=(np.linalg.norm(label['boxes'][:,None,:3]-xyz[None],axis=-1).min(1)<1e-4) if len(xyz) else np.zeros(len(boxes),bool)
            for j,identifier in enumerate(ids):
                if identifier not in indexed:continue
                i=indexed[identifier]
                (hist if h<4 else fut)[j,h if h<4 else h-4]=boxes[i]
                mask[j,h]=bool(visible_h[i]) if h<4 else True
                visual_mask[j,h]=bool(visible_h[i]) and bool((abs(label['boxes'][i,:2])+label['boxes'][i,3:5]/2<51.2).all())
                if identifier in cache_index:visual[j,h]=cache['roi'][cache_index[identifier]]
                else:mask[j,h]=False;visual_mask[j,h]=False
            if h>=4:
                full_future.append(boxes);full_category.append(label['category']);future_poses.append([transform[0,3],transform[1,3],np.arctan2(transform[1,0],transform[0,0])])
        code=(visual-self.codec['mean'].numpy())@self.codec['weight'].numpy().T/self.codec['scale'].numpy()
        if self.spatial_teacher:
            # Fixed spatial tags for teacher ROI locations. Labels only; never forward inputs.
            xy=np.concatenate((hist,fut),axis=1)[...,:2]
            frequency=2*np.pi/np.geomspace(4.,128.,32).astype(np.float32)
            phase=xy[...,None]*frequency
            code+=np.concatenate((np.sin(phase),np.cos(phase)),axis=-1).reshape(len(ids),8,128)
        tensor=lambda v:torch.as_tensor(v)
        return dict(scene=e['scene'],window=e['window'],split=e['split'],entry=e,calibration=calibration,
            current=tensor(current[good]),category=tensor(gc).long(),ignored_current=tensor(np.concatenate((current[~good],ignored))),history=tensor(hist),future=tensor(fut),
            history_mask=tensor(mask[:,:4]),future_mask=tensor(mask[:,4:]),teacher=tensor(code),teacher_mask=tensor(mask),visual_mask=tensor(visual_mask),
            current_to_past=tensor(np.asarray([np.linalg.inv(l['pose'])@pose for l in labels[:4]],np.float32)),full_future=full_future,full_category=full_category,future_poses=np.asarray(future_poses))
    def get(self,index):
        row=dict(self.rows[index]);maps=[np.load(self.root/'features'/(r['key']+'.npy'),mmap_mode='r') for r in row['entry']['history']]
        feature=torch.as_tensor(np.stack(maps),device=self.device)
        row['feature']=align_features(feature,row['current_to_past'].to(self.device)).half()
        for k,v in row.items():
            if isinstance(v,torch.Tensor):row[k]=v.to(self.device)
        return row
