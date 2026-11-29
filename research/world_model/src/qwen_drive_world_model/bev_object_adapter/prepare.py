"""Pair causal five-camera inputs with real future laser labels and measured poses."""
import argparse
import json
from pathlib import Path
import numpy as np
from lidar_supervision.waymo_perception import _fields,iter_tfrecords
from qwen_drive_perception_finetune.data import parse,pack,doubles
from ..object_metrics import atomic_json


def measured_pose(raw):
    message=next(v for n,w,v in _fields(raw) if n==3 and w==2)
    values=[x for n,w,v in _fields(message) if n==1 for x in doubles(v,w)]
    pose=np.asarray(values,np.float64).reshape(4,4)
    if not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1]):
        raise ValueError('Invalid measured Frame.pose')
    return pose


def labels_in_frame(raw):
    scene,timestamp,images,calibs,labels=parse(raw)
    keep=[l for l in labels if l[1]>=0 and l[3]>0]
    # Map QD class IDs to WM categories, without changing physical box axes.
    classes={0:0,4:1,2:2}
    return dict(scene=scene,timestamp=timestamp,pose=measured_pose(raw),
        boxes=np.asarray([l[0] for l in keep],np.float32).reshape(-1,7),
        category=np.asarray([classes[l[1]] for l in keep],np.int64),
        ids=np.asarray([l[4] for l in keep]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,default=Path('outputs/perception_finetune/data_scale_64/manifest.json'))
    p.add_argument('--output',type=Path,default=Path('outputs/world_model/bev_object_adapter/source'))
    p.add_argument('--train-scenes',type=int,default=64)
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    ref=json.loads(args.reference.read_text())
    scenes={}
    for row in ref['entries']:
        scenes.setdefault(row['scene'],row)
    entries=[]; counts={}
    for scene,row in scenes.items():
        split=row['split']; counts.setdefault(split,0)
        if split=='train' and counts[split]>=args.train_scenes: continue
        records=[]; targets=[]; history=list(range(16))
        source=Path(row['source'])
        raw_frames=[]; raw_times=[]
        for i,raw in enumerate(iter_tfrecords(source)):
            timestamp=next(v for n,w,v in _fields(raw) if n==2 and w==0)
            raw_frames.append(raw); raw_times.append(timestamp)
            if i>=15 and timestamp>=raw_times[15]+5_050_000:break
        if len(raw_frames)<16:raise ValueError('Short history')
        raw_times=np.array(raw_times)
        anchor=int(np.argmin(np.abs(raw_times-(raw_times[0]+1_500_000))))
        history=[int(np.argmin(np.abs(raw_times-(raw_times[anchor]+h*1e6)))) for h in (np.arange(16)-15)*.1]
        future=[int(np.argmin(np.abs(raw_times-(raw_times[anchor]+h*1e6)))) for h in (1,2,3,5)]
        for slot,i in enumerate(history+future):
            raw=raw_frames[i]
            if i in history+future:
                token=source.name.split('_with_camera_labels')[0]+f'-{i:03d}'
                target=labels_in_frame(raw)
                target_path=args.output/'labels'/f'{token}.npz'; target_path.parent.mkdir(exist_ok=True)
                np.savez_compressed(target_path,**{k:v for k,v in target.items() if k!='scene'})
                rec=dict(key=token,index=i,timestamp=target['timestamp'],labels=str(target_path))
                if i in history:
                    # Reuse images only if exactly the same frame was already rectified.
                    existing=Path(row['path']).parent/token
                    if existing.exists(): path=existing
                    elif slot not in (0,5,10,15): path=args.output/'frames'/token
                    else:
                        path=args.output/'frames'/token
                        if not (path/'gt.npz').exists(): pack(raw,path,split,str(source))
                    rec['path']=str(path); records.append(rec)
                else: targets.append(rec)
        if len(records)!=16 or len(targets)!=4: raise ValueError('Incomplete history/future window')
        ts=np.array([r['timestamp'] for r in records]+[r['timestamp'] for r in targets])
        expected=np.r_[(np.arange(16)-15)*.1,[1,2,3,5]]
        actual_seconds=(ts-ts[15])/1e6
        if not np.allclose(actual_seconds[[0,5,10,15,16,17,18,19]],expected[[0,5,10,15,16,17,18,19]],atol=.06):
            print('Skipping unavailable sample times',scene,flush=True)
            continue
        entries.append(dict(scene=scene,split=split,source=str(source),token=records[-1]['key'],
                            history=records,future=targets,actual_seconds=actual_seconds.tolist()))
        counts[split]+=1
        print(split,scene,'future frame indices',future,flush=True)
    assert len({e['scene'] for e in entries})==len(entries)
    atomic_json(args.output/'manifest.json',dict(entries=entries,counts=counts,horizons=[1,2,3,5],
        labels='True Waymo Perception laser_labels and object IDs; NOT QD teacher future predictions',
        history='Four historical camera feature timestamps; nearest real timestamps, no fabricated camera images',
        poses='Measured Frame.pose, full rigid transform into current ego; no estimated future poses',
        scope='Initial scene-disjoint pilot; original perception-head development/holdout split retained',
        limitations='Static camera extrinsics; rolling shutter not fully compensated; no dense map/voxel GT'))

if __name__=='__main__':main()
