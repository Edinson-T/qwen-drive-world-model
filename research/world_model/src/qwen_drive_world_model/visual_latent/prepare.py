"""Scene-disjoint sliding windows, measured timestamps, shared unique frame cache."""
import argparse,json
from pathlib import Path
import numpy as np
from lidar_supervision.waymo_perception import iter_tfrecords,_fields
from qwen_drive_perception_finetune.data import pack
from ..bev_object_adapter.prepare import labels_in_frame
from ..object_metrics import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/visual_latent'))
    p.add_argument('--reference',type=Path,default=Path('outputs/world_model/bev_object_adapter/source/manifest.json'));p.add_argument('--windows',type=int,default=10)
    args=p.parse_args();root=args.root;root.mkdir(parents=True,exist_ok=True)
    old=json.loads(args.reference.read_text());entries=[];frame_index={};counts={}
    for original in old['entries']:
        scene=original['scene'];split=original['split'];raws=[];times=[]
        for raw in iter_tfrecords(original['source']):
            ts=next(v for n,w,v in _fields(raw) if n==2 and w==0)
            raws.append(raw);times.append(ts)
            if ts-times[0]>19_000_000:break
        times=np.asarray(times);wanted=[];windows=args.windows if split=='train' else 1
        for attempt in range(27):
            if len(wanted)==windows:break
            anchor_index=int(np.argmin(abs(times-times[0]-(1.5+attempt*.5)*1e6)))
            anchor=(times[anchor_index]-times[0])/1e6;desired=np.r_[anchor+np.array([-1.5,-1,-.5,0]),anchor+np.array([1,2,3,5])]
            indices=[int(np.argmin(abs(times-times[0]-s*1e6))) for s in desired]
            if np.max(abs((times[indices]-times[0])/1e6-desired))>.06:continue
            wanted.append((len(wanted),indices))
        if len(wanted)!=windows:raise ValueError(f'Insufficient real windows: {scene}, {len(wanted)}')
        records={}
        for i in sorted(set(k for _,ii in wanted for k in ii)):
            token=Path(original['source']).name.split('_with_camera_labels')[0]+f'-{i:03d}'
            label=root/'labels'/f'{token}.npz';label.parent.mkdir(exist_ok=True)
            if not label.exists():np.savez_compressed(label,**{k:v for k,v in labels_in_frame(raws[i]).items() if k!='scene'})
            choices=[Path('outputs/world_model/bev_object_adapter/source/frames')/token,Path('outputs/perception_finetune/frames')/token,root/'frames'/token]
            path=next((c for c in choices if (c/'gt.npz').exists()),choices[-1])
            if not (path/'gt.npz').exists():pack(raws[i],path,split,original['source'])
            rec=dict(key=token,path=str(path),labels=str(label),timestamp=int(times[i]),scene=scene,split=split)
            records[i]=rec;frame_index[token]=rec
        for n,indices in wanted:
            hist=[records[i] for i in indices[:4]];future=[records[i] for i in indices[4:]]
            entries.append(dict(scene=scene,split=split,window=f'{scene}-a{n:02d}',history=hist,future=future,source=original['source']))
            counts[split]=counts.get(split,0)+1
        print(scene,split,windows,'unique frames',len(records),flush=True)
        atomic_json(root/'prepare_progress.json',dict(completed_scenes=len({e['scene'] for e in entries}),counts=counts))
    scene_sets={s:{e['scene'] for e in entries if e['split']==s} for s in counts}
    assert all(not scene_sets[a]&scene_sets[b] for a in scene_sets for b in scene_sets if a!=b)
    atomic_json(root/'manifest.json',dict(entries=entries,frames=list(frame_index.values()),counts=counts,history_times=[-1.5,-1,-.5,0],horizons=[1,2,3,5],
        input='Historical images only; future images are frozen-teacher targets only',split='Original scene assignment retained; no cross-split cache fitting'))
if __name__=='__main__':main()
