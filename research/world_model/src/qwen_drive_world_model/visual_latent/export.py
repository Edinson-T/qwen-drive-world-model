"""Cache unique full-resolution frozen QD frames; future frames target-only."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from ..waymo.export_latents import _load_models
from qwen_drive_perception.dataset import PerceptionFrame
from ..object_metrics import atomic_json

def roi_features(feature,boxes):
    """Train-target ROI samples; never used to select inference queries."""
    if not len(boxes):return feature.new_zeros((0,256))
    offsets=feature.new_tensor([(x,y) for x in (-.4,0,.4) for y in (-.4,0,.4)])
    xy=offsets[None]*boxes[:,None,3:5];c=boxes[:,6].cos()[:,None];s=boxes[:,6].sin()[:,None]
    sample=torch.stack((c*xy[...,0]-s*xy[...,1],s*xy[...,0]+c*xy[...,1]),-1)+boxes[:,None,:2]
    v=F.grid_sample(feature.float(),(sample/51.2)[None],align_corners=False,padding_mode='zeros')[0]
    return v.mean(-1).T

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/visual_latent'));p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--device',default='cuda:0');p.add_argument('--vlm',type=Path,default=Path('Qwen-Drive-1.0-4B'));p.add_argument('--perception',type=Path,default=Path('Qwen-Drive-1.0-4B/perception'));p.add_argument('--dtype',default='bfloat16');p.add_argument('--attn-implementation',default='sdpa')
    args=p.parse_args();torch.set_num_threads(4);model,processor,_=_load_models(args)
    rows=json.loads((args.root/'manifest.json').read_text())['frames'];cache=args.root/'features';cache.mkdir(exist_ok=True);start=time.perf_counter();done=0
    for i,row in enumerate(rows):
        if i%args.workers!=args.worker:continue
        path=cache/(row['key']+'.npy');target=cache/(row['key']+'_targets.npz')
        if path.exists() and target.exists():continue
        inputs,metas=processor(PerceptionFrame(row['path']),device=args.device)
        with torch.inference_mode():
            result=model.infer(inputs,metas,latent_only=True,latent_size=None,latent_channels=None)
            feature=torch.as_tensor(result['bev_feat'],device=args.device)[None]
            with np.load(row['labels']) as z:
                boxes=torch.as_tensor(z['boxes'],device=args.device);ids=z['ids'];category=z['category']
                roi=roi_features(feature,boxes).cpu().numpy().astype(np.float16)
            # Deterministic spatial samples for unsupervised visual-codec fitting.
            sample=feature[0].float().flatten(1)[:,::79].T.cpu().numpy().astype(np.float16)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,result['bev_feat'])
        tmp.replace(path)
        np.savez_compressed(target,roi=roi,ids=ids,category=category,spatial_sample=sample)
        done+=1
        if done%10==0:print(json.dumps(dict(worker=args.worker,completed=done,frame=row['key'],seconds=round(time.perf_counter()-start,1),shape=list(feature.shape))),flush=True)
    atomic_json(args.root/f'export_worker{args.worker}.json',dict(complete=True,assigned=sum(i%args.workers==args.worker for i in range(len(rows))),new=done,seconds=time.perf_counter()-start))
if __name__=='__main__':main()
