"""Export pre-output-decoder ego BEV latents from four historical camera sets."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ..waymo.export_latents import _load_models
from qwen_drive_perception.dataset import PerceptionFrame
from ..object_metrics import atomic_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('outputs/world_model/bev_object_adapter'))
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--device',default='cuda:0');p.add_argument('--vlm',type=Path,default=Path('Qwen-Drive-1.0-4B'))
    p.add_argument('--perception',type=Path,default=Path('Qwen-Drive-1.0-4B/perception'))
    p.add_argument('--dtype',default='bfloat16');p.add_argument('--attn-implementation',default='sdpa')
    args=p.parse_args();torch.set_num_threads(4);torch.cuda.set_device(args.device)
    manifest=json.loads((args.root/'source/manifest.json').read_text())
    rows=[e['history'][i] for e in manifest['entries'] for i in (0,5,10,15)]
    cache=args.root/'features';cache.mkdir(exist_ok=True)
    model,processor,_=_load_models(args)
    if args.worker==0:atomic_json(args.root/'feature_protocol.json',dict(
        source='QD bev_ego_feat_2d before detection/map output decoding',shape=[256,100,100],
        bounds=[-51.2,51.2,-51.2,51.2],axes='rows=y, columns=x',
        input='Four actual historical five-camera image sets; no detected boxes or future images',
        frozen='Released QD VLM and shared BEV backbone; detection-only adapter does not change shared BEV'))
    for i,r in enumerate(rows):
        if i%args.workers!=args.worker:continue
        path=cache/(r['key']+'.npz')
        if path.exists():continue
        frame=PerceptionFrame(r['path']);inputs,metas=processor(frame,device=args.device)
        result=model.infer(inputs,metas,latent_only=True,latent_size=(100,100),latent_channels=None)
        np.savez_compressed(path,feature=result['bev_feat'],timestamp=r['timestamp'])
        print(r['key'],flush=True)

if __name__=='__main__':main()
