"""Compare full perception and latent-only taps on real five/eight camera inputs."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import torch
from .export import _load_models,PerceptionFrame
from ..waymo.pack_waymo import _write_teacher_frame,e2e_proto
from ..object_metrics import atomic_json

def main():
    root=Path('outputs/world_model/bev_object_adapter')
    args=argparse.Namespace(vlm=Path('Qwen-Drive-1.0-4B'),perception=Path('Qwen-Drive-1.0-4B/perception'),dtype='bfloat16',device='cuda:0',attn_implementation='sdpa')
    torch.set_num_threads(4)
    model,processor,_=_load_models(args)
    entry=json.loads((root/'source/manifest.json').read_text())['entries'][0]
    scratch=root/'feature_api_scratch'
    record=json.loads(Path('outputs/perception_finetune/replay_manifest.json').read_text())['entries'][0]['record']
    payload=e2e_proto.read_record(record['shard'],record['byte_offset'],record['byte_length'])
    _write_teacher_frame(scratch,e2e_proto.parse_e2ed_frame(payload),payload)
    results={}
    try:
        for name,path in [('five_camera',Path(entry['history'][15]['path'])),('eight_camera',scratch)]:
            inputs,metas=processor(PerceptionFrame(path),device=args.device)
            with torch.inference_mode():
                full=model.infer(inputs,metas,return_latent=True,latent_size=(100,100),latent_channels=None)
                tap=model.infer(inputs,metas,latent_only=True,latent_size=(100,100),latent_channels=None)
            delta=np.abs(full['bev_feat'].astype('float32')-tap['bev_feat'].astype('float32'))
            assert np.array_equal(full['bev_feat'],tap['bev_feat']),float(delta.max())
            results[name]=dict(cameras=len(metas['cam_order']),shape=list(tap['bev_feat'].shape),max_absolute_difference=float(delta.max()))
            print(name,results[name],flush=True)
        atomic_json(root/'feature_api_verification.json',results)
    finally:shutil.rmtree(scratch,ignore_errors=True)
if __name__=='__main__':main()
