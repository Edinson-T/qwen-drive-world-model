"""Cache final decoder queries from real five-camera and replay eight-camera inputs."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import torch
import numpy as np
from .data import visibility


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('outputs/perception_finetune'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--vlm',type=Path,default=Path('Qwen-Drive-1.0-4B'))
    p.add_argument('--perception',type=Path,default=Path('Qwen-Drive-1.0-4B/perception'))
    p.add_argument('--dtype',default='bfloat16')
    p.add_argument('--attn-implementation',default='sdpa')
    args=p.parse_args()
    torch.set_num_threads(4); torch.cuda.set_device(args.device)
    from qwen_drive_world_model.waymo.export_latents import _load_models
    from qwen_drive_perception.dataset import PerceptionFrame
    from qwen_drive_world_model.waymo.pack_waymo import _write_teacher_frame
    import e2e_proto
    rows=json.loads((args.output/'manifest.json').read_text())['entries']
    replay=json.loads(Path('outputs/perception_finetune/replay_manifest.json').read_text())['entries']
    rows.extend(replay)
    (args.output/'queries').mkdir(exist_ok=True)
    if args.worker==0:
        (args.output/'query_manifest.json').write_text(json.dumps(dict(entries=rows),indent=2))
    model,processor,_=_load_models(args)
    head=model.bev_modeling.head
    # Cache modules rather than reinitializing layers. Only these exact copies
    # are optimized. Last-layer reg refinement cannot change earlier queries.
    if args.worker==0:
        torch.save(dict(cls=copy.deepcopy(head.cls_branches[-1]).cpu().float(),
                        reg=copy.deepcopy(head.reg_branches[-1]).cpu().float(),
                        pc_range=head.pc_range,base_checkpoint=str(args.perception.resolve())),args.output/'branches.pt')
    for i,row in enumerate(rows):
        if i%args.workers!=args.worker: continue
        path=args.output/'queries'/f"{row['token']}.npz"
        if path.exists(): continue
        scratch=None
        if row['cameras']==8:
            r=row['record']
            raw=e2e_proto.read_record(Path(r['shard']),r['byte_offset'],r['byte_length'])
            f=e2e_proto.parse_e2ed_frame(raw)
            if len(f.images)!=8: raise ValueError('Replay requires eight real cameras')
            expected,number=row['token'].rsplit('-',1)
            scene,actual=f.context_name.rsplit('-',1)
            if expected!=scene or int(number)!=int(actual): raise ValueError('Replay identity mismatch')
            scratch=args.output/f'scratch{args.worker}'
            _write_teacher_frame(scratch,f,raw)
            frame=PerceptionFrame(scratch)
        else:
            frame=PerceptionFrame(row['path'])
        inputs,metas=processor(frame,device=args.device)
        captured={}
        def cls_hook(module,inputs,output):
            captured['query']=inputs[0].detach().clone()
        def reg_hook(module,inputs,output):
            captured['reg']=output.detach().clone()
        def out_hook(module,inputs,output):
            captured['cls']=output['all_cls_scores'][-1].detach().clone()
            captured['box']=output['all_bbox_preds'][-1].detach().clone()
        hooks=[head.cls_branches[-1].register_forward_hook(cls_hook),head.reg_branches[-1].register_forward_hook(reg_hook),head.register_forward_hook(out_hook)]
        try:
            with torch.inference_mode(): model.infer(inputs,metas)
        finally:
            for h in hooks: h.remove()
        fields={k:v[0].float().cpu().numpy() for k,v in captured.items()}
        if row['cameras']==5:
            gt=frame.gt
            fields.update({k:gt[k] for k in ('boxes','labels','positive','projections','image_shapes','valid_pixels')})
            xyz=fields['box'][:,[0,1,4]]
            fields['query_visible']=visibility(xyz,gt['projections'],gt['image_shapes'],gt['valid_pixels'])
        np.savez_compressed(path,**fields)
        if scratch: shutil.rmtree(scratch)
        print(row['cameras'],row['split'],row['token'],flush=True)

if __name__=='__main__': main()
