"""Live regression check and English before/after/GT figures (not cache-only)."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('outputs/perception_finetune'))
    p.add_argument('--checkpoint',type=Path,default=Path('outputs/perception_finetune/run_lr1e-05_replay10_protected-five/best.pt'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--vlm',type=Path,default=Path('Qwen-Drive-1.0-4B'))
    p.add_argument('--perception',type=Path,default=Path('Qwen-Drive-1.0-4B/perception'))
    p.add_argument('--dtype',default='bfloat16')
    p.add_argument('--attn-implementation',default='sdpa')
    args=p.parse_args(); torch.set_num_threads(4); torch.cuda.set_device(args.device)
    from qwen_drive_world_model.waymo.export_latents import _load_models
    from qwen_drive_world_model.waymo.pack_waymo import _write_teacher_frame
    from qwen_drive_perception.dataset import PerceptionFrame
    from .integration import attach_five_camera_branches
    import e2e_proto
    model,processor,_=_load_models(args)
    manifest=json.loads((args.output/'query_manifest.json').read_text())['entries']
    selected=[r for r in manifest if r['cameras']==5 and r['split'] in ('development','holdout')]
    figure_tokens={r['token'] for r in selected if r['split']=='holdout'}
    figure_tokens=set(sorted(figure_tokens)[::8][:4])
    selected += [next(r for r in manifest if r['cameras']==8 and r['split']==s) for s in ('development','holdout')]
    baseline={}; inputs_by_token={}
    raw_baseline={}; raw_actual={}; captured={}
    def capture(module,inputs,output):
        captured['cls']=output['all_cls_scores'][-1][0].detach().float().cpu()
        captured['box']=output['all_bbox_preds'][-1][0].detach().float().cpu()
    capture_hook=model.bev_modeling.head.register_forward_hook(capture)
    for r in selected:
        scratch=None
        if r['cameras']==8:
            rec=r['record']; raw=e2e_proto.read_record(Path(rec['shard']),rec['byte_offset'],rec['byte_length'])
            scratch=args.output/'verify_scratch'; _write_teacher_frame(scratch,e2e_proto.parse_e2ed_frame(raw),raw)
            frame=PerceptionFrame(scratch)
        else: frame=PerceptionFrame(r['path'])
        inputs,meta=processor(frame,device=args.device)
        # CPU inputs are small enough to hold; avoid repeat JPEG and token work.
        inputs_by_token[r['token']]=(inputs,meta)
        baseline[r['token']]=model.infer(inputs,meta)
        raw_baseline[r['token']]=dict(captured)
        if scratch: shutil.rmtree(scratch)
    hook=attach_five_camera_branches(model,args.checkpoint)
    model.eval()
    rows=[]; figures=args.output/'figures'; figures.mkdir(exist_ok=True)
    for r in selected:
        inputs,meta=inputs_by_token[r['token']]
        with torch.inference_mode(): actual=model.infer(inputs,meta)
        raw_actual[r['token']]=dict(captured)
        before=baseline[r['token']]
        # Shape and value equality for the protected eight-camera branch.
        checks={k:bool(np.array_equal(before[k],actual[k])) for k in ('boxes','scores','labels','map','occ')}
        rows.append(dict(token=r['token'],cameras=r['cameras'],exact_equal=checks))
        if r['cameras']==8 and not all(checks.values()):
            raise AssertionError(f'Protected eight-camera regression failed: {checks}')
        if r['cameras']==5:
            if not checks['map'] or not checks['occ']: raise AssertionError('Frozen semantic outputs changed')
            if r['token'] in figure_tokens: plot(r,before,actual,figures)
        print(json.dumps(rows[-1]),flush=True)
    hook.remove(); capture_hook.remove()
    from .train import evaluate
    live_metrics={}
    for split in ('development','holdout'):
        base_samples=[]; actual_samples=[]
        for row in selected:
            if row['cameras']!=5 or row['split']!=split: continue
            with np.load(args.output/'queries'/f"{row['token']}.npz") as z:
                target={k:torch.as_tensor(z[k].copy()) for k in ('boxes','labels','positive','query_visible')}
            base_samples.append(dict(target,**raw_baseline[row['token']]))
            actual_samples.append(dict(target,**raw_actual[row['token']]))
        live_metrics[split]=dict(baseline=evaluate(None,base_samples,base=True),adapted=evaluate(None,actual_samples,base=True))
    (args.output/'live_metrics.json').write_text(json.dumps(live_metrics,indent=2)+'\n')
    (args.output/'live_verification.json').write_text(json.dumps(dict(checks=rows,
        note='5-camera live BF16 path vs baseline; eight-camera exact equality checks include decoded detection/map/occupancy. Cached training uses FP32 branch residuals; live numeric results can differ.'),indent=2)+'\n')


def plot(row,before,after,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from qwen_drive_perception.dataset import PerceptionFrame
    frame=PerceptionFrame(row['path']); gt=frame.gt
    fig=plt.figure(figsize=(15,9),layout='constrained')
    grid=fig.add_gridspec(2,5,height_ratios=[1,3])
    for i,cam in enumerate(frame.cam_order):
        ax=fig.add_subplot(grid[0,i]); ax.imshow(frame.image(cam)); ax.set_title(cam,fontsize=9); ax.axis('off')
    colors={0:'#f28e2b',4:'#e15759',2:'#59a14f'}
    def draw(ax,boxes,labels):
        for b,label in zip(boxes,labels):
            if label not in colors: continue
            x,y,z,dx,dy,h,yaw=b[:7]
            corners=np.array([[dx/2,dy/2],[dx/2,-dy/2],[-dx/2,-dy/2],[-dx/2,dy/2]])
            R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            xy=corners@R.T+[x,y]
            ax.add_patch(Polygon(xy[:,[1,0]],facecolor=colors[int(label)],edgecolor=colors[int(label)],alpha=.45,lw=1))
        ax.set(xlim=(40,-40),ylim=(-40,60),xlabel='Left y (m)',ylabel='Forward x (m)')
        ax.set_aspect('equal'); ax.grid(alpha=.15); ax.scatter([0],[0],c='black',marker='^',s=50)
    bottom=grid[1,:].subgridspec(1,3)
    for j,(title,result) in enumerate([('Original QD (5 cameras)',before),('Fine-tuned detection branch',after),('Visible Waymo 3D boxes (GT)',None)]):
        ax=fig.add_subplot(bottom[0,j])
        if result is None:
            positive=gt['positive']; draw(ax,gt['boxes'][positive],gt['labels'][positive])
        else:
            keep=(result['scores']>=.3)&np.isin(result['labels'],[0,2,4])
            draw(ax,result['boxes'][keep],result['labels'][keep])
        ax.set_title(title,fontsize=10)
    fig.suptitle(f"Waymo Perception | {row['token']}\nOrange: vehicle / Red: pedestrian / Green: cyclist | score >= 0.3",fontsize=10)
    fig.savefig(output/f"{row['token']}.png",dpi=150); plt.close(fig)

if __name__=='__main__': main()
