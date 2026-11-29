"""Three bounded diagnostics: GT transfer, resolution, visual/geometry separation."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .metrics import Metrics,matching
from ..bev_object_adapter.data import load_data
from ..bev_object_adapter.inference import BEVObjectWorldModel
from ..bev_object_adapter.proposals import PretrainedQueries
from ..object_latent_motion import ObjectBoxAutoencoder,box_state,decode_prediction
from ..transformer_latent_motion import TransformerConfig,TransformerLatentPredictor,HORIZONS
from ..instance_motion_model import history_features
from ..object_metrics import atomic_json

@torch.inference_mode()
def oracle(args):
    saved=torch.load('outputs/world_model/transformer_latent_multi_horizon/best.pt',map_location=args.device,weights_only=True)
    ae=ObjectBoxAutoencoder().to(args.device);ae.load_state_dict(saved['autoencoder']);ae.eval()
    wm=TransformerLatentPredictor(TransformerConfig(**saved['config'])).to(args.device);wm.load_state_dict(saved['model']);wm.eval()
    metrics={s:Metrics() for s in ('development','holdout')};distribution=[]
    for row in load_data(args.source,args.device,load_features=False,splits=set(metrics)):
        history=row['history'];current=row['current'];mask=row['history_mask'].clone();mask[:,-1]=True
        motion,bases,_,_=history_features(history,mask,row['category'])
        reference=current[:,None].expand(-1,4,-1);z=ae.encoder(box_state(history,reference))
        prior=torch.cat((bases[:,0]/current[:,2:4].clamp_min(1),torch.zeros_like(current[:,:1]),torch.ones_like(current[:,:1]),torch.zeros_like(current[:,:2])),-1)[:,None].expand(-1,4,-1).clone()
        prior[...,:2]*=current.new_tensor(HORIZONS)[None,:,None]
        future,presence=wm(z,mask,motion[:,28:],ae.encoder(prior));state=ae.decoder(future)
        decoded=decode_prediction(state.reshape(-1,6),reference.reshape(-1,5),None).reshape(-1,4,5)
        distribution.append(z[mask].cpu())
        out=dict(current=current.cpu().numpy(),category=row['category'].cpu().numpy(),current_score=np.ones(len(current)),
            future=decoded.cpu().numpy(),score=presence.sigmoid().cpu().numpy(),history=history.cpu().numpy())
        metrics[row['split']].update(row,out,.5)
    z=torch.cat(distribution)
    report=dict(results={s:m.result() for s,m in metrics.items()},latent_std_per_channel=z.std(0).tolist(),latent_norm_mean=float(z.norm(dim=-1).mean()),
        limitation='GT IDs and GT current queries are oracle diagnostic only; no absent-current entrants can be forecast. Uses existing camera-visible history mask, not hidden GT histories.')
    atomic_json(args.output/'gt_oracle.json',report);print(json.dumps(report),flush=True)

@torch.inference_mode()
def errors(args):
    api=BEVObjectWorldModel(args.source/'runs/active_seed44/best.pt',args.device);model=api.model
    metrics={s:Metrics() for s in ('development','holdout')};diagnosis=[];timings=[];latents=[];target_latents=[]
    for row in load_data(args.source,args.device,splits=set(metrics)):
        feature=row['feature'][None]
        torch.cuda.synchronize();start=time.perf_counter();out=model(feature);torch.cuda.synchronize();timings.append((time.perf_counter()-start)*1000)
        probs=out['category_logits'][0].softmax(-1);score,category=probs[:,:3].max(-1)
        obj=dict(current=out['current'][0].cpu().numpy(),category=category.cpu().numpy(),current_score=score.cpu().numpy(),
            future=out['future'][0].cpu().numpy(),score=(score[:,None]*out['future_presence'][0].sigmoid()).cpu().numpy(),history=out['history_boxes'][0].cpu().numpy())
        metrics[row['split']].update(row,obj,api.threshold)
        score_dir=args.output/'current_scores';score_dir.mkdir(exist_ok=True)
        np.savez_compressed(score_dir/(row['scene']+'.npz'),score=score.cpu().numpy())
        _,reference,_,_=model.extractor(feature[:,-1]);current=out['current'][0]
        gt=row['current'];distance=torch.cdist(reference[0,:,:2],gt[:,:2]);distance2=torch.cdist(current[:,:2],gt[:,:2])
        nearest=distance.argmin(0);counts=torch.bincount(distance.argmin(1),minlength=len(gt)) if len(gt) else torch.zeros(0,device=args.device)
        a,b=matching(obj['current'],obj['category'],gt.cpu().numpy(),row['category'].cpu().numpy())
        if len(a):
            pred=out['history_latent'][0,a];teacher=model.ae.encoder(box_state(row['history'][b],current[a,None].expand(-1,4,-1)))
            latents.append(pred.flatten(0,1).cpu());target_latents.append(teacher.flatten(0,1).cpu())
        state=model.ae.decoder(out['history_latent'][0,:,-1]);state_boxes=decode_prediction(state,current,None)
        diagnosis.append(dict(scene=row['scene'],native_recall2m=float((distance.min(0).values<2).float().mean()),
            adapted_recall2m=float((distance2.min(0).values<2).float().mean()),duplicate_near_gt_fraction=float(((distance2<2).sum(0)-1).clamp_min(0).sum()/((distance2<2).sum().clamp_min(1))),native_recall_outside_4m=float((distance.min(0).values>4).float().mean()),
            center_correction_max=float((current[:,:2]-reference[0,:,:2]).abs().max()),
            current_latent_decoder_center_disagreement=float((state_boxes[:,:2]-current[:,:2]).norm(dim=-1).mean()),
            presence_min=float(out['future_presence'].sigmoid().min()),presence_max=float(out['future_presence'].sigmoid().max())))
    pred=torch.cat(latents);teacher=torch.cat(target_latents)
    fresh=model.ae.encoder(model.neutral.new_tensor([[0,0,0,1,0,0]]))[0]
    report=dict(results={s:m.result() for s,m in metrics.items()},scenes=diagnosis,
        raw_latent_smooth_l1=float(F.smooth_l1_loss(pred,teacher)),normalized_latent_smooth_l1=float(F.smooth_l1_loss(F.layer_norm(pred,(16,)),F.layer_norm(teacher,(16,)))),
        predicted_std=pred.std(0).tolist(),teacher_std=teacher.std(0).tolist(),predicted_norm=float(pred.norm(dim=-1).mean()),teacher_norm=float(teacher.norm(dim=-1).mean()),
        neutral_buffer_max_error=float((fresh-model.neutral).abs().max()),latency_ms_median=float(np.median(timings[1:])),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,
        timing_scope='Cached BEV -> object queries + adapter + WM, batch1. QD image encoder and cache I/O excluded.')
    atomic_json(args.output/'baseline_errors.json',report);print(json.dumps(report),flush=True)

@torch.inference_mode()
def resolution(args):
    from ..waymo.export_latents import _load_models
    from qwen_drive_perception.dataset import PerceptionFrame
    q=PretrainedQueries().to(args.device).eval()
    model,processor,_=_load_models(argparse.Namespace(vlm=Path('Qwen-Drive-1.0-4B'),perception=Path('Qwen-Drive-1.0-4B/perception'),dtype='bfloat16',device=args.device,attn_implementation='sdpa'))
    rows=load_data(args.source,args.device,load_features=False,splits={'development'})
    report={};full_metrics={size:Metrics() for size in (200,100,20)}
    for row in rows:
        entry=row['entry']['history'][15];inputs,metas=processor(PerceptionFrame(entry['path']),device=args.device)
        result=model.infer(inputs,metas,latent_only=True,latent_size=None,latent_channels=None)
        feature=torch.as_tensor(result['bev_feat'],device=args.device)[None]
        for size in (200,100,20):
            reduced=F.adaptive_avg_pool2d(feature.float(),(size,size)).to(torch.bfloat16)
            _,box,logits,_=q(reduced);prob=logits[0].softmax(-1);score,category=prob[:,:3].max(-1)
            # Current-only via equal placeholder future; future fields not reported.
            obj=dict(current=box[0].cpu().numpy(),category=category.cpu().numpy(),current_score=score.cpu().numpy(),
                future=box[0,:,None].expand(-1,4,-1).cpu().numpy(),score=score[:,None].expand(-1,4).cpu().numpy())
            full_metrics[size].update(row,obj,.3)
    for size,m in full_metrics.items():report[str(size)]=m.result()['current']
    report['scope']='Same four development images, same frozen native 900-query decoder and adapted last branches, threshold .3; 20-grid is a stress test of decoder detail, not the old adapter itself.'
    atomic_json(args.output/'resolution.json',report);print(json.dumps(report),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['oracle','errors','resolution']);p.add_argument('--device',default='cuda:0')
    p.add_argument('--source',type=Path,default=Path('outputs/world_model/bev_object_adapter'));p.add_argument('--output',type=Path,default=Path('outputs/world_model/visual_latent/diagnostics'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    globals()[args.mode](args)
if __name__=='__main__':main()
