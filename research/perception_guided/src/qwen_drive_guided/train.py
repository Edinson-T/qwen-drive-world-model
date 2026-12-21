"""Staged training of the ONE specified model, with real-data preflight gates."""
import argparse
import json
import os
from pathlib import Path
import time
import torch
from safetensors.torch import load_file
from qwen_drive.configuration_qwen_drive import QwenDriveConfig
from qwen_drive.planning_expert import PlanningExpert
from qwen_drive.trajectory import normalize_history, normalize_trajectory
from .cache import sha256, ROOT
from .evaluation import evaluate, move, sample_kwargs
from .model import GuidedConfig, GuidedPlanningExpert
from .objective import sample_flow, flow_loss


def load_base(model_dir, device):
    config = QwenDriveConfig.from_pretrained(model_dir)
    base = PlanningExpert(config.expert_config,config.num_future_points,config.num_history_points,
                          config.trajectory_point_dim,'sdpa').to(dtype=torch.bfloat16)
    state = load_file(str(model_dir/'planner-rl/model.safetensors'))
    state = {k.removeprefix('planning_expert.'):v for k,v in state.items()}
    base.load_state_dict(state,strict=True)
    return base.to(device).eval().requires_grad_(False), config


def manifests(train_root,val_root):
    a,b = [json.loads((p/'manifest.json').read_text()) for p in (train_root,val_root)]
    if (a['split'],b['split']) != ('training','val'):
        raise ValueError('requires official training and val caches; test is never accepted')
    if any(m['dataset'] != 'Waymo Open Dataset E2E' or m['mode'] != 'direct_planning' for m in (a,b)):
        raise ValueError('only direct-planning WOD-E2E caches accepted')
    if not a['entries'] or not b['entries']: raise ValueError('empty train or validation split')
    if {e['scene_token'] for e in a['entries']} & {e['scene_token'] for e in b['entries']}:
        raise ValueError('train/validation scene leakage')
    for key in ('vlm_sha256','planner_sha256','perception_sha256','model_config'):
        if a[key] != b[key]: raise ValueError(f'incompatible cache provenance: {key}')
    return [train_root/e['path'] for e in a['entries']], [val_root/e['path'] for e in b['entries']], a


def loss_on_row(m, row, config, fixed=None, forward=None):
    device = row['bev_latent'].device
    scale = torch.tensor(config.trajectory_scale,device=device)
    target = normalize_trajectory(row['future'][None].float(),scale)
    x,t,n = sample_flow(target) if fixed is None else fixed
    i = row['inputs']
    history = m.encode_history(normalize_history(i['history'].float(),scale),i['nav_command'],
                               i['history_velocity'].float(),i['history_acceleration'].float())
    kwargs = dict(waypoints=x,flow_time=t,history_queries=history,scene_cache=row['scene_cache'],
                  position_anchor=row['position_anchor'],nav_command=i['nav_command'],ego_status=i['ego_status'],
                  bev_tokens=m.prepare_bev(row['bev_latent']))
    pred = m.predict_endpoint(**kwargs) if forward is None else forward(**kwargs)
    return flow_loss(pred,target,x,t,n)


def assert_gradients(m):
    for name,p in m.named_parameters():
        if p.requires_grad:
            if p.grad is None or not torch.isfinite(p.grad).all(): raise RuntimeError(f'invalid gradient: {name}')
        elif p.grad is not None: raise RuntimeError(f'frozen parameter has gradient: {name}')


def write_json(path,value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)); tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['preflight','pilot','full'])
    p.add_argument('--train-cache',required=True,type=Path)
    p.add_argument('--val-cache',required=True,type=Path)
    p.add_argument('--model',type=Path,default=ROOT/'Qwen-Drive-1.0-4B')
    p.add_argument('--config',type=Path,default=ROOT/'research/perception_guided/configs/proposed.json')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--previous-stage',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--eval-every',type=int,default=50)
    p.add_argument('--gradient-accumulation',type=int,default=8)
    p.add_argument('--learning-rate',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--candidates',type=int,default=16)
    p.add_argument('--solver-steps',type=int,default=10)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--feature-device',default='cuda:1',help='online frozen VLM/perception device')
    a = p.parse_args()
    if min(a.steps,a.eval_every,a.gradient_accumulation,a.candidates,a.solver_steps) < 1: p.error('counts must be positive')
    if not 0<a.learning_rate<=1e-4: p.error('low SFT learning rate required (0,1e-4]')
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable: preflight/training NOT started')
    world = int(os.environ.get('WORLD_SIZE','1')); rank = int(os.environ.get('RANK','0'))
    if a.stage=='preflight' and world!=1: raise ValueError('preflight must run on one GPU')
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}" if world>1 else a.device)
    torch.cuda.set_device(device)
    if world>1: torch.distributed.init_process_group('nccl')
    torch.manual_seed(a.seed+rank)
    train_paths,val_paths,cache_meta = manifests(a.train_cache,a.val_cache)
    cfg = GuidedConfig(**json.loads(a.config.read_text()))
    if not cfg.enabled: raise ValueError('training expects proposed config enabled')
    implementation_hash = __import__('hashlib').sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    protocol = dict(implementation_sha256=implementation_hash, config=cfg.to_dict(),train_manifest_sha256=sha256(a.train_cache/'manifest.json'),
                    val_manifest_sha256=sha256(a.val_cache/'manifest.json'),planner_sha256=sha256(a.model/'planner-rl/model.safetensors'),
                    model_config_sha256=sha256(a.model/'config.json'),seed=a.seed,candidates=a.candidates,solver_steps=a.solver_steps,
                    learning_rate=a.learning_rate,gradient_accumulation=a.gradient_accumulation)
    # Normalize tuples to lists for comparisons against JSON.
    protocol = json.loads(json.dumps(protocol))
    if protocol['planner_sha256'] != cache_meta['planner_sha256']: raise ValueError('cache planner differs from loaded RL base')
    if a.stage != 'preflight':
        if a.previous_stage is None: raise ValueError('previous-stage result required')
        prior = json.loads(a.previous_stage.read_text())
        required = 'preflight' if a.stage=='pilot' else 'pilot'
        if prior.get('stage') != required or not prior.get('passed') or prior.get('protocol') != protocol:
            raise ValueError('previous stage must pass with exactly the same data/config/protocol')
    if rank==0:
        a.output.mkdir(parents=True,exist_ok=True)
        if any(a.output.iterdir()): raise FileExistsError('output must be empty; use a fresh run directory')
        write_json(a.output/'run_config.json',dict(stage=a.stage,protocol=protocol,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}))
    if world>1: torch.distributed.barrier()
    if a.stage == 'pilot': train_paths = train_paths[:64]
    online = any(json.loads((root/'manifest.json').read_text()).get('cache_mode') == 'online' for root in (a.train_cache,a.val_cache))
    if online and world>1: raise ValueError('online uses two-GPU pipeline; use single process with --device cuda:0 --feature-device cuda:1')
    if online:
        from .rows import FrozenRows
        loader = FrozenRows((a.train_cache,a.val_cache),a.model,a.feature_device,device)
    else:
        loader = lambda path: move(torch.load(path,map_location='cpu',weights_only=True),device)
    base,config = load_base(a.model,device)
    first = loader(train_paths[0])
    if not torch.isfinite(first['bev_latent']).all() or first['bev_latent'].float().std() == 0:
        raise RuntimeError('degenerate raw BEV latent; verify extraction and cross-device transfer')
    if a.stage == 'full':
        a.steps=max(a.steps,__import__('math').ceil(len(train_paths)/(a.gradient_accumulation*world)))
    scale = torch.tensor(config.trajectory_scale,device=device)
    if a.stage=='preflight':
        kw = sample_kwargs(first,scale,config,a.candidates,a.seed,a.solver_steps)
        torch.cuda.synchronize(device); baseline_start=time.perf_counter()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): baseline = base.sample(**kw)
        torch.cuda.synchronize(device); baseline_ms=(time.perf_counter()-baseline_start)*1000
    m = GuidedPlanningExpert(base,cfg).to(device)
    if a.resume:
        saved = torch.load(a.resume,map_location='cpu',weights_only=True)
        if saved['protocol'] != protocol: raise ValueError('resume protocol mismatch')
        m.load_trainable(saved['trainable'])
    parameters = [p for p in m.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=a.learning_rate,weight_decay=.01)
    if a.resume:
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng_cpu'])
        torch.cuda.set_rng_state(saved['rng_cuda'],device)
    if a.stage=='preflight':
        if a.resume: raise ValueError('zero-gate preflight must start from untouched QD-RL')
        m.eval()
        torch.cuda.synchronize(device); proposed_start=time.perf_counter()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            proposed = m.sample(**kw,bev_tokens=m.prepare_bev(first['bev_latent']))
        torch.cuda.synchronize(device); proposed_ms=(time.perf_counter()-proposed_start)*1000
        maximum = float((baseline-proposed).abs().max())
        if maximum != 0.: raise RuntimeError(f'zero-gate released-weight solver parity failed: {maximum}')
        fixed = sample_flow(normalize_trajectory(first['future'][None].float(),scale))
        seen,losses = set(),[]
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
        start = time.perf_counter()
        for step in range(a.steps):
            m.train(); optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss,_ = loss_on_row(m,first,config,fixed)
            loss.backward(); assert_gradients(m)
            seen.update(n for n,p in m.named_parameters() if p.requires_grad and p.grad.abs().sum()>0)
            torch.nn.utils.clip_grad_norm_(parameters,1.); optimizer.step(); losses.append(float(loss.detach()))
        torch.cuda.synchronize(device)
        missing = sorted({n for n,p in m.named_parameters() if p.requires_grad}-seen)
        passed = not missing and losses[-1]<losses[0]*.8
        write_json(a.output/'preflight.json',dict(stage='preflight',passed=passed,protocol=protocol,
                   baseline_planner_latency_ms=baseline_ms,proposed_planner_latency_ms=proposed_ms,
                   feature_gpu_peak_memory_bytes=torch.cuda.max_memory_allocated(loader.feature_device) if online else None,
                   latency_note='single correctness-pass timings, not warmed benchmark; compare command performs warmup',
                   zero_gate_max_abs_error=maximum,overfit_initial_loss=losses[0],overfit_final_loss=losses[-1],
                   missing_nonzero_gradients=missing,steps=a.steps,seconds=time.perf_counter()-start,steps_per_second=a.steps/(time.perf_counter()-start),
                   peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device),trainable_parameters=sum(p.numel() for p in parameters)))
        if not passed: raise RuntimeError('real-data preflight failed; inspect report, do not scale training')
        return
    # Only base tensors frozen before insertion; original attention is still evaluated normally.
    m.forward = m.predict_endpoint
    forward = torch.nn.parallel.DistributedDataParallel(m,device_ids=[device.index]) if world>1 else None
    sampler = torch.utils.data.DistributedSampler(train_paths,num_replicas=world,rank=rank,shuffle=True,seed=a.seed)
    epoch,order,cursor = 0,[],0
    best = float(saved.get('validation_RFS',-float('inf'))) if a.resume else -float('inf')
    if a.resume and rank==0: torch.save(saved,a.output/'best.pt')
    m.train(); optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter(); torch.cuda.reset_peak_memory_stats(device)
    for step in range(1,a.steps+1):
        total = 0.
        for micro in range(a.gradient_accumulation):
            if cursor>=len(order):
                sampler.set_epoch(epoch); order=list(sampler); cursor=0; epoch+=1
            path = train_paths[order[cursor]]; cursor+=1
            row = loader(path)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss,parts = loss_on_row(m,row,config,forward=forward)
            (loss/a.gradient_accumulation).backward(); total+=float(loss.detach())/a.gradient_accumulation
        assert_gradients(m)
        torch.nn.utils.clip_grad_norm_(parameters,1.); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        if rank==0:
            torch.cuda.synchronize(device)
            with (a.output/'train.jsonl').open('a') as f: f.write(json.dumps(dict(step=step,loss=total,flow_loss=float(parts['flow']),delta1=float(parts['delta1']),delta2=float(parts['delta2']),elapsed_s=time.perf_counter()-start,
                   peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device)))+'\n')
        if step%a.eval_every==0 or step==a.steps:
            if world>1: torch.distributed.barrier()
            if rank==0:
                metrics = evaluate(m,val_paths,config,device,a.candidates,a.seed,a.solver_steps,row_loader=loader)
                write_json(a.output/f'validation_step{step}.json',metrics)
                state = dict(trainable=m.trainable_state_dict(),optimizer=optimizer.state_dict(),protocol=protocol,
                             step=step,validation_RFS=metrics['RFS'],rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(device))
                torch.save(state,a.output/'last.pt')
                if metrics['RFS']>best:
                    best=metrics['RFS']; torch.save(state,a.output/'best.pt')
                write_json(a.output/f'{a.stage}.json',dict(stage=a.stage,passed=step==a.steps,protocol=protocol,
                           best_validation_RFS=best,steps=step,world_size=world,train_scenes=len(train_paths),validation_scenes=len(val_paths)))
            if world>1: torch.distributed.barrier()
            m.train()
    if world>1: torch.distributed.destroy_process_group()

if __name__ == '__main__': main()
