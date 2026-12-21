"""Matched first-candidate evaluation; label-based selection is oracle-only."""
import time
import numpy as np
import torch
from qwen_drive.metrics import rater_feedback_score, waymo_displacement_metrics
from qwen_drive.trajectory import normalize_history, denormalize_trajectory, resample_to_4hz


def move(x, device):
    if torch.is_tensor(x):
        target = torch.device(device)
        # This host advertises P2P but direct cuda:1 -> cuda:0 copies silently
        # returned zeros in a reproducible random-tensor check. Preserve exact
        # frozen features through host staging without changing system settings.
        if x.is_cuda and target.type == 'cuda' and x.device.index != target.index:
            return x.cpu().to(target)
        return x.to(target)
    if isinstance(x,dict): return {k:move(v,device) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return type(x)(move(v,device) for v in x)
    return x


def sample_kwargs(row, scale, config, candidates, seed, steps):
    inputs = row['inputs']
    def tile(x): return x.repeat_interleave(candidates,dim=0)
    noise = torch.cat([torch.randn((1,config.num_future_points,3),device=scale.device,
                       generator=torch.Generator(device=scale.device).manual_seed(seed+i))
                       for i in range(candidates)]) * config.noise_init_std
    return dict(scene_cache=row['scene_cache'],position_anchor=row['position_anchor'].expand(-1,candidates),
                history=tile(normalize_history(inputs['history'].float(),scale)),
                history_velocity=tile(inputs['history_velocity'].float()),
                history_acceleration=tile(inputs['history_acceleration'].float()),
                nav_command=tile(inputs['nav_command']),ego_status=tile(inputs['ego_status'].float()),
                noise=noise,num_steps=steps,min_one_minus_t=config.min_one_minus_t)


def diversity(candidates):
    xy = candidates[...,:2]
    if len(xy) < 2: return 0.
    i,j = np.triu_indices(len(xy),k=1)
    pair = np.linalg.norm(xy[i]-xy[j],axis=-1).mean(0)
    scale = 1e-6 + np.linalg.norm(xy,axis=-1).mean(0)
    return 100*float(np.clip(pair/scale,0,1).mean())


@torch.no_grad()
def evaluate(expert, paths, config, device, candidates=1, seed=42, steps=10, row_loader=None):
    expert.eval()
    scale = torch.tensor(config.trajectory_scale,device=device,dtype=torch.float32)
    predictions, targets, references, labels, speeds = [],[],[],[],[]
    divs, latencies, all_rfs, tokens, total_latencies = [],[],[],[],[]
    torch.cuda.reset_peak_memory_stats(device)
    if hasattr(row_loader,'feature_device'): torch.cuda.reset_peak_memory_stats(row_loader.feature_device)
    for path in paths:
        row = row_loader(path) if row_loader else move(torch.load(path,map_location='cpu',weights_only=True),device)
        if not row['preference_scores']: raise ValueError('validation RFS requires human rater labels for every scene')
        kw = sample_kwargs(row,scale,config,candidates,seed,steps)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            bev = expert.prepare_bev(row['bev_latent']) if hasattr(expert,'prepare_bev') else None
            if bev is None: normalized = expert.sample(**kw)
            else: normalized = expert.sample(**kw,bev_tokens=bev)
        torch.cuda.synchronize(device)
        latencies.append((time.perf_counter()-start)*1000)
        if '_frozen_latency_ms' in row: total_latencies.append(row['_frozen_latency_ms']+latencies[-1])
        trajectories = denormalize_trajectory(normalized,scale).cpu().numpy()
        predictions.append(trajectories[0])  # deterministic label-free selection
        targets.append(row['future'].cpu().numpy())
        refs = [v.cpu().numpy()[:20,:2] for v in row['preference_trajectories']]
        scores = np.asarray(row['preference_scores'])
        references.append(refs); labels.append(scores); speeds.append(row['initial_speed'])
        divs.append(diversity(trajectories)); tokens.append(row['token'])
        candidate_scores = []
        for candidate in trajectories:
            grid = resample_to_4hz(candidate,20,official_grid=False)
            rfs = rater_feedback_score(grid[None],[refs],[scores],np.array([row['initial_speed']]))
            candidate_scores.append(float(np.asarray(rfs['rater_feedback_score']).mean()))
        all_rfs.append(candidate_scores)
    metrics = waymo_displacement_metrics(np.stack(predictions),np.stack(targets),official_4hz_grid=False)
    metrics.update(RFS=float(np.asarray(all_rfs)[:,0].mean()),
                   Oracle_RFS=float(np.asarray(all_rfs).max(1).mean()) if candidates>1 else None,
                   DDv2_Diversity=float(np.mean(divs)),
                   planner_latency_ms=float(np.mean(latencies)),
                   inference_latency_ms=float(np.mean(total_latencies)) if total_latencies else None,
                   latency_scope='planner_latency excludes extraction; online inference_latency includes preprocessing, frozen VLM, optional perception, transfer, planner' ,
                   peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device),
                   trainable_parameters=sum(p.numel() for p in expert.parameters() if p.requires_grad),
                   num_scenes=len(paths),candidates=candidates,seed=seed,solver_steps=steps,
                   mode='direct_planning',official_4hz_grid=False,
                   feature_gpu_peak_memory_bytes=torch.cuda.max_memory_allocated(row_loader.feature_device) if hasattr(row_loader,'feature_device') else None,
                   per_scene=[dict(token=t,RFS=s[0],Oracle_RFS=max(s)) for t,s in zip(tokens,all_rfs)])
    return metrics
