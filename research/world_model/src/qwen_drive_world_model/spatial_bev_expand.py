"""Enumerate cached Waymo Perception windows and train SpatialBEV in full shuffled epochs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .object_metrics import atomic_json
from .bev_object_adapter.data import align_features
from .visual_latent.stages_native import frame_rows
from .visual_latent.stages_temporal import window_rows
from .train_spatial_bev import (
    ROOT, DEV, TIMES, HORIZONS, SpatialBEV, FrozenDetection, load_bev,
    loss_per_time, aux_loss, evaluate, attach_cache,
)

OFFSETS = np.array([-3, -2, -1, 0, 2, 4, 6, 10], dtype=np.int64)
TOLERANCE_US = 61_000


def enumerate_rows(root):
    manifest = json.loads((root/'manifest.json').read_text())
    records = [r for r in manifest['frames'] if r['split'] == 'train']
    valid_records = []
    rejected = []
    for r in records:
        try:
            bev = np.load(root/'features'/f"{r['key']}.npy", mmap_mode='r', allow_pickle=False)
            if bev.shape != (256, 200, 200) or bev.dtype != np.float16 or not np.isfinite(bev).all():
                raise ValueError('invalid BEV')
            with np.load(r['labels'], allow_pickle=False) as labels:
                pose, boxes = labels['pose'], labels['boxes']
                if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                    or not np.allclose(pose[3], [0, 0, 0, 1])
                    or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=.005)
                    or abs(np.linalg.det(pose[:3,:3])-1) > .005
                    or boxes.ndim != 2 or boxes.shape[1] != 7 or not np.isfinite(boxes).all()
                    or len(labels['category']) != len(boxes) or len(labels['ids']) != len(boxes)):
                    raise ValueError('invalid pose or box labels')
            with np.load(Path(r['path'])/'gt.npz', allow_pickle=False) as labels:
                for k in ('boxes', 'labels', 'positive', 'projections', 'image_shapes', 'valid_pixels'):
                    labels[k]
        except (OSError, ValueError, KeyError, EOFError) as error:
            rejected.append(dict(key=r['key'], error=str(error)))
            continue
        valid_records.append(r)
    all_frames = frame_rows({r['key'] for r in valid_records}, with_calibration=False, source=root)
    records = valid_records
    by_key = {r['window']: r for r in all_frames}
    scenes = {}
    for record in records:
        scenes.setdefault(record['scene'], []).append(record)
    rows, audit = [], []
    for scene, frames in scenes.items():
        frames.sort(key=lambda r: r['timestamp'])
        timestamps = np.asarray([f['timestamp'] for f in frames], dtype=np.int64)
        for now in timestamps:
            wanted = now + OFFSETS * 500_000
            indices = np.searchsorted(timestamps, wanted)
            candidates = np.clip(indices, 0, len(timestamps)-1)
            left = np.maximum(candidates-1, 0)
            choose_left = abs(timestamps[left]-wanted) < abs(timestamps[candidates]-wanted)
            indices = np.where(choose_left, left, candidates)
            if np.max(abs(timestamps[indices]-wanted)) > TOLERANCE_US:
                continue
            selected = [frames[int(i)] for i in indices]
            if len({f['key'] for f in selected}) != 8:
                continue
            paths = [root/'features'/f"{f['key']}.npy" for f in selected]
            label_paths = [Path(f['labels']) for f in selected]
            if not all(p.is_file() for p in paths+label_paths):
                continue
            targets = [dict(by_key[f['key']]) for f in selected]
            pose = targets[3]['pose']
            for target in targets:
                transform = np.linalg.inv(pose) @ target['pose']
                target['transform'] = transform
                target['current_to_frame'] = np.linalg.inv(target['pose']) @ pose
            transforms = [t['transform'] for t in targets]
            if not all(np.isfinite(x).all() and abs(np.linalg.det(x[:3,:3])-1) < .05 for x in transforms):
                continue
            rows.append(dict(entry=dict(scene=scene, split=selected[0]['split']),
                             window=f'{scene}-{now}', split=selected[0]['split'], targets=targets,
                             cache=paths, timestamp=int(now)))
        audit.append(dict(scene=scene, split=frames[0]['split'], cached_frames=len(frames)))
    # De-duplicate by scene and anchor timestamp.
    unique = {(r['entry']['scene'], r['timestamp']): r for r in rows}
    return list(unique.values()), audit, rejected


class WindowDataset(Dataset):
    def __init__(self, rows, device):
        self.rows, self.device = rows, device

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        bev, valid, _, inverse = load_bev(row, self.device)
        return dict(row=row, bev=bev[0], valid=valid[0], inverse=inverse)


def collate(items):
    return dict(
        rows=[x['row'] for x in items],
        bev=torch.stack([x['bev'] for x in items]),
        valid=torch.stack([x['valid'] for x in items]),
        inverse=[x['inverse'] for x in items],
    )


def train_step(model, head, optimizer, batch, step, device, audit=False):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        pred = model(batch['bev'][:, :4], batch['valid'][:, :4])
    latent = loss_per_time(pred, batch['bev'][:, 4:], batch['valid'][:, 4:]).mean()
    h = (step-1) % 4
    feature = align_features(pred[:, h], torch.stack(batch['inverse'])[:, h])
    # Free each frozen detector graph immediately. Inject the exact mean geometry
    # gradient into the differentiable BEV warp in a single WM backward pass.
    grad = torch.empty_like(feature)
    terms = []
    for i, row in enumerate(batch['rows']):
        native = feature[i:i+1].detach().requires_grad_(True)
        term = aux_loss(head, native, row['targets'][h+4])
        grad[i:i+1] = torch.autograd.grad(term, native)[0]
        terms.append(term.detach())
    geometry = torch.stack(terms).mean()
    grad.mul_(.05 / len(terms))
    if not torch.isfinite(latent + geometry):
        raise RuntimeError(f'Nonfinite loss at step {step}')
    metrics = dict(latent=float(latent.detach()), geometry=float(geometry))
    if audit:
        params = tuple(model.parameters())
        for name, output, weight in [('latent', latent, None), ('weighted_geometry', feature, grad)]:
            gradients = torch.autograd.grad(output, params, grad_outputs=weight, retain_graph=True, allow_unused=True)
            metrics[name+'_grad_norm'] = float(torch.linalg.vector_norm(torch.stack(
                [g.norm() for g in gradients if g is not None])))
    torch.autograd.backward((latent, feature), (None, grad))
    metrics['grad_norm'] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
    optimizer.step()
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(43)
    train, audit, rejected = enumerate_rows(ROOT)
    dev = window_rows('development', source=DEV)
    start_path = Path('outputs/world_model/spatial_bev_perception_pilot')
    pilot = json.loads((start_path/'protocol.json').read_text())
    assert [r['window'] for r in dev] == pilot['dev'] and len(dev) == 24
    attach_cache(dev, DEV)
    scenes = {r['entry']['scene'] for r in train}
    assert not scenes & {r['entry']['scene'] for r in dev}
    atomic_json(a.output/'manifest.json', dict(
        times=TIMES, tolerance_us=TOLERANCE_US, rejected_frames=rejected, scene_audit=audit,
        entries=[dict(scene=r['entry']['scene'], timestamp=r['timestamp'], window=r['window'],
                      frames=[dict(cache=str(path), record=t['record'],
                                   anchor_to_frame=t['current_to_frame'].tolist(),
                                   frame_to_anchor=t['transform'].tolist())
                              for path,t in zip(r['cache'],r['targets'])]) for r in train]))
    print(f'{len(train)} verified windows in {len(scenes)} training scenes', flush=True)
    dataset = WindowDataset(train, a.device)
    ckpt = torch.load(start_path/'best.pt', map_location='cpu', weights_only=True)
    assert ckpt['step'] == 480
    model = SpatialBEV().to(a.device)
    head = FrozenDetection().to(a.device).eval()
    head.requires_grad_(False)
    bench = []
    for bs in (4, 8, 16):
        model.load_state_dict(ckpt['model'], strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        batches = iter(DataLoader(dataset, batch_size=bs, collate_fn=collate))
        try:
            train_step(model, head, optimizer, next(batches), 1, a.device)
            torch.cuda.synchronize(a.device)
            torch.cuda.reset_peak_memory_stats(a.device)
            start = time.perf_counter()
            for step in range(2, 5):
                train_step(model, head, optimizer, next(batches), step, a.device)
            torch.cuda.synchronize(a.device)
            elapsed = time.perf_counter()-start
            bench.append(dict(batch_size=bs, seconds_per_step=elapsed/3,
                              windows_per_second=3*bs/elapsed,
                              peak_gib=torch.cuda.max_memory_allocated(a.device)/2**30))
        except torch.cuda.OutOfMemoryError:
            bench.append(dict(batch_size=bs, oom=True))
        del optimizer, batches
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        atomic_json(a.output/'batch_benchmark.json', bench)
        print(bench[-1], flush=True)
    memory_limit = .85 * torch.cuda.get_device_properties(a.device).total_memory / 2**30
    feasible = [b for b in bench if b.get('peak_gib', np.inf) < memory_limit]
    if not feasible:
        feasible = [b for b in bench if not b.get('oom')]
    bs = max(feasible, key=lambda b: b['windows_per_second'])['batch_size']
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(43))
    model.load_state_dict(ckpt['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    protocol = dict(train_windows=len(train), train_scenes=len(scenes),
                    train_unique_frames=len({p for r in train for p in r['cache']}),
                    frame_references_per_epoch=8*len(train), development_windows=pilot['dev'],
                    batch_size=bs, steps_per_epoch=len(loader), init=str(start_path/'best.pt'))
    atomic_json(a.output/'protocol.json', protocol)
    torch.cuda.reset_peak_memory_stats(a.device)
    curve, history = [], []
    best, step, best_epoch = -1., 0, 0
    start = time.perf_counter()
    for epoch in range(21):
        epoch_start = time.perf_counter()
        model.train()
        logs = []
        if epoch:
            for batch in loader:
                step += 1
                metrics = train_step(model, head, optimizer, batch, step, a.device,
                                     audit=(not logs))
                logs.append(dict(epoch=epoch, step=step, **metrics))
            del batch
        train_seconds = time.perf_counter()-epoch_start
        dev_metrics = evaluate(model, head, dev, a.device, oracle=False)
        score = dev_metrics['wm']['mean_iou']
        if score > best:
            best, best_epoch = score, epoch
            torch.save(dict(model=model.state_dict(), epoch=epoch, step=step), a.output/'best.pt')
        history.extend(logs)
        curve.append(dict(epoch=epoch, step=step, train_seconds=train_seconds,
                          total_seconds=time.perf_counter()-epoch_start, development=dev_metrics,
                          train={k: float(np.mean([r[k] for r in logs if k in r]))
                                 for k in logs[0] if k not in ('epoch','step')} if logs else {}))
        atomic_json(a.output/'curve.json', curve)
        atomic_json(a.output/'training.json', history)
        atomic_json(a.output/'metrics.json', dict(
            best_epoch=best_epoch, best_development_iou=best, epoch=epoch, optimizer_steps=step,
            seconds=time.perf_counter()-start, peak_gib=torch.cuda.max_memory_allocated(a.device)/2**30))
        print(f'epoch {epoch} step {step} IoU {score:.4f} best epoch {best_epoch}', flush=True)
        if epoch == 10 and best_epoch < 8:
            break


if __name__ == '__main__':
    main()
