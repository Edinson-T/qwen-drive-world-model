"""Pretrain a history-only object latent WM on Waymo Motion."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .object_latent_motion import ObjectBoxAutoencoder
from .object_metrics import atomic_json, rasterize
from .transformer_latent_motion import HORIZONS, TARGET_STEPS, HistoryLatentPredictor, TransformerConfig

DATA = Path('outputs/world_model/motion_pretrain_data')
PRETRAINED = Path('outputs/world_model/transformer_latent_multi_horizon/best.pt')


def encode_boxes(boxes):
    """All XY and yaw values are in the current ego frame, with fixed feature scales."""
    size = (boxes[..., 2:4].clamp_min(.05) / boxes.new_tensor([4., 2.])).log()
    yaw = boxes[..., 4:5]
    return torch.cat((boxes[..., :2] / 10, yaw.sin(), yaw.cos(), size), -1)


def decode_boxes(states):
    xy = states[..., :2] * 10
    size = states[..., 4:6].clamp(-4, 3).exp() * states.new_tensor([4., 2.])
    yaw = torch.atan2(states[..., 2:3], states[..., 3:4])
    return torch.cat((xy, size, yaw), -1)


def load_split(root, split, device):
    base = root / ('development_dense' if split == 'train' else 'holdout_dense')
    with np.load(base/'windows.npz') as f:
        scene, anchor, partitions = (f[k] for k in ('scene', 'anchor', 'split'))
        evaluation = f['validation_rows'] if split == 'train' else np.arange(len(scene))
    file = root / f'instances_{split}' / 'instances.npz'
    with np.load(file) as f:
        history = f['oracle_history']
        mask = f['oracle_mask'].astype(bool)
        category = f['category']
        offsets = f['offsets']
        np.testing.assert_array_equal(scene, f['scene'])
        np.testing.assert_array_equal(anchor, f['anchor'])
    targets_path = root / f'targets_{split}' / 'targets.npz'
    with np.load(targets_path) as f:
        np.testing.assert_array_equal(scene, f['scene'])
        np.testing.assert_array_equal(anchor, f['anchor'])
        np.testing.assert_array_equal(offsets, f['offsets'])
        future = f['target'][:, TARGET_STEPS]
        valid = f['valid'][:, TARGET_STEPS].astype(bool)
    # Match the old current actor field of view using current observations only.
    inside = (np.abs(history[:, -1, :2]) <= (60, 30)).all(-1)
    actor_rows = np.repeat(np.arange(len(scene)), np.diff(offsets))
    row_counts = np.bincount(actor_rows[inside], minlength=len(scene))
    selected = np.flatnonzero(inside)
    current = history[inside, -1]
    assert mask[inside, -1].all()
    # Audit current positions against the legacy cohort. Never load its tracked history as input.
    # The old cache does not store a separate current array, so compare row counts only.
    with np.load(base/'wide_objects.npz') as f:
        np.testing.assert_array_equal(row_counts, np.diff(f['offsets']))
    index = lambda x: torch.as_tensor(x[inside], device=device)
    return dict(scene=scene, evaluation=evaluation, train_rows=np.flatnonzero(partitions == 'train'),
                offsets=np.r_[0, row_counts.cumsum()], category=category[inside], selected=selected,
                current=current, history=index(history), mask=index(mask), future=index(future),
                valid=index(valid), instances=file, targets=targets_path,
                actor_rows=actor_rows[inside])


@torch.no_grad()
def encode_dataset(ae, data):
    state = encode_boxes(data['history'])
    targets = encode_boxes(data['future'])
    return ae.encoder(state).masked_fill(~data['mask'][..., None], 0), ae.encoder(targets)


def geometry_error(boxes, truth):
    center = F.smooth_l1_loss(boxes[..., :2]/2, truth[..., :2]/2, reduction='none').mean(-1)
    size = F.smooth_l1_loss(boxes[..., 2:4].log(), truth[..., 2:4].clamp_min(.05).log(),
                           reduction='none').mean(-1)
    yaw = 1 - (2*(boxes[..., 4]-truth[..., 4])).cos()
    return center + .25*size + .25*yaw


def future_losses(ae, latent, presence, target, truth, valid):
    representation = F.smooth_l1_loss(latent, target, reduction='none').mean(-1)
    # Decoder is auxiliary. Its outputs and their gradients never enter forward inputs.
    boxes = decode_boxes(ae.decoder(latent))
    per_horizon = lambda x: ((x*valid).sum(0)/valid.sum(0).clamp_min(1)).mean()
    geometry = per_horizon(geometry_error(boxes, truth))
    return dict(latent=per_horizon(representation), geometry=geometry,
                presence=.1*F.binary_cross_entropy_with_logits(presence, valid.float()))


def training_loss(model, ae, data, encoded, ids):
    past, target = encoded
    latent, presence = model(past[ids], data['mask'][ids])
    return future_losses(ae, latent, presence, target[ids], data['future'][ids], data['valid'][ids])


def occupancy(boxes, category, pose, keep):
    return rasterize(boxes, category, pose, keep).any(0)


def triples(pred, target):
    return [(pred & target).sum(), (pred & ~target).sum(), (~pred & target).sum()]


def evaluation_reference(data, rows):
    """Evaluation-only raster labels and explicitly isolated privileged CV baseline."""
    with np.load(data['targets']) as f:
        poses, offsets, boxes, classes = (f[k] for k in
            ('future_ego', 'future_offsets', 'future_boxes', 'future_classes'))
    with np.load(data['instances']) as f:
        velocity = f['gt_velocity'][data['selected']]
    gt = []
    counts = defaultdict(lambda: np.zeros((4, 3), dtype=np.int64))
    for row in rows:
        lo, hi = data['offsets'][row:row+2]
        current, category = data['current'][lo:hi], data['category'][lo:hi]
        available = np.ones(hi-lo, bool)
        for h, t in enumerate(HORIZONS):
            step = TARGET_STEPS[h]
            a, b = offsets[row*10+step:row*10+step+2]
            pose = poses[row, step]
            target = occupancy(boxes[a:b], classes[a:b], pose, np.ones(b-a, bool))
            gt.append((lo, hi, h, pose, target))
            cv = current.copy()
            cv[:, :2] += velocity[lo:hi] * t
            counts['persistence'][h] += triples(occupancy(current, category, pose, available), target)
            counts['gt_velocity_cv'][h] += triples(occupancy(cv, category, pose, available), target)
    return gt, {k: iou_report(v) for k, v in counts.items()}


def iou_report(counts):
    values = counts[:, 0] / counts.sum(-1).clip(1)
    return dict(mean_iou=float(values.mean()), horizons={str(int(t)): dict(
        iou=float(v), counts=c.tolist()) for t, v, c in zip(HORIZONS, values, counts)})


@torch.inference_mode()
def evaluate(model, ae, data, past, rows, references, batch_size):
    model.eval()
    actor_ids = np.flatnonzero(np.isin(data['actor_rows'], rows))
    boxes = np.zeros((len(past), 4, 5), np.float32)
    keep = np.zeros((len(past), 4), bool)
    for ids in np.array_split(actor_ids, max(1, int(np.ceil(len(actor_ids)/batch_size)))):
        if not len(ids):
            continue
        z, confidence = model(past[ids], data['mask'][ids])
        boxes[ids] = decode_boxes(ae.decoder(z)).cpu().numpy()
        keep[ids] = confidence.cpu().numpy() > 0
    counts = np.zeros((4, 3), dtype=np.int64)
    for lo, hi, h, pose, target in references:
        pred = occupancy(boxes[lo:hi, h], data['category'][lo:hi], pose, keep[lo:hi, h])
        counts[h] += triples(pred, target)
    result = iou_report(counts)
    truth = data['future'][actor_ids].cpu().numpy()
    valid = data['valid'][actor_ids].cpu().numpy()
    error = np.linalg.norm(boxes[actor_ids, :, :2]-truth[..., :2], axis=-1)
    last = (valid*np.arange(1, 5)).max(1)-1
    index = np.arange(len(last))
    step = last.clip(min=0)
    speed = np.linalg.norm(truth[index, step, :2]-data['current'][actor_ids, :2], axis=-1)/np.array(HORIZONS)[step]
    result['center_errors'] = {}
    for name, group in [('dynamic', speed > 1), ('static', speed < .25)]:
        group &= last >= 0
        if group.any():
            result['center_errors'][name] = dict(actors=int(group.sum()),
                ade_m=float(((error*valid).sum(1)[group]/valid.sum(1)[group]).mean()),
                fde_m=float(error[index, step][group].mean()))
    return result


def initialize_temporal(model, checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)['model']
    keys = ('encoder.', 'decoder.', 'time_projection.')
    transferred = {k: v for k, v in saved.items() if k.startswith(keys)}
    expected = {k for k in model.state_dict() if k.startswith(keys)}
    if transferred.keys() != expected:
        raise ValueError('Temporal checkpoint keys differ')
    state = model.state_dict()
    state.update(transferred)
    model.load_state_dict(state, strict=True)
    return len(transferred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--init-temporal', type=Path, default=PRETRAINED)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--ae-steps', type=int, default=2000)
    parser.add_argument('--eval-every', type=int, default=600)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if min(args.steps, args.ae_steps, args.eval_every, args.batch_size) <= 0:
        parser.error('Expected positive training counts')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train = load_split(args.root, 'train', args.device)
    held = load_split(args.root, 'holdout', args.device)
    train_rows, dev_rows, held_rows = train['train_rows'], train['evaluation'], held['evaluation']
    scenes = [set(train['scene'][train_rows]), set(train['scene'][dev_rows]), set(held['scene'][held_rows])]
    assert all(not scenes[i] & scenes[j] for i, j in ((0, 1), (0, 2), (1, 2)))
    actors = np.flatnonzero(np.isin(train['actor_rows'], train_rows))
    config = TransformerConfig()
    ae = ObjectBoxAutoencoder(config.latent_dim).to(args.device)
    model = HistoryLatentPredictor(config).to(args.device)
    transferred = initialize_temporal(model, args.init_temporal)
    atomic_json(args.output/'protocol.json', dict(
        input_contract=['history_latent[N,4,16]', 'history_valid_mask[N,4]'],
        history_seconds=[-1.5, -1, -.5, 0], future_seconds=HORIZONS,
        coordinates='All boxes in current ego axes, XY divided by 10 m; no actor-yaw rotation',
        source='Motion GT ID-aligned oracle_history/oracle_mask, current actor range 120×60 m',
        cached_fields_model_data=['oracle_history', 'oracle_mask'],
        comparisons='Persistence and privileged GT-velocity CV only in evaluation; same current actors',
        training_windows=len(train_rows), development_windows=len(dev_rows), holdout_windows=len(held_rows),
        training_actors=len(actors), scene_counts=list(map(len, scenes)), geometry_ae='Same 6-64-16-64-6 MLP refit in ego axes',
        warm_start=str(args.init_temporal), warm_start_sha256=hashlib.sha256(args.init_temporal.read_bytes()).hexdigest(),
        transferred_states=transferred, steps=args.steps, ae_steps=args.ae_steps, seed=args.seed))
    states = torch.cat((encode_boxes(train['history'][actors])[train['mask'][actors]],
                        encode_boxes(train['future'][actors])[train['valid'][actors]]))
    optimizer = torch.optim.AdamW(ae.parameters(), lr=1e-3)
    ae_curve = []
    for step in range(1, args.ae_steps+1):
        batch = states[rng.integers(len(states), size=4096)]
        loss = F.smooth_l1_loss(ae(batch), batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0 or step == args.ae_steps:
            ae_curve.append(dict(step=step, loss=float(loss.detach())))
    atomic_json(args.output/'ae_curve.json', ae_curve)
    del states
    ae.eval().requires_grad_(False)
    encoded = encode_dataset(ae, train)
    # Verify the actual deployed forward signature and the mask with real cached tensors.
    with torch.no_grad():
        model.eval()
        sample = encoded[0][actors[:8]]
        mask = train['mask'][actors[:8]].clone()
        mask[:, 0] = False
        out, status = model(sample, mask)
        changed = sample.clone()
        changed[:, 0] = 10_000
        torch.testing.assert_close(model(changed, mask)[0], out, atol=0, rtol=0)
        assert out.shape == (len(sample), 4, 16) and status.shape == (len(sample), 4)
        boxes = train['history'][actors[:8]].clone()
        before = encode_boxes(boxes)
        boxes[..., 4] += torch.pi
        torch.testing.assert_close(encode_boxes(boxes)[..., :2], before[..., :2], atol=0, rtol=0)
    refs, baselines = evaluation_reference(train, dev_rows)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    curve, running, best = [], [], -1.
    for step in range(args.steps+1):
        if step:
            model.train()
            parts = training_loss(model, ae, train, encoded, rng.choice(actors, args.batch_size))
            loss = sum(parts.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at step {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            running.append([float(v.detach()) for v in parts.values()])
        if step % args.eval_every == 0 or step == args.steps:
            result = evaluate(model, ae, train, encoded[0], dev_rows, refs, args.batch_size)
            trace = dict(step=step, development=result, training=dict(
                zip(parts, np.mean(running, 0).tolist())) if running else None)
            curve.append(trace)
            running.clear()
            atomic_json(args.output/'curve.json', curve)
            print(f'Step {step}: development mean IoU {result["mean_iou"]:.4f}', flush=True)
            if result['mean_iou'] > best:
                best = result['mean_iou']
                torch.save(dict(model=model.state_dict(), autoencoder=ae.state_dict(),
                                config=config.to_dict(), horizons=HORIZONS, step=step,
                                architecture='history_latent', development=result), args.output/'best.pt')
    saved = torch.load(args.output/'best.pt', map_location=args.device, weights_only=True)
    model.load_state_dict(saved['model'], strict=True)
    held_past, _ = encode_dataset(ae, held)
    refs, held_baselines = evaluation_reference(held, held_rows)
    test = evaluate(model, ae, held, held_past, held_rows, refs, args.batch_size)
    atomic_json(args.output/'metrics.json', dict(step=saved['step'], development=saved['development'],
                development_baselines=baselines, holdout=test, holdout_baselines=held_baselines,
                forward_checks=dict(masked_tokens_invariant=True, coordinate_xy_invariant_to_actor_yaw=True)))


if __name__ == '__main__':
    main()
