"""Train a temporal Transformer latent WM for +1, +2, +3 and +5 seconds."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from .instance_motion_model import forecast_loss
from .object_latent_motion import ObjectBoxAutoencoder, box_state, box_prediction, decode_prediction, object_latent_loss
from .object_metrics import atomic_json, rasterize
from .object_windows import matched_windows
from .object_windows import prepare_latent_inputs as prepare
from .transformer_latent_motion import HORIZONS, TARGET_STEPS, TransformerConfig, TransformerLatentPredictor


def load_targets(window, current, instances, target_root, device):
    """Match precise current boxes and verify scene order before joining labels."""
    with np.load(instances/'instances.npz') as data:
        source = {key: data[key] for key in ('scene', 'anchor', 'offsets', 'history', 'category', 'gt_velocity')}
    with np.load(target_root/'targets.npz') as data:
        labels = {key: data[key] for key in data.files}
    for key in ('scene', 'anchor'):
        np.testing.assert_array_equal(window.data[key], source[key])
        np.testing.assert_array_equal(source[key], labels[key])
    np.testing.assert_array_equal(source['offsets'], labels['offsets'])
    matches = []
    objects = current['objects']
    for row in range(len(source['scene'])):
        lo, hi = source['offsets'][row:row+2]
        start, end = objects['offsets'][row:row+2]
        if start == end:
            continue
        distance, index = cKDTree(source['history'][lo:hi, -1]).query(objects['history'][start:end, -1])
        if np.any(distance > 1e-4) or len(np.unique(index)) != len(index):
            raise ValueError(f'Current object labels cannot be uniquely matched in window {row}')
        index += lo
        np.testing.assert_array_equal(source['category'][index], objects['category'][start:end])
        matches.extend(index.tolist())
    matches = np.asarray(matches, dtype=np.int64)
    target = labels['target'][matches][:, TARGET_STEPS]
    valid = labels['valid'][matches][:, TARGET_STEPS].astype(bool)
    np.testing.assert_allclose(target[:, 0], objects['target'], atol=1e-5)
    np.testing.assert_array_equal(valid[:, 0], objects['valid'].astype(bool))
    current['targets'] = torch.as_tensor(target, device=device)
    current['valid_future'] = torch.as_tensor(valid, device=device)
    reference = current['current'][:, None].expand(-1, len(HORIZONS), -1)
    safe = torch.where(current['valid_future'][..., None], current['targets'], reference)
    current['future_states'] = box_state(safe, reference)
    return labels, source


@torch.no_grad()
def encode_inputs(data, ae):
    times = data['current'].new_tensor(HORIZONS)
    prior = data['prior'][:, None].expand(-1, len(HORIZONS), -1).clone()
    prior[..., :2] *= times[None, :, None]
    return dict(history=ae.encoder(data['history']), priors=ae.encoder(prior),
                targets=ae.encoder(data['future_states']))


def loss_terms(model, ae, data, encoded, selected):
    latent, presence = model(encoded['history'][selected], data['mask'][selected],
                             data['motion'][selected], encoded['priors'][selected])
    decoded = ae.decoder(latent)
    geometry, representation = [], []
    for h in range(len(HORIZONS)):
        valid = data['valid_future'][selected, h]
        current = data['current'][selected]
        prediction = box_prediction(decoded[:, h], current, presence[:, h])
        box_loss, _ = forecast_loss(prediction, current, data['targets'][selected, h], valid)
        geometry.append(box_loss)
        representation.append(object_latent_loss(latent[:, h], encoded['targets'][selected, h], valid, current))
    return torch.stack(geometry).mean(), torch.stack(representation).mean()


@torch.inference_mode()
def evaluate(model, ae, data, encoded, rows, labels, source, batch_size):
    model.eval()
    objects = data['objects']
    counts = np.zeros((len(HORIZONS), 3), np.int64)
    cv_counts = np.zeros_like(counts)
    for row in rows:
        lo, hi = objects['offsets'][row:row+2]
        boxes, keep = [], []
        for start in range(lo, hi, batch_size):
            end = min(start+batch_size, hi)
            latent, logits = model(encoded['history'][start:end], data['mask'][start:end],
                                   data['motion'][start:end], encoded['priors'][start:end])
            states = ae.decoder(latent)
            decoded = torch.stack([decode_prediction(states[:, h], data['current'][start:end], logits[:, h])
                                   for h in range(len(HORIZONS))], 1)
            boxes.append(decoded.cpu().numpy())
            keep.append((logits > 0).cpu().numpy())
        boxes = np.concatenate(boxes) if boxes else np.empty((0, len(HORIZONS), 5))
        keep = np.concatenate(keep) if keep else np.empty((0, len(HORIZONS)), bool)
        a, b = source['offsets'][row:row+2]
        for h, step in enumerate(TARGET_STEPS):
            pose = labels['future_ego'][row, step]
            begin, end = labels['future_offsets'][row*10+step:row*10+step+2]
            target = rasterize(labels['future_boxes'][begin:end], labels['future_classes'][begin:end],
                               pose, np.ones(end-begin, bool)).any(0)
            pred = rasterize(boxes[:, h], objects['category'][lo:hi], pose, keep[:, h]).any(0)
            cv = source['history'][a:b, -1].copy()
            cv[:, :2] += source['gt_velocity'][a:b] * HORIZONS[h]
            baseline = rasterize(cv, source['category'][a:b], pose, np.ones(b-a, bool)).any(0)
            for totals, value in ((counts, pred), (cv_counts, baseline)):
                totals[h] += [(value & target).sum(), (value & ~target).sum(), (~value & target).sum()]
    iou = counts[:, 0] / counts.sum(1).clip(1)
    cv_iou = cv_counts[:, 0] / cv_counts.sum(1).clip(1)
    return dict(mean_iou=float(iou.mean()), horizons={
        str(int(t)): dict(iou=float(iou[h]), gt_velocity_cv=float(cv_iou[h]), counts=counts[h].tolist())
        for h, t in enumerate(HORIZONS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('outputs/world_model/motion_pretrain_data'))
    parser.add_argument('--instances', type=Path, default=Path('outputs/world_model/motion_pretrain_data'))
    parser.add_argument('--targets', type=Path, default=Path('outputs/world_model/motion_pretrain_data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--ae-steps', type=int, default=2000)
    parser.add_argument('--eval-every', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true', help='Use small disjoint row subsets for pipeline verification.')
    args = parser.parse_args()
    if min(args.steps, args.ae_steps, args.eval_every, args.batch_size) < 1:
        parser.error('Training counts and intervals must be positive')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu for a pipeline check.')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev, hold, train = matched_windows(args.root)
    current = prepare(dev, args.root/'development_dense', device)
    held = prepare(hold, args.root/'holdout_dense', device)
    dev_labels, dev_source = load_targets(dev, current, args.instances/'instances_train', args.targets/'targets_train', device)
    held_labels, held_source = load_targets(hold, held, args.instances/'instances_holdout', args.targets/'targets_holdout', device)
    if args.smoke:
        train, dev.rows, hold.rows = train[:8], dev.rows[:8], hold.rows[:8]
    actor_rows = np.repeat(np.arange(len(dev.data['scene'])), np.diff(current['objects']['offsets']))
    actors = np.flatnonzero(np.isin(actor_rows, train))
    if not len(actors):
        raise ValueError('No training actors')
    args.output.mkdir(parents=True, exist_ok=False)
    config = TransformerConfig()
    atomic_json(args.output/'protocol.json', dict(
        args={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        architecture=config.to_dict(), horizons=HORIZONS, train_windows=len(train),
        development_windows=len(dev.rows), holdout_windows=len(hold.rows),
        inputs='Motion annotated boxes; causal 16-frame association, four history tokens per object',
        attention='Temporal history encoder and causal future-query decoder, separately per object',
        evaluation='Full future annotated box population in logged future ego frame; 60x30m footprint IoU',
        comparison='One logged future ego pose per horizon; differs from the original three-candidate benchmark',
        loss='Equal horizon mean of normalized latent Smooth L1 plus decoded box geometry and validity loss',
        model_selection='Development mean IoU only; holdout evaluated after selection',
        scope='Object latents and future boxes; map and volumetric occupancy are outside this model'))
    ae = ObjectBoxAutoencoder().to(device)
    states = torch.cat((current['history'][actors][current['mask'][actors]],
                        current['future_states'][actors][current['valid_future'][actors]]))
    optimizer = torch.optim.AdamW(ae.parameters(), lr=1e-3)
    for _ in range(args.ae_steps):
        batch = states[rng.integers(len(states), size=min(4096, len(states)))]
        loss = F.smooth_l1_loss(ae(batch), batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    ae.eval().requires_grad_(False)
    encoded, held_encoded = encode_inputs(current, ae), encode_inputs(held, ae)
    model = TransformerLatentPredictor(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    best, curve = -1., []
    for step in range(args.steps+1):
        if step:
            model.train()
            geometry, latent = loss_terms(model, ae, current, encoded, rng.choice(actors, args.batch_size))
            loss = geometry + latent
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite Transformer training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            result = evaluate(model, ae, current, encoded, dev.rows, dev_labels, dev_source, args.batch_size)
            trace = dict(step=step, development=result, loss=float(loss.detach()) if step else None)
            curve.append(trace)
            atomic_json(args.output/'curve.json', curve)
            print(json.dumps(trace), flush=True)
            if result['mean_iou'] > best:
                best = result['mean_iou']
                torch.save(dict(model=model.state_dict(), autoencoder=ae.state_dict(),
                                config=config.to_dict(), horizons=HORIZONS, seed=args.seed, step=step,
                                development=result), args.output/'best.pt')
    saved = torch.load(args.output/'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(saved['model'])
    result = evaluate(model, ae, held, held_encoded, hold.rows, held_labels, held_source, args.batch_size)
    atomic_json(args.output/'metrics.json', dict(step=saved['step'], smoke=args.smoke,
                                               development=saved['development'], holdout=result))
    print(json.dumps(dict(holdout=result, smoke=args.smoke)), flush=True)


if __name__ == '__main__':
    main()
