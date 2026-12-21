"""Matched Oracle objective comparison using frozen visual tokens and geometry readout."""
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import footprint
from .model import PureLatentPredictor
from .stages import OUT, SOURCE
from .stages_expanded import cache, examples
from .stages_temporal import bank, gt_assignment, load_probe, window_rows
from ..bev_object_adapter.train import geometry
from ..object_metrics import atomic_json

ROOT = OUT / 'oracle_loss'
HORIZONS = (1, 2, 3, 5)


def pack(rows, codec, probe, device):
    packed = []
    for row, history, teacher, mask, ids in examples(rows, codec, probe, device):
        truth = teacher.new_zeros((*mask.shape, 5))
        classes = torch.zeros_like(mask, dtype=torch.long)
        speeds = teacher.new_zeros(mask.shape)
        poses = []
        current = row['targets'][3]
        lookup = {str(key): i for i, key in enumerate(current['ids'])}
        now = current['current'][[lookup[key] for key in ids], :2].to(device)
        for h, target in enumerate(row['targets'][4:]):
            lookup = {str(key): i for i, key in enumerate(target['ids'])}
            indices = [lookup[key] for key, valid in zip(ids, mask[:, h].tolist()) if valid]
            truth[mask[:, h], h] = target['current'][indices].to(device)
            classes[mask[:, h], h] = target['category'][indices].to(device)
            dt = (target['record']['timestamp'] - current['record']['timestamp']) / 1e6
            speeds[:, h] = (truth[:, h, :2] - now).norm(dim=-1) / dt
            pose = target['transform']
            poses.append(np.array([*pose[:2, 3], np.arctan2(pose[1, 0], pose[0, 0])]))
        packed.append((row['window'], history, teacher, mask, truth, classes, speeds, poses))
    return packed


@torch.no_grad()
def evaluate(model, probe, data, all_methods=True):
    model.eval()
    stats = defaultdict(list)
    for _, history, teacher, mask, truth, classes, speeds, poses in data:
        persistence = history[:, :, -1:].expand_as(teacher)
        outputs = {'wm': model(history)}
        if all_methods:
            outputs.update(persistence=persistence, teacher=teacher)
        for name, predicted in outputs.items():
            boxes, logits, _ = probe(predicted[0])
            for h, seconds in enumerate(HORIZONS):
                groups = {'all': mask[:, h]}
                if all_methods:
                    groups.update(dynamic=mask[:, h] & (speeds[:, h] > 1),
                                  static=mask[:, h] & (speeds[:, h] < .25))
                for group, keep in groups.items():
                    n = int(keep.sum())
                    if not n:
                        continue
                    pred = boxes[keep, h]
                    gt = truth[keep, h]
                    delta = predicted[0, keep, h] - teacher[0, keep, h]
                    yaw = (pred[:, 4] - gt[:, 4] + torch.pi/2).remainder(torch.pi) - torch.pi/2
                    counts = footprint(pred.cpu().numpy(), logits[keep, h, :3].argmax(-1).cpu().numpy(),
                                       gt.cpu().numpy(), classes[keep, h].cpu().numpy(), poses[h])
                    vals = [delta[:, :126].square().mean(-1), delta[:, -2:].norm(dim=-1)*51.2,
                            (pred[:, :2]-gt[:, :2]).norm(dim=-1),
                            (pred[:, 2:4]-gt[:, 2:4]).abs().mean(-1), yaw.abs().rad2deg()]
                    stats[name, group, seconds].append([n, *counts.tolist(), *torch.stack(vals).sum(1).tolist()])
    result = {}
    for (name, group, horizon), rows in stats.items():
        n, tp, fp, fn, visual, pos, center, size, yaw = np.sum(rows, 0)
        result.setdefault(name, {}).setdefault(group, {})[str(horizon)] = dict(
            pairs=int(n), iou=float(tp/max(tp+fp+fn, 1)), visual_rms=float(np.sqrt(visual/n)),
            reference_error_m=float(pos/n), center_error_m=float(center/n),
            size_mae_m=float(size/n), yaw_mae_deg=float(yaw/n))
    return result


@torch.no_grad()
def duplicate_audit(rows, codec, probe, device):
    groups = defaultdict(list)
    for row in rows:
        for h, target in enumerate(row['targets']):
            z = bank(row, h, codec, device)
            boxes, logits, _ = probe(z)
            gt = target['current'].to(device)
            if not len(gt):
                continue
            assignment = gt_assignment(probe, z, target)
            distance, nearest = torch.cdist(boxes[0, :, :2], gt[:, :2]).min(1)
            category = logits[0, :, :3].argmax(-1)
            for i, key in enumerate(target['ids']):
                if str(key) not in assignment:
                    continue
                duplicate = (nearest == i) & (distance < 2) & (category == target['category'][i].item())
                duplicate[assignment[str(key)]] = False
                idx = duplicate.nonzero().flatten()
                if len(idx):
                    anchor = assignment[str(key)]
                    d = z[0, idx] - z[0, anchor]
                    delta = (boxes[0, idx, :2] - boxes[0, anchor, :2]).norm(dim=-1)
                    groups['past_current' if h < 4 else 'future'].append(
                        [len(idx), float(d[:, :126].square().mean(-1).sum()),
                         float(d[:, -2:].norm(dim=-1).sum()*51.2), float(delta.sum())])
    result = {}
    for name, rows in groups.items():
        n, visual, position, center = np.sum(rows, 0)
        result[name] = dict(duplicate_pairs=int(n), objects_with_duplicates=len(rows),
                            visual_rms=float(np.sqrt(visual/n)), reference_delta_m=float(position/n),
                            decoded_center_delta_m=float(center/n))
    return result


def losses(predicted, teacher, truth, probe):
    boxes = probe(predicted)[0]
    return {
        'visual': F.smooth_l1_loss(predicted[:, :126], teacher[:, :126]),
        'position': F.smooth_l1_loss(predicted[:, -2:]*25.6, teacher[:, -2:]*25.6),
        'geometry': geometry(boxes, truth).mean(),
    }


def gradient_norm(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return float(torch.stack([g.detach().square().sum() for g in gradients if g is not None]).sum().sqrt())


def run(mode, device):
    torch.manual_seed(43)
    _, codec, probe = load_probe(device)
    probe.requires_grad_(False)
    dev = window_rows('development', source=OUT / 'expanded_dev')
    validation = pack(dev, codec, probe, device)
    torch.manual_seed(43)
    model = PureLatentPredictor().to(device)
    with torch.no_grad():
        model.eval()
        for _, history, teacher, *_ in validation:
            assert torch.equal(model(history), history[:, :, -1:].expand_as(teacher))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    if mode == 'diagnose':
        fit = pack(window_rows('train', limit=24), codec, probe, device)
        for step in range(800):
            _, history, teacher, mask, *_ = fit[step % len(fit)]
            optimizer.zero_grad()
            F.smooth_l1_loss(model.train()(history)[0, mask], teacher[0, mask]).backward()
            optimizer.step()
        atomic_json(ROOT / 'diagnosis.json', dict(
            initial_equivalence=True, legacy_training_windows=len(fit),
            metrics=evaluate(model, probe, validation),
            duplicates=duplicate_audit(dev, codec, probe, device)))
        return

    train = window_rows('train')
    if {r['entry']['scene'] for r in train} & {r['entry']['scene'] for r in dev}:
        raise ValueError('Train and validation scenes overlap')
    fit = pack(train, codec, probe, device)
    if not fit or not validation:
        raise ValueError('No paired Oracle windows')
    output = ROOT / mode
    output.mkdir(exist_ok=False)
    weights = dict(visual=1., position=1., geometry=.25)
    steps = 1600
    rng = np.random.default_rng(43)
    order = []
    while len(order) < steps:
        order.extend(rng.permutation(len(fit)).tolist())
    protocol = dict(seed=43, steps=steps, objective=mode, training_total=len(train),
                    training_windows=[sample[0] for sample in fit],
                    validation_windows=[sample[0] for sample in validation],
                    training_pairs=sum(int(sample[3].sum()) for sample in fit),
                    training_pairs_per_horizon=[sum(int(sample[3][:, h].sum()) for sample in fit) for h in range(4)],
                    validation_total=len(dev), weights=weights if mode == 'B' else None,
                    position_scale_m=2., initialization='Identical seed-43 fresh visual Transformer')
    atomic_json(output / 'protocol.json', protocol)
    history_log = []
    running = []
    best = -1.
    for step, index in enumerate(order[:steps], start=1):
        _, history, teacher, mask, truth, *_ = fit[index]
        optimizer.zero_grad()
        prediction = model.train()(history)[0, mask]
        target = teacher[0, mask]
        parts = losses(prediction, target, truth[mask], probe)
        if mode == 'A':
            loss = F.smooth_l1_loss(prediction, target)
        else:
            loss = sum(weights[key] * value for key, value in parts.items())
        running.append([float(loss.detach()), *[float(v.detach()) for v in parts.values()]])
        grad = None
        if step in (1, 200, 800, 1600):
            parameters = tuple(model.parameters())
            grad = {key: gradient_norm(value, parameters) for key, value in parts.items()}
        loss.backward()
        optimizer.step()
        if grad is not None or step % 200 == 0:
            scores = evaluate(model, probe, validation, all_methods=False)['wm']['all']
            score = float(np.mean([v['iou'] for v in scores.values()]))
            history_log.append(dict(step=step, validation=scores, mean_iou=score,
                                    gradient_norm=grad, training_mean=dict(zip(
                                        ('total', *parts.keys()), np.mean(running, 0).tolist()))))
            running.clear()
            atomic_json(output / 'curve.json', history_log)
            print(mode, step, score, flush=True)
            if score > best:
                best = score
                torch.save(dict(step=step, state_dict=model.state_dict()), output / 'best.pt')
    state = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(state['state_dict'])
    atomic_json(output / 'metrics.json', dict(step=state['step'], metrics=evaluate(model, probe, validation)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['cache', 'diagnose', 'A', 'B'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.mode == 'cache':
        cache(window_rows('train')[args.shard::args.shards], SOURCE, args.device)
        return
    run(args.mode, args.device)


if __name__ == '__main__':
    main()
