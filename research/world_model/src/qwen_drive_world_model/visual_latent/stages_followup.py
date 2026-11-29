"""Frozen association ablations and an isolated, same-window visual-token Oracle."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import footprint
from .model import PureLatentPredictor
from .stages import OUT
from .stages_association import HistoryAttention, PastData
from .stages_temporal import bank, gt_assignment, load_probe
from ..object_metrics import atomic_json


def sparse(model, past, weights, k):
    """Apply top-k independently per head, preserving learned value/output projections."""
    scores, indices = weights.topk(k, dim=-1)
    scores = scores / scores.sum(-1, keepdim=True)
    heads = weights.shape[1]
    values = F.linear(past, model.attention.in_proj_weight[256:], model.attention.in_proj_bias[256:])
    values = values.reshape(-1, heads, 128 // heads).transpose(0, 1)
    picked = values[torch.arange(heads, device=past.device)[:, None, None], indices[0]]
    observed = (picked * scores[0, ..., None]).sum(-2).transpose(0, 1).reshape(1, -1, 128)
    observed = model.attention.out_proj(observed)
    return observed + model.mix(observed), torch.zeros_like(weights).scatter_(-1, indices, scores).mean(1)[0]


def spatial(query, past, horizon):
    # A soft, time-scaled penalty keeps fast actors eligible across the entire bank.
    visual = F.normalize(query[:, :126]) @ F.normalize(past[:, :126]).T
    meters = torch.cdist(query[:, -2:], past[:, -2:]) * 51.2
    return (visual - (meters / (10 * horizon)).square()).topk(4, dim=-1).indices


@torch.inference_mode()
def association(data, probe, device):
    model = HistoryAttention(initialize=False).to(device).eval()
    saved = torch.load(OUT / 'stage2_association/best.pt', map_location=device, weights_only=True)
    model.load_state_dict(saved['association'])
    totals = defaultdict(lambda: defaultdict(list))
    coverage = []
    for i, row in enumerate(data.rows):
        z = data.get(i)
        targets = row['targets']
        current = gt_assignment(probe, z[3], targets[3])
        propagated = z[3][0]
        for h in (2, 1, 0):
            pool = z[h][0]
            direct = spatial(z[3][0], pool, (3-h)/2)
            step = spatial(propagated, pool, .5)
            propagated = pool[step[:, 0]]
            pair = data.pairs[i][h]
            gc = targets[h]['current'].to(device)
            coverage.append([sum(identifier in targets[h]['ids'] for identifier in current), len(pair['ids'])])
            if not pair['ids']:
                continue
            a, b, gi = [torch.tensor(pair[key], device=device) for key in ('current', 'past', 'gt')]
            truth = gc[gi, :2]
            previous_xy = probe(z[h])[0][0, :, :2]
            distances = torch.cdist(previous_xy, gc[:, :2])
            positive = (distances.argmin(1)[None] == gi[:, None]) & (distances.min(1).values[None] < 2)
            soft, weights = model(z[3], z[h], return_weights=True)
            mean = weights.mean(1)[0]
            top = mean.argmax(-1, keepdim=True)
            candidates = {'soft': (soft, mean), 'top1_raw': (z[h][:, top[:, 0]], torch.zeros_like(mean).scatter_(1, top, 1))}
            for k in (1, 4):
                token, mass = sparse(model, z[h], weights, k)
                candidates[f'top{k}_per_head'] = token, mass
            for name, indices in [('spatial_direct', direct), ('spatial_step', step)]:
                candidates[name] = z[h][:, indices[:, 0]], torch.zeros_like(mean).scatter_(1, indices[:, :1], 1)
            for name, (token, mass) in candidates.items():
                xy = probe(token)[0][0, a, :2]
                error = (xy - truth).norm(dim=-1)
                correct = (torch.cdist(xy, gc[:, :2]).argmin(1) == gi) & (error < 2)
                support = {'spatial_direct': direct, 'spatial_step': step}.get(name)
                available = positive.gather(1, support[a]).any(1) if support is not None else ((mass[a] > 0) & positive).any(1)
                value = torch.stack((correct, error, available, (mass[a] * positive).sum(1),
                                     (token[0, a] - pool[b]).square().mean(-1).sqrt()), dim=-1).cpu().numpy()
                dt = (targets[3]['record']['timestamp'] - targets[h]['record']['timestamp']) / 1e6
                for j, identifier in enumerate(pair['ids']):
                    index = np.flatnonzero(targets[3]['ids'] == identifier)[0]
                    speed = float((targets[3]['current'][index, :2] - truth[j].cpu()).norm()) / dt
                    group = 'dynamic' if speed > 1 else 'static' if speed < .25 else 'intermediate'
                    for tag in ('overall', group):
                        totals[name][tag].append(value[j])
    keys = ('identity_within2m', 'center_error_m', 'candidate_coverage', 'correct_weight_mass', 'paired_token_rms')
    return dict(groups={name: {tag: dict(count=len(rows), **dict(zip(keys, np.mean(rows, 0).tolist())))
                              for tag, rows in groups.items()} for name, groups in totals.items()},
                visible_current_pairs=int(np.sum(coverage, 0)[0]), matched_pairs=int(np.sum(coverage, 0)[1]))


def oracle(data, codec, probe, device, steps):
    torch.manual_seed(43)
    row = data.rows[0]
    history, teacher, mask, ids = oracle_tokens(row, codec, probe, device)
    model = PureLatentPredictor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.smooth_l1_loss(model(history)[0, mask], teacher[0, mask])
        loss.backward()
        opt.step()
    return oracle_metrics(model, probe, row, history, teacher, mask, ids, steps)


def oracle_tokens(row, codec, probe, device):
    with torch.no_grad():
        tokens = [bank(row, h, codec, device) for h in range(8)]
        maps = [gt_assignment(probe, z, t) for z, t in zip(tokens, row['targets'])]
        ids = sorted(set.intersection(*(set(m) for m in maps[:4])))
        if not ids:
            raise RuntimeError('Window has no fully paired historical objects')
        history = torch.stack([z[:, [m[v] for v in ids]] for z, m in zip(tokens[:4], maps[:4])], 2)
        mask = torch.tensor([[v in m for m in maps[4:]] for v in ids], device=device)
        teacher = torch.stack([z[:, [m.get(v, 0) for v in ids]] for z, m in zip(tokens[4:], maps[4:])], 2)
    return history, teacher, mask, ids


def oracle_metrics(model, probe, row, history, teacher, mask, ids, steps):
    model.eval()
    with torch.no_grad():
        predictions = {'wm': model(history), 'persistence': history[:, :, -1:].expand_as(teacher), 'teacher_readout': teacher}
        result = {}
        for label, predicted in predictions.items():
            metrics = {}
            for h, seconds in enumerate((1, 2, 3, 5)):
                target = row['targets'][h+4]
                keep = mask[:, h]
                indices = [int(np.flatnonzero(target['ids'] == v)[0]) for j, v in enumerate(ids) if keep[j]]
                boxes, logits, _ = probe(predicted[:, keep, h])
                transform = target['transform']
                pose = np.array([*transform[:2, 3], np.arctan2(transform[1, 0], transform[0, 0])])
                counts = footprint(boxes[0].cpu().numpy(), logits[0, :, :3].argmax(-1).cpu().numpy(),
                                   target['current'][indices].numpy(), target['category'][indices].numpy(), pose)
                metrics[str(seconds)] = dict(pairs=len(indices), footprint_counts=counts.tolist(), iou=float(counts[0]/counts.sum()) if counts.sum() else None,
                                             latent_rms=float((predicted[0, keep, h] - teacher[0, keep, h]).square().mean().sqrt()) if indices else None)
            result[label] = metrics
    return dict(window=row['window'], steps=steps, history_objects=len(ids), metrics=result,
                scope='Same development window fit and evaluation, GT-ID-associated visual tokens, paired-only footprint IoU. No production checkpoint.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    _, codec, probe = load_probe(args.device)
    data = PastData('development', codec, probe, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / 'association.json', association(data, probe, args.device))
    atomic_json(args.output / 'oracle.json', oracle(data, codec, probe, args.device, args.steps))


if __name__ == '__main__':
    main()
