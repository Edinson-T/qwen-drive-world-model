"""Supervised shortlist scorer with a learned no-match option."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .stages_followup import spatial
from .stages_temporal import gt_assignment


class AssociationScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(255, 64), nn.GELU(), nn.Linear(64, 1))
        self.no_match = nn.Parameter(torch.zeros(()))

    def forward(self, query, candidates, elapsed):
        q = F.normalize(query[:, :126], dim=-1)[:, None].expand_as(candidates[..., :126])
        k = F.normalize(candidates[..., :126], dim=-1)
        offset = (candidates[..., -2:] - query[:, None, -2:]) * 5.12
        time = torch.full_like(offset[..., :1], elapsed)
        scores = self.score(torch.cat((q, k, offset, time), -1)).squeeze(-1)
        return torch.cat((scores, self.no_match.expand(len(query), 1)), -1)


def candidate_labels(pool_xy, gt_xy, gt_indices):
    if not len(gt_xy):
        return torch.zeros((len(gt_indices), len(pool_xy)), device=pool_xy.device, dtype=torch.bool)
    distance, nearest = torch.cdist(pool_xy, gt_xy).min(1)
    return (nearest[None] == gt_indices[:, None]) & (distance[None] < 2) & (gt_indices[:, None] >= 0)


def elapsed(row, a, b):
    return (row['targets'][a]['record']['timestamp'] - row['targets'][b]['record']['timestamp']) / 1e6


@torch.no_grad()
def training_batches(data, probe):
    for i, row in enumerate(data.rows):
        tokens = data.get(i)
        for h in range(3):
            source, target = row['targets'][h+1], row['targets'][h]
            assignment = gt_assignment(probe, tokens[h+1], source)
            if not assignment:
                continue
            query = tokens[h+1][0, list(assignment.values())]
            pool = tokens[h][0]
            dt = elapsed(row, h+1, h)
            indices = spatial(query, pool, .5)
            gt_lookup = {str(v): j for j, v in enumerate(target['ids'])}
            ids = torch.tensor([gt_lookup.get(v, -1) for v in assignment], device=pool.device)
            pool_xy = probe(tokens[h])[0][0, :, :2]
            positive = candidate_labels(pool_xy, target['current'][:, :2].to(pool.device), ids).gather(1, indices)
            labels = torch.cat((positive, ~positive.any(1, keepdim=True)), 1)
            yield query, pool[indices], dt, labels


def train_scoring(data, probe, device):
    torch.manual_seed(43)
    model = AssociationScorer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    examples = list(training_batches(data, probe))
    if not examples:
        raise RuntimeError('No scoring supervision')
    for step in range(400):
        query, candidates, dt, positive = examples[step % len(examples)]
        logits = model(query, candidates, dt)
        loss = (logits.logsumexp(1) - logits.masked_fill(~positive, -torch.inf).logsumexp(1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def evaluate_scoring(model, data, probe):
    groups = defaultdict(list)
    for i, row in enumerate(data.rows):
        tokens = data.get(i)
        last_valid = tokens[3][0]
        last_frame = torch.full((len(last_valid),), 3, device=last_valid.device)
        for h in (2, 1, 0):
            pool = tokens[h][0]
            accepted = torch.zeros_like(last_frame, dtype=torch.bool)
            shortlist = torch.empty((len(last_valid), 4), device=pool.device, dtype=torch.long)
            updated = last_valid.clone()
            for frame in range(h+1, 4):
                active = last_frame == frame
                if not active.any():
                    continue
                dt = elapsed(row, frame, h)
                query = last_valid[active]
                candidates = spatial(query, pool, (frame-h)/2)
                choice = model(query, pool[candidates], dt).argmax(-1)
                accepted[active] = choice < 4
                shortlist[active] = candidates
                selected = pool[candidates.gather(1, choice.clamp_max(3)[:, None])[:, 0]]
                updated[active] = torch.where((choice < 4)[:, None], selected, query)
            last_valid = updated
            last_frame[accepted] = h
            pair = data.pairs[i][h]
            if not pair['ids']:
                continue
            a = torch.tensor(pair['current'], device=pool.device)
            gi = torch.tensor(pair['gt'], device=pool.device)
            gt = row['targets'][h]['current'][:, :2].to(pool.device)
            xy = probe(last_valid[None])[0][0, a, :2]
            error = (xy - gt[gi]).norm(dim=-1)
            good = accepted[a] & (torch.cdist(xy, gt).argmin(-1) == gi) & (error < 2)
            pool_xy = probe(tokens[h])[0][0, :, :2]
            covered = candidate_labels(pool_xy, gt, gi).gather(1, shortlist[a]).any(1)
            current = row['targets'][3]
            lookup = {str(v): j for j, v in enumerate(current['ids'])}
            for j, identifier in enumerate(pair['ids']):
                speed = float((current['current'][lookup[identifier], :2].to(pool.device) - gt[gi[j]]).norm()) / elapsed(row, 3, h)
                tag = 'dynamic' if speed > 1 else 'static' if speed < .25 else 'intermediate'
                value = dict(correct=bool(good[j]), accepted=bool(accepted[a[j]]), covered=bool(covered[j]),
                             error=float(error[j]) if accepted[a[j]] else None)
                for group in ('overall', tag):
                    groups[group].append(value)
    return {tag: dict(count=len(rows), identity_within2m=float(np.mean([r['correct'] for r in rows])),
                      candidate_coverage=float(np.mean([r['covered'] for r in rows])),
                      rejection_rate=1-float(np.mean([r['accepted'] for r in rows])),
                      accepted_center_error_m=float(np.mean(errors)) if (errors := [r['error'] for r in rows if r['accepted']]) else None)
            for tag, rows in groups.items()}
