"""Scene-disjoint Stage 2 replication using frozen native visual tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import PureLatentPredictor
from .stages import OUT, SOURCE
from .stages_association import PastData
from .stages_followup import association, oracle_metrics, oracle_tokens
from .stages_scoring import evaluate_scoring, train_scoring
from .stages_temporal import align_features, bank_path, extract, load_probe, window_rows
from ..bev_object_adapter.proposals import PretrainedQueries
from ..object_metrics import atomic_json


@torch.inference_mode()
def cache(rows, source, device):
    model = PretrainedQueries().to(device).eval()
    for row in rows:
        for h, target in enumerate(row['targets']):
            path = bank_path(row, h)
            if path.exists():
                continue
            raw = np.load(source / 'features' / (target['record']['key'] + '.npy'))
            feature = torch.as_tensor(raw, device=device)[None]
            if h != 3:
                pose = torch.as_tensor(target['current_to_frame'], device=device, dtype=torch.float32)[None]
                feature = align_features(feature, pose).half()
            token, refs = extract(model, feature)
            temporary = path.with_suffix('.pending.npz')
            np.savez_compressed(temporary, token=token, reference=refs)
            temporary.replace(path)


def examples(rows, codec, probe, device):
    for row in rows:
        try:
            history, teacher, mask, ids = oracle_tokens(row, codec, probe, device)
        except RuntimeError as error:
            if str(error) != 'Window has no fully paired historical objects':
                raise
            continue
        if mask.any():
            yield row, history, teacher, mask, ids


def cross_scene(train, development, codec, probe, device, steps):
    torch.manual_seed(43)
    fit = list(examples(train, codec, probe, device))
    if not fit:
        raise RuntimeError('No Oracle training pairs')
    model = PureLatentPredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(steps):
        _, history, teacher, mask, _ = fit[step % len(fit)]
        optimizer.zero_grad()
        F.smooth_l1_loss(model(history)[0, mask], teacher[0, mask]).backward()
        optimizer.step()
    model.eval()
    reports = []
    for row, history, teacher, mask, ids in examples(development, codec, probe, device):
        report = oracle_metrics(model, probe, row, history, teacher, mask, ids, steps)
        report.pop('scope')
        reports.append(report)
    pooled = {}
    for method in ('wm', 'persistence', 'teacher_readout'):
        pooled[method] = {}
        for horizon in ('1', '2', '3', '5'):
            rows = [report['metrics'][method][horizon] for report in reports]
            counts = np.array([row['footprint_counts'] for row in rows], dtype=np.int64).reshape(-1, 3).sum(0)
            pooled[method][horizon] = dict(
                pairs=sum(row['pairs'] for row in rows), counts=counts.tolist(),
                iou=float(counts[0] / counts.sum()) if counts.sum() else None,
            )
    return dict(pooled=pooled, scope='Scene-disjoint Oracle. GT IDs select visual tokens; paired-object evaluation only.',
                training_windows=[row['window'] for row, *_ in fit], evaluated_windows=len(reports),
                total_development_windows=len(development), steps=steps, windows=reports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(4)
    _, codec, probe = load_probe(args.device)
    dev = window_rows('development', source=args.root)
    train = window_rows('train', limit=24)
    original = {entry['scene'] for entry in json.loads((SOURCE / 'manifest.json').read_text())['entries']}
    novel = {row['entry']['scene'] for row in dev}
    if not 20 <= len(novel) <= 32 or len(novel) != len(dev) or original & novel:
        raise ValueError('Expected 20–32 new development scenes with one window per scene')
    if not (args.root / 'scoring.json').exists():
        cache(dev, args.root, args.device)
        data = PastData('development', codec, probe, args.device, rows=dev)
        result = association(data, probe, args.device)
        result['scenes'] = sorted(novel)
        for name in ('spatial_direct', 'spatial_step'):
            for group in result['groups'][name].values():
                group['candidate_miss_rate'] = 1 - group['candidate_coverage']
                group['covered_but_ranked_wrong_rate'] = group['candidate_coverage'] - group['identity_within2m']
        atomic_json(args.root / 'association.json', result)
        step = result['groups']['spatial_step']['overall']
        rank_dominates = step['covered_but_ranked_wrong_rate'] > step['candidate_miss_rate']
        if rank_dominates:
            scoring_data = PastData('train', codec, probe, args.device, rows=train)
            head = train_scoring(scoring_data, probe, args.device)
            atomic_json(args.root / 'scoring.json', dict(trained=True, steps=400, groups=evaluate_scoring(head, data, probe)))
            with (args.root / 'scoring.pt').open('xb') as file:
                torch.save(head.state_dict(), file)
        else:
            atomic_json(args.root / 'scoring.json', dict(trained=False, reason='Ranking errors do not exceed candidate misses'))
    if (args.root / 'cross_scene_oracle.json').exists():
        return
    cache(train, SOURCE, args.device)
    atomic_json(args.root / 'cross_scene_oracle.json', cross_scene(train, dev, codec, probe, args.device, 800))


if __name__ == '__main__':
    main()
