"""Fine-tune only the two existing heading outputs and audit the Motion reference."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import matching
from .motion_transfer import (DEFAULT_MOTION, Evaluation, forecast, load_motion, prediction,
                              prepare, teacher_inputs)
from .stages import OUT, current_metrics
from .stages_native import frame_rows, token_from_row
from .stages_temporal import bank, load_probe, window_rows
from ..object_metrics import atomic_json

CLASSES = ('vehicle', 'pedestrian', 'cyclist')


def wrap(x):
    return (x + torch.pi).remainder(2*torch.pi) - torch.pi


@torch.no_grad()
def matched(probe, token, row):
    box, logit, _ = probe(token)
    score, category = logit.softmax(-1)[:, :3].max(-1)
    query, actor = matching(box.cpu().numpy(), category.cpu().numpy(),
                            row['current'].numpy(), row['category'].numpy())
    return box, score, category, query, actor


@torch.no_grad()
def training_pairs(rows, codec, probe, device):
    tokens, headings = [], []
    for row in rows:
        token = token_from_row(row, codec, device)[0]
        _, _, _, query, actor = matched(probe, token, row)
        if len(query):
            tokens.append(token[query])
            heading = row['current'][actor, 4].to(device)
            headings.append(torch.stack((heading.sin(), heading.cos()), -1))
    return torch.cat(tokens), torch.cat(headings)


@torch.no_grad()
def label_audit(rows):
    # Use aligned visible GT boxes for the last 0.5 s. Direction of travel is a sanity check, not a yaw label.
    groups = defaultdict(list)
    for row in rows:
        past, current = row['targets'][2:4]
        lookup = {str(k): i for i, k in enumerate(past['ids'])}
        dt = (current['record']['timestamp']-past['record']['timestamp'])/1e6
        for i, key in enumerate(current['ids']):
            if str(key) not in lookup:
                continue
            now = current['current'][i]
            then = past['current'][lookup[str(key)]]
            if not torch.isfinite(torch.stack((now, then))).all():
                continue
            delta = now[:2]-then[:2]
            travel = torch.atan2(delta[1], delta[0])
            groups[int(current['category'][i])].append([float(delta.norm()/dt),
                float(wrap(now[4]-then[4]).abs().rad2deg()), float(wrap(now[4]-travel).abs().rad2deg())])
    out = {}
    for cls, rows in groups.items():
        speed, temporal, travel = np.array(rows).T
        moving = speed >= 1.
        out[CLASSES[cls]] = dict(pairs=len(rows), moving_pairs=int(moving.sum()),
            temporal_mae_deg=float(temporal.mean()), temporal_flip_rate=float((temporal > 90).mean()),
            moving_vs_travel_mae_deg=float(travel[moving].mean()) if moving.any() else None,
            moving_opposed_to_travel_rate=float((travel[moving] > 90).mean()) if moving.any() else None)
    return out


@torch.no_grad()
def head_metrics(probe, records, threshold):
    errors = defaultdict(list)
    geometry = []
    for target, token in records:
        boxes, scores, classes, q, a = matched(probe, token, target)
        geometry.append((target, boxes.cpu().numpy(), scores.cpu().numpy(), classes.cpu().numpy()))
        gt = target['current'][a].to(token.device)
        delta = wrap(boxes[q, 4]-gt[:, 4]).abs().rad2deg()
        for cls, err, size in zip(target['category'][a].tolist(), delta.tolist(),
                                  (boxes[q, 2:4]-gt[:, 2:4]).abs().mean(-1).tolist()):
            for key in ('all', CLASSES[cls]):
                errors[key].append((err, err > 90., size))
    heading = {}
    for key, values in errors.items():
        angle, flip, size = np.array(values).T
        heading[key] = dict(count=len(values), mae_deg=float(angle.mean()), flip_rate=float(flip.mean()),
                            size_mae_m=float(size.mean()))
    return dict(heading=heading, current=current_metrics(geometry, threshold))


@torch.no_grad()
def reference_audit(old, new, samples, wm, ae):
    evaluator = Evaluation()
    for sample in samples:
        actor, query = sample['actor'], sample['query']
        gt = sample['gt'][actor]
        mask = sample['mask']
        inputs = teacher_inputs(ae, sample['history'][actor], mask, sample['category'][actor], gt)
        index = torch.arange(len(actor), device=gt.device)
        for name, reference in [('gt', gt), ('old', old[sample['window']][query]),
                                ('directed', new[sample['window']][query])]:
            boxes, presence = forecast(wm, ae, inputs, mask, reference)
            pred = prediction(boxes, sample['category'][actor], presence.sigmoid() >= .5, actor, index, reference)
            evaluator.update(name, sample, pred, actor, subset='matched')
    return evaluator.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--axis-preserving', type=Path, help='Resume directed outputs and preserve the original footprint axis')
    parser.add_argument('--joint-box-head', action='store_true', help='Fine-tune the existing box MLP after heading-only fails')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(43)
    device = args.device
    state, codec, probe = load_probe(device)
    wm, ae = load_motion(DEFAULT_MOTION, device)
    train = [r for r in frame_rows(with_calibration=False) if r['split'] == 'train']
    dev = window_rows('development', source=OUT/'expanded_dev')
    records = [(row['targets'][3], bank(row, 3, codec, device)[0]) for row in dev]
    threshold = float(state['threshold'])
    baseline = head_metrics(probe, records, threshold)
    old_boxes = {row['window']: probe(token)[0].detach() for row, (_, token) in zip(dev, records)}
    # Reuse a fixed matched cohort and history mask for every reference evaluation.
    samples = prepare(dev, codec, probe, ae, device, validation=True)
    x, y = training_pairs(train, codec, probe, device)
    with torch.no_grad():
        original_raw = probe.box_head(x)[:, :4]
        axis = probe.heading_vector(x)
        axis = F.normalize(axis, dim=-1)
    if args.axis_preserving:
        resumed = torch.load(args.axis_preserving, map_location=device, weights_only=True)
        probe.load_state_dict(resumed['probe'], strict=True)
    probe.requires_grad_(False)
    final = probe.box_head[-1]
    final.requires_grad_(True)
    frozen_weight, frozen_bias = final.weight[:4].detach().clone(), final.bias[:4].detach().clone()
    if args.joint_box_head:
        probe.box_head.requires_grad_(True)
    else:
        final.weight.register_hook(lambda grad: torch.cat((torch.zeros_like(grad[:4]), grad[4:]), 0))
        final.bias.register_hook(lambda grad: torch.cat((torch.zeros_like(grad[:4]), grad[4:]), 0))
    probe.directed_heading = True
    optimizer = torch.optim.Adam(probe.box_head.parameters(), lr=.001 if args.axis_preserving else .002)
    curve = []
    rng = torch.Generator(device=device).manual_seed(43)
    best = float('inf')
    has_passing = False
    previous_pose = reference_audit(old_boxes, old_boxes, samples, wm, ae)['old']['matched']

    def preserves_current(metrics):
        return (metrics['current']['iou'] >= baseline['current']['iou'] - .002 and
                metrics['current']['center_error_m'] <= baseline['current']['center_error_m'] + .02 and
                metrics['heading']['all']['size_mae_m'] <= baseline['heading']['all']['size_mae_m'] + .02)
    for epoch in range(1, 33 if args.joint_box_head else 17):
        total = []
        for idx in torch.randperm(len(x), device=device, generator=rng).split(256):
            raw = probe.box_head(x[idx])
            vector = raw[:, 4:6] + raw.new_tensor([0., 1.])
            loss = F.mse_loss(vector, y[idx])
            if args.axis_preserving:
                sin, cos = F.normalize(vector, dim=-1, eps=1e-4).unbind(-1)
                double = torch.stack((2*sin*cos, cos.square()-sin.square()), -1)
                loss = loss + 2 * F.mse_loss(double, axis[idx])
            if args.joint_box_head:
                loss = loss + 20 * F.mse_loss(raw[:, :4], original_raw[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total.append(float(loss.detach()))
        metrics = head_metrics(probe, records, threshold)
        metric = metrics['heading']['all']['mae_deg']
        if args.axis_preserving:
            # Retain the best directed heading compatible with the footprint tolerance.
            metric += 18000 * max(0., baseline['current']['iou'] - .002 - metrics['current']['iou'])
        curve.append(dict(epoch=epoch, loss=float(np.mean(total)), development=metrics))
        meets_gate = False
        if args.joint_box_head and preserves_current(metrics):
            candidate_boxes = {row['window']: probe(token)[0].detach() for row, (_, token) in zip(dev, records)}
            reference = reference_audit(old_boxes, candidate_boxes, samples, wm, ae)['directed']['matched']
            meets_gate = (reference['mean_iou'] > previous_pose['mean_iou'] and
                          reference['errors']['dynamic_ade_m']['mean'] < previous_pose['errors']['dynamic_ade_m']['mean'] and
                          metrics['heading']['all']['mae_deg'] < baseline['heading']['all']['mae_deg'])
            curve[-1]['reference'] = reference
            curve[-1]['gate'] = meets_gate
        if (meets_gate and not has_passing) or (meets_gate == has_passing and metric < best):
            best = metric
            has_passing = meets_gate
            torch.save(dict(probe=probe.state_dict(), codec=state['codec'], threshold=threshold,
                            heading_encoding='single_angle', epoch=epoch), args.output/'best.pt')
    if not args.joint_box_head:
        assert torch.equal(final.weight[:4], frozen_weight) and torch.equal(final.bias[:4], frozen_bias)
    selected = torch.load(args.output/'best.pt', map_location=device, weights_only=True)
    probe.load_state_dict(selected['probe'])
    directed = head_metrics(probe, records, threshold)
    new_boxes = {row['window']: probe(token)[0].detach() for row, (_, token) in zip(dev, records)}
    pose = reference_audit(old_boxes, new_boxes, samples, wm, ae)
    a, b = pose['old']['matched'], pose['directed']['matched']
    gate = (b['mean_iou'] > a['mean_iou'] and
            b['errors']['dynamic_ade_m']['mean'] < a['errors']['dynamic_ade_m']['mean'] and
            directed['current']['iou'] >= baseline['current']['iou'] - .002 and
            directed['heading']['all']['mae_deg'] < baseline['heading']['all']['mae_deg'] and
            directed['current']['center_error_m'] <= baseline['current']['center_error_m'] + .02 and
            directed['heading']['all']['size_mae_m'] <= baseline['heading']['all']['size_mae_m'] + .02)
    atomic_json(args.output/'metrics.json', dict(gate=gate, training_frames=len(train),
        training_pairs=len(x), epoch=selected['epoch'],
        axis_preserving=bool(args.axis_preserving), joint_box_head=args.joint_box_head, baseline=baseline, directed=directed,
        reference=pose, label_audit=label_audit(dev), fixed_center_size_rows_verified=not args.joint_box_head))
    atomic_json(args.output/'curve.json', curve)
    print('Heading repair gate:', gate, flush=True)


if __name__ == '__main__':
    main()
