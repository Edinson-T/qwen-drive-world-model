"""Pretrain a spatial BEV world model on cached Waymo Perception windows."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

from qwen_drive_perception.layers import inverse_sigmoid
from qwen_drive_perception_finetune.data import visibility
from qwen_drive_perception_finetune.train import supervised

from .bev_object_adapter.data import align_features
from .bev_object_adapter.proposals import PretrainedQueries
from .object_metrics import atomic_json
from .visual_latent.metrics import footprint, in_roi
from .visual_latent.stages_temporal import window_rows

ROOT = Path('outputs/world_model/visual_latent')
DEV = Path('outputs/world_model/staged_latent/expanded_dev')
HORIZONS = (1, 2, 3, 5)
TIMES = (-1.5, -1., -.5, 0., *HORIZONS)
CONFIDENCE = .30


class SpatialBEV(nn.Module):
    """Factorized attention on learned patches, with a native-grid residual."""
    def __init__(self, width=128):
        super().__init__()
        self.patch = nn.Conv2d(257, width, kernel_size=4, stride=4)
        self.readout = nn.ConvTranspose2d(width, 256, kernel_size=4, stride=4)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.row = nn.Parameter(torch.randn(50, width) * .02)
        self.col = nn.Parameter(torch.randn(50, width) * .02)
        self.future_query = nn.Parameter(torch.randn(4, width) * .02)
        self.time = nn.Linear(1, width)
        self.register_buffer('timestamps', torch.tensor(TIMES)[:, None] / 5)
        self.blocks = nn.ModuleList(nn.ModuleList(
            nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0., batch_first=True, norm_first=True)
            for _ in range(3)) for _ in range(2))

    def forward(self, history, valid):
        hist = torch.cat((history * valid, valid.to(history.dtype)), dim=2)
        patches = self.patch(hist.flatten(0, 1)).unflatten(0, (-1, 4)).permute(0, 1, 3, 4, 2)
        n, _, h, w, c = patches.shape
        pos = self.row[:, None] + self.col[None]
        future = patches[:, -1:] + self.future_query[None, :, None, None]
        x = torch.cat((patches, future), dim=1) + pos + self.time(self.timestamps)[None, :, None, None]
        for temporal, along_x, along_y in self.blocks:
            x = temporal(x.permute(0, 2, 3, 1, 4).reshape(n*h*w, 8, c))
            x = x.reshape(n, h, w, 8, c).permute(0, 3, 1, 2, 4)
            x = along_x(x.reshape(n*8*h, w, c)).reshape(n, 8, h, w, c)
            x = along_y(x.transpose(2, 3).reshape(n*8*w, h, c)).reshape(n, 8, w, h, c).transpose(2, 3)
        delta = self.readout(x[:, 4:].permute(0, 1, 4, 2, 3).reshape(n*4, c, h, w))
        return history[:, -1:].float() + delta.unflatten(0, (n, 4)).float()


class FrozenDetection(PretrainedQueries):
    """QD detector readout. Its internal queries are never exported or fed to WM."""
    def forward(self, feature):
        dtype = self.query_embedding.weight.dtype
        if feature.shape != (1, 256, 200, 200):
            raise ValueError('Frozen detection expects one native 256×200×200 feature map')
        h, w = feature.shape[-2:]
        position, query = self.query_embedding.weight.split(256, -1)
        reference = self.reference_points(position[None]).sigmoid()
        states, refs = self.decoder(
            query=query[:, None], key=None, value=feature.to(dtype).flatten(2).permute(2, 0, 1),
            query_pos=position[:, None], reference_points=reference,
            reg_branches=self.reg, cls_branches=None,
            spatial_shapes=torch.tensor([[h, w]], device=feature.device),
            level_start_index=torch.zeros(1, device=feature.device, dtype=torch.long))
        query = states[-1, :, 0]
        raw = self.reg[-1](query).float()
        ref = inverse_sigmoid(refs[-2][0] if len(refs) > 1 else reference[0]).float()
        xy = (raw[:, :2] + ref[:, :2]).sigmoid()*102.4 - 51.2
        z = (raw[:, 4:5] + ref[:, 2:3]).sigmoid()*10.4 - 5
        return self.cls(query).float(), torch.cat((xy, raw[:, 2:4], z, raw[:, 5:]), dim=1)


def attach_cache(rows, root):
    for row in rows:
        records = [x['record'] for x in row['targets']]
        elapsed = (np.array([x['timestamp'] for x in records])-records[3]['timestamp'])/1e6
        if np.max(abs(elapsed - np.array(TIMES))) > .061:
            raise ValueError(f"Invalid timestamps for {row['window']}")
        row['cache'] = [root/'features'/f"{x['key']}.npy" for x in records]
        if not all(p.is_file() for p in row['cache']):
            raise FileNotFoundError(row['cache'])


def load_bev(row, device):
    raw = torch.from_numpy(np.stack([np.load(p) for p in row['cache']])).to(device)
    if raw.shape != (8, 256, 200, 200):
        raise ValueError(f'Expected native BEV, got {raw.shape}')
    transform = torch.as_tensor(np.stack([t['current_to_frame'] for t in row['targets']]), device=device)
    inverse = torch.as_tensor(np.stack([t['transform'] for t in row['targets'][4:]]), device=device)
    valid = align_features(torch.ones_like(raw[:, :1]), transform) > .999
    aligned = align_features(raw, transform).to(raw.dtype)
    aligned[3] = raw[3]
    valid[3] = True
    return aligned[None], valid[None], raw[4:], inverse


def loss_per_time(pred, target, valid):
    error = F.smooth_l1_loss(pred, target.float(), reduction='none').mean(dim=2, keepdim=True)
    return (error*valid).sum(dim=(0, 2, 3, 4))/valid.sum(dim=(0, 2, 3, 4)).clamp_min(1)


def aux_loss(head, feature, target):
    cls, boxes = head(feature)
    path = Path(target['record']['path'])/'gt.npz'
    with np.load(path) as data:
        centers = boxes.detach()[:, [0, 1, 4]].cpu().numpy()
        visible = visibility(centers, data['projections'], data['image_shapes'], data['valid_pixels'])
        sample = {k: torch.as_tensor(data[k], device=boxes.device) for k in ('boxes', 'labels', 'positive')}
    sample['query_visible'] = torch.as_tensor(visible, device=boxes.device)
    return supervised(cls, boxes, sample)[0]


def box_predictions(head, bev):
    cls, raw = head(bev)
    scores, category = torch.cat((cls[:, [0, 4, 2]], torch.zeros_like(cls[:, :1])), -1).softmax(-1)[:, :3].max(-1)
    boxes = torch.cat((raw[:, :2], raw[:, 2:4].exp().clamp(.2, 30),
                       torch.atan2(raw[:, 6], raw[:, 7])[:, None]), -1)
    keep = scores >= CONFIDENCE
    return boxes[keep].cpu().numpy(), category[keep].cpu().numpy()


def truth_for(row, h):
    target = row['targets'][h+4]
    with np.load(target['record']['labels']) as data:
        boxes = data['boxes'][:, [0, 1, 3, 4, 6]]
        categories = data['category']
        ids = list(map(str, data['ids']))
    current = row['targets'][3]
    xy = dict(zip(map(str, current['ids']), current['current'][:, :2].numpy()))
    transform = target['transform']
    future_xy = boxes[:, :2] @ transform[:2, :2].T + transform[:2, 3]
    speed = np.array([np.linalg.norm(point-xy[key])/HORIZONS[h] if key in xy else -1.
                      for key, point in zip(ids, future_xy)])
    return boxes, categories, speed


def update_objects(totals, h, boxes, categories, truth, labels, speed):
    roi = in_roi(truth, np.zeros(3))
    p = in_roi(boxes, np.zeros(3))
    distance = np.linalg.norm(boxes[p, None, :2]-truth[None, roi, :2], axis=-1)
    mismatch = categories[p, None] != labels[None, roi]
    q, g = linear_sum_assignment(np.where(mismatch | (distance > 5), 1e6, distance))
    good = ~mismatch[q, g] & (distance[q, g] <= 5)
    g, dist = g[good], distance[q[good], g[good]]
    if 'all' in totals:
        totals['all'][h] += [len(g), p.sum(), roi.sum()]
    for key, subset in [('dynamic', speed[roi] > 1), ('static', (speed[roi] >= 0) & (speed[roi] < .25))]:
        totals[key][h] += [dist[subset[g]].sum(), subset[g].sum(), subset.sum()]


@torch.no_grad()
def evaluate(wm, head, rows, device, *, oracle):
    wm.eval()
    methods = ('wm', 'persistence', 'future_qd') if oracle else ('wm', 'persistence')
    latent = {key: np.zeros(4) for key in methods[:2]}
    counts = {key: np.zeros((4, 3), dtype=np.int64) for key in methods}
    objects = {key: {group: np.zeros((4, 3)) for group in ('dynamic', 'static', 'all')} for key in methods}
    for row in rows:
        bev, valid, raw, inverse = load_bev(row, device)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            preds = wm(bev[:, :4], valid[:, :4])
        persistence = bev[:, 3:4].expand_as(preds)
        for key, pred in [('wm', preds), ('persistence', persistence)]:
            latent[key] += loss_per_time(pred, bev[:, 4:], valid[:, 4:]).cpu().numpy()
        for h in range(4):
            truth, labels, speed = truth_for(row, h)
            aligned = {'wm': preds[:, h], 'persistence': persistence[:, h]}
            native = {key: align_features(value, inverse[h:h+1]) for key, value in aligned.items()}
            if oracle:
                native['future_qd'] = raw[h:h+1]
            for key, value in native.items():
                boxes, cls = box_predictions(head, value)
                counts[key][h] += footprint(boxes, cls, truth, labels, np.zeros(3))
                update_objects(objects[key], h, boxes, cls, truth, labels, speed)
    out = {}
    for key in methods:
        iou = counts[key][:, 0]/counts[key].sum(1).clip(1)
        result = dict(iou=iou.tolist(), mean_iou=float(iou.mean()), footprint_counts=counts[key].tolist())
        if key in latent:
            result['latent_smooth_l1'] = (latent[key]/len(rows)).tolist()
        tp, pred_count, gt_count = objects[key].pop('all').T
        result['precision'] = (tp/pred_count.clip(1)).tolist()
        result['recall'] = (tp/gt_count.clip(1)).tolist()
        for group, value in objects[key].items():
            result[group] = [dict(center_mae_m=float(err/n) if n else None, matched=int(n), total=int(total),
                                  recall=float(n/total) if total else None) for err, n, total in value]
        out[key] = result
    return out


@torch.no_grad()
def benchmark(wm, row, device):
    bev, valid, _, _ = load_bev(row, device)
    wm.eval()
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        for _ in range(5):
            wm(bev[:, :4], valid[:, :4])
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(25):
            wm(bev[:, :4], valid[:, :4])
        torch.cuda.synchronize(device)
    return (time.perf_counter()-start)*1000/25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=480)
    parser.add_argument('--eval-every', type=int, default=160)
    parser.add_argument('--windows-per-scene', type=int, default=1)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--init', type=Path)
    parser.add_argument('--skip-test', action='store_true')
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.windows_per_scene) <= 0:
        parser.error('Steps, evaluation interval and windows per scene must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_by_scene = {}
    for row in window_rows('train'):
        train_by_scene.setdefault(row['entry']['scene'], []).append(row)
    fit = [rows[i] for rows in train_by_scene.values()
           for i in np.linspace(0, len(rows)-1, min(args.windows_per_scene, len(rows)), dtype=int)]
    dev = window_rows('development', source=DEV)
    test = window_rows('holdout')
    groups = [{r['entry']['scene'] for r in rows} for rows in (fit, dev, test)]
    assert all(not groups[i] & groups[j] for i, j in [(0, 1), (0, 2), (1, 2)])
    for rows, root in [(fit, ROOT), (dev, DEV), (test, ROOT)]:
        attach_cache(rows, root)
    geometry = FrozenDetection().to(args.device).eval()
    wm = SpatialBEV().to(args.device)
    if args.init:
        wm.load_state_dict(torch.load(args.init, map_location=args.device, weights_only=True)['model'], strict=True)
    optimizer = torch.optim.AdamW(wm.parameters(), lr=2e-4)
    atomic_json(args.output/'protocol.json', dict(
        train=[r['window'] for r in fit], dev=[r['window'] for r in dev], test=[r['window'] for r in test],
        times=TIMES, steps=args.steps, seed=args.seed, confidence=CONFIDENCE,
        channels=256, token_width=128, patch=4, aux_weight=.05, init=str(args.init) if args.init else None,
        labels='Frozen QD future BEV for latent loss, real Perception boxes for frozen detector loss',
        occupancy='Union of decoded 2D box footprints, 60x30m in logged future ego frame',
        aux_geometry='One rotating horizon per optimizer update, future ego pose used by readout only'))
    best, curve, training = -1., [], []
    checkpoint = args.output/'best.pt'
    for step in range(args.steps+1):
        if step:
            wm.train()
            row = fit[int(rng.integers(len(fit)))]
            bev, valid, _, inverse = load_bev(row, args.device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = wm(bev[:, :4], valid[:, :4])
            latent = loss_per_time(pred, bev[:, 4:], valid[:, 4:]).mean()
            h = (step-1) % 4
            feature = align_features(pred[:, h], inverse[h:h+1])
            aux = aux_loss(geometry, feature, row['targets'][h+4])
            loss = latent + .05*aux
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            optimizer.zero_grad(set_to_none=True)
            if step == 1:
                grad = torch.autograd.grad(aux, feature, retain_graph=True)[0].norm().item()
                if not np.isfinite(grad) or grad <= 0:
                    raise RuntimeError('The frozen detection decode did not backpropagate to BEV')
                print(f'aux gradient on decoded BEV: {grad:.5f}', flush=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.)
            optimizer.step()
            training.append(dict(step=step, latent=float(latent.detach()), geometry=float(aux.detach()), gradient=float(norm)))
        if step % args.eval_every and step != args.steps:
            continue
        result = evaluate(wm, geometry, dev, args.device, oracle=(step == 0))
        curve.append(dict(step=step, development=result))
        atomic_json(args.output/'curve.json', curve)
        atomic_json(args.output/'training.json', training)
        score = result['wm']['mean_iou']
        if score > best:
            best = score
            torch.save(dict(model=wm.state_dict(), step=step), checkpoint)
        print(f'step {step}: wm IoU {score:.4f}; persistence {result["persistence"]["mean_iou"]:.4f}; '
              f'latent {np.mean(result["wm"]["latent_smooth_l1"]):.5f}', flush=True)
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    wm.load_state_dict(state['model'], strict=True)
    analysis = dict(best_step=state['step'], best_development=next(
        row['development'] for row in curve if row['step'] == state['step']),
        benchmark_ms=benchmark(wm, dev[0], args.device),
        peak_allocated_gib=torch.cuda.max_memory_allocated(args.device)/2**30)
    # Keep the independent test blind until a model beats Persistence in development.
    if not args.skip_test and analysis['best_development']['wm']['mean_iou'] > analysis['best_development']['persistence']['mean_iou']:
        analysis['independent_test'] = evaluate(wm, geometry, test, args.device, oracle=True)
    atomic_json(args.output/'metrics.json', analysis)


if __name__ == '__main__':
    main()
