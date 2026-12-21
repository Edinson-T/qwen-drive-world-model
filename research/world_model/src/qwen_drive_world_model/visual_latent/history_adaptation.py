"""Adapt native visual tokens to a Motion-pretrained history-only WM."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .motion_transfer import Evaluation, digest, prediction, prepare
from .stages import OUT
from .stages_temporal import load_probe, window_rows
from ..object_metrics import atomic_json
from ..train_history_latent import encode_boxes, decode_boxes
from ..object_latent_motion import ObjectBoxAutoencoder
from ..transformer_latent_motion import HORIZONS, HistoryLatentPredictor, TransformerConfig

CHECKPOINT = Path('outputs/world_model/motion_history_latent/best.pt')
PROBE = OUT / 'motion_heading_gated/best.pt'
OLD = OUT / 'motion_transfer_directed/metrics.json'
OLD_PROTOCOL = OUT / 'motion_transfer_directed/protocol.json'


class FrameAdapter(nn.Module):
    """The same projection acts independently on every historical frame."""
    def __init__(self, center=None, scale=None):
        super().__init__()
        self.register_buffer('input_center', torch.zeros(128) if center is None else center)
        self.register_buffer('input_scale', torch.ones(128) if scale is None else scale)
        self.project = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 16))

    def forward(self, tokens, mask):
        return self.project((tokens-self.input_center)/self.input_scale).masked_fill(~mask[..., None], 0.)


def load_frozen(device):
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if ckpt['architecture'] != 'history_latent' or tuple(ckpt['horizons']) != HORIZONS:
        raise ValueError('Expected the Motion history-only checkpoint')
    config = TransformerConfig(**ckpt['config'])
    if config.latent_dim != 16:
        raise ValueError('Expected the original 16D representation')
    ae = ObjectBoxAutoencoder(config.latent_dim)
    wm = HistoryLatentPredictor(config)
    ae.load_state_dict(ckpt['autoencoder'], strict=True)
    wm.load_state_dict(ckpt['model'], strict=True)
    return tuple(m.to(device).eval().requires_grad_(False) for m in (ae, wm))


def forecast(wm, ae, history, mask):
    if not len(history):
        return history.new_empty((0, 4, 5)), history.new_empty((0, 4))
    z, presence = wm(history, mask)
    return decode_boxes(ae.decoder(z)), presence


@torch.no_grad()
def encode_supervision(samples, ae):
    for s in samples:
        # Cached boxes are already aligned to t0 ego. Encoder and decoder use
        # absolute XY in that frame, with no object-origin addition or yaw rotation.
        s['gt_latent'] = ae.encoder(encode_boxes(s['history'])).masked_fill(~s['gt_mask'][..., None], 0.)


def loss_terms(adapter, wm, ae, sample, scale):
    mask, actor = sample['mask'], sample['actor']
    z = adapter(sample['paired'], mask)
    target = sample['gt_latent'][actor]
    alignment = F.smooth_l1_loss((z[mask]-target[mask])/scale, torch.zeros_like(target[mask]))
    boxes, _ = forecast(wm, ae, z, mask)
    valid = sample['valid'][actor]
    truth = sample['future'][actor]
    center = F.smooth_l1_loss(boxes[..., :2]/2, truth[..., :2]/2, reduction='none').mean(-1)
    size = F.smooth_l1_loss(boxes[..., 2:4].log(), truth[..., 2:4].clamp_min(.05).log(),
                           reduction='none').mean(-1)
    yaw = 1 - (2*(boxes[..., 4]-truth[..., 4])).cos()
    future = ((center+.25*size+.25*yaw)*valid).sum(0)/valid.sum(0).clamp_min(1)
    return alignment, future.mean()


@torch.no_grad()
def independent_cv(sample):
    """GT history CV baseline only, using the most recent valid earlier center."""
    gt, mask = sample['history'], sample['gt_mask']
    now = gt[:, -1, :2]
    velocity = torch.zeros_like(now)
    times = gt.new_tensor([(item['record']['timestamp'] -
                            sample['row']['targets'][3]['record']['timestamp'])/1e6
                           for item in sample['row']['targets'][:3]])
    for index in range(3):
        velocity = torch.where(mask[:, index, None], (gt[:, index, :2]-now)/times[index], velocity)
    future = gt[:, -1, None].expand(-1, 4, -1).clone()
    future[..., :2] += velocity[:, None]*gt.new_tensor(HORIZONS)[None, :, None]
    return future


@torch.no_grad()
def evaluate(adapter, wm, ae, samples, threshold, *, collect=None):
    adapter.eval()
    wm.eval()
    evaluator = Evaluation()
    alignment = []
    for s in samples:
        actor, query = s['actor'], s['query']
        gt, boxes, scores, category = s['gt'], s['boxes'], s['score'], s['classes']
        idx_gt = torch.arange(len(gt), device=gt.device)
        idx_paired = torch.arange(len(query), device=gt.device)
        mask = s['actual_mask'] if 'actual_mask' in s else torch.ones_like(s['actual'][..., 0], dtype=torch.bool)
        actual = adapter(s['actual'], mask)
        paired = adapter(s['paired'], s['mask'])
        actual_boxes, actual_pres = forecast(wm, ae, actual, mask)
        paired_boxes, paired_pres = forecast(wm, ae, paired, s['mask'])
        oracle, oracle_pres = forecast(wm, ae, s['gt_latent'], s['gt_mask'])
        vis_keep = (scores[:, None] >= threshold).expand(-1, 4)
        oracle_keep = oracle_pres.sigmoid() >= .5
        visual_persistence = boxes[:, None].expand(-1, 4, -1)
        ae_current = decode_boxes(ae.decoder(actual[:, -1]))
        latent_persistence = ae_current[:, None].expand_as(visual_persistence)
        runs = {
            'gt_history': prediction(oracle, s['category'], oracle_keep, idx_gt, idx_gt, gt),
            'gt_id': prediction(paired_boxes, category[query],
                                scores[query, None]*paired_pres.sigmoid() >= threshold,
                                actor, idx_paired, decode_boxes(ae.decoder(paired[:, -1]))),
            'spatial': prediction(actual_boxes, category, scores[:, None]*actual_pres.sigmoid() >= threshold,
                                  actor, query, ae_current),
            'visual_persistence': prediction(visual_persistence, category, vis_keep, actor, query, boxes),
            'latent_persistence': prediction(latent_persistence, category, vis_keep, actor, query, ae_current),
            'gt_history_cv': prediction(s['cv'], s['category'], torch.ones_like(oracle_keep), idx_gt, idx_gt, gt),
        }
        if collect is not None:
            collect(s, runs, actual, paired, actual_pres, paired_pres)
        for name, pred in runs.items():
            evaluator.update(name, s, pred, actor)
        if len(actor):
            error = (paired[s['mask']]-s['gt_latent'][actor][s['mask']]).square()
            alignment.extend(error.mean(-1).tolist())
    return dict(methods=evaluator.result(), common_actors=sum(len(s['actor']) for s in samples),
                visual_history_latent_rmse=float(np.sqrt(np.mean(alignment))) if alignment else None)


def score(result):
    return result['methods']['spatial']['common']['mean_iou']


def passed(result):
    methods = result['methods']
    return all(methods['spatial'][subset]['mean_iou'] >
               max(methods[b][subset]['mean_iou'] for b in ('visual_persistence', 'latent_persistence'))
               for subset in ('common', 'full_population'))


def fit_stage(adapter, wm, ae, fit, dev, scale, threshold, args, name, steps, joint=False):
    folder = args.output/name
    folder.mkdir()
    wm.requires_grad_(joint)
    rng = np.random.default_rng(args.seed)
    groups = [dict(params=adapter.parameters(), lr=3e-4 if not joint else 1e-4)]
    if joint:
        groups.append(dict(params=wm.parameters(), lr=1e-5))
    optimizer = torch.optim.AdamW(groups)
    curve, accumulated, best_result = [], [], None
    best = (-1, -1.)
    checkpoint = folder/'best.pt'
    for step in range(steps+1):
        if step:
            adapter.train()
            wm.train(joint)
            batch = [fit[int(i)] for i in rng.integers(len(fit), size=args.windows_per_step)]
            if len(batch) == 1:
                sample = batch[0]
            else:
                # These are only training tensors. Actor offsets keep local GT row indices valid.
                keys = ('paired', 'mask', 'gt_latent', 'future', 'valid')
                sample = {k: torch.cat([s[k] for s in batch]) for k in keys}
                offsets = np.cumsum([0]+[len(s['gt_latent']) for s in batch[:-1]])
                sample['actor'] = torch.cat([s['actor']+int(o) for s, o in zip(batch, offsets)])
                sample['window'] = ','.join(s['window'] for s in batch)
            align, future = loss_terms(adapter, wm, ae, sample, scale)
            loss = align + future
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite adapter loss on {sample["window"]} at step {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            params = [p for group in groups for p in group['params']]
            grad = torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            accumulated.append((float(align.detach()), float(future.detach()), float(grad)))
        if step != 0 and step % args.eval_every and step != steps:
            continue
        result = evaluate(adapter, wm, ae, dev, threshold)
        row = dict(step=step, validation=result)
        if accumulated:
            row['training_loss'] = dict(zip(('alignment', 'future_geometry', 'gradient_norm'),
                                            np.mean(accumulated, 0).tolist()))
        curve.append(row)
        accumulated.clear()
        atomic_json(folder/'curve.json', curve)
        # Prefer a checkpoint that clears both Persistence comparisons.
        ranking = (int(passed(result)), score(result))
        if ranking > best:
            best, best_result = ranking, row
            torch.save(dict(step=step, adapter=adapter.state_dict(), wm=wm.state_dict(),
                            motion_sha256=args.sha, stage=name), checkpoint)
        print(f'{name} step {step}: matched IoU {score(result):.4f}, gate={passed(result)}', flush=True)
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    wm.load_state_dict(state['wm'], strict=True)
    adapter.load_state_dict(state['adapter'], strict=True)
    atomic_json(folder/'metrics.json', best_result)
    return best_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=2400)
    parser.add_argument('--eval-every', type=int, default=400)
    parser.add_argument('--normalize-input', action='store_true')
    parser.add_argument('--windows-per-step', type=int, default=1)
    parser.add_argument('--seed', type=int, default=43)
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.windows_per_step) <= 0:
        parser.error('Expected positive training steps and evaluation interval')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    args.sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    ae, wm = load_frozen(args.device)
    probe_state, codec, probe = load_probe(args.device, PROBE)
    codec.eval().requires_grad_(False)
    probe.requires_grad_(False)
    frozen_state = {name: digest(module) for name, module in
                    [('autoencoder', ae), ('wm', wm), ('visual_codec', codec), ('geometry_probe', probe)]}
    old_protocol = json.loads(OLD_PROTOCOL.read_text())
    train_windows = set(old_protocol['training_windows'])
    all_rows = window_rows()
    training = [row for row in all_rows if row['split'] == 'train' and row['window'] in train_windows]
    dev_rows = window_rows('development', source=OUT/'expanded_dev')
    if len(dev_rows) != 24 or {r['entry']['scene'] for r in dev_rows} & {r['entry']['scene'] for r in all_rows}:
        raise ValueError('Expanded development split is not independent')
    if [r['window'] for r in dev_rows] != old_protocol['validation_windows']:
        raise ValueError('Legacy comparison uses different validation windows')
    fit = prepare(training, codec, probe, ae, args.device, history_only=True)
    if {s['window'] for s in fit} != train_windows:
        raise ValueError('Training cohort changed')
    dev = prepare(dev_rows, codec, probe, ae, args.device, validation=True, history_only=True)
    encode_supervision(fit, ae)
    encode_supervision(dev, ae)
    for item in dev:
        item['cv'] = independent_cv(item)
    latents = torch.cat([s['gt_latent'][s['actor']][s['mask']] for s in fit])
    scale = latents.std(0, unbiased=False).clamp_min(.1)
    del latents
    # Verify that the Perception box codec uses the Motion checkpoint convention.
    gt_boxes = torch.cat([s['gt'] for s in dev])
    torch.testing.assert_close(decode_boxes(encode_boxes(gt_boxes))[..., :4], gt_boxes[..., :4])
    angles = decode_boxes(encode_boxes(gt_boxes))[..., 4]-gt_boxes[..., 4]
    wrapped = (angles + torch.pi).remainder(2*torch.pi) - torch.pi
    torch.testing.assert_close(wrapped, torch.zeros_like(angles), atol=1e-6, rtol=0)
    atomic_json(args.output/'protocol.json', dict(
        motion_checkpoint=str(CHECKPOINT), motion_sha256=args.sha, strict_load=True,
        frozen_state=frozen_state, train_windows=[s['window'] for s in fit],
        development_windows=[s['window'] for s in dev],
        independent_holdout_scenes=len({s['entry']['scene'] for s in all_rows if s['split'] == 'holdout'}),
        actor_history_times=[-1.5, -1., -.5, 0.], horizons=HORIZONS,
        input_contract=['history_latent[N,4,16]', 'history_mask[N,4]'],
        coordinates='Absolute center in the t0 ego frame, fixed 10m XY scaling, no object center shift or yaw rotation',
        actual_association='Existing spatial top-1, no GT IDs. Top-1 always yields a candidate, so mask is all valid.',
        matching='Class-aware Hungarian <2m for evaluation and training only',
        losses='Unit weight latent Smooth L1 in train-channel SD units and auxiliary future box geometry',
        input_scales=scale.tolist(), steps=args.steps, eval_every=args.eval_every, seed=args.seed,
        selection='Prefer checkpoints exceeding both Persistence baselines in matched and full mean IoU, then matched IoU',
        validation_threshold=float(probe_state['threshold']), joint_steps_if_gate=600,
        normalize_input=args.normalize_input, windows_per_step=args.windows_per_step))
    if args.normalize_input:
        visual = torch.cat([s['paired'][s['mask']] for s in fit])
        adapter = FrameAdapter(visual.mean(0), visual.std(0, unbiased=False).clamp_min(.02)).to(args.device)
    else:
        adapter = FrameAdapter().to(args.device)
    threshold = float(probe_state['threshold'])
    print(f'Prepared {len(fit)} training and {len(dev)} development windows', flush=True)
    result = fit_stage(adapter, wm, ae, fit, dev, scale, threshold, args, 'frozen', args.steps)
    assert digest(wm) == frozen_state['wm']
    summary = dict(frozen=result, frozen_gate=passed(result['validation']))
    if summary['frozen_gate']:
        summary['joint'] = fit_stage(adapter, wm, ae, fit, dev, scale, threshold, args, 'joint', 600, joint=True)
    assert digest(ae) == frozen_state['autoencoder']
    assert digest(codec) == frozen_state['visual_codec'] and digest(probe) == frozen_state['geometry_probe']
    old = json.loads(OLD.read_text())
    if old['diagnostics']['native_matches'] != result['validation']['common_actors']:
        raise ValueError('Legacy scheme and new scheme have different paired populations')
    summary['old_motion_adapter'] = {
        name: dict(common=old['methods'][name]['native_matched'],
                   full_population=old['methods'][name]['full_population'])
        for name in ('adapter_gt_id', 'adapter_spatial')
    }
    atomic_json(args.output/'metrics.json', summary)


if __name__ == '__main__':
    main()
