"""Continue calibrated Perception adaptation with matched frozen and joint WM runs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .history_adaptation import (
    CHECKPOINT, OLD, OLD_PROTOCOL, PROBE, FrameAdapter, encode_supervision,
    evaluate, independent_cv, load_frozen, score,
)
from .motion_transfer import digest, prepare
from .stages import OUT
from .stages_temporal import load_probe, window_rows
from ..object_metrics import atomic_json, rasterize
from ..train_history_latent import decode_boxes, encode_boxes, future_losses, geometry_error


CALIBRATED = OUT / 'history_adaptation_calibrated'
KEYS = ('paired', 'mask', 'actual', 'actual_mask', 'history', 'gt_latent',
        'future', 'future_latent', 'valid')


def pack(sample):
    actor, query = sample['actor'], sample['query']
    return {
        'paired': sample['paired'], 'mask': sample['mask'],
        'actual': sample['actual'][query], 'actual_mask': sample['actual_mask'][query],
        **{key: sample[key][actor] for key in KEYS[4:]},
    }


def losses(adapter, wm, ae, data, scale):
    mask = data['mask']
    paired = adapter(data['paired'], mask)[mask]
    alignment = F.smooth_l1_loss(paired / scale, data['gt_latent'][mask] / scale)
    reconstruction = geometry_error(decode_boxes(ae.decoder(paired)), data['history'][mask]).mean()
    actual = adapter(data['actual'], data['actual_mask'])
    latent, presence = wm(actual, data['actual_mask'])
    future = future_losses(ae, latent, presence, data['future_latent'], data['future'], data['valid'])
    return dict(history_latent=alignment, history_geometry=reconstruction,
                **{f'future_{name}': value for name, value in future.items()})


def association(samples):
    totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for s in samples:
        actor, query = s['actor'], s['query']
        idx = s['actual_indices'][query, :3]
        active = s['actual_mask'][query, :3]
        exists = s['gt_mask'][actor, :3]
        valid = active & exists
        # Duplicate queries are counted as correct if their nearest same-class
        # current-frame-aligned label is the tracked actor and lies within 2 m.
        correct_parts = []
        for h in range(3):
            boxes = s['probe_boxes'][idx[:, h], h]
            cls = s['probe_classes'][idx[:, h], h]
            candidates = s['history'][s['gt_mask'][:, h], h, :2]
            candidate_ids = s['gt_mask'][:, h].nonzero().flatten()
            if len(candidates) == 0:
                correct_parts.append(torch.zeros_like(active[:, h]))
                continue
            dist = torch.cdist(boxes[:, :2], candidates)
            compatible = cls[:, None] == s['category'][candidate_ids][None, :]
            nearest_dist, nearest = dist.masked_fill(~compatible, torch.inf).min(-1)
            correct_parts.append((nearest_dist < 2) & (candidate_ids[nearest] == actor))
        correct = torch.stack(correct_parts, 1) & valid
        totals['paired_cohort'] += np.array([active.numel(), int(exists.sum()), int(valid.sum()), int(correct.sum())])
        all_active = s['actual_mask'][:, :3]
        totals['all_queries'] += np.array([all_active.numel(), int(all_active.sum()), 0, 0])
    n, present, accepted, correct = map(int, totals['paired_cohort'])
    total, valid, *_ = map(int, totals['all_queries'])
    return dict(association_accuracy=correct / max(1, accepted), valid_gt_history_coverage=accepted / max(1, present),
                all_query_coverage=valid / max(1, total), correct=correct, accepted_with_gt=accepted,
                gt_history_slots=present, paired_slots=n, accepted_all=valid, all_slots=total)


def measure(totals, name, boxes, truth, valid):
    delta = boxes - truth
    errors = torch.stack((delta[..., :2].norm(dim=-1), delta[..., 2].abs(),
                          delta[..., 3].abs(), torch.atan2(delta[..., 4].sin(), delta[..., 4].cos()).abs().rad2deg()), -1)
    totals[name].append((errors[valid].sum(0).cpu().numpy(), int(valid.sum())))


def draw(path, sample, runs, threshold):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    methods = ('Ground truth', 'Actual association', 'Latent persistence', 'QD box persistence')
    keys = (None, 'spatial', 'latent_persistence', 'visual_persistence')
    fig, axes = plt.subplots(4, 4, figsize=(11, 10), layout='constrained')
    for h, (seconds, pose) in enumerate(zip((1, 2, 3, 5), sample['poses'])):
        gt = sample['full'][h]
        target = rasterize(gt['current'].numpy(), gt['category'], pose, np.ones(len(gt['category']), bool)).any(0)
        for row, key in enumerate(keys):
            pred = runs[key] if key else None
            occupied = target if pred is None else rasterize(
                pred['boxes'][:, h].cpu().numpy(), pred['category'].cpu().numpy(),
                pose, pred['keep'][:, h].cpu().numpy()).any(0)
            canvas = np.full((*target.shape, 3), .97)
            canvas[target] = (.35, .60, .88)
            canvas[occupied & ~target] = (.95, .46, .20)
            if row:
                canvas[occupied & target] = (.12, .57, .35)
            ax = axes[row, h]
            ax.imshow(canvas, origin='lower', extent=(-30, 30, -15, 15))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f'{seconds} s')
            if h == 0:
                ax.set_ylabel(methods[row])
    fig.suptitle(f"{sample['window']}\nFuture ego frame | Blue: GT only | Orange: prediction only | Green: overlap")
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def validation(adapter, wm, ae, dev, scale, threshold, figures=None):
    totals = defaultdict(list)
    presence = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    dev_losses = []

    def collect(s, runs, actual, paired, logits, paired_logits):
        actor, query = s['actor'], s['query']
        gt, gt_mask = s['history'][actor], s['gt_mask'][actor]
        gt_decoded = decode_boxes(ae.decoder(s['gt_latent'][actor]))
        true = torch.ones_like(gt_mask[:, -1])
        for name, boxes in [('gt_ae', gt_decoded[:, -1]), ('qd_head', s['boxes'][query]),
                            ('adapter', runs['spatial']['reference'][query])]:
            measure(totals, name + '_current', boxes, gt[:, -1], true)
        measure(totals, 'gt_ae_history', gt_decoded, gt, gt_mask)
        measure(totals, 'qd_head_history', s['probe_boxes'][s['actual_indices'][query], torch.arange(4, device=query.device)],
                gt, gt_mask & s['actual_mask'][query])
        measure(totals, 'adapter_gt_id_history', decode_boxes(ae.decoder(paired)), gt, s['mask'])
        measure(totals, 'adapter_spatial_history', decode_boxes(ae.decoder(actual[query])),
                gt, gt_mask & s['actual_mask'][query])
        valid, future = s['valid'][actor], s['future'][actor]
        measure(totals, 'gt_ae_future', decode_boxes(ae.decoder(s['future_latent'][actor])), future, valid)
        for horizon in range(4):
            for key in ('gt_history', 'gt_id', 'spatial', 'latent_persistence'):
                run = runs[key]
                measure(totals, f'{key}_future_{(1, 2, 3, 5)[horizon]}s',
                        run['boxes'][run['query'], horizon] if key != 'gt_history' else run['boxes'][actor, horizon],
                        future[:, horizon], valid[:, horizon])
        for name, values in [('spatial', logits[query]), ('gt_id', paired_logits)]:
            present = values >= 0
            presence[name] += torch.stack((present & valid, present & ~valid,
                                           ~present & valid, ~present & ~valid)).sum(1).cpu().numpy()
        if len(actor):
            dev_losses.append({k: float(v) for k, v in losses(adapter, wm, ae, pack(s), scale).items()})
        if figures is not None and s['window'] in figures:
            draw(figures[s['window']], s, runs, threshold)

    result = evaluate(adapter, wm, ae, dev, threshold, collect=collect)
    result['geometry'] = {}
    for name, values in totals.items():
        errors, counts = zip(*values)
        count = sum(counts)
        result['geometry'][name] = dict(count=count, **dict(zip(
            ('center_m', 'length_mae_m', 'width_mae_m', 'heading_mae_deg'),
            (np.sum(errors, axis=0) / max(1, count)).tolist())))
    result['presence'] = {}
    for name, counts in presence.items():
        tp, fp, fn, tn = counts
        result['presence'][name] = dict(tp_fp_fn_tn=counts.tolist(), precision=(tp / (tp+fp).clip(1)).tolist(),
                                        recall=(tp / (tp+fn).clip(1)).tolist(),
                                        accuracy=((tp+tn)/counts.sum(0).clip(1)).tolist())
    result['loss'] = {k: float(np.mean([s[k] for s in dev_losses])) for k in dev_losses[0]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('frozen', 'joint'), required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(43)
    ae, wm = load_frozen(args.device)
    motion_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    source = CALIBRATED / 'frozen/best.pt'
    initial = torch.load(source, map_location=args.device, weights_only=True)
    if initial['step'] != 2400 or initial['motion_sha256'] != motion_sha:
        raise ValueError('Expected calibrated step 2400 from this Motion checkpoint')
    if any(not torch.equal(t, initial['wm'][k]) for k, t in wm.state_dict().items()):
        raise ValueError('Calibrated WM differs from the strictly loaded Motion checkpoint')
    adapter = FrameAdapter().to(args.device)
    adapter.load_state_dict(initial['adapter'], strict=True)
    del initial
    probe_state, codec, probe = load_probe(args.device, PROBE)
    for module in (codec, probe):
        module.eval().requires_grad_(False)
    fixed = {name: digest(module) for name, module in [('ae', ae), ('codec', codec), ('probe', probe), ('wm', wm)]}
    threshold = float(probe_state['threshold'])
    old_protocol = json.loads(OLD_PROTOCOL.read_text())
    all_rows = window_rows()
    train = [r for r in all_rows if r['split'] == 'train' and r['window'] in set(old_protocol['training_windows'])]
    dev_rows = window_rows('development', source=OUT/'expanded_dev')
    assert len(dev_rows) == 24 and not ({r['entry']['scene'] for r in dev_rows} & {r['entry']['scene'] for r in all_rows})
    assert [r['window'] for r in dev_rows] == old_protocol['validation_windows']
    fit = prepare(train, codec, probe, ae, args.device, history_only=True, masked_association=True)
    dev = prepare(dev_rows, codec, probe, ae, args.device, validation=True, history_only=True, masked_association=True)
    assert len(fit) == 576 and {s['window'] for s in fit} == set(old_protocol['training_windows'])
    train_association, dev_association = association(fit), association(dev)
    print(f'Fixed association before training: train={train_association}, dev={dev_association}', flush=True)
    with torch.no_grad():
        for samples in (fit, dev):
            encode_supervision(samples, ae)
            for s in samples:
                s['future_latent'] = ae.encoder(encode_boxes(s['future']))
        for s in dev:
            s['cv'] = independent_cv(s)
    fit = [pack(s) for s in fit]
    scale = torch.cat([s['gt_latent'][s['mask']] for s in fit]).std(0, unbiased=False).clamp_min(.1)
    joint = args.mode == 'joint'
    wm.requires_grad_(joint)
    adapter_parameters = list(adapter.parameters())
    wm_parameters = list(wm.parameters()) if joint else []
    groups = [dict(params=adapter_parameters, lr=3e-4)]
    if joint:
        groups.append(dict(params=wm_parameters, lr=3e-5))
    optimizer = torch.optim.AdamW(groups)
    order = np.random.default_rng(43).integers(len(fit), size=(2400, 8))
    atomic_json(args.output/'protocol.json', dict(
        mode=args.mode, motion_sha256=motion_sha, adapter_checkpoint=str(source),
        adapter_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), fixed=fixed,
        sampling_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
        train_windows=[r['window'] for r in train], development_windows=[r['window'] for r in dev_rows],
        held_out_scenes=len({r['entry']['scene'] for r in all_rows if r['split'] == 'holdout'}),
        association=dict(train=train_association, development=dev_association,
                         rule='Accept visual cosine minus squared distance penalty > 0; skip rejected frames'),
        seed=43, windows_per_step=8, steps=2400, clip=1., loss_weights=[1., 1., 1., 1., .1],
        geometry_frame='t0 ego', history_latent_scale=scale.tolist(), confidence_threshold=threshold))
    curve, training = [], []
    best = -1.
    save = args.output/'best.pt'
    for step in range(2401):
        if step:
            adapter.train()
            wm.train()
            batch = {k: torch.cat([fit[i][k] for i in order[step-1]]) for k in KEYS}
            terms = losses(adapter, wm, ae, batch, scale)
            total = sum(terms.values())
            if not torch.isfinite(total):
                raise ValueError(f'Nonfinite loss at step {step}')
            log = {k: float(v.detach()) for k, v in terms.items()}
            if step == 1 or step % 100 == 0:
                for name, term in terms.items():
                    grads = torch.autograd.grad(term, adapter_parameters + wm_parameters, retain_graph=True, allow_unused=True)
                    for side, segment in [('adapter', grads[:len(adapter_parameters)]), ('wm', grads[len(adapter_parameters):])]:
                        if segment:
                            log[f'{side}_grad_{name}'] = float(sum(g.detach().square().sum() for g in segment if g is not None) ** .5)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            log['gradient_norm_preclip'] = float(torch.nn.utils.clip_grad_norm_(adapter_parameters + wm_parameters, 1.))
            optimizer.step()
            training.append(dict(step=step, **log))
        if step % 200:
            continue
        result = validation(adapter, wm, ae, dev, scale, threshold)
        curve.append(dict(step=step, validation=result))
        atomic_json(args.output/'curve.json', curve)
        atomic_json(args.output/'training.json', training)
        if score(result) > best:
            best = score(result)
            torch.save(dict(adapter=adapter.state_dict(), wm=wm.state_dict(), step=step, motion_sha256=motion_sha), save)
        print(f'{args.mode} {step}: matched={score(result):.4f}, full={result["methods"]["spatial"]["full_population"]["mean_iou"]:.4f}', flush=True)
    state = torch.load(save, map_location=args.device, weights_only=True)
    adapter.load_state_dict(state['adapter'], strict=True)
    wm.load_state_dict(state['wm'], strict=True)
    for name, module in [('ae', ae), ('codec', codec), ('probe', probe)] + ([] if joint else [('wm', wm)]):
        assert digest(module) == fixed[name], name
    figures = {s['window']: args.output/f'bev_{i+1}.png' for i, s in enumerate(dev[::8])}
    result = validation(adapter, wm, ae, dev, scale, threshold, figures)
    legacy = json.loads(OLD.read_text())
    calibrated = json.loads((CALIBRATED/'metrics.json').read_text())
    assert legacy['diagnostics']['native_matches'] == result['common_actors']
    atomic_json(args.output/'metrics.json', dict(
        best_step=state['step'], validation=result, zero_step=curve[0]['validation'],
        old_motion_adapter=calibrated['old_motion_adapter'],
        calibrated_previous=calibrated['frozen']['validation'],
        peak_gpu_gib=torch.cuda.max_memory_allocated(args.device)/2**30))


if __name__ == '__main__':
    main()
