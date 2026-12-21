"""Transfer the frozen Motion WM through a learned adapter of native QD tokens."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .metrics import footprint, matching
from .stages import OUT
from .stages_followup import spatial
from .stages_temporal import bank, load_probe, window_rows
from ..bev_object_adapter.data import align_features, to_anchor
from ..bev_object_adapter.model import VisualObjectWM
from ..bev_object_adapter.train import geometry
from ..instance_motion_model import decoded_boxes, history_features
from ..object_latent_motion import ObjectBoxAutoencoder, box_state, decode_prediction
from ..object_metrics import atomic_json
from ..transformer_latent_motion import HORIZONS, TransformerConfig, TransformerLatentPredictor

DEFAULT_MOTION = Path('outputs/world_model/transformer_latent_multi_horizon/best.pt')
DEFAULT_A = Path('outputs/world_model/bev_object_adapter/runs/active_seed44/best.pt')


class MotionAdapter(nn.Module):
    def __init__(self, neutral):
        super().__init__()
        self.register_buffer('neutral', neutral)
        self.register_buffer('times', neutral.new_tensor([-1.5, -1., -.5, 0.]) / 5)
        self.frame = nn.Sequential(nn.Linear(129, 128), nn.LayerNorm(128), nn.GELU())
        self.temporal = nn.Sequential(nn.Linear(4 * 129, 128), nn.LayerNorm(128), nn.GELU())
        self.history = nn.Linear(256, 16)
        self.context = nn.Linear(128, 15)
        self.prior = nn.Linear(128, 64)
        for head in (self.history, self.context, self.prior):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, tokens, mask):
        times = self.times[None, :, None].expand(len(tokens), -1, -1)
        frame = self.frame(torch.cat((tokens, times), -1)) * mask[..., None]
        summary = self.temporal(torch.cat((frame, mask[..., None]), -1).flatten(1))
        history = self.history(torch.cat((frame, summary[:, None].expand(-1, 4, -1)), -1))
        history = history + self.neutral
        history = torch.cat((history[:, :3], self.neutral.expand(len(tokens), 1, -1)), 1)
        return history, self.context(summary), self.prior(summary).reshape(-1, 4, 16) + self.neutral


def load_motion(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    wm = TransformerLatentPredictor(TransformerConfig(**state['config']))
    ae = ObjectBoxAutoencoder(state['config']['latent_dim'])
    assert len(state['model']) == 79 and len(state['autoencoder']) == 8
    assert state['config']['latent_dim'] == 16 and tuple(state['horizons']) == HORIZONS
    wm.load_state_dict(state['model'], strict=True)
    ae.load_state_dict(state['autoencoder'], strict=True)
    return tuple(m.to(device).eval().requires_grad_(False) for m in (wm, ae))


@torch.no_grad()
def teacher_inputs(ae, history, mask, category, reference, *, preserve_motion=False):
    # Use visual current reference consistently for supervised visual inputs and readout.
    past = history[:, :3]
    if preserve_motion:
        # Move the complete GT history to the visual anchor, preserving displacements in ego axes
        # and relative yaw/size changes. Replacing only t=0 introduces false motion.
        current = history[:, -1]
        xy = past[..., :2] + (reference[:, :2] - current[:, :2])[:, None]
        size = past[..., 2:4] * (reference[:, 2:4] / current[:, 2:4].clamp_min(.05))[:, None]
        yaw = past[..., 4] + (reference[:, 4] - current[:, 4])[:, None]
        past = torch.cat((xy, size, yaw[..., None]), -1)
    history = torch.cat((past, reference[:, None]), 1)
    state = box_state(history, reference[:, None]).masked_fill(~mask[..., None], 0.)
    features, bases, _, _ = history_features(history, mask, category)
    prior = history.new_zeros((len(history), 4, 6))
    prior[..., :2] = (bases[:, :1] / reference[:, None, 2:4].clamp_min(1)) * history.new_tensor(HORIZONS)[None, :, None]
    prior[..., 3] = 1
    # Original Motion convention masks encoded history inside the Transformer.
    return ae.encoder(state), features[:, 28:], ae.encoder(prior)


def readout(ae, latent, reference):
    states = ae.decoder(latent)
    current = reference[:, None].expand(-1, states.shape[1], -1)
    return decode_prediction(states.flatten(0, 1), current.flatten(0, 1), None).reshape(*states.shape[:-1], 5)


def forecast(wm, ae, values, mask, reference):
    if not len(reference):
        return reference.new_empty((0, 4, 5)), reference.new_empty((0, 4))
    z, presence = wm(values[0], mask, values[1], values[2])
    return readout(ae, z, reference), presence


@torch.no_grad()
def associate(banks):
    token = banks[3]
    history = [token] * 4
    for frame in (2, 1, 0):
        pool = banks[frame]
        token = pool[spatial(token, pool, .5)[:, 0]]
        history[frame] = token
    # The fixed existing Top-1 rule always selects a candidate.
    return torch.stack(history, 1)


def associate_masked(banks):
    """Skip rejected matches and continue from the last accepted frame."""
    token = banks[3]
    indices = [torch.arange(len(token), device=token.device)] * 4
    valid = [torch.ones(len(token), dtype=torch.bool, device=token.device)] * 4
    history = [token] * 4
    last = torch.full_like(indices[3], 3)
    for frame in (2, 1, 0):
        pool = banks[frame]
        cosine = F.normalize(token[:, :126]) @ F.normalize(pool[:, :126]).T
        meters = torch.cdist(token[:, -2:], pool[:, -2:]) * 51.2
        quality, chosen = (cosine - (meters / (5 * (last - frame)[:, None])).square()).max(-1)
        accept = quality > 0
        indices[frame], valid[frame], history[frame] = chosen, accept, pool[chosen]
        token = torch.where(accept[:, None], history[frame], token)
        last = torch.where(accept, frame, last)
    return torch.stack(history, 1), torch.stack(valid, 1), torch.stack(indices, 1)


@torch.no_grad()
def infer_associated(adapter, wm, ae, tokens, mask, reference):
    """Predict from associated visual tokens and the current geometry readout."""
    conditions = adapter(tokens, mask)
    future, presence = forecast(wm, ae, conditions, mask, reference)
    return future, presence, conditions


def lookup(ids, target, device):
    indices = {str(key): i for i, key in enumerate(target['ids'])}
    selected = torch.tensor([indices.get(key, -1) for key in ids], device=device, dtype=torch.long)
    boxes = target['current'].to(device)
    safe = torch.cat((boxes.new_zeros((1, 5)), boxes))
    return safe[selected + 1], selected >= 0


def future_labels(target):
    with np.load(target['record']['labels']) as raw:
        return dict(current=torch.from_numpy(to_anchor(raw['boxes'], target['transform'])),
                    ids=raw['ids'], category=raw['category'])


@torch.no_grad()
def prepare(rows, codec, probe, ae, device, validation=False, *, history_only=False, masked_association=False):
    samples = []
    for row in rows:
        targets = row['targets']
        banks = [bank(row, h, codec, device)[0] for h in range(4)]
        current = targets[3]
        gt = current['current'].to(device)
        category = current['category'].to(device)
        boxes, logits, _ = probe(banks[3])
        score, classes = logits.softmax(-1)[:, :3].max(-1)
        query, actor = matching(boxes.cpu().numpy(), classes.cpu().numpy(), gt.cpu().numpy(), category.cpu().numpy())
        query = torch.as_tensor(query, device=device)
        actor = torch.as_tensor(actor, device=device)
        ids = list(map(str, current['ids']))
        raw_history, available = zip(*(lookup(ids, target, device) for target in targets[:4]))
        history = torch.stack(raw_history, 1)
        gt_mask = torch.stack(available, 1)
        paired_history, paired_mask, probe_boxes, probe_classes = [], [], [], []
        common_ids = [ids[j] for j in actor.tolist()]
        for h, tokens in enumerate(banks):
            target = targets[h]
            if h == 3:
                selected = query
                h_boxes, h_logits = boxes, logits
            else:
                h_boxes, h_logits, _ = probe(tokens)
                q, g = matching(h_boxes.cpu().numpy(), h_logits[:, :3].argmax(-1).cpu().numpy(),
                                target['current'].numpy(), target['category'].numpy())
                assignment = {str(target['ids'][j]): int(i) for i, j in zip(q, g)}
                selected = torch.tensor([assignment.get(key, -1) for key in common_ids],
                                        device=device, dtype=torch.long)
            paired_history.append(tokens[selected.clamp_min(0)])
            paired_mask.append(selected >= 0)
            if masked_association:
                probe_boxes.append(h_boxes)
                probe_classes.append(h_logits[:, :3].argmax(-1))
        paired = torch.stack(paired_history, 1)
        mask = torch.stack(paired_mask, 1)
        full = [future_labels(target) for target in targets[4:]]
        raw_future, visible = zip(*(lookup(ids, target, device) for target in full))
        future = torch.stack(raw_future, 1)
        valid = torch.stack(visible, 1)
        # Targets retain every visible GT history frame for which a token can be paired.
        conditions = None if history_only else teacher_inputs(
            ae, history[actor], mask, category[actor], boxes[query],
            preserve_motion=probe.directed_heading)
        sample = dict(window=row['window'], row=row, paired=paired, mask=mask, reference=boxes[query],
                      conditions=conditions, future=future, valid=valid, actor=actor, query=query, gt=gt,
                      history=history, gt_mask=gt_mask, category=category)
        if masked_association:
            actual, actual_mask, actual_indices = associate_masked(banks)
            sample.update(actual=actual, actual_mask=actual_mask, actual_indices=actual_indices,
                          probe_boxes=torch.stack(probe_boxes, 1), probe_classes=torch.stack(probe_classes, 1))
        if validation:
            sample.update(boxes=boxes, classes=classes, score=score, full=full)
            if not masked_association:
                sample['actual'] = associate(banks)
            if not history_only:
                sample['oracle'] = teacher_inputs(ae, history, gt_mask, category, gt)
                _, bases, _, _ = history_features(history, gt_mask, category)
                sample['cv'] = torch.stack([decoded_boxes(gt, bases[:, 0]*t, torch.zeros_like(gt[:, 0]),
                                                          torch.zeros_like(gt[:, 2:4])) for t in HORIZONS], 1)
            sample['poses'] = [np.array([*t['transform'][:2, 3], np.arctan2(t['transform'][1, 0], t['transform'][0, 0])])
                               for t in targets[4:]]
        if validation or (len(actor) and bool(valid[actor].any())):
            samples.append(sample)
    return samples


def prediction(boxes, category, keep, actor, query, reference):
    return dict(boxes=boxes, category=category, keep=keep, actor=actor, query=query, reference=reference)


@torch.no_grad()
def old_prediction(model, saved, sample, root, device):
    parts = sample['row']['targets'][:4]
    maps = torch.cat([torch.as_tensor(np.load(root / 'features' / (p['record']['key'] + '.npy')),
                                     device=device).reshape(1, 256, 200, 200) for p in parts])
    maps = F.adaptive_avg_pool2d(maps.float(), (100, 100))
    transform = torch.as_tensor(np.array([p['current_to_frame'] for p in parts]), device=device, dtype=torch.float32)
    out = model(align_features(maps, transform).half()[None])
    reference = out['current'][0]
    score, category = out['category_logits'][0].softmax(-1)[:, :3].max(-1)
    q, a = matching(reference.cpu().numpy(), category.cpu().numpy(),
                    sample['gt'].cpu().numpy(), sample['category'].cpu().numpy())
    keep = score[:, None] * out['future_presence'][0].sigmoid() >= saved['threshold']
    return prediction(out['future'][0], category, keep,
                      torch.as_tensor(a, device=device), torch.as_tensor(q, device=device), reference)


@torch.no_grad()
def predictions(adapter, wm, ae, sample, threshold, swaps=False):
    boxes = sample['boxes']
    ids = torch.arange(len(boxes), device=boxes.device)
    gt_ids = torch.arange(len(sample['gt']), device=boxes.device)
    actor, query = sample['actor'], sample['query']
    visual_mask = torch.ones_like(sample['actual'][..., 0], dtype=torch.bool)
    actual_boxes, actual_presence, actual_inputs = infer_associated(
        adapter, wm, ae, sample['actual'], visual_mask, boxes)
    paired_inputs = adapter(sample['paired'], sample['mask'])
    paired_boxes, paired_presence = forecast(wm, ae, paired_inputs, sample['mask'], boxes[query])
    oracle_boxes, oracle_presence = forecast(wm, ae, sample['oracle'], sample['gt_mask'], sample['gt'])
    score, classes = sample['score'], sample['classes']
    oracle_keep = oracle_presence.sigmoid() >= .5
    result = dict(
        oracle=prediction(oracle_boxes, sample['category'], oracle_keep, gt_ids, gt_ids, sample['gt']),
        adapter_gt_id=prediction(paired_boxes, classes[query],
                                 score[query, None]*paired_presence.sigmoid() >= threshold,
                                 actor, torch.arange(len(actor), device=boxes.device), boxes[query]),
        adapter_spatial=prediction(actual_boxes, classes, score[:, None]*actual_presence.sigmoid() >= threshold,
                                   actor, query, boxes),
        persistence=prediction(boxes[:, None].expand_as(actual_boxes), classes,
                               (score[:, None] >= threshold).expand_as(actual_presence), actor, query, boxes),
        cv_gt_history=prediction(sample['cv'],
                                 sample['category'], torch.ones_like(oracle_keep), gt_ids, gt_ids, sample['gt']),
    )
    if swaps:
        # Separate frame availability from substituting a noisy visual motion origin.
        matched_gt = sample['gt'][actor]
        gt_inputs = teacher_inputs(ae, sample['history'][actor], sample['mask'],
                                   sample['category'][actor], matched_gt)
        visual_ref = boxes[query]
        visual_xy_size_gt_yaw = torch.cat((visual_ref[:, :4], matched_gt[:, 4:]), 1)
        wrapped = visual_ref[:, 4] - matched_gt[:, 4]
        directed = matched_gt[:, 4] + (wrapped + torch.pi/2).remainder(torch.pi) - torch.pi/2
        visual_yaw_resolved = torch.cat((visual_ref[:, :4], directed[:, None]), 1)
        reference_diagnostics = [
            ('gt_paired_mask', matched_gt),
            ('gt_source_visual_readout', visual_ref),
            ('gt_source_visual_readout_gt_yaw', visual_xy_size_gt_yaw),
            ('gt_source_visual_readout_gt_yaw_sign', visual_yaw_resolved),
        ]
        for name, reference in reference_diagnostics:
            future, presence = forecast(wm, ae, gt_inputs, sample['mask'], reference)
            result[name] = prediction(future, classes[query], score[query, None]*presence.sigmoid() >= threshold,
                                      actor, torch.arange(len(actor), device=boxes.device), reference)
        labels = ('history', 'motion', 'prior')
        for index, name in enumerate((*labels, 'all')):
            values = tuple(truth if index in (j, 3) else pred for j, (pred, truth) in
                           enumerate(zip(paired_inputs, sample['conditions'])))
            future, presence = forecast(wm, ae, values, sample['mask'], boxes[query])
            result['gt_swap_' + name] = prediction(future, classes[query],
                                                   score[query, None]*presence.sigmoid() >= threshold,
                                                   actor, torch.arange(len(actor), device=boxes.device), boxes[query])
    actual_on_pairs = tuple(x[query] for x in actual_inputs)
    return result, dict(adapter_gt_id=paired_inputs, adapter_spatial=actual_on_pairs)


class Evaluation:
    def __init__(self):
        self.counts = defaultdict(lambda: np.zeros((4, 3), dtype=np.int64))
        self.errors = defaultdict(list)

    def update(self, name, sample, pred, common, subset='common'):
        take = torch.isin(pred['actor'], common)
        actor, query = pred['actor'][take], pred['query'][take]
        ref = pred['reference'][query]
        self.errors[name, subset, 'current_center_m'].extend((ref[:, :2]-sample['gt'][actor, :2]).norm(dim=-1).tolist())
        pred_boxes = pred['boxes'][query]
        truth = sample['future'][actor]
        available = sample['valid'][actor]
        center = (pred_boxes[..., :2]-truth[..., :2]).norm(dim=-1)
        times = truth.new_tensor(HORIZONS)
        speeds = (truth[..., :2]-sample['gt'][actor, None, :2]).norm(dim=-1)/times
        # Tag each actor by its last available future endpoint.
        last = (available*torch.arange(1, 5, device=truth.device)).amax(-1) - 1
        for i, j in enumerate(last.tolist()):
            if j < 0:
                continue
            speed = float(speeds[i, j])
            tag = 'dynamic' if speed > 1 else 'static' if speed < .25 else 'intermediate'
            self.errors[name, subset, tag+'_ade_m'].append(float(center[i, available[i]].mean()))
            self.errors[name, subset, tag+'_fde_m'].append(float(center[i, j]))
        for h, pose in enumerate(sample['poses']):
            valid = available[:, h]
            gt_cls = sample['category'][actor]
            self.counts[name, subset][h] += footprint(
                pred_boxes[valid, h].cpu().numpy(), pred['category'][query[valid]].cpu().numpy(),
                truth[valid, h].cpu().numpy(), gt_cls[valid].cpu().numpy(), pose)
            if subset != 'common':
                continue
            full = sample['full'][h]
            keep = pred['keep'][:, h]
            self.counts[name, 'full_population'][h] += footprint(
                pred['boxes'][keep, h].cpu().numpy(), pred['category'][keep].cpu().numpy(),
                full['current'].numpy(), full['category'], pose)

    def result(self):
        out = {}
        for (name, subset), counts in self.counts.items():
            iou = counts[:, 0] / counts.sum(1).clip(1)
            out.setdefault(name, {})[subset] = dict(
                iou={str(int(t)): float(v) for t, v in zip(HORIZONS, iou)}, mean_iou=float(iou.mean()),
                footprint_counts=counts.tolist(),
                errors={key: dict(mean=float(np.mean(vals)), count=len(vals))
                        for (method, group, key), vals in self.errors.items()
                        if method == name and group == subset and vals})
        return out


@torch.no_grad()
def evaluate(adapter, wm, ae, dev, threshold, old=None, detailed=False, eligible=None):
    adapter.eval()
    evaluator = Evaluation()
    diagnostics = defaultdict(list)
    for index, sample in enumerate(dev):
        runs, inputs = predictions(adapter, wm, ae, sample, threshold, swaps=detailed)
        common = sample['actor']
        if old is not None:
            # Use the same paired population for every method including A.
            runs['original_A'] = old[index]
            common = common[torch.isin(common, old[index]['actor'])]
        if eligible is not None:
            common = common[torch.isin(common, eligible[index])]
        for name, pred in runs.items():
            evaluator.update(name, sample, pred, common)
            if detailed:
                evaluator.update(name, sample, pred, sample['actor'], subset='native_matched')
        diagnostics['population'].append([len(common), len(sample['actor']), len(sample['gt'])])
        if not detailed:
            continue
        paired = torch.isin(sample['actor'], common)
        mask = sample['mask'] & paired[:, None]
        target_h, target_m, target_p = sample['conditions']
        for name, (h, m, p) in inputs.items():
            errors = (h-target_h).square().mean(-1), (m-target_m).square(), (p-target_p).square().mean(-1)
            for label, values in zip(('history', 'motion', 'prior'),
                                     (errors[0][mask], errors[1][paired].flatten(), errors[2][paired].flatten())):
                diagnostics[name, label+'_rmse'].extend(values.tolist())
            gt_hist = sample['history'][sample['actor']]
            valid = mask[:, :3]
            decoded = readout(ae, h, sample['reference'])
            diagnostics[name, 'history_center_m'].extend((decoded[:, :3, :2]-gt_hist[:, :3, :2]).norm(dim=-1)[valid].tolist())
    population = np.sum(diagnostics.pop('population'), axis=0)
    extra = dict(common_actors=int(population[0]), native_matches=int(population[1]), visible_current_gt=int(population[2]))
    for (method, label), vals in diagnostics.items():
        if vals:
            extra.setdefault(method, {})[label] = dict(
                count=len(vals), value=float(np.sqrt(np.mean(vals)) if label.endswith('rmse') else np.mean(vals)))
    return dict(methods=evaluator.result(), diagnostics=extra)


def loss_terms(adapter, wm, ae, sample, scales):
    mask = sample['mask']
    actual = adapter(sample['paired'], mask)
    target_h, target_m, target_p = sample['conditions']
    h, m, p = actual
    # Motion training aligns normalized latent shape and also uses decoded geometry.
    # Raw latent alignment here retains the magnitudes consumed by frozen projections.
    predicted, _ = forecast(wm, ae, actual, mask, sample['reference'])
    actor = sample['actor']
    valid = sample['valid'][actor]
    return dict(history=F.smooth_l1_loss((h[mask]-target_h[mask])/scales[0], torch.zeros_like(h[mask])),
                motion=F.smooth_l1_loss((m-target_m)/scales[1], torch.zeros_like(m)),
                prior=F.smooth_l1_loss((p-target_p)/scales[2], torch.zeros_like(p)),
                geometry=geometry(predicted[valid], sample['future'][actor][valid]).mean())


def digest(module):
    h = hashlib.sha256()
    for key, value in module.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def infer_native_bev(adapter, wm, ae, probe, codec, native, bev, current_to_frame):
    """Four native BEVs to future 16D latents, with visual inputs and ego poses only."""
    from .stages_temporal import extract

    if bev.shape != (4, 256, 200, 200):
        raise ValueError('Expected four native 256-channel 200x200 BEV tensors')
    aligned = torch.cat((align_features(bev[:3], current_to_frame[:3]).half(), bev[-1:]), 0)
    banks = []
    for feature in aligned:
        token, reference = extract(native, feature[None])
        visual = codec.encode(torch.as_tensor(token, device=bev.device))[:, :126]
        xy = torch.as_tensor(reference[:, :2], device=bev.device)*2-1
        banks.append(torch.cat((visual, xy), -1))
    history = associate(banks)
    reference, logits, _ = probe(banks[-1])
    mask = torch.ones_like(history[..., 0], dtype=torch.bool)
    h, m, p = adapter(history, mask)
    latent, presence = wm(h, mask, m, p)
    score, category = logits.softmax(-1)[:, :3].max(-1)
    return dict(latent=latent, boxes=readout(ae, latent, reference), current=reference,
                scores=score[:, None]*presence.sigmoid(), category=category)


@torch.inference_mode()
def benchmark_images(path, motion_path, device):
    from .stages_temporal import PretrainedQueries
    from ..waymo.export_latents import _load_models
    from qwen_drive_perception.dataset import PerceptionFrame

    wm, ae = load_motion(motion_path, device)
    protocol = json.loads((path/'protocol.json').read_text())
    _, codec, probe = load_probe(device, protocol.get('heading_checkpoint'))
    saved = torch.load(path / 'best.pt', map_location=device, weights_only=True)
    if saved['motion_sha256'] != hashlib.sha256(motion_path.read_bytes()).hexdigest():
        raise ValueError('Motion checkpoint mismatch')
    adapter = MotionAdapter(saved['adapter']['neutral']).to(device).eval()
    adapter.load_state_dict(saved['adapter'], strict=True)
    native = PretrainedQueries().to(device).eval()
    options = argparse.Namespace(vlm='Qwen-Drive-1.0-4B', perception='Qwen-Drive-1.0-4B/perception',
                                 dtype='bfloat16', attn_implementation='sdpa', device=device)
    qd, processor, _ = _load_models(options)
    row = window_rows('development', source=OUT/'expanded_dev')[0]
    parts = row['targets'][:4]
    inputs = [processor(PerceptionFrame(p['record']['path']), device=device) for p in parts]
    transforms = torch.as_tensor(np.array([p['current_to_frame'] for p in parts]), device=device, dtype=torch.float32)

    def run():
        features = [qd.infer(x, meta, latent_only=True, latent_size=None, latent_channels=None)['bev_feat']
                    for x, meta in inputs]
        bev = torch.cat([torch.as_tensor(x, device=device).reshape(1, 256, 200, 200) for x in features])
        return infer_native_bev(adapter, wm, ae, probe, codec, native, bev, transforms)

    sync = lambda: torch.cuda.synchronize(device) if device.startswith('cuda') else None
    result = run()
    if not result['latent'].isfinite().all():
        raise RuntimeError('Image benchmark produced nonfinite latent')
    sync()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for _ in range(5):
        start = time.perf_counter()
        run()
        sync()
        elapsed.append((time.perf_counter()-start)*1000)
    atomic_json(path/'image_latency.json', dict(window=row['window'], median_ms=float(np.median(elapsed)),
        samples_ms=elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20
        if device.startswith('cuda') else None, shape=list(result['latent'].shape),
        scope='Four preprocessed historical frames, five cameras per frame. Includes QD encoder, alignment, '
              'native queries, spatial association, Adapter, WM, and readout. Excludes image preprocessing and disk I/O.'))


@torch.no_grad()
def benchmark(adapter, wm, ae, probe, sample, codec, device):
    from ..bev_object_adapter.proposals import PretrainedQueries

    native = PretrainedQueries().to(device).eval()
    source = OUT / 'expanded_dev'
    parts = sample['row']['targets'][:4]
    raw = torch.cat([torch.as_tensor(np.load(source / 'features' / (p['record']['key'] + '.npy')),
                                    device=device).reshape(1, 256, 200, 200) for p in parts])
    transform = torch.as_tensor(np.array([p['current_to_frame'] for p in parts]), device=device, dtype=torch.float32)

    def cached():
        mask = torch.ones_like(sample['actual'][..., 0], dtype=torch.bool)
        return forecast(wm, ae, adapter(sample['actual'], mask), mask, sample['boxes'])

    def native_bev():
        return infer_native_bev(adapter, wm, ae, probe, codec, native, raw, transform)

    sync = lambda: torch.cuda.synchronize(device) if str(device).startswith('cuda') else None
    result = {}
    for label, fn in [('cached_associated_tokens', cached), ('native_bev_to_future', native_bev)]:
        for _ in range(3):
            fn()
        sync()
        base = torch.cuda.memory_allocated(device) if str(device).startswith('cuda') else 0
        if base:
            torch.cuda.reset_peak_memory_stats(device)
        ms = []
        for _ in range(15):
            t = time.perf_counter()
            fn()
            sync()
            ms.append((time.perf_counter()-t)*1000)
        result[label] = dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                             extra_peak_allocated_mib=(torch.cuda.max_memory_allocated(device)-base)/2**20 if base else None)
    return result


def figure(adapter, wm, ae, sample, threshold, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ..object_metrics import rasterize

    runs, _ = predictions(adapter, wm, ae, sample, threshold)
    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for col, (horizon, pose) in enumerate(zip(HORIZONS, sample['poses'])):
        gt = sample['full'][col]
        gt_map = rasterize(gt['current'].numpy(), gt['category'], pose,
                           np.ones(len(gt['category']), dtype=bool)).any(0)
        for row, key in enumerate(('ground_truth', 'oracle', 'adapter_gt_id', 'adapter_spatial')):
            pred_map = gt_map
            if row:
                pred = runs[key]
                pred_map = rasterize(pred['boxes'][:, col].cpu().numpy(), pred['category'].cpu().numpy(),
                                     pose, pred['keep'][:, col].cpu().numpy()).any(0)
            canvas = np.ones((*gt_map.shape, 3), dtype=np.float32)
            canvas[gt_map] = (.67, .81, .96)
            canvas[pred_map] = (.16, .43, .25) if row == 0 else (.95, .49, .26)
            if row:
                canvas[pred_map & gt_map] = (.17, .60, .38)
            axes[row, col].imshow(canvas, origin='lower', extent=(-30, 30, -15, 15))
            if row == 0:
                axes[row, col].set_title(f'{horizon:g} s')
            if col == 0:
                axes[row, col].set_ylabel(('Ground truth', 'GT to Motion WM', 'Adapter: GT ID', 'Adapter: spatial')[row])
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    fig.suptitle('Future box footprints in the logged future ego frame\nBlue: missed GT   Orange: prediction only   Green: overlap')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--motion', type=Path, default=DEFAULT_MOTION)
    parser.add_argument('--original-a', type=Path, default=DEFAULT_A)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=2400)
    parser.add_argument('--heading-checkpoint', type=Path)
    parser.add_argument('--training-protocol', type=Path, help='Reuse exactly the training windows in this protocol')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--image-benchmark-only', action='store_true')
    args = parser.parse_args()
    if args.image_benchmark_only:
        torch.set_num_threads(4)
        benchmark_images(args.output, args.motion, args.device)
        return
    if args.steps < 1:
        parser.error('--steps must be positive')
    if not args.evaluate_only:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(43)
    wm, ae = load_motion(args.motion, args.device)
    if args.evaluate_only and args.heading_checkpoint is None:
        recorded = json.loads((args.output/'protocol.json').read_text()).get('heading_checkpoint')
        args.heading_checkpoint = Path(recorded) if recorded else None
    if args.heading_checkpoint and not args.evaluate_only:
        heading_gate = json.loads(args.heading_checkpoint.with_name('metrics.json').read_text())
        if not heading_gate['gate'] or args.heading_checkpoint.name != 'best.pt':
            raise ValueError('Directed reference checkpoint has not passed its validation gate')
    state, codec, probe = load_probe(args.device, args.heading_checkpoint)
    probe.requires_grad_(False)
    visual_root = OUT / 'expanded_dev'
    train_rows, dev_rows = window_rows('train'), window_rows('development', source=visual_root)
    seen = {r['entry']['scene'] for r in window_rows()}
    novel = {r['entry']['scene'] for r in dev_rows}
    if len(dev_rows) != 24 or len(novel) != 24 or seen & novel:
        raise ValueError('Expected 24 separate development scenes disjoint from all original splits')
    frozen = {name: digest(m) for name, m in [('wm', wm), ('geometry_ae', ae), ('visual_ae', codec), ('probe', probe)]}
    dev = prepare(dev_rows, codec, probe, ae, args.device, validation=True)
    if args.evaluate_only:
        protocol = json.loads((args.output/'protocol.json').read_text())
        if frozen != protocol['frozen_digests']:
            raise ValueError('Frozen model states differ from the recorded training states')
        state_dict = torch.load(args.output/'best.pt', map_location=args.device, weights_only=True)['adapter']
        adapter = MotionAdapter(state_dict['neutral']).to(args.device)
        peak_path = args.output/'training_memory.json'
        peak = json.loads(peak_path.read_text())['peak_allocated_mib'] if peak_path.exists() else None
        finish(args, adapter, wm, ae, probe, codec, dev, float(state['threshold']), peak)
        return
    initial_total = len(train_rows)
    selected_windows = None
    if args.training_protocol:
        selected_windows = set(json.loads(args.training_protocol.read_text())['training_windows'])
        train_rows = [row for row in train_rows if row['window'] in selected_windows]
    fit = prepare(train_rows, codec, probe, ae, args.device)
    if selected_windows is not None and {row['window'] for row in fit} != selected_windows:
        raise ValueError('Could not reproduce the requested training windows')
    if not fit:
        raise ValueError('No usable training samples')
    print(f'Prepared {len(fit)}/{len(train_rows)} training windows and {len(dev)} validation windows', flush=True)
    neutral = ae.encoder(next(ae.parameters()).new_tensor([0, 0, 0, 1, 0, 0])).detach()
    adapter = MotionAdapter(neutral).to(args.device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-4)
    samples = [torch.cat([s['conditions'][i][s['mask']] if i == 0 else s['conditions'][i].flatten(0, 1)
                          if i == 2 else s['conditions'][i] for s in fit]) for i in range(3)]
    scales = tuple(x.std(0, unbiased=False).clamp_min(.1) for x in samples)
    del samples
    is_cuda = args.device.startswith('cuda')
    threshold = float(state['threshold'])
    atomic_json(args.output / 'protocol.json', dict(
        training_total=initial_total, training_windows=[s['window'] for s in fit],
        validation_windows=[s['window'] for s in dev], motion_checkpoint=str(args.motion),
        motion_sha256=hashlib.sha256(args.motion.read_bytes()).hexdigest(),
        original_A_checkpoint=str(args.original_a), states_loaded=dict(wm=79, ae=8), frozen_digests=frozen,
        heading_checkpoint=str(args.heading_checkpoint) if args.heading_checkpoint else None,
        preserve_motion_in_targets=probe.directed_heading,
        seed=43, steps=args.steps, learning_rate=3e-4, scales=[x.tolist() for x in scales],
        losses='Equal weight, Smooth L1 input errors in training-set SD units (floor 0.1); original decoded future geometry',
        association='GT paired training only; inference uses fixed Top-1 spatial propagation, every slot has a candidate',
        threshold=threshold, selection='Mean matched IoU with actual spatial association on 24 development scenes',
        horizons=HORIZONS, population_truth='All cached positive-LiDAR-point vehicle/pedestrian/cyclist annotations, 60 x 30 m future ego ROI',
        held_out='The eight original holdout scenes remain outside this run.'))
    rng = np.random.default_rng(43)
    zero = evaluate(adapter, wm, ae, dev, threshold)
    best = zero['methods']['adapter_spatial']['common']['mean_iou']
    logs = [dict(step=0, mean_losses=None, gradient_norm=None, validation=zero)]
    atomic_json(args.output/'curve.json', logs)
    torch.save(dict(adapter=adapter.state_dict(), step=0, motion_sha256=hashlib.sha256(
        args.motion.read_bytes()).hexdigest()), args.output/'best.pt')
    print(f'Step 0: actual matched IoU {best:.4f}', flush=True)
    totals = []
    step = 0
    peak = 0.
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(args.device)
    while step < args.steps:
        for index in rng.permutation(len(fit)):
            if step >= args.steps:
                break
            step += 1
            adapter.train()
            optimizer.zero_grad(set_to_none=True)
            parts = loss_terms(adapter, wm, ae, fit[index], scales)
            loss = sum(parts.values())
            grad = {}
            if step == 1 or step % 400 == 0 or step == args.steps:
                for name, value in parts.items():
                    grads = torch.autograd.grad(value, tuple(adapter.parameters()), retain_graph=True, allow_unused=True)
                    grad[name] = float(torch.stack([g.detach().square().sum() for g in grads if g is not None]).sum().sqrt())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
            optimizer.step()
            totals.append([float(v.detach()) for v in parts.values()])
            if grad:
                if is_cuda:
                    peak = max(peak, torch.cuda.max_memory_allocated(args.device)/2**20)
                    atomic_json(args.output/'training_memory.json', dict(peak_allocated_mib=peak))
                    torch.cuda.reset_peak_memory_stats(args.device)
                validation = evaluate(adapter, wm, ae, dev, threshold)
                score = validation['methods']['adapter_spatial']['common']['mean_iou']
                logs.append(dict(step=step, mean_losses=dict(zip(parts, np.mean(totals, axis=0).tolist())),
                                 gradient_norm=grad, validation=validation))
                totals.clear()
                atomic_json(args.output / 'curve.json', logs)
                print(f'Step {step}: actual matched IoU {score:.4f}, geometry grad {grad["geometry"]:.4f}', flush=True)
                if score > best:
                    best = score
                    torch.save(dict(adapter=adapter.state_dict(), step=step, motion_sha256=hashlib.sha256(
                        args.motion.read_bytes()).hexdigest()), args.output / 'best.pt')
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats(args.device)
    for name, m in [('wm', wm), ('geometry_ae', ae), ('visual_ae', codec), ('probe', probe)]:
        assert digest(m) == frozen[name], f'Frozen module changed: {name}'
    finish(args, adapter, wm, ae, probe, codec, dev, threshold, peak if is_cuda else None)

def finish(args, adapter, wm, ae, probe, codec, dev, threshold, peak):
    best_state = torch.load(args.output / 'best.pt', map_location=args.device, weights_only=True)
    if best_state['motion_sha256'] != hashlib.sha256(args.motion.read_bytes()).hexdigest():
        raise ValueError('Motion checkpoint mismatch')
    adapter.load_state_dict(best_state['adapter'], strict=True)
    old_model = VisualObjectWM(args.motion, proposal_init=True).to(args.device).eval()
    old_state = torch.load(args.original_a, map_location='cpu', weights_only=True)
    old_model.load_state_dict(old_state['model'], strict=True)
    original = [old_prediction(old_model, old_state, s, OUT / 'expanded_dev', args.device) for s in dev]
    del old_model
    result = evaluate(adapter, wm, ae, dev, threshold, old=original, detailed=True)
    prior_run = OUT/'motion_transfer_frozen'
    if probe.directed_heading and (prior_run/'best.pt').exists():
        baseline_state, baseline_codec, baseline_probe = load_probe(args.device)
        baseline_rows = prepare([s['row'] for s in dev], baseline_codec, baseline_probe,
                                ae, args.device, validation=True)
        valid = [s['actor'][torch.isin(s['actor'], b['actor'])] for s, b in zip(dev, baseline_rows)]
        previous = torch.load(prior_run/'best.pt', map_location=args.device, weights_only=True)
        previous_adapter = MotionAdapter(previous['adapter']['neutral']).to(args.device)
        previous_adapter.load_state_dict(previous['adapter'], strict=True)
        kwargs = dict(old=original, eligible=valid)
        result['matched_across_heading_versions'] = dict(
            legacy=evaluate(previous_adapter, wm, ae, baseline_rows, float(baseline_state['threshold']), **kwargs),
            directed=evaluate(adapter, wm, ae, dev, threshold, **kwargs))
    result.update(best_step=best_state['step'], frozen_state_verified=True,
                  training_peak_allocated_mib=peak)
    # Persist metrics independently of optional rendering or latency benchmarking.
    atomic_json(args.output / 'metrics.json', result)
    example = next(s for s in dev if len(s['actor']))
    figure(adapter, wm, ae, example, threshold, args.output / 'bev.png')
    timing = benchmark(adapter, wm, ae, probe, example, codec, args.device)
    atomic_json(args.output / 'latency.json', dict(window=example['window'], results=timing,
        scope='Batch one, 900 queries; synchronised. No image encoder or disk I/O in timed region. Native cache round-trip included.'))


if __name__ == '__main__':
    main()
