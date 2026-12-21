"""Compare learned and geometry-encoded histories with fixed Perception filtering."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .history_adaptation import CHECKPOINT, PROBE, FrameAdapter, forecast, load_frozen
from .history_adaptation_refine import association, measure
from .motion_transfer import Evaluation, prediction, prepare
from .stages import OUT
from .stages_temporal import load_probe, window_rows
from ..object_metrics import atomic_json
from ..train_history_latent import decode_boxes, encode_boxes
from ..transformer_latent_motion import HORIZONS


REFINE = OUT / 'history_adaptation_refine/joint'


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    ae, motion = load_frozen(args.device)
    _, joint = load_frozen(args.device)
    state = torch.load(REFINE/'best.pt', map_location=args.device, weights_only=True)
    joint.load_state_dict(state['wm'], strict=True)
    adapter = FrameAdapter().to(args.device).eval().requires_grad_(False)
    adapter.load_state_dict(state['adapter'], strict=True)
    probe_state, codec, probe = load_probe(args.device, PROBE)
    rows = window_rows('development', source=OUT/'expanded_dev')
    protocol = json.loads((REFINE/'protocol.json').read_text())
    assert [r['window'] for r in rows] == protocol['development_windows']
    dev = prepare(rows, codec, probe, ae, args.device, validation=True, history_only=True, masked_association=True)
    cohort = sum(len(s['actor']) for s in dev)
    assert len(dev) == 24 and cohort == 201
    threshold = float(probe_state['threshold'])
    geometry = defaultdict(list)
    evaluator = Evaluation()
    retained = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for s in dev:
        actor, query = s['actor'], s['query']
        frames = torch.arange(4, device=query.device)
        truth, valid = s['history'][actor], s['gt_mask'][actor]
        for mode, tokens, mask, scores, cls, track in [
            ('gt_id', s['paired'], s['mask'], s['score'][query], s['classes'][query], torch.arange(len(query), device=query.device)),
            ('spatial', s['actual'], s['actual_mask'], s['score'], s['classes'], query),
        ]:
            # The same probe and aligned cached tokens used by B. No box-derived motion terms.
            probe_boxes = probe(tokens.reshape(-1, 128))[0].reshape(*mask.shape, 5)
            if mode == 'spatial':
                torch.testing.assert_close(probe_boxes, s['probe_boxes'][s['actual_indices'], frames],
                                           atol=1e-4, rtol=1e-4)
            geometry_latent = ae.encoder(encode_boxes(probe_boxes)).masked_fill(~mask[..., None], 0.)
            adapter_latent = adapter(tokens, mask)
            base_boxes, presence = forecast(joint, ae, adapter_latent, mask)
            keep = scores[:, None] * presence.sigmoid() >= threshold
            retained[mode] += keep.sum(0).cpu().numpy()
            pair_mask = mask[track] & valid
            paths = (
                ('gt_ae', decode_boxes(ae.decoder(ae.encoder(encode_boxes(truth))))),
                ('qd_head', probe_boxes[track]),
                ('qd_head_ae', decode_boxes(ae.decoder(geometry_latent[track]))),
                ('adapter_ae', decode_boxes(ae.decoder(adapter_latent[track]))),
            )
            for name, boxes in paths:
                measure(geometry, f'{mode}/{name}/current', boxes[:, -1], truth[:, -1], pair_mask[:, -1])
                measure(geometry, f'{mode}/{name}/all_history', boxes, truth, pair_mask)
                for h, t in enumerate((-1.5, -1., -.5)):
                    measure(geometry, f'{mode}/{name}/{t:g}s', boxes[:, h], truth[:, h], pair_mask[:, h])
            for path, latent in [('adapter', adapter_latent), ('geometry', geometry_latent)]:
                ref = decode_boxes(ae.decoder(latent[:, -1]))
                for model, wm in [('motion', motion), ('joint', joint)]:
                    boxes = base_boxes if (path, model) == ('adapter', 'joint') else forecast(wm, ae, latent, mask)[0]
                    evaluator.update(f'{mode}/{path}/{model}', s, prediction(boxes, cls, keep, actor, track, ref), actor)
                persist = ref[:, None].expand(-1, 4, -1)
                evaluator.update(f'{mode}/{path}/persistence', s, prediction(persist, cls, keep, actor, track, ref), actor)
            ref = probe_boxes[:, -1]
            evaluator.update(f'{mode}/qd_box_persistence', s,
                             prediction(ref[:, None].expand(-1, 4, -1), cls, keep, actor, track, ref), actor)
        # Match exactly the frames available from both associations. This removes
        # mask differences from the identity and representation controls.
        shared_mask = s['mask'] & s['actual_mask'][query] & valid
        scores, cls = s['score'][query], s['classes'][query]
        track = torch.arange(len(query), device=query.device)
        paired_latent = adapter(s['paired'], shared_mask)
        _, presence = forecast(joint, ae, paired_latent, shared_mask)
        keep = scores[:, None] * presence.sigmoid() >= threshold
        box_inputs = {
            'actual_geometry': s['probe_boxes'][s['actual_indices'][query], frames],
            'gt_id_geometry': probe(s['paired'])[0],
            'gt_boxes': truth,
        }
        for name, boxes in box_inputs.items():
            latent = ae.encoder(encode_boxes(boxes)).masked_fill(~shared_mask[..., None], 0.)
            ref = decode_boxes(ae.decoder(latent[:, -1]))
            for model, wm in [('motion', motion), ('joint', joint)]:
                outputs, _ = forecast(wm, ae, latent, shared_mask)
                evaluator.update(f'shared_mask/{name}/{model}', s,
                                 prediction(outputs, cls, keep, actor, track, ref), actor)
            measure(geometry, f'shared_mask/{name}/all_history',
                    decode_boxes(ae.decoder(latent)), truth, shared_mask)
    errors = {}
    for key, entries in geometry.items():
        values, counts = zip(*entries)
        count = sum(counts)
        errors[key] = dict(count=count, **dict(zip(
            ('center_m', 'length_mae_m', 'width_mae_m', 'heading_mae_deg'),
            (np.sum(values, axis=0)/max(1, count)).tolist())))
    result = evaluator.result()
    original_b = json.loads((REFINE/'metrics.json').read_text())['validation']['methods']
    for key, baseline in [('spatial', 'spatial'), ('gt_id', 'gt_id')]:
        for subset in ('common', 'full_population'):
            assert result[f'{key}/adapter/joint'][subset]['footprint_counts'] == original_b[baseline][subset]['footprint_counts']
    atomic_json(args.output/'metrics.json', dict(
        methods=result, geometry=errors, association=association(dev), paired_objects=cohort,
        bins=HORIZONS, motion_checkpoint=str(CHECKPOINT), joint_checkpoint=str(REFINE/'best.pt'),
        joint_step=state['step'], development_windows=protocol['development_windows'],
        filter='Fixed B adapter and B WM presence × QD score within each association; shared-mask controls use the same GT-ID B mask for every path',
        retained={key: value.tolist() for key, value in retained.items()}))
    for name, item in result.items():
        print(name, *(round(item[key]['mean_iou'], 4) for key in ('common', 'full_population')), flush=True)


if __name__ == '__main__':
    main()
