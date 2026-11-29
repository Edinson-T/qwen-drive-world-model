"""Render held-out Transformer latent forecasts against full future GT boxes."""
import argparse
import hashlib
import json
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import torch

from ..bev_plot import COLORS, panel, plt
from ..object_latent_motion import ObjectBoxAutoencoder, decode_prediction
from ..object_metrics import rasterize
from ..object_windows import Windows
from ..object_windows import prepare_latent_inputs as prepare
from ..transformer_latent_motion import HORIZONS, TARGET_STEPS, TransformerConfig, TransformerLatentPredictor
from ..bev_plot import map_for, select_rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/world_model/transformer_latent_multi_horizon'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = json.loads((args.run/'protocol.json').read_text())
    paths=protocol.get('data_paths',protocol['args'])
    root = Path(paths['root'])
    target_root = Path(paths['targets'])/'targets_holdout'
    with np.load(root/'holdout_dense/windows.npz') as payload:
        rows = select_rows(payload['scene'])
    windows = Windows(root/'holdout_dense', rows)
    data = prepare(windows, root/'holdout_dense', 'cpu')
    objects = data['objects']
    saved = torch.load(args.run/'best.pt', map_location='cpu', weights_only=True)
    if tuple(saved['horizons']) != HORIZONS:
        raise ValueError('Checkpoint forecast times differ from plotting times')
    config = TransformerConfig(**saved['config'])
    ae = ObjectBoxAutoencoder(config.latent_dim).eval()
    model = TransformerLatentPredictor(config).eval()
    ae.load_state_dict(saved['autoencoder'])
    model.load_state_dict(saved['model'])
    with np.load(target_root/'targets.npz') as payload:
        target = {k: payload[k] for k in ('scene', 'anchor', 'future_ego', 'future_boxes',
                                         'future_classes', 'future_offsets')}
    for key in ('scene', 'anchor'):
        np.testing.assert_array_equal(windows.data[key], target[key])
    records = {r['scene']: r for r in json.loads((target_root/'dataset.json').read_text())['records']}
    args.output.mkdir(parents=True, exist_ok=False)
    font = FontProperties(family='DejaVu Sans')
    legend = [Patch(color=color, alpha=.7, label=category) for color, category in
              zip(COLORS, ('Vehicle', 'Pedestrian', 'Cyclist', 'Other'))]
    legend += [Line2D([0], [0], color='#ffbf00', label='Road marking'),
               Line2D([0], [0], color='#e76145', label='Road edge')]
    examples = []
    with plt.rc_context({'pdf.fonttype': 42}), PdfPages(args.output/'comparison.pdf') as pdf:
        for index, row in enumerate(rows, 1):
            scene, anchor = str(windows.data['scene'][row]), int(windows.data['anchor'][row])
            lo, hi = objects['offsets'][row:row+2]
            features = map_for(records[scene], anchor)
            # Only historical observations and history-estimated CV priors reach the predictor.
            prior = data['prior'][lo:hi, None].expand(-1, 4, -1).clone()
            prior[..., :2] *= prior.new_tensor(HORIZONS)[None, :, None]
            latent, presence = model(ae.encoder(data['history'][lo:hi]), data['mask'][lo:hi],
                                     data['motion'][lo:hi], ae.encoder(prior))
            states = ae.decoder(latent)
            predicted = torch.stack([
                decode_prediction(states[:, h], data['current'][lo:hi], presence[:, h])
                for h in range(4)], 1).numpy()
            keep = (presence > 0).numpy()
            classes = objects['category'][lo:hi]
            fig, axes = plt.subplots(3, 4, figsize=(13.5, 17),
                                     gridspec_kw=dict(hspace=.18, wspace=.16))
            fig.subplots_adjust(left=.055, right=.98, top=.91, bottom=.105)
            for h, time in enumerate((-1.5, -1., -.5, 0.)):
                title = f'History {time:+g} s' if time else 'Current'
                panel(axes[0, h], features, objects['history'][lo:hi, h], classes,
                      objects['mask'][lo:hi, h].astype(bool), np.zeros(3), title, font)
            metrics = []
            for h, (seconds, step) in enumerate(zip(HORIZONS, TARGET_STEPS, strict=True)):
                begin, end = target['future_offsets'][row*10+step:row*10+step+2]
                gt_boxes = target['future_boxes'][begin:end]
                gt_classes = target['future_classes'][begin:end]
                pose = target['future_ego'][row, step]
                truth = rasterize(gt_boxes, gt_classes, pose, np.ones(len(gt_boxes), bool)).any(0)
                pred = rasterize(predicted[:, h], classes, pose, keep[:, h]).any(0)
                counts = [(pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()]
                iou = float(counts[0]/max(sum(counts), 1))
                metrics.append(dict(seconds=seconds, iou=iou, counts=list(map(int, counts))))
                panel(axes[1, h], features, gt_boxes, gt_classes, np.ones(len(gt_boxes), bool),
                      pose, f'Ground truth  +{seconds:g} s', font)
                panel(axes[2, h], features, predicted[:, h], classes, keep[:, h],
                      pose, f'Transformer WM  +{seconds:g} s\nIoU {iou:.3f}', font)
            fig.suptitle('Transformer Latent World Model | Future Prediction vs Ground Truth\n'
                         f'Scene {index}  ·  {scene}  ·  Anchor {anchor}  ·  Checkpoint step {saved["step"]}',
                         fontproperties=font, fontsize=17, y=.97, linespacing=1.5, color='#2f3437')
            fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .068),
                       ncol=6, prop=font, frameon=False)
            footer = [
                'Input: Motion annotated historical boxes. MLP object AE + temporal Transformer predictor.',
                'Each GT/prediction pair uses the same logged future ego frame. Display: 60 × 30 m; input: 120 × 60 m.',
                'Motion map labels are shown as reference background. Box occupancy IoU uses a 0.6 m grid.',
                'Five held-out scenes chosen in source order at evenly spaced intervals; first anchor per scene.',
            ]
            for line, text in enumerate(footer):
                fig.text(.055, .052-line*.012, text, fontsize=9, color='#606b77')
            name = f'{index:02d}_{scene}.png'
            fig.savefig(args.output/name, dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
            examples.append(dict(scene=scene, anchor=anchor, row=int(row), file=name, horizons=metrics))
    with (args.run/'best.pt').open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    (args.output/'index.json').write_text(json.dumps(dict(
        checkpoint=str(args.run/'best.pt'), sha256=digest, step=saved['step'],
        horizons=HORIZONS, language='English', examples=examples,
        selection='Five evenly spaced held-out scenes in source order, first anchor; no quality filtering',
        semantics='Annotated history inputs; full future GT population; map background for reference'), indent=2)+'\n')


if __name__ == '__main__':
    main()
