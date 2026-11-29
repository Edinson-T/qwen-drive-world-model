"""Object histories and matched evaluation windows."""
import numpy as np
import torch

from .instance_motion_model import history_features
from .object_metrics import rasterize


def matched_windows(root):
    context = root/'development_dense'
    with np.load(context/'windows.npz') as windows:
        train = np.flatnonzero(windows['split'] == 'train')
        validation = (windows['validation_rows'] if 'validation_rows' in windows
                      else np.flatnonzero(windows['split'] == 'val'))
    dev = Windows(context, validation)
    holdout = Windows(root/'holdout_dense')
    scenes = dev.data['scene']
    if set(scenes[train]) & set(scenes[validation]) or set(scenes) & set(holdout.data['scene']):
        raise ValueError('Motion scene splits overlap')
    return dev, holdout, train


class Windows:
    def __init__(self, context, rows=None):
        fields = ('scene', 'anchor', 'split', 'actions', 'target_occ', 'cv_occ')
        with np.load(context/'windows.npz') as data:
            self.data = {k: data[k] for k in fields}
        self.root = context
        self.rows = np.arange(len(self.data['scene'])) if rows is None else rows
        self.entrant_mask = {}
        with np.load(context/'entering.npz') as data:
            entry = {k: data[k] for k in data.files}
        for row in self.rows:
            lo, hi = entry['offsets'][row:row+2]
            self.entrant_mask[row] = np.stack([
                rasterize(entry['boxes'][lo:hi], entry['classes'][lo:hi], action[4], np.ones(hi-lo, bool)).any(0)
                for action in self.data['actions'][row]])

    def objects(self, mode, device, *, context=None):
        with np.load((context or self.root)/f'{mode}_objects.npz') as data:
            a = {k: data[k] for k in data.files}
        inputs = history_features(*(torch.as_tensor(a[k], device=device) for k in ('history','mask','category')))
        return a, inputs


from .object_latent_motion import box_state

def prepare_latent_inputs(window, context, device):
    objects, (features, bases, omega, current) = window.objects('wide', device, context=context)
    tensor = lambda value: torch.as_tensor(value, device=device)
    mask = tensor(objects['mask']).bool()
    history = box_state(tensor(objects['history']), current[:, None]).masked_fill(~mask[..., None], 0.)
    target = tensor(objects['target'])
    valid = tensor(objects['valid'])
    future = box_state(torch.where(valid[:, None], target, current), current)
    # Fixed kinematic starting point in latent space. The network predicts a latent residual.
    prior = torch.cat((bases[:, 0] / current[:, 2:4].clamp_min(1.),
                       torch.zeros_like(omega[:, None]), torch.ones_like(omega[:, None]),
                       torch.zeros_like(current[:, 2:4])), -1)
    return dict(objects=objects, current=current, mask=mask, history=history, target=target,
                future=future, valid=valid, motion=features[:, 28:], prior=prior)

