"""Forecast a learned object embedding from box history without a raster encoder."""

import torch
from torch import nn
import torch.nn.functional as F

from .instance_motion_model import decoded_boxes


def box_state(boxes, current):
    """Express box geometry relative to the current actor in its body frame."""
    delta = boxes[..., :2] - current[..., :2]
    c, s = current[..., 4].cos(), current[..., 4].sin()
    center = torch.stack((c * delta[..., 0] + s * delta[..., 1],
                          -s * delta[..., 0] + c * delta[..., 1]), -1)
    center = center / current[..., 2:4].clamp_min(1.)
    angle = 2 * (boxes[..., 4] - current[..., 4])
    size = (boxes[..., 2:4].clamp_min(.05) / current[..., 2:4].clamp_min(.05)).log()
    return torch.cat((center, angle.sin().unsqueeze(-1), angle.cos().unsqueeze(-1), size), -1)


def box_prediction(state, current, presence):
    displacement = state[..., :2] * current[..., 2:4].clamp_min(1.)
    yaw = .5 * torch.atan2(state[..., 2], state[..., 3])
    return displacement, yaw, state[..., 4:6].clamp(-2., 2.), presence


def decode_prediction(state, current, presence):
    return decoded_boxes(current, *box_prediction(state, current, presence)[:3])


class ObjectBoxAutoencoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, 6))

    def forward(self, value):
        return self.decoder(self.encoder(value))






def object_latent_loss(prediction, target, valid, current):
    shape = (prediction.shape[-1],)
    error = F.smooth_l1_loss(F.layer_norm(prediction, shape), F.layer_norm(target, shape),
                             reduction='none').mean(-1)
    weight = current[:, 2:4].prod(1).sqrt().clamp(1, 8) * valid.float()
    return (error * weight).sum() / weight.sum().clamp_min(1.)


