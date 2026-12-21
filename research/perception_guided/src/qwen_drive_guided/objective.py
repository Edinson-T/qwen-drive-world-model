"""QD technical report Eqs. 7-8, including the original temporal regularizers.

Reference: papers/Qwen-Drive-1.0.pdf pp.5-6. The released repo supplies an
inference interface, not an official training implementation. This is an explicit
implementation of the published objective, not a claim of bitwise trainer parity.
"""
import torch
from torch.nn import functional as F


def sample_flow(target, generator=None):
    noise = torch.randn(target.shape, device=target.device, dtype=torch.float32, generator=generator)
    # Inverse CDF of Beta(1.5, 1.0), preserving a caller-owned RNG.
    t = torch.rand((target.shape[0],), device=target.device, generator=generator).pow(1/1.5).clamp_max(.9)
    noisy = (1-t[:,None,None])*noise + t[:,None,None]*target
    return noisy, t, noise


def flow_loss(endpoint, target, noisy, t, noise):
    induced_velocity = (endpoint.float()-noisy.float())/(1-t[:,None,None])
    target_velocity = target.float()-noise.float()
    fm = F.mse_loss(induced_velocity, target_velocity)
    # The report specifies Huber, but does not state delta; PyTorch default delta=1.
    d1 = F.huber_loss(endpoint.diff(dim=1), target.diff(dim=1), delta=1.)
    d2 = F.huber_loss(endpoint.diff(n=2,dim=1), target.diff(n=2,dim=1), delta=1.)
    return fm + 2e-4*d1 + 2e-5*d2, dict(flow=fm.detach(), delta1=d1.detach(), delta2=d2.detach())
