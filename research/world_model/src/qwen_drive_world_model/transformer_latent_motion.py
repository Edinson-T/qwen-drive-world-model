"""Temporal Transformer forecasting continuous object latents at four future times."""
from dataclasses import asdict, dataclass

import torch
from torch import nn


HORIZONS = (1., 2., 3., 5.)
TARGET_STEPS = (1, 3, 5, 9)


@dataclass
class TransformerConfig:
    latent_dim: int = 16
    width: int = 128
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class TransformerLatentPredictor(nn.Module):
    """History encoder and causal future-query decoder, independently per object.

    Later future queries attend to earlier future hidden states. No future labels
    enter the forward pass. Object interactions are outside this temporal model.
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = config or TransformerConfig()
        cfg = self.config
        self.latent_projection = nn.Linear(cfg.latent_dim, cfg.width)
        self.motion_projection = nn.Linear(15, cfg.width)
        self.time_projection = nn.Linear(1, cfg.width)
        self.history_role = nn.Parameter(torch.randn(cfg.width) * .02)
        self.future_role = nn.Parameter(torch.randn(cfg.width) * .02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(cfg.width, cfg.heads, cfg.width * 4,
                                       cfg.dropout, batch_first=True, norm_first=True),
            cfg.layers, norm=nn.LayerNorm(cfg.width), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(cfg.width, cfg.heads, cfg.width * 4,
                                       cfg.dropout, batch_first=True, norm_first=True),
            cfg.layers, norm=nn.LayerNorm(cfg.width))
        self.latent_head = nn.Linear(cfg.width, cfg.latent_dim)
        self.presence_head = nn.Linear(cfg.width, 1)
        nn.init.zeros_(self.latent_head.weight)
        nn.init.zeros_(self.latent_head.bias)
        nn.init.zeros_(self.presence_head.weight)
        nn.init.constant_(self.presence_head.bias, 4.6)
        self.register_buffer('history_times', torch.tensor([-1.5, -1., -.5, 0.]).view(1, 4, 1))
        self.register_buffer('future_times', torch.tensor(HORIZONS).view(1, 4, 1))
        self.register_buffer('causal_mask', torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1))

    def forward(self, history, mask, motion, priors):
        if history.shape[1:] != (4, self.config.latent_dim) or priors.shape != history.shape:
            raise ValueError('Expected four history latents and four future prior latents')
        mask = mask.bool()
        if not mask[:, -1].all():
            raise ValueError('Each queried object must have a valid current observation')
        history = history.masked_fill(~mask.unsqueeze(-1), 0.)
        context = self.motion_projection(motion).unsqueeze(1)
        tokens = (self.latent_projection(history) + context + self.history_role
                  + self.time_projection(self.history_times / 5))
        memory = self.encoder(tokens, src_key_padding_mask=~mask)
        queries = (self.latent_projection(priors) + context + self.future_role
                   + self.time_projection(self.future_times / 5))
        future = self.decoder(queries, memory, tgt_mask=self.causal_mask,
                              memory_key_padding_mask=~mask)
        return priors + self.latent_head(future), self.presence_head(future).squeeze(-1)


class HistoryLatentPredictor(nn.Module):
    """Forecast future object latents from observed latents and their validity mask."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or TransformerConfig()
        cfg = self.config
        self.latent_projection = nn.Linear(cfg.latent_dim, cfg.width)
        self.time_projection = nn.Linear(1, cfg.width)
        self.history_role = nn.Parameter(torch.randn(cfg.width) * .02)
        self.future_role = nn.Parameter(torch.randn(cfg.width) * .02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(cfg.width, cfg.heads, cfg.width * 4, cfg.dropout,
                                       batch_first=True, norm_first=True), cfg.layers,
            norm=nn.LayerNorm(cfg.width), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(cfg.width, cfg.heads, cfg.width * 4, cfg.dropout,
                                       batch_first=True, norm_first=True), cfg.layers,
            norm=nn.LayerNorm(cfg.width))
        self.latent_head = nn.Linear(cfg.width, cfg.latent_dim)
        self.presence_head = nn.Linear(cfg.width, 1)
        nn.init.zeros_(self.latent_head.weight)
        nn.init.zeros_(self.latent_head.bias)
        nn.init.zeros_(self.presence_head.weight)
        nn.init.constant_(self.presence_head.bias, 4.6)
        self.register_buffer('history_times', torch.tensor([-1.5, -1., -.5, 0.]).view(1, 4, 1))
        self.register_buffer('future_times', torch.tensor(HORIZONS).view(1, 4, 1))
        self.register_buffer('causal_mask', torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1))

    def forward(self, history, mask):
        if history.shape[1:] != (4, self.config.latent_dim) or mask.shape != history.shape[:2]:
            raise ValueError('Expected four historical latent tokens and a matching validity mask')
        mask = mask.bool()
        if not mask[:, -1].all():
            raise ValueError('Current observation must be valid')
        observed = self.latent_projection(history.masked_fill(~mask[..., None], 0))
        tokens = observed + self.history_role + self.time_projection(self.history_times / 5)
        memory = self.encoder(tokens, src_key_padding_mask=~mask)
        queries = self.future_role + self.time_projection(self.future_times / 5)
        future = self.decoder(queries.expand(len(history), -1, -1), memory,
                              tgt_mask=self.causal_mask, memory_key_padding_mask=~mask)
        return history[:, -1:] + self.latent_head(future), self.presence_head(future).squeeze(-1)
