"""Raw BEV conditioning of the released Planning Expert, disabled by default."""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from qwen_drive.planning_expert import PlanningExpert, _one_hot


@dataclass
class GuidedConfig:
    enabled: bool = False
    blocks: tuple = (3, 11, 19, 27)  # zero-based, one midpoint per eight-layer group
    bev_h: int = 200
    bev_w: int = 200
    bev_channels: int = 256
    attention_heads: int = 8
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    gradient_checkpointing: bool = True

    def to_dict(self):
        return asdict(self)


class LoRALinear(nn.Module):
    def __init__(self, base, config):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = config.alpha / config.rank
        self.dropout = nn.Dropout(config.dropout)
        self.lora_a = nn.Parameter(torch.empty(config.rank, base.in_features, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, config.rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        # Keep trainable low-rank weights in FP32; autocast handles compute.
        z = F.linear(self.dropout(x).to(self.lora_a.dtype), self.lora_a)
        return y + F.linear(z, self.lora_b).to(y.dtype) * self.scale


class BEVLatentAdapter(nn.Module):
    def __init__(self, config, hidden):
        super().__init__()
        self.config = config
        self.proj = nn.Linear(config.bev_channels, hidden)
        self.norm = nn.LayerNorm(hidden)
        # Actual encoder flattening: row=Y, column=X. No pooling/rasterization.
        y = (torch.arange(config.bev_h).float() + .5) / config.bev_h * 2 - 1
        x = (torch.arange(config.bev_w).float() + .5) / config.bev_w * 2 - 1
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        self.register_buffer('xy', torch.stack((xx, yy), -1).reshape(1, -1, 2))
        self.position = nn.Linear(2, hidden, bias=False)

    def forward(self, latent):
        c = self.config
        if latent.ndim != 3 or latent.shape[1:] != (c.bev_h*c.bev_w, c.bev_channels):
            raise ValueError(f'expected [B,{c.bev_h*c.bev_w},{c.bev_channels}], got {latent.shape}')
        if not torch.isfinite(latent).all():
            raise ValueError('non-finite raw BEV latent')
        return self.norm(self.proj(latent.to(self.proj.weight.dtype)) + self.position(self.xy))


class BEVCrossAttention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, trajectory_hidden, bev_tokens):
        if bev_tokens.shape[0] not in (1, trajectory_hidden.shape[0]):
            raise ValueError('BEV batch must equal trajectory batch or be a singleton scene')
        tokens = bev_tokens.expand(trajectory_hidden.shape[0], -1, -1)
        # Every BEV cell represents a current-scene spatial position: no causal mask.
        # No padding is accepted by this fixed-grid interface.
        out = self.attn(self.norm(trajectory_hidden), tokens, tokens, need_weights=False)[0]
        return trajectory_hidden + self.gate.tanh().to(out.dtype) * out


class GuidedPlanningExpert(nn.Module):
    """Owns a frozen released expert; keeps all original attention and Euler semantics."""
    def __init__(self, base: PlanningExpert, config: GuidedConfig):
        super().__init__()
        self.base = base
        self.guided_config = config
        self.config = base.config
        self.base.requires_grad_(False)
        self.cross = nn.ModuleDict()
        if config.enabled:
            if len(config.blocks) != 4 or len(set(config.blocks)) != 4:
                raise ValueError('exactly four distinct insertion blocks required')
            if min(config.blocks) < 0 or max(config.blocks) >= len(base.layers):
                raise ValueError('insertion block outside released expert')
            self.adapter = BEVLatentAdapter(config, base.config.hidden_size).to(base.out_proj.weight.device)
            self.cross = nn.ModuleDict({str(i): BEVCrossAttention(base.config.hidden_size, config.attention_heads)
                                       for i in config.blocks}).to(base.out_proj.weight.device)
            for layer in self.base.layers:
                for name in ('qkv_proj', 'o_proj'):
                    linear = getattr(layer, name)
                    if not isinstance(linear, nn.Linear):
                        raise TypeError(f'{name} is not an original Linear; refusing duplicate injection')
                    setattr(layer, name, LoRALinear(linear, config))

    @property
    def dtype(self):
        return self.base.dtype

    def encode_history(self, *args, **kwargs):
        return self.base.encode_history(*args, **kwargs)

    def prepare_bev(self, latent):
        return self.adapter(latent) if self.guided_config.enabled else None

    def predict_endpoint(self, waypoints, flow_time, history_queries, scene_cache,
                         position_anchor, nav_command, ego_status, bev_tokens=None):
        b = self.base
        if not self.guided_config.enabled:
            return b.predict_endpoint(waypoints, flow_time, history_queries, scene_cache,
                                      position_anchor, nav_command, ego_status)
        if bev_tokens is None:
            raise ValueError('enabled guidance requires current-scene BEV tokens')
        dtype = b.dtype
        waypoints = waypoints.to(dtype)
        batch, length, _ = waypoints.shape
        pose_query, velocity_query, acceleration_query = history_queries
        time_condition = b.time_mlp(b.time_embed(flow_time).to(dtype))
        waypoint_index = torch.arange(length, device=waypoints.device)
        broadcast = [b.trajectory_proj(waypoints), b.fourier_encoder(waypoints),
                     time_condition.unsqueeze(1).expand(-1, length, -1),
                     pose_query.unsqueeze(1).expand(-1, length, -1),
                     b.waypoint_embed(waypoint_index).unsqueeze(0).expand(batch, -1, -1).to(dtype),
                     velocity_query.unsqueeze(1).expand(-1, length, -1),
                     acceleration_query.unsqueeze(1).expand(-1, length, -1)]
        hidden = b.query_fusion(torch.cat(broadcast, dim=-1))
        condition = time_condition + b.nav_mlp(_one_hot(nav_command, b.config.nav_command_classes, dtype)) + b.ego_mlp(ego_status.to(dtype))
        cos, sin = b.rotary_emb(b._waypoint_positions(position_anchor, length), dtype)
        for index, layer in enumerate(b.layers):
            key, value = scene_cache[index // b.config.layers_per_kv]
            # Bind loop values: checkpoint replays after the loop has advanced.
            cross = self.cross[str(index)] if str(index) in self.cross else None
            def block(x, tokens, layer=layer, cross=cross, key=key, value=value):
                x = layer(x, key.expand(batch, -1, -1, -1), value.expand(batch, -1, -1, -1), cos, sin, condition)
                return cross(x, tokens) if cross is not None else x
            if self.training and self.guided_config.gradient_checkpointing:
                hidden = checkpoint(block, hidden, bev_tokens, use_reentrant=False)
            else:
                hidden = block(hidden, bev_tokens)
        return b.out_proj(b.final_layernorm(hidden)).float()

    @torch.no_grad()
    def sample(self, scene_cache, position_anchor, history, history_velocity,
               history_acceleration, nav_command, ego_status, noise, num_steps,
               min_one_minus_t, bev_tokens=None):
        history_queries = self.encode_history(history, nav_command, history_velocity, history_acceleration)
        waypoints = noise.float()
        step = 1.0 / num_steps
        for index in range(num_steps):
            t = torch.full((waypoints.shape[0],), index*step, device=waypoints.device)
            endpoint = self.predict_endpoint(waypoints, t, history_queries, scene_cache,
                                            position_anchor, nav_command, ego_status, bev_tokens)
            waypoints = waypoints + (endpoint-waypoints)/max(1-index*step, min_one_minus_t)*step
        return waypoints

    def trainable_state_dict(self):
        return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state):
        expected = {n:p for n,p in self.named_parameters() if p.requires_grad}
        if set(expected) != set(state):
            raise ValueError('adapter checkpoint keys differ from configured trainable parameters')
        with torch.no_grad():
            for n,p in expected.items():
                p.copy_(state[n].to(p))
