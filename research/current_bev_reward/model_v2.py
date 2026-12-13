"""Pure-latent Current BEV Reward Model with ROI-aware multi-scale context and candidate interaction."""
import torch
from torch import nn
from torch.nn import functional as F


class BEVContextEncoder(nn.Module):
    """Expand spatial receptive field (~20m+ at 0.512m/cell) and produce 8x8 global BEV latent tokens."""

    def __init__(self, in_channels=256, hidden=128, bev_bounds=(-51.2, 51.2, -51.2, 51.2), bev_dropout=0.0, bev_noise=0.0):
        super().__init__()
        self.bev_drop = nn.Dropout2d(bev_dropout) if bev_dropout > 0 else nn.Identity()
        self.bev_noise = float(bev_noise)
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.local_ctx = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, hidden),
        )
        self.wide_ctx = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=8, dilation=8, bias=False),
            nn.GroupNorm(8, hidden),
        )
        self.global_down = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        x_min, x_max, y_min, y_max = bev_bounds
        u = (torch.arange(8, dtype=torch.float32) + 0.5) / 8.0
        cx = (x_min + u * (x_max - x_min)) / 51.2
        cy = (y_min + u * (y_max - y_min)) / 51.2
        gy, gx = torch.meshgrid(cy, cx, indexing="ij")
        self.register_buffer("global_xy", torch.stack((gx, gy), dim=-1).reshape(1, 64, 2))
        self.global_pos = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, hidden))

    def forward(self, field, stamp_value):
        x = field.to(dtype=self.proj[0].weight.dtype)
        if self.training:
            if self.bev_noise > 0:
                x = x + torch.randn_like(x) * self.bev_noise
            x = self.bev_drop(x)
        h = self.proj(x)
        h = F.gelu(h + self.local_ctx(h))
        h = F.gelu(h + self.wide_ctx(h))                    # [B, H, H_bev, W_bev]
        g = self.global_down(h).flatten(2).transpose(1, 2)  # [B, 64, H]
        t_feat = torch.full((g.shape[0], 64, 1), float(stamp_value) / 4.0,
                            device=g.device, dtype=g.dtype)
        xy = self.global_xy.to(device=g.device, dtype=g.dtype).expand(g.shape[0], -1, -1)
        g = g + self.global_pos(torch.cat((xy, t_feat), dim=-1))
        return h, g


class LocalGlobalAttentionBlock(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden)
        self.scene_norm = nn.LayerNorm(hidden)
        self.cross_local = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.global_q_norm = nn.LayerNorm(hidden)
        self.global_kv_norm = nn.LayerNorm(hidden)
        self.cross_global = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.temporal = nn.TransformerEncoderLayer(
            hidden, heads, 2 * hidden, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, local_kv, local_invalid, global_kv, batch, candidates):
        bk, steps, width = query.shape
        q_loc = self.query_norm(query).reshape(bk * steps, 1, width)
        kv_loc = self.scene_norm(local_kv)
        u_loc, _ = self.cross_local(q_loc, kv_loc, kv_loc, key_padding_mask=local_invalid, need_weights=False)
        query = query + self.dropout(u_loc.reshape(bk, steps, width))

        q_glb = self.global_q_norm(query).reshape(batch, candidates * steps, width)
        kv_glb = self.global_kv_norm(global_kv)
        u_glb, _ = self.cross_global(q_glb, kv_glb, kv_glb, need_weights=False)
        query = query + self.dropout(u_glb.reshape(bk, steps, width))

        return self.temporal(query)


class TrajectoryBEVRewardV2(nn.Module):
    """Predict PDMS components, relative safety risks, and calibrated delta-PDMS from BEV latents."""

    def __init__(self, hidden=128, layers=2, heads=4, dropout=0.1, in_channels=256,
                 bev_bounds=(-51.2, 51.2, -51.2, 51.2), bev_dropout=0.0, bev_noise=0.0, aux_channels=0):
        super().__init__()
        self.hidden = hidden
        self.bev_bounds = tuple(float(v) for v in bev_bounds)
        self.trajectory = nn.Linear(11, hidden)
        self.bev_encoder = BEVContextEncoder(in_channels, hidden, bev_bounds=self.bev_bounds, bev_dropout=bev_dropout, bev_noise=bev_noise)
        self.spatial_time = nn.Sequential(nn.Linear(6, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.time_embedding = nn.Parameter(torch.zeros(8, hidden))
        self.null_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.blocks = nn.ModuleList(
            LocalGlobalAttentionBlock(hidden, heads, dropout) for _ in range(layers)
        )
        self.cand_proj = nn.Linear(2 * hidden, hidden)
        self.cand_role = nn.Embedding(2, hidden)
        self.cand_attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                hidden, heads, 2 * hidden, dropout, activation="gelu",
                batch_first=True, norm_first=True,
            ),
            num_layers=2,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 5),
        )
        self.risk_head = nn.Sequential(
            nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 4),
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )
        self.aux_head = (
            nn.Sequential(
                nn.Conv2d(hidden, hidden // 2, 3, padding=1, bias=False),
                nn.GroupNorm(8, hidden // 2),
                nn.GELU(),
                nn.Conv2d(hidden // 2, aux_channels, 1),
            )
            if aux_channels > 0 else None
        )
        self.register_buffer("offsets", torch.tensor([
            [-1.6, -2.4], [-1.6, 0.0], [-1.6, 2.4],
            [0.0,  -2.4], [0.0,  0.0], [0.0,  2.4],
            [2.4,  -2.4], [2.4,  0.0], [2.4,  2.4],
            [4.8,  -2.4], [4.8,  0.0], [4.8,  2.4],
            [8.0,  -2.4], [8.0,  0.0], [8.0,  2.4],
        ]))

    def forward(self, poses, bev, future_bev=None, future_seconds=None, *,
                return_risk=False, return_delta=False, return_aux=False):
        """Current BEV [B, C, H, W] + optional future_bev [B, F, C, H, W]. No history."""
        batch, candidates, steps, channels = poses.shape
        if steps != 8 or channels != 3:
            raise ValueError(f"Expected [B, K, 8, 3], got {poses.shape}")
        if (future_bev is None) != (future_seconds is None):
            raise ValueError("Future fields and timestamps must be supplied together")

        metric_scale = poses.new_tensor((50.0, 20.0, torch.pi))
        delta_p = poses - poses[:, :1]
        delta_heading = torch.atan2(delta_p[..., 2].sin(), delta_p[..., 2].cos())
        speed = torch.diff(poses[..., :2], dim=2, prepend=torch.zeros_like(poses[:, :, :1, :2])) * 2.0
        t = torch.arange(1, steps + 1, device=poses.device, dtype=poses.dtype) * 0.5
        length = torch.linalg.vector_norm(speed, dim=-1, keepdim=True)
        clock = t.view(1, 1, steps, 1).expand(batch, candidates, steps, 1)
        route = torch.cat((
            poses / metric_scale,
            delta_p[..., :2] / 2.0,
            delta_heading[..., None],
            speed / 20.0,
            length / 20.0,
            clock / 4.0,
            poses[..., 2:3].sin(),
        ), dim=-1)
        q = (self.trajectory(route) + self.time_embedding).reshape(batch * candidates, steps, -1)

        c, s = poses[..., 2, None].cos(), poses[..., 2, None].sin()
        dx, dy = self.offsets.unbind(-1)
        x = poses[..., 0, None] + c * dx - s * dy
        y = poses[..., 1, None] + s * dx + c * dy
        points = torch.stack((x, y), dim=-1)
        patch = len(self.offsets)

        # 非对称 ROI 精确仿射映射（避免裁剪后坐标错位）
        x_min, x_max, y_min, y_max = self.bev_bounds
        margin = 0.8
        valid = (
            (points[..., 0] >= x_min + margin) & (points[..., 0] <= x_max - margin)
            & (points[..., 1] >= y_min + margin) & (points[..., 1] <= y_max - margin)
        )
        gx = 2.0 * (points[..., 0] - x_min) / (x_max - x_min) - 1.0
        gy = 2.0 * (points[..., 1] - y_min) / (y_max - y_min) - 1.0
        grid = torch.stack((gx, gy), dim=-1).reshape(batch, candidates * steps, patch, 2)

        offset_scale = self.offsets.abs().max().clamp_min(1e-6)
        position = torch.cat((points / 51.2, (self.offsets / offset_scale).expand_as(points)), dim=-1)
        position = position.reshape(batch * candidates * steps, patch, 4)
        query_t = t.expand(batch, candidates, steps).reshape(-1, 1, 1)

        fields = [(bev, 0.0)]
        if future_bev is not None:
            if future_bev.ndim != 5 or len(future_seconds) != future_bev.shape[1]:
                raise ValueError("Future BEV temporal dimension must match its timestamps")
            fields.extend((field, float(stamp)) for field, stamp in zip(future_bev.unbind(1), future_seconds))

        local_kvs, global_kvs, masks = [], [], []
        h0 = None
        for idx_f, (field, stamp_val) in enumerate(fields):
            h, g = self.bev_encoder(field, stamp_val)
            if idx_f == 0:
                h0 = h
            global_kvs.append(g)
            masks.append(~valid.reshape(-1, patch))
            z = F.grid_sample(h.float(), grid.float(), mode="bilinear", align_corners=False).to(h.dtype)
            z = z.permute(0, 2, 3, 1).reshape(batch * candidates * steps, patch, self.hidden)
            stamp = poses.new_tensor(stamp_val)
            age = ((stamp - query_t) / 4.0).expand(-1, patch, 1)
            abs_time = (stamp / 4.0).expand_as(age)
            st = self.spatial_time(torch.cat((position, age, abs_time), dim=-1)).to(z.dtype)
            local_kvs.append(z + st)

        local_kv = torch.cat(local_kvs, dim=1)
        null = self.null_token.expand(len(local_kv), 1, -1).to(local_kv.dtype)
        local_kv = torch.cat((local_kv, null), dim=1)
        local_invalid = F.pad(torch.cat(masks, dim=1), (0, 1), value=False)
        global_kv = torch.cat(global_kvs, dim=1).to(local_kv.dtype)
        q = q.to(local_kv.dtype)

        for block in self.blocks:
            q = block(q, local_kv, local_invalid, global_kv, batch, candidates)

        pooled = torch.cat((q.mean(dim=1), q[:, -1]), dim=-1).reshape(batch, candidates, -1)
        role = torch.ones(candidates, dtype=torch.long, device=poses.device)
        role[0] = 0
        cand_h = self.cand_proj(pooled) + self.cand_role(role)[None]
        cand_h = self.cand_attn(cand_h)
        rel_h = torch.cat((cand_h, cand_h - cand_h[:, :1]), dim=-1)

        components = self.head(cand_h)
        if not return_risk and not return_delta and not return_aux:
            return components
        out = [components]
        if return_risk:
            out.append(self.risk_head(rel_h))
        if return_delta:
            delta_out = self.delta_head(rel_h).squeeze(-1)
            out.append(delta_out - delta_out[:, :1])
        if return_aux:
            out.append(self.aux_head(h0) if self.aux_head is not None else None)
        return tuple(out)