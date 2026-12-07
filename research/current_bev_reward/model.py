"""Trajectory-guided attention over local tokens from frozen BEV fields."""
import torch
from torch import nn
from torch.nn import functional as F


class LocalAttentionBlock(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden)
        self.scene_norm = nn.LayerNorm(hidden)
        self.cross = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.temporal = nn.TransformerEncoderLayer(
            hidden, heads, 2 * hidden, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, scene, invalid):
        batch, steps, width = query.shape
        q = self.query_norm(query).reshape(batch * steps, 1, width)
        kv = self.scene_norm(scene)
        update, _ = self.cross(q, kv, kv, key_padding_mask=invalid, need_weights=False)
        return self.temporal(query + self.dropout(update.view(batch, steps, width)))


class TrajectoryBEVReward(nn.Module):
    """Predict candidate PDMS components from current BEV and optional future fields."""

    def __init__(self, hidden=128, layers=2, heads=4, dropout=.1, shared=False, risk=False):
        super().__init__()
        self.trajectory = nn.Linear(11, hidden)
        self.bev = nn.Linear(256, hidden)
        self.spatial_time = nn.Sequential(nn.Linear(6, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.time_embedding = nn.Parameter(torch.zeros(8, hidden))
        self.null_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.layers = layers
        self.shared = shared
        self.blocks = nn.ModuleList(
            LocalAttentionBlock(hidden, heads, dropout) for _ in range(1 if shared else layers)
        )
        self.head = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, hidden),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 5))
        if risk:
            self.risk_head = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Linear(4 * hidden, hidden),
                                           nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 4))
        self.register_buffer("offsets", torch.tensor([
            [-1.6, -2.4], [-1.6, 0.], [-1.6, 2.4],
            [0., -2.4], [0., 0.], [0., 2.4],
            [2.4, -2.4], [2.4, 0.], [2.4, 2.4],
            [4.8, -2.4], [4.8, 0.], [4.8, 2.4],
        ]))

    def forward(self, poses, bev, future_bev=None, future_seconds=None, *,
                historical=None, ego_offsets=None, history_seconds=None, coverage=None,
                frame_valid=None, return_risk=False):
        """Use [B,K,8,3] ego poses and [B,256,64,64] current BEV.

        Optional future fields are [B,F,256,64,64], already aligned to current ego.
        Their timestamps in seconds add temporal coordinates to the extra K/V tokens.
        """
        batch, candidates, steps, channels = poses.shape
        if steps != 8 or channels != 3:
            raise ValueError(f"Expected eight SE(2) candidate poses, got {poses.shape}")
        if (future_bev is None) != (future_seconds is None):
            raise ValueError("Future fields and timestamps must be supplied together")
        metric_scale = poses.new_tensor((50, 20, torch.pi))
        delta = poses - poses[:, :1]
        delta_heading = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos())
        speed = torch.diff(poses[..., :2], dim=2, prepend=torch.zeros_like(poses[:, :, :1, :2])) * 2
        t = torch.arange(1, steps + 1, device=poses.device, dtype=poses.dtype) * .5
        length = torch.linalg.vector_norm(speed, dim=-1, keepdim=True)
        clock = t.view(1, 1, steps, 1).expand(batch, candidates, steps, 1)
        route = torch.cat((poses / metric_scale, delta[..., :2] / 2,
                           delta_heading[..., None], speed / 20, length / 20, clock / 4,
                           poses[..., 2:3].sin()), dim=-1)
        q = (self.trajectory(route) + self.time_embedding).reshape(batch * candidates, steps, -1)

        c, s = poses[..., 2, None].cos(), poses[..., 2, None].sin()
        dx, dy = self.offsets.unbind(-1)
        x = poses[..., 0, None] + c * dx - s * dy
        y = poses[..., 1, None] + s * dx + c * dy
        points = torch.stack((x, y), dim=-1)
        patch = len(self.offsets)
        valid = (points.abs() <= 50.4).all(dim=-1)
        grid = (points / 51.2).reshape(batch, candidates * steps, patch, 2)
        position = torch.cat((points / 51.2, (self.offsets / 4.8).expand_as(points)),dim=-1)
        position = position.reshape(batch * candidates * steps, patch, 4)
        query_t = t.expand(batch, candidates, steps).reshape(-1, 1, 1)

        fields = [(bev, poses.new_tensor(0.), points, None if coverage is None else coverage[:, 0], None)]
        if historical is not None:
            for frame, past in enumerate(historical.unbind(1)):
                dx, dy, angle = ego_offsets[:, frame].view(batch, 1, 1, 1, 3).unbind(-1)
                relative_x, relative_y = x - dx, y - dy
                cosine, sine = angle.cos(), angle.sin()
                source_points = torch.stack((cosine * relative_x + sine * relative_y,
                                             -sine * relative_x + cosine * relative_y), dim=-1)
                stamp = history_seconds[:, frame].repeat_interleave(candidates * steps).view(-1, 1, 1)
                fields.append((past, stamp, source_points,
                               None if coverage is None else coverage[:, frame + 1], frame_valid[:, frame]))
        if future_bev is not None:
            if future_bev.ndim != 5 or len(future_seconds) != future_bev.shape[1]:
                raise ValueError("Future BEV temporal dimension must match its timestamps")
            fields.extend((field, stamp, points, None, None) for field, stamp in
                          zip(future_bev.unbind(1), torch.as_tensor(future_seconds, device=poses.device)))
        kv = []
        masks = []
        for field, stamp, source_points, source_coverage, available in fields:
            sample_grid = grid if source_points is points else (source_points / 51.2).reshape_as(grid)
            source_valid = valid if source_points is points else (source_points.abs() <= 50.4).all(dim=-1)
            if source_coverage is not None:
                sampled = F.grid_sample(source_coverage.float(), sample_grid, align_corners=False)
                source_valid = source_valid & (sampled.reshape_as(valid) >= .999)
            if available is not None:
                source_valid = source_valid & available.view(batch, 1, 1, 1)
            masks.append(~source_valid.reshape(-1, patch))
            z = F.grid_sample(field.float(), sample_grid, mode="bilinear", align_corners=False)
            z = z.permute(0, 2, 3, 1).reshape(batch * candidates * steps, patch, 256)
            age = ((stamp-query_t)/4).expand(-1, patch, 1)
            absolute_time = (stamp/4).expand_as(age)
            kv.append(self.bev(z) + self.spatial_time(torch.cat((position, age, absolute_time),dim=-1)))
        kv = torch.cat(kv, dim=1)
        null = self.null_token.expand(len(kv), 1, -1).to(kv.dtype)
        kv = torch.cat((kv, null), dim=1)
        invalid = torch.cat(masks, dim=1)
        invalid = F.pad(invalid, (0, 1), value=False)
        for layer in range(self.layers):
            q = self.blocks[0 if self.shared else layer](q, kv, invalid)
        pooled = torch.cat((q.mean(dim=1), q[:, -1]), dim=-1)
        components = self.head(pooled).reshape(batch, candidates, 5)
        if return_risk:
            hidden = pooled.reshape(batch, candidates, -1)
            risk = self.risk_head(torch.cat((hidden, hidden - hidden[:, :1]), dim=-1))
            return components, risk
        return components
