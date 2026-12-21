"""Scheme A: WoTE / V-JEPA Unified Native-128x128 Pure-Latent Joint World Model + Reward Model."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from bev_world_model_axial import AxialWindowBlock

BEV_BOUNDS = (-14.336, 51.2, -32.768, 32.768)


class SharedBEVEncoder128(nn.Module):
    """Maps raw frozen Qwen-Drive BEV [B, 256, 128, 128] -> clean decision latent h [B, 128, 128, 128]."""
    def __init__(self, in_channels=256, dim=128, bev_dropout=0.15, bev_noise=0.05):
        super().__init__()
        self.bev_dropout = bev_dropout
        self.bev_noise = bev_noise
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dim, 1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(inplace=True),
        )
        # Multi-dilation context at native 128x128 (zero downsampling!)
        h = dim // 2
        self.b1 = nn.Conv2d(dim, h, 3, padding=1, dilation=1, bias=False)
        self.b2 = nn.Conv2d(dim, h, 3, padding=4, dilation=4, bias=False)
        self.fuse = nn.Sequential(
            nn.GroupNorm(8, dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, z, apply_aug=False):
        if apply_aug and self.training:
            if self.bev_noise > 0:
                z = z + torch.randn_like(z) * self.bev_noise
            if self.bev_dropout > 0:
                z = F.dropout2d(z, p=self.bev_dropout, training=True)
        x = self.stem(z)
        ctx = torch.cat((self.b1(x), self.b2(x)), dim=1)
        return x + self.fuse(ctx)


class LatentAxialWM128(nn.Module):
    """Pure-latent Native-128x128 Axial-Window WM operating directly in clean h-space [B, 128, 128, 128]."""
    def __init__(self, dim=128, depth=3, heads=4, n_hist=4, max_steps=5, dropout=0.05, grad_ckpt=True):
        super().__init__()
        self.dim = dim
        self.n_hist = n_hist
        self.max_steps = max_steps
        self.grad_ckpt = grad_ckpt

        # Multi-dilation history fusion at native 128x128 (covers +/-4m high-speed shifts!)
        hd = 48
        self.h_comp = nn.Conv2d(dim, hd, 1, bias=False)
        c_in = hd * (2 * n_hist - 1)  # 4 frames + 3 diffs = 336
        self.h_d1 = nn.Conv2d(c_in, dim // 2, 3, padding=1, dilation=1, bias=False)
        self.h_d4 = nn.Conv2d(c_in, dim // 4, 3, padding=4, dilation=4, bias=False)
        self.h_d8 = nn.Conv2d(c_in, dim // 4, 3, padding=8, dilation=8, bias=False)
        self.h_norm = nn.Sequential(nn.GroupNorm(8, dim), nn.SiLU(inplace=True))

        # Autoregressive step core at native 128x128
        self.step_fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(inplace=True),
        )
        self.step_emb = nn.Parameter(torch.randn(max_steps, dim, 1, 1) * 0.02)
        self.blocks = nn.ModuleList([
            AxialWindowBlock(dim=dim, heads=heads, hw=128, win=16, shift=0 if i % 2 == 0 else 8, dropout=dropout)
            for i in range(depth)
        ])
        self.state_gate = nn.Conv2d(dim * 2, dim, 3, padding=1)
        self.out_norm = nn.GroupNorm(8, dim)
        self.out_proj = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _step(self, h_curr, state, step_e):
        x = self.step_fuse(torch.cat((h_curr, state), dim=1)) + step_e
        for blk in self.blocks:
            x = blk(x)
        g = torch.sigmoid(self.state_gate(torch.cat((x, state), dim=1)))
        new_state = (1.0 - g) * state + g * x
        delta = self.out_proj(F.silu(self.out_norm(new_state)))
        return h_curr + delta, new_state

    def forward(self, h_hist, steps=5):
        # h_hist: [B, 4, 128, 128, 128]
        B, T, D, H, W = h_hist.shape
        fh = self.h_comp(h_hist.reshape(B * T, D, H, W)).view(B, T, -1, H, W)
        diffs = [fh[:, t] - fh[:, t - 1] for t in range(1, T)]
        cat = torch.cat([fh[:, t] for t in range(T)] + diffs, dim=1)
        state = self.h_norm(torch.cat((self.h_d1(cat), self.h_d4(cat), self.h_d8(cat)), dim=1))

        h_curr = h_hist[:, -1]
        preds = []
        for k in range(steps):
            se = self.step_emb[k : k + 1]
            if self.training and self.grad_ckpt:
                h_curr, state = checkpoint(self._step, h_curr, state, se, use_reentrant=False)
            else:
                h_curr, state = self._step(h_curr, state, se)
            preds.append(h_curr)
        return torch.stack(preds, dim=1)  # [B, steps, 128, 128, 128]


class TrajectoryRewardHead128(nn.Module):
    """Upgraded RM Head: consumes h_0 + h_fut directly, with kinematics (accel/jerk) + forward TTC probes."""
    def __init__(self, dim=128, layers=2, heads=4, dropout=0.15, bev_bounds=BEV_BOUNDS):
        super().__init__()
        self.dim = dim
        self.bev_bounds = bev_bounds

        # 9 ego footprint points + 3 forward TTC probe rays (+3.0, +6.0, +9.5m along heading)
        # Exact nuPlan Pacifica rear-axle geometry (+4.049m front, -1.127m rear, +-1.1485m width) + forward TTC probes
        offsets = [
            (1.461, 0.0), (4.049, 0.0), (-1.127, 0.0),
            (1.461, 1.1485), (1.461, -1.1485),
            (4.049, 1.1485), (4.049, -1.1485), (-1.127, 1.1485), (-1.127, -1.1485),
            (5.5, 0.0), (8.0, 0.0), (11.5, 0.0),
        ]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.float32))
        self.time_emb = nn.Parameter(torch.randn(1, 1, 8, dim) * 0.02)
        self.field_time_emb = nn.Parameter(torch.randn(5, dim) * 0.02)  # t = 0, 1, 2, 3, 4s

        # Route kinematics: pose(3) + delta_p(2) + delta_h(1) + speed(2) + speed_norm(1)
        #                 + accel(2) + jerk(2) + yaw_rate(1) + clock(1) + sin_h(1) = 16 dims
        self.traj_enc = nn.Sequential(
            nn.Linear(16, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim),
        )
        self.local_proj = nn.Sequential(nn.Linear(dim + 5, dim), nn.LayerNorm(dim), nn.GELU())
        self.global_proj = nn.Sequential(nn.Linear(dim + 1, dim), nn.LayerNorm(dim), nn.GELU())

        self.local_attn = nn.ModuleList([
            nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True) for _ in range(layers)
        ])
        self.global_attn = nn.ModuleList([
            nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True) for _ in range(layers)
        ])
        self.norms1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.norms3 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
            for _ in range(layers)
        ])

        # Temporal pooling over 8 steps + cross-candidate self-attention
        cand_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.cand_attn = nn.TransformerEncoder(cand_layer, num_layers=2)
        self.pool_norm = nn.LayerNorm(dim)
        self.comp_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 5))
        self.risk_head = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 4))
        self.delta_head = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, poses, h_seq):
        """poses: [B, K, 8, 3], h_seq: [B, 5, 128, 128, 128] (t=0, 1, 2, 3, 4s)."""
        B, K, S, _ = poses.shape
        device, dtype = poses.device, poses.dtype

        # 1) Kinematics (includes accel, jerk, yaw_rate for Comfort & smooth dynamics)
        metric_scale = poses.new_tensor((50.0, 20.0, torch.pi))
        delta_p = poses - poses[:, :1]
        delta_h = torch.atan2(delta_p[..., 2].sin(), delta_p[..., 2].cos())
        speed = torch.diff(poses[..., :2], dim=2, prepend=torch.zeros_like(poses[:, :, :1, :2])) * 2.0
        speed_norm = torch.linalg.vector_norm(speed, dim=-1, keepdim=True)
        accel = torch.diff(speed, dim=2, prepend=speed[:, :, :1, :]) * 2.0
        jerk = torch.diff(accel, dim=2, prepend=accel[:, :, :1, :]) * 2.0
        dyaw = torch.diff(poses[..., 2], dim=2, prepend=torch.zeros_like(poses[:, :, :1, 2]))
        yaw_rate = torch.atan2(dyaw.sin(), dyaw.cos()).unsqueeze(-1) * 2.0
        t = torch.arange(1, S + 1, device=device, dtype=dtype) * 0.5
        clock = t.view(1, 1, S, 1).expand(B, K, S, 1)

        route = torch.cat((
            poses / metric_scale,
            delta_p[..., :2] / 2.0,
            delta_h.unsqueeze(-1),
            speed / 20.0,
            speed_norm / 20.0,
            (accel / 5.0).clamp(-3.0, 3.0),
            (jerk / 10.0).clamp(-3.0, 3.0),
            yaw_rate.clamp(-2.0, 2.0),
            clock / 4.0,
            poses[..., 2:3].sin(),
        ), dim=-1)
        q = (self.traj_enc(route) + self.time_emb).reshape(B * K, S, self.dim)

        # 2) Sample h_seq at footprint + forward TTC probe offsets
        c, s = poses[..., 2, None].cos(), poses[..., 2, None].sin()
        dx, dy = self.offsets.unbind(-1)
        px = poses[..., 0, None] + c * dx - s * dy
        py = poses[..., 1, None] + s * dx + c * dy
        pts = torch.stack((px, py), dim=-1)  # [B, K, S, P, 2]
        P = len(self.offsets)

        x0, x1, y0, y1 = self.bev_bounds
        valid = (px >= x0 + 0.5) & (px <= x1 - 0.5) & (py >= y0 + 0.5) & (py <= y1 - 0.5)
        gx = 2.0 * (px - x0) / (x1 - x0) - 1.0
        gy = 2.0 * (py - y0) / (y1 - y0) - 1.0
        grid = torch.stack((gx, gy), dim=-1).reshape(B, K * S, P, 2)

        off_scale = self.offsets.abs().max().clamp_min(1e-6)
        pos_feat = torch.cat((pts / 51.2, (self.offsets / off_scale).expand_as(pts)), dim=-1)
        pos_feat = pos_feat.reshape(B * K * S, P, 4)
        q_t = t.expand(B, K, S).reshape(-1, 1, 1)

        local_kvs, global_kvs, invalid_masks = [], [], []
        F_cnt = h_seq.shape[1]  # 5 (t=0,1,2,3,4s)
        for fi in range(F_cnt):
            hf = h_seq[:, fi]  # [B, 128, 128, 128]
            sampled = F.grid_sample(hf, grid.to(hf.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
            sampled = sampled.permute(0, 2, 3, 1).reshape(B * K * S, P, self.dim)
            dt_feat = (q_t - float(fi)).expand(B * K * S, P, 1) / 4.0
            lkv = self.local_proj(torch.cat((sampled, pos_feat.to(sampled.dtype), dt_feat.to(sampled.dtype)), dim=-1))
            lkv = lkv + self.field_time_emb[fi]
            local_kvs.append(lkv)
            invalid_masks.append(~valid.reshape(B * K * S, P))

            g_tok = F.adaptive_avg_pool2d(hf, (8, 8)).flatten(2).transpose(1, 2)  # [B, 64, 128]
            gt_col = torch.full((B, 64, 1), float(fi) / 4.0, device=device, dtype=g_tok.dtype)
            gkv = self.global_proj(torch.cat((g_tok, gt_col), dim=-1)) + self.field_time_emb[fi]
            global_kvs.append(gkv)

        local_kv = torch.cat(local_kvs, dim=1)            # [B*K*S, 5*P, D]
        local_inv = torch.cat(invalid_masks, dim=1)       # [B*K*S, 5*P]
        all_inv = local_inv.all(dim=-1, keepdim=True)
        local_inv = local_inv & ~all_inv                  # avoid NaN if all out-of-bounds
        global_kv = torch.cat(global_kvs, dim=1)          # [B, 5*64, D]
        global_kv_bk = global_kv.unsqueeze(1).expand(B, K, -1, self.dim).reshape(B * K, -1, self.dim)

        # 3) Local + Global cross-attention
        for la, ga, n1, n2, n3, ffn in zip(self.local_attn, self.global_attn, self.norms1, self.norms2, self.norms3, self.ffns):
            qn = n1(q).reshape(B * K * S, 1, self.dim)
            l_out, _ = la(qn, local_kv, local_kv, key_padding_mask=local_inv, need_weights=False)
            q = q + l_out.view(B * K, S, self.dim)

            qn2 = n2(q)
            g_out, _ = ga(qn2, global_kv_bk, global_kv_bk, need_weights=False)
            q = q + g_out
            q = q + ffn(n3(q))

        # 4) Pool over 8 steps + Candidate-to-Candidate Transformer
        cand_feat = self.pool_norm(q.mean(dim=1).view(B, K, self.dim))
        cand_feat = self.cand_attn(cand_feat)
        rel_feat = torch.cat((cand_feat, cand_feat - cand_feat[:, :1]), dim=-1)

        comp_logits = self.comp_head(cand_feat)           # [B, K, 5]
        risk_logits = self.risk_head(rel_feat)            # [B, K, 4]
        delta = self.delta_head(rel_feat).squeeze(-1)     # [B, K]
        return comp_logits, risk_logits, delta


class JointWoTEJEPA128(nn.Module):
    """Unified Pure-Latent Native-128x128 Joint World Model + Reward Model."""
    def __init__(self, in_channels=256, dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4,
                 dropout=0.15, ema_momentum=0.995, grad_ckpt=True):
        super().__init__()
        self.ema_momentum = ema_momentum
        self.encoder = SharedBEVEncoder128(in_channels=in_channels, dim=dim, bev_dropout=0.15, bev_noise=0.05)
        self.ema_encoder = copy.deepcopy(self.encoder)
        for p in self.ema_encoder.parameters():
            p.requires_grad_(False)
        self.wm = LatentAxialWM128(dim=dim, depth=wm_depth, heads=wm_heads, dropout=0.05, grad_ckpt=grad_ckpt)
        self.rm_head = TrajectoryRewardHead128(dim=dim, layers=rm_layers, heads=rm_heads, dropout=dropout)

    @torch.no_grad()
    def update_ema(self):
        m = self.ema_momentum
        for p_ema, p_on in zip(self.ema_encoder.parameters(), self.encoder.parameters()):
            p_ema.data.mul_(m).add_(p_on.data, alpha=1.0 - m)

    def encode_ema_targets(self, fut_bev):
        """Encode warped ground-truth future BEVs [B, K, 256, 128, 128] with stop-grad EMA encoder."""
        self.ema_encoder.eval()
        B, K, C, H, W = fut_bev.shape
        with torch.no_grad():
            h = self.ema_encoder(fut_bev.reshape(B * K, C, H, W), apply_aug=False)
        return h.view(B, K, -1, H, W)

    def forward(self, hist_bev, poses, wm_steps=5):
        """
        hist_bev: [B, 4, 256, 128, 128] (ego-warped to t=0)
        poses:    [B, 16, 8, 3]
        Returns:  comp_logits, risk_logits, delta, h_fut [B, wm_steps, 128, 128, 128], h0 [B, 128, 128, 128]
        """
        B, T, C, H, W = hist_bev.shape
        h_hist = self.encoder(hist_bev.reshape(B * T, C, H, W), apply_aug=self.training).view(B, T, -1, H, W)
        h_fut = self.wm(h_hist, steps=wm_steps)                # [B, 5, 128, 128, 128]
        h0 = h_hist[:, -1]
        h_seq_4s = torch.cat((h0.unsqueeze(1), h_fut[:, :4]), dim=1)  # [B, 5, 128, 128, 128] (t=0..4s)
        comp_logits, risk_logits, delta = self.rm_head(poses, h_seq_4s)
        return comp_logits, risk_logits, delta, h_fut, h0
