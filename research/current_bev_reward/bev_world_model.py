"""Pure-latent autoregressive Hybrid Transformer BEV World Model (unified NAVSIM 4s & Waymo RFS 5s)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1):
        super().__init__()
        g = 16 if c_out % 16 == 0 else (8 if c_out % 8 == 0 else 1)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, k, stride=s, padding=p, bias=False),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResBlock2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b1 = ConvGNAct(c, c, 3, 1, 1)
        g = 16 if c % 16 == 0 else 8
        self.c2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.gn2 = nn.GroupNorm(g, c)

    def forward(self, x):
        return F.silu(x + self.gn2(self.c2(self.b1(x))), inplace=True)


class ConvGRUCell2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gates = nn.Conv2d(dim * 2, dim * 2, 3, padding=1)
        self.cand = nn.Conv2d(dim * 2, dim, 3, padding=1)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.gates(torch.cat((x, h), dim=1))).chunk(2, dim=1)
        n = torch.tanh(self.cand(torch.cat((x, r * h), dim=1)))
        return (1.0 - z) * h + z * n


class PureLatentBEVWorldModel(nn.Module):
    """
    Input:  hist_bev [B, 4, C, 128, 128] at t=(-1.5, -1.0, -0.5, 0.0) warped into t=0 ego frame.
    Output: pred_fut [B, K, C, 128, 128] at t=(+1, +2, ..., +K) seconds (K=4 NAVSIM, K=5 Waymo RFS).
    """
    def __init__(self, in_channels=256, base_dim=96, bottleneck_dim=256, n_hist=4,
                 trans_layers=2, trans_heads=8, dropout=0.1, max_steps=5):
        super().__init__()
        self.in_channels = in_channels
        self.n_hist = n_hist
        self.max_steps = max_steps

        # Shared per-frame spatial encoder: 128 -> 64 -> 32 -> 16
        self.stem = ConvGNAct(in_channels, base_dim, k=1, s=1, p=0)
        self.down1 = ConvGNAct(base_dim, base_dim, k=3, s=2, p=1)          # 64x64
        self.down2 = ConvGNAct(base_dim, base_dim * 2, k=3, s=2, p=1)      # 32x32
        self.down3 = ConvGNAct(base_dim * 2, bottleneck_dim, k=3, s=2, p=1)  # 16x16

        # History fusion at 16x16: 4 frames + 3 frame-to-frame velocity diffs = 7 * D
        self.hist_fuse = nn.Sequential(
            ConvGNAct(bottleneck_dim * (2 * n_hist - 1), bottleneck_dim, k=3, s=1, p=1),
            ResBlock2d(bottleneck_dim),
        )
        # Velocity-aware skip compression at 32x32 and 64x64 (z0 + (z0 - z_-0.5))
        self.skip32_proj = ConvGNAct(base_dim * 4, base_dim * 2, k=1, s=1, p=0)
        self.skip64_proj = ConvGNAct(base_dim * 2, base_dim, k=1, s=1, p=0)

        # Shared-weight 1-second autoregressive dynamics core at 16x16 (256 tokens)
        self.pos_emb = nn.Parameter(torch.randn(1, 256, bottleneck_dim) * 0.02)
        self.step_emb = nn.Parameter(torch.randn(max_steps, bottleneck_dim, 1, 1) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=bottleneck_dim, nhead=trans_heads, dim_feedforward=bottleneck_dim * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.spatial_transformer = nn.TransformerEncoder(enc_layer, num_layers=trans_layers)
        self.gru = ConvGRUCell2d(bottleneck_dim)

        # Residual decoder: 16 -> 32 -> 64 -> 128
        self.up32 = ConvGNAct(bottleneck_dim + base_dim * 2, base_dim * 2, k=3, s=1, p=1)
        self.res32 = ResBlock2d(base_dim * 2)
        self.up64 = ConvGNAct(base_dim * 2 + base_dim, base_dim, k=3, s=1, p=1)
        self.res64 = ResBlock2d(base_dim)
        self.up128 = ConvGNAct(base_dim, base_dim, k=3, s=1, p=1)
        self.delta_head = nn.Conv2d(base_dim, in_channels, kernel_size=1)
        # Start near identity so step-0 rollout doesn't corrupt static roads
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def encode_frame(self, x):
        f128 = self.stem(x)
        f64 = self.down1(f128)
        f32 = self.down2(f64)
        f16 = self.down3(f32)
        return f64, f32, f16

    def decode_delta(self, h16, s32, s64):
        u32 = F.interpolate(h16, scale_factor=2, mode="bilinear", align_corners=False)
        u32 = self.res32(self.up32(torch.cat((u32, s32), dim=1)))
        u64 = F.interpolate(u32, scale_factor=2, mode="bilinear", align_corners=False)
        u64 = self.res64(self.up64(torch.cat((u64, s64), dim=1)))
        u128 = F.interpolate(u64, scale_factor=2, mode="bilinear", align_corners=False)
        return self.delta_head(self.up128(u128))

    def forward(self, hist_bev, steps=5):
        B, T, C, H, W = hist_bev.shape
        assert T == self.n_hist and steps <= self.max_steps
        flat = hist_bev.reshape(B * T, C, H, W)
        f64, f32, f16 = self.encode_frame(flat)
        f64 = f64.view(B, T, -1, 64, 64)
        f32 = f32.view(B, T, -1, 32, 32)
        f16 = f16.view(B, T, -1, 16, 16)

        # Temporal diffs expose velocity & acceleration directly
        diffs16 = [f16[:, t] - f16[:, t - 1] for t in range(1, T)]
        h = self.hist_fuse(torch.cat([f16[:, t] for t in range(T)] + diffs16, dim=1))
        s32 = self.skip32_proj(torch.cat((f32[:, -1], f32[:, -1] - f32[:, -2]), dim=1))
        s64 = self.skip64_proj(torch.cat((f64[:, -1], f64[:, -1] - f64[:, -2]), dim=1))

        z_curr = hist_bev[:, -1]
        preds = []
        for k in range(steps):
            h_in = h + self.step_emb[k]
            tok = h_in.flatten(2).transpose(1, 2) + self.pos_emb   # [B, 256, D]
            tok = self.spatial_transformer(tok)
            trans_map = tok.transpose(1, 2).view(B, -1, 16, 16)
            h = self.gru(trans_map, h)
            z_curr = z_curr + self.decode_delta(h, s32, s64)
            preds.append(z_curr)
        return torch.stack(preds, dim=1)  # [B, steps, C, 128, 128]
