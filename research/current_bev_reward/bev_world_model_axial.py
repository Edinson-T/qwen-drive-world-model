"""Native 128x128 Axial-Window Pure-Latent BEV World Model (zero downsampling, zero explicit flow)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class SDPA1D(nn.Module):
    """Multi-head self-attention via PyTorch Flash/SDPA on [N, L, D]."""
    def __init__(self, dim, heads=4, dropout=0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        N, L, D = x.shape
        qkv = self.qkv(x).view(N, L, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp)
        return self.proj(out.transpose(1, 2).reshape(N, L, D))


class AxialWindowBlock(nn.Module):
    """Native 128x128 block: Row-Attn (W=128) -> Col-Attn (H=128) -> Shifted 16x16 Win-Attn -> DW-FFN."""
    def __init__(self, dim=128, heads=4, hw=128, win=16, shift=0, dropout=0.05):
        super().__init__()
        self.hw = hw
        self.win = win
        self.shift = shift

        self.norm_row = nn.LayerNorm(dim)
        self.pos_row = nn.Parameter(torch.randn(1, hw, dim) * 0.02)
        self.attn_row = SDPA1D(dim, heads, dropout)

        self.norm_col = nn.LayerNorm(dim)
        self.pos_col = nn.Parameter(torch.randn(1, hw, dim) * 0.02)
        self.attn_col = SDPA1D(dim, heads, dropout)

        self.norm_win = nn.LayerNorm(dim)
        self.pos_win = nn.Parameter(torch.randn(1, win * win, dim) * 0.02)
        self.attn_win = SDPA1D(dim, heads, dropout)

        # Spatial-aware FFN at full 128x128
        self.norm_ffn = nn.GroupNorm(8, dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1, bias=False),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1),
        )

    def forward(self, x):
        # x: [B, C, H, W] with H = W = 128
        B, C, H, W = x.shape

        # 1) Row Attention along W (forward/backward x-axis, full 65.5m)
        t = x.permute(0, 2, 3, 1).reshape(B * H, W, C)
        t = self.attn_row(self.norm_row(t) + self.pos_row)
        x = x + t.view(B, H, W, C).permute(0, 3, 1, 2)

        # 2) Col Attention along H (left/right y-axis, full 65.5m)
        t = x.permute(0, 3, 2, 1).reshape(B * W, H, C)
        t = self.attn_col(self.norm_col(t) + self.pos_col)
        x = x + t.view(B, W, H, C).permute(0, 3, 2, 1)

        # 3) Shifted 16x16 Window Attention (8.2m x 8.2m local 2D neighborhood at 0.512m/cell)
        xs = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(2, 3)) if self.shift > 0 else x
        nw = H // self.win
        t = xs.view(B, C, nw, self.win, nw, self.win).permute(0, 2, 4, 3, 5, 1).reshape(B * nw * nw, self.win * self.win, C)
        t = self.attn_win(self.norm_win(t) + self.pos_win)
        out = t.view(B, nw, nw, self.win, self.win, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)
        if self.shift > 0:
            out = torch.roll(out, shifts=(self.shift, self.shift), dims=(2, 3))
        x = x + out

        # 4) Depthwise-conv FFN
        x = x + self.ffn(self.norm_ffn(x))
        return x


class Axial128BEVWorldModel(nn.Module):
    """
    100% Pure-Latent, Native 128x128 (0.512 m/cell) Autoregressive BEV World Model.
    Input:  hist_bev [B, 4, 256, 128, 128] at t=(-1.5, -1.0, -0.5, 0.0) warped to t=0 ego frame.
    Output: pred_fut [B, K, 256, 128, 128] at t=(+1, ..., +K)s (K=4 NAVSIM, K=5 Waymo RFS).
    """
    def __init__(self, in_channels=256, dim=128, depth=4, heads=4, n_hist=4,
                 max_steps=5, dropout=0.05, grad_ckpt=True):
        super().__init__()
        self.dim = dim
        self.n_hist = n_hist
        self.max_steps = max_steps
        self.grad_ckpt = grad_ckpt

        # Native 128x128 channel projection (ZERO spatial downsampling)
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, dim, 1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(inplace=True),
        )
        # History temporal fusion at full 128x128: compress each frame to dim//2 + temporal diffs
        hd = dim // 2
        self.hist_compress = nn.Conv2d(dim, hd, 1, bias=False)
        self.hist_fuse = nn.Sequential(
            nn.Conv2d(hd * (2 * n_hist - 1), dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.SiLU(inplace=True),
        )

        # Autoregressive step fusion & shared-weight Native-128x128 Axial-Window Transformer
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

        # Pure-latent gated state update at 128x128
        self.state_gate = nn.Conv2d(dim * 2, dim, 3, padding=1)
        self.out_norm = nn.GroupNorm(8, dim)
        self.out_proj = nn.Conv2d(dim, in_channels, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _step_core(self, z_curr, state, step_e):
        e_curr = self.in_proj(z_curr)
        x = self.step_fuse(torch.cat((e_curr, state), dim=1)) + step_e
        for blk in self.blocks:
            x = blk(x)
        g = torch.sigmoid(self.state_gate(torch.cat((x, state), dim=1)))
        new_state = (1.0 - g) * state + g * x
        delta = self.out_proj(F.silu(self.out_norm(new_state)))
        return z_curr + delta, new_state

    def forward(self, hist_bev, steps=5):
        B, T, C, H, W = hist_bev.shape
        assert T == self.n_hist and H == 128 and W == 128 and steps <= self.max_steps

        # Encode all 4 synced history frames at full 128x128
        f = self.in_proj(hist_bev.reshape(B * T, C, H, W))
        fh = self.hist_compress(f).view(B, T, -1, H, W)
        diffs = [fh[:, t] - fh[:, t - 1] for t in range(1, T)]
        state = self.hist_fuse(torch.cat([fh[:, t] for t in range(T)] + diffs, dim=1))

        z_curr = hist_bev[:, -1]
        preds = []
        for k in range(steps):
            se = self.step_emb[k : k + 1]
            if self.training and self.grad_ckpt:
                z_curr, state = checkpoint(self._step_core, z_curr, state, se, use_reentrant=False)
            else:
                z_curr, state = self._step_core(z_curr, state, se)
            preds.append(z_curr)
        return torch.stack(preds, dim=1)  # [B, steps, 256, 128, 128]
