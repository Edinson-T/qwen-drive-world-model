"""Phase 2A: Train & verify 5s autoregressive Pure-Latent BEV World Model (zero new export)."""
import argparse
import json
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pyquaternion import Quaternion
from torch.utils.data import DataLoader, Dataset


BEV_BOUNDS = (-14.336, 51.2, -32.768, 32.768)
HIST_OFFSETS = (-3, -2, -1, 0)       # -1.5, -1.0, -0.5, 0.0s at 2 Hz
FUT_OFFSETS = (2, 4, 6, 8, 10)       # +1, +2, +3, +4, +5s at 2 Hz


def rel_transform(fr0, frk):
    """Map t=0 ego coords (x0, y0) -> t+k ego coords (xk, yk)."""
    p0 = np.asarray(fr0["ego2global_translation"][:2], dtype=np.float64)
    y0 = Quaternion(*fr0["ego2global_rotation"]).yaw_pitch_roll[0]
    pk = np.asarray(frk["ego2global_translation"][:2], dtype=np.float64)
    yk = Quaternion(*frk["ego2global_rotation"]).yaw_pitch_roll[0]
    dpsi = y0 - yk
    ck, sk = np.cos(yk), np.sin(yk)
    dp = p0 - pk
    return [np.cos(dpsi), np.sin(dpsi), ck * dp[0] + sk * dp[1], -sk * dp[0] + ck * dp[1]]


def build_wm_sequences(meta_dir: Path, cache_dir: Path, require_all_hist=False):
    """Build all sequences with at least t=+1s future; mask missing further steps cleanly."""
    row_map = json.loads((cache_dir / "qd_dense_index.json").read_text())
    hist_rows, hist_tf, fut_rows, fut_tf, fut_mask, drives = [], [], [], [], [], []
    for p in sorted(meta_dir.glob("*.pkl")):
        drive = p.stem.rsplit("_", 2)[0]
        log = pickle.load(p.open("rb"))
        for i, fr0 in enumerate(log):
            tok0 = fr0["token"]
            if tok0 not in row_map:
                continue
            # Must have at least +1s future to supervise
            if i + FUT_OFFSETS[0] >= len(log) or log[i + FUT_OFFSETS[0]]["token"] not in row_map:
                continue

            # History (-1.5, -1.0, -0.5, 0.0): pad earliest missing frame with earliest available
            avail_hist = []
            all_h = True
            for d in HIST_OFFSETS:
                j = i + d
                if 0 <= j < len(log) and log[j]["token"] in row_map:
                    avail_hist.append((row_map[log[j]["token"]], rel_transform(fr0, log[j])))
                else:
                    avail_hist.append(None)
                    all_h = False
            if require_all_hist and not all_h:
                continue
            # Back-fill missing earliest history entries with first valid frame
            first_valid = next(x for x in avail_hist if x is not None)
            h_r, h_t = [], []
            for x in avail_hist:
                r, t = first_valid if x is None else x
                h_r.append(r)
                h_t.append(t)

            # Future (+1, +2, +3, +4, +5s): step-wise valid mask
            f_r, f_t, f_m = [], [], []
            for d in FUT_OFFSETS:
                j = i + d
                if j < len(log) and log[j]["token"] in row_map:
                    f_r.append(row_map[log[j]["token"]])
                    f_t.append(rel_transform(fr0, log[j]))
                    f_m.append(1.0)
                else:
                    f_r.append(row_map[tok0])
                    f_t.append([1.0, 0.0, 0.0, 0.0])
                    f_m.append(0.0)

            hist_rows.append(h_r)
            hist_tf.append(h_t)
            fut_rows.append(f_r)
            fut_tf.append(f_t)
            fut_mask.append(f_m)
            drives.append(drive)

    return dict(
        hist_rows=np.asarray(hist_rows, dtype=np.int64),
        hist_tf=np.asarray(hist_tf, dtype=np.float32),
        fut_rows=np.asarray(fut_rows, dtype=np.int64),
        fut_tf=np.asarray(fut_tf, dtype=np.float32),
        fut_mask=np.asarray(fut_mask, dtype=np.float32),
        drives=np.asarray(drives),
    )


def make_base_grid(h=128, w=128, bounds=BEV_BOUNDS, device="cuda"):
    x0, x1, y0, y1 = bounds
    dx, dy = (x1 - x0) / w, (y1 - y0) / h
    xs = torch.linspace(x0 + dx / 2, x1 - dx / 2, w, device=device)
    ys = torch.linspace(y0 + dy / 2, y1 - dy / 2, h, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return xx, yy


def warp_seq(frames, rel_tf, xx, yy, fill_ref=None, bounds=BEV_BOUNDS):
    """frames: [B, T, C, H, W], rel_tf: [B, T, 4] -> (warped, valid_mask [B, T, 1, H, W])."""
    x0, x1, y0, y1 = bounds
    B, T, C, H, W = frames.shape
    c = rel_tf[..., 0].view(B * T, 1, 1)
    s = rel_tf[..., 1].view(B * T, 1, 1)
    tx = rel_tf[..., 2].view(B * T, 1, 1)
    ty = rel_tf[..., 3].view(B * T, 1, 1)
    xk = c * xx.unsqueeze(0) - s * yy.unsqueeze(0) + tx
    yk = s * xx.unsqueeze(0) + c * yy.unsqueeze(0) + ty
    u = 2.0 * (xk - x0) / (x1 - x0) - 1.0
    v = 2.0 * (yk - y0) / (y1 - y0) - 1.0
    grid = torch.stack((u, v), dim=-1).to(frames.dtype)
    warped = F.grid_sample(
        frames.reshape(B * T, C, H, W), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    ).view(B, T, C, H, W)
    valid = ((u >= -1.0) & (u <= 1.0) & (v >= -1.0) & (v <= 1.0)).view(B, T, 1, H, W).to(frames.dtype)
    if fill_ref is not None:
        warped = warped * valid + fill_ref.unsqueeze(1) * (1.0 - valid)
    return warped, valid


class WMDataset(Dataset):
    def __init__(self, cache_dir: Path, pack, ids):
        self.path = str(cache_dir / "qd_dense.npy")
        self.mmap = None
        self.hr = pack["hist_rows"][ids]
        self.ht = pack["hist_tf"][ids]
        self.fr = pack["fut_rows"][ids]
        self.ft = pack["fut_tf"][ids]
        self.fm = pack["fut_mask"][ids]

    def __len__(self):
        return len(self.hr)

    def __getitem__(self, i):
        if self.mmap is None:
            self.mmap = np.load(self.path, mmap_mode="r")
        h_bev = np.stack([np.array(self.mmap[r], dtype=np.float16) for r in self.hr[i]], axis=0)
        f_bev = np.stack([np.array(self.mmap[r], dtype=np.float16) for r in self.fr[i]], axis=0)
        return h_bev, self.ht[i], f_bev, self.ft[i], self.fm[i]


def wm_loss(pred, target, z0, valid_mask, step_mask, motion_boost=4.0):
    """
    pred/target: [B, K, C, H, W] (float32)
    valid_mask:  [B, K, 1, H, W] (1 inside future FOV, 0 outside)
    step_mask:   [B, K]          (1 if future step exists)
    """
    m = valid_mask * step_mask[:, :, None, None, None]  # [B, K, 1, H, W]
    denom = m.sum().clamp_min(1.0)

    # Motion-weighted map: emphasize pixels where future != z0 (moving vehicles!)
    with torch.no_grad():
        diff0 = (target - z0.unsqueeze(1)).abs().mean(dim=2, keepdim=True)  # [B, K, 1, H, W]
        mean_diff = (diff0 * m).sum() / denom
        weight = 1.0 + motion_boost * (diff0 / mean_diff.clamp_min(1e-4)).clamp(0.0, 5.0)
    w = m * weight
    w_denom = w.sum().clamp_min(1.0)

    l1_map = F.smooth_l1_loss(pred, target, beta=0.1, reduction="none").mean(dim=2, keepdim=True)
    cos_map = 1.0 - F.cosine_similarity(pred, target, dim=2, eps=1e-6).unsqueeze(2)
    loss_l1 = (l1_map * w).sum() / w_denom
    loss_cos = (cos_map * w).sum() / w_denom
    return loss_l1 + 0.5 * loss_cos, float(loss_l1.item()), float(loss_cos.item())


@torch.no_grad()
def evaluate_wm(model, loader, xx, yy, device="cuda"):
    model.eval()
    K = 5
    # Accumulators per horizon step: [all_l1, all_cos, mov_l1, mov_cos, static_all_l1, static_mov_l1, static_mov_cos, count]
    stats = np.zeros((K, 8), dtype=np.float64)
    val_loss_sum, n_b = 0.0, 0

    for h_raw, h_tf, f_raw, f_tf, f_m in loader:
        h_raw = h_raw.to(device, non_blocking=True).float()
        h_tf = h_tf.to(device, non_blocking=True).float()
        f_raw = f_raw.to(device, non_blocking=True).float()
        f_tf = f_tf.to(device, non_blocking=True).float()
        f_m = f_m.to(device, non_blocking=True).float()

        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
        f_w, f_val = warp_seq(f_raw, f_tf, xx, yy, fill_ref=None)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(h_w, steps=K)
        pred = pred.float()
        loss, _, _ = wm_loss(pred, f_w, z0, f_val, f_m)
        val_loss_sum += float(loss.item())
        n_b += 1

        for k in range(K):
            mk = f_m[:, k] > 0.5
            if not mk.any():
                continue
            pk = pred[mk, k]
            tk = f_w[mk, k]
            z0k = z0[mk]
            vk = f_val[mk, k, 0] > 0.5  # [n, H, W]

            l1_p = (pk - tk).abs().mean(1)
            cos_p = F.cosine_similarity(pk, tk, dim=1, eps=1e-6)
            l1_s = (z0k - tk).abs().mean(1)
            cos_s = F.cosine_similarity(z0k, tk, dim=1, eps=1e-6)

            # Top-10% highest-motion valid pixels = moving vehicles!
            for b in range(pk.shape[0]):
                vb = vk[b]
                if vb.sum() < 100:
                    continue
                d0 = l1_s[b][vb]
                thr = torch.quantile(d0, 0.90)
                mov = vb & (l1_s[b] >= thr)
                stats[k, 0] += float(l1_p[b][vb].mean().item())
                stats[k, 1] += float(cos_p[b][vb].mean().item())
                stats[k, 2] += float(l1_p[b][mov].mean().item())
                stats[k, 3] += float(cos_p[b][mov].mean().item())
                stats[k, 4] += float(l1_s[b][vb].mean().item())
                stats[k, 5] += float(l1_s[b][mov].mean().item())
                stats[k, 6] += float(cos_s[b][mov].mean().item())
                stats[k, 7] += 1.0

    res = {}
    for k in range(K):
        cnt = max(stats[k, 7], 1.0)
        res[f"t+{k+1}s"] = {
            "n": int(stats[k, 7]),
            "wm_all_l1": stats[k, 0] / cnt,
            "static_all_l1": stats[k, 4] / cnt,
            "wm_all_cos": stats[k, 1] / cnt,
            "wm_mov_l1": stats[k, 2] / cnt,
            "static_mov_l1": stats[k, 5] / cnt,
            "wm_mov_cos": stats[k, 3] / cnt,
            "static_mov_cos": stats[k, 6] / cnt,
        }
    return val_loss_sum / max(n_b, 1), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs/bev_wm_proto_5s"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    tr_cache = Path("outputs/qd_bev_128/train")
    te_cache = Path("outputs/qd_bev_128/test")
    tr_pack = build_wm_sequences(Path("outputs/navsim_rm_10000/cohort_metadata"), tr_cache, require_all_hist=False)
    te_pack = build_wm_sequences(Path("outputs/navsim_navtest_current_bev/cohort_metadata"), te_cache, require_all_hist=True)

    uniq_d = sorted(set(tr_pack["drives"]))
    val_drives = set(uniq_d[::5])
    va_ids = np.flatnonzero(np.isin(tr_pack["drives"], list(val_drives)))
    fit_ids = np.flatnonzero(~np.isin(tr_pack["drives"], list(val_drives)))
    # Eval WM on navtest complete 5s sequences (1,139) for apples-to-apples 1..5s report
    te_ids = np.flatnonzero(te_pack["fut_mask"].sum(1) == 5)
    print(f"WM Train Fold 0: fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives)", flush=True)
    print(f"WM Train step counts (fit): {tr_pack['fut_mask'][fit_ids].sum(0).astype(int).tolist()}", flush=True)
    print(f"WM Navtest complete 5s eval: {len(te_ids)} sequences", flush=True)

    fit_ld = DataLoader(WMDataset(tr_cache, tr_pack, fit_ids), batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(WMDataset(tr_cache, tr_pack, va_ids), batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(WMDataset(te_cache, te_pack, te_ids), batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    torch.manual_seed(42)
    from bev_world_model import PureLatentBEVWorldModel
    model = PureLatentBEVWorldModel().cuda()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"PureLatentBEVWorldModel params: {n_params:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    history = []
    best_va, best_state, bad = 1e9, None, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_sum, l1_sum, cos_sum, n_b = 0.0, 0.0, 0.0, 0
        for h_raw, h_tf, f_raw, f_tf, f_m in fit_ld:
            h_raw = h_raw.cuda(non_blocking=True).float()
            h_tf = h_tf.cuda(non_blocking=True).float()
            f_raw = f_raw.cuda(non_blocking=True).float()
            f_tf = f_tf.cuda(non_blocking=True).float()
            f_m = f_m.cuda(non_blocking=True).float()

            z0 = h_raw[:, -1]
            h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
            f_w, f_val = warp_seq(f_raw, f_tf, xx, yy, fill_ref=None)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(h_w, steps=5)
                loss, l1_v, cos_v = wm_loss(pred.float(), f_w, z0, f_val, f_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item())
            l1_sum += l1_v
            cos_sum += cos_v
            n_b += 1
        sched.step()

        va_loss, va_res = evaluate_wm(model, va_ld, xx, yy)
        m1, m3, m5 = va_res["t+1s"], va_res["t+3s"], va_res["t+5s"]
        print(
            f"ep={ep:02d} | tr={tr_sum/n_b:.4f} va={va_loss:.4f} | "
            f"mov_cos t+1s:{m1['wm_mov_cos']:.3f}(st {m1['static_mov_cos']:.3f}) "
            f"t+3s:{m3['wm_mov_cos']:.3f}(st {m3['static_mov_cos']:.3f}) "
            f"t+5s:{m5['wm_mov_cos']:.3f}(st {m5['static_mov_cos']:.3f}) | "
            f"mov_L1 t+1s:{m1['wm_mov_l1']:.3f}(st {m1['static_mov_l1']:.3f}) ({time.time()-t0:.1f}s)",
            flush=True,
        )
        history.append({"ep": ep, "tr": tr_sum / n_b, "va": va_loss, "va_res": va_res})
        if va_loss < best_va:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.output / "wm_fold0.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stop at ep={ep} (best va={best_va:.4f})", flush=True)
                break

    # Final unseen navtest 5s evaluation
    model.load_state_dict(best_state)
    te_loss, te_res = evaluate_wm(model, te_ld, xx, yy)
    print(f"\n================ [NAVTEST 5s PURE-LATENT WM REPORT (n={len(te_ids)})] ================")
    print(f"{'Step':>6} | {'WM_All_L1':>9} {'St_All_L1':>9} | {'WM_Mov_L1':>9} {'St_Mov_L1':>9} | {'WM_Mov_Cos':>10} {'St_Mov_Cos':>10}")
    for k in range(1, 6):
        r = te_res[f"t+{k}s"]
        print(f"  t+{k}s | {r['wm_all_l1']:9.4f} {r['static_all_l1']:9.4f} | "
              f"{r['wm_mov_l1']:9.4f} {r['static_mov_l1']:9.4f} | "
              f"{r['wm_mov_cos']:10.4f} {r['static_mov_cos']:10.4f}")
    (args.output / "wm_report.json").write_text(json.dumps({"navtest_loss": te_loss, "navtest": te_res, "history": history}, indent=2))

    # Plot training curves
    eps = [h["ep"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(eps, [h["tr"] for h in history], "o-", label="train_loss")
    ax[0].plot(eps, [h["va"] for h in history], "s-", label="val_loss")
    ax[0].set_title("5s Pure-Latent BEV World Model Loss")
    ax[0].set_xlabel("Epoch"); ax[0].grid(True, alpha=0.3); ax[0].legend()
    for s in ("t+1s", "t+3s", "t+5s"):
        ax[1].plot(eps, [h["va_res"][s]["wm_mov_cos"] for h in history], "o-", label=f"WM {s}")
    ax[1].axhline(history[0]["va_res"]["t+1s"]["static_mov_cos"], ls="--", c="gray", label="Static z0 (t+1s)")
    ax[1].set_title("Val Moving-Vehicle Latent Cosine Sim")
    ax[1].set_xlabel("Epoch"); ax[1].grid(True, alpha=0.3); ax[1].legend()
    fig.tight_layout(); fig.savefig(args.output / "wm_curves.png", dpi=150)
    print(f"Saved checkpoint & curves to {args.output}", flush=True)


if __name__ == "__main__":
    main()
