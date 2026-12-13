"""Train & verify Native 128x128 Axial-Window Pure-Latent BEV World Model (Pass Gate before RM)."""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bev_world_model_axial import Axial128BEVWorldModel
from eval_wm_rm_e2e import visualize_wm_rollout
from train_bev_wm import BEV_BOUNDS, WMDataset, build_wm_sequences, make_base_grid, warp_seq


def sharp_latent_loss(pred, target, z0, valid_mask, step_mask, motion_boost=4.0):
    """
    100% Pure-Latent Sharpness Loss (zero explicit flow, zero perception heads):
      1) Motion-weighted SmoothL1 + Cosine on valid FOV pixels
      2) L2-Norm Vehicle Peak Energy Loss (forbids fading moving car peaks to fog!)
      3) Native 128x128 Spatial Gradient Loss (forbids spatial blurring!)
    """
    m = valid_mask * step_mask[:, :, None, None, None]  # [B, K, 1, H, W]
    denom = m.sum().clamp_min(1.0)

    with torch.no_grad():
        diff0 = (target - z0.unsqueeze(1)).abs().mean(dim=2, keepdim=True)
        mean_diff = (diff0 * m).sum() / denom
        gt_norm = torch.linalg.vector_norm(target, dim=2, keepdim=True)
        norm_scale = ((gt_norm * m).sum() / denom).clamp_min(1e-3)
        # Boost both moving pixels AND high-energy vehicle peaks
        peak_boost = (gt_norm / norm_scale - 1.0).clamp(0.0, 3.0)
        weight = 1.0 + motion_boost * (diff0 / mean_diff.clamp_min(1e-4)).clamp(0.0, 5.0) + 1.5 * peak_boost

    w = m * weight
    w_denom = w.sum().clamp_min(1.0)

    l1_map = F.smooth_l1_loss(pred, target, beta=0.1, reduction="none").mean(dim=2, keepdim=True)
    cos_map = 1.0 - F.cosine_similarity(pred, target, dim=2, eps=1e-6).unsqueeze(2)
    loss_l1 = (l1_map * w).sum() / w_denom
    loss_cos = (cos_map * w).sum() / w_denom

    # Vehicle peak energy preservation (relative L2-norm SmoothL1)
    pred_norm = torch.linalg.vector_norm(pred, dim=2, keepdim=True)
    norm_err = F.smooth_l1_loss(pred_norm / norm_scale, gt_norm / norm_scale, beta=0.1, reduction="none")
    loss_norm = (norm_err * w).sum() / w_denom

    # Spatial gradient sharpness along W (x) and H (y)
    mx = m[..., :, 1:] * m[..., :, :-1]
    my = m[..., 1:, :] * m[..., :-1, :]
    gx_p, gx_t = pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1]
    gy_p, gy_t = pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :]
    wx = mx * weight[..., :, 1:]
    wy = my * weight[..., 1:, :]
    loss_gx = (F.smooth_l1_loss(gx_p, gx_t, beta=0.1, reduction="none").mean(dim=2, keepdim=True) * wx).sum() / wx.sum().clamp_min(1.0)
    loss_gy = (F.smooth_l1_loss(gy_p, gy_t, beta=0.1, reduction="none").mean(dim=2, keepdim=True) * wy).sum() / wy.sum().clamp_min(1.0)
    loss_grad = 0.5 * (loss_gx + loss_gy)

    total = loss_l1 + 0.5 * loss_cos + 0.6 * loss_norm + 0.5 * loss_grad
    return total, float(loss_l1.item()), float(loss_norm.item()), float(loss_grad.item())


@torch.no_grad()
def evaluate_wm_sharp(model, loader, xx, yy, device="cuda"):
    model.eval()
    K = 5
    # [wm_all_l1, st_all_l1, wm_mov_l1, st_mov_l1, wm_mov_cos, st_mov_cos, wm_peak_err, st_peak_err, count]
    stats = np.zeros((K, 9), dtype=np.float64)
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
        loss, _, _, _ = sharp_latent_loss(pred, f_w, z0, f_val, f_m)
        val_loss_sum += float(loss.item())
        n_b += 1

        for k in range(K):
            mk = f_m[:, k] > 0.5
            if not mk.any():
                continue
            pk, tk, z0k = pred[mk, k], f_w[mk, k], z0[mk]
            vk = f_val[mk, k, 0] > 0.5

            l1_p = (pk - tk).abs().mean(1)
            cos_p = F.cosine_similarity(pk, tk, dim=1, eps=1e-6)
            l1_s = (z0k - tk).abs().mean(1)
            cos_s = F.cosine_similarity(z0k, tk, dim=1, eps=1e-6)
            np_k = torch.linalg.vector_norm(pk, dim=1)
            nt_k = torch.linalg.vector_norm(tk, dim=1)
            ns_k = torch.linalg.vector_norm(z0k, dim=1)

            for b in range(pk.shape[0]):
                vb = vk[b]
                if vb.sum() < 100:
                    continue
                thr_m = torch.quantile(l1_s[b][vb], 0.90)
                mov = vb & (l1_s[b] >= thr_m)
                # Peak vehicle pixels (top 5% future L2 norm)
                thr_p = torch.quantile(nt_k[b][vb], 0.95)
                peak = vb & (nt_k[b] >= thr_p)
                stats[k, 0] += float(l1_p[b][vb].mean().item())
                stats[k, 1] += float(l1_s[b][vb].mean().item())
                stats[k, 2] += float(l1_p[b][mov].mean().item())
                stats[k, 3] += float(l1_s[b][mov].mean().item())
                stats[k, 4] += float(cos_p[b][mov].mean().item())
                stats[k, 5] += float(cos_s[b][mov].mean().item())
                stats[k, 6] += float((np_k[b][peak] - nt_k[b][peak]).abs().mean().item())
                stats[k, 7] += float((ns_k[b][peak] - nt_k[b][peak]).abs().mean().item())
                stats[k, 8] += 1.0

    res = {}
    for k in range(K):
        cnt = max(stats[k, 8], 1.0)
        res[f"t+{k+1}s"] = {
            "n": int(stats[k, 8]),
            "wm_all_l1": stats[k, 0] / cnt, "st_all_l1": stats[k, 1] / cnt,
            "wm_mov_l1": stats[k, 2] / cnt, "st_mov_l1": stats[k, 3] / cnt,
            "wm_mov_cos": stats[k, 4] / cnt, "st_mov_cos": stats[k, 5] / cnt,
            "wm_peak_err": stats[k, 6] / cnt, "st_peak_err": stats[k, 7] / cnt,
        }
    return val_loss_sum / max(n_b, 1), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs/bev_wm_axial128_v2"))
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    tr_cache, te_cache = Path("outputs/qd_bev_128/train"), Path("outputs/qd_bev_128/test")
    tr_meta, te_meta = Path("outputs/navsim_rm_10000/cohort_metadata"), Path("outputs/navsim_navtest_current_bev/cohort_metadata")
    tr_pack = build_wm_sequences(tr_meta, tr_cache, require_all_hist=False)
    te_pack = build_wm_sequences(te_meta, te_cache, require_all_hist=True)

    uniq_d = sorted(set(tr_pack["drives"]))
    val_drives = set(uniq_d[::5])
    va_ids = np.flatnonzero(np.isin(tr_pack["drives"], list(val_drives)))
    fit_ids = np.flatnonzero(~np.isin(tr_pack["drives"], list(val_drives)))
    te_ids = np.flatnonzero(te_pack["fut_mask"].sum(1) == 5)
    print(f"[Axial-128 WM] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives), navtest_5s={len(te_ids)}", flush=True)

    fit_ld = DataLoader(WMDataset(tr_cache, tr_pack, fit_ids), batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(WMDataset(tr_cache, tr_pack, va_ids), batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(WMDataset(te_cache, te_pack, te_ids), batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    torch.manual_seed(42)
    model = Axial128BEVWorldModel(dim=args.dim, depth=args.depth, heads=args.heads, grad_ckpt=True).cuda()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Axial128BEVWorldModel (D={args.dim}, L={args.depth}, H={args.heads}) params: {n_params:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    history = []
    best_va, best_state, bad = 1e9, None, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_sum, n_b = 0.0, 0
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
                loss, _, _, _ = sharp_latent_loss(pred.float(), f_w, z0, f_val, f_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item())
            n_b += 1
        sched.step()

        va_loss, va_res = evaluate_wm_sharp(model, va_ld, xx, yy)
        m1, m3, m5 = va_res["t+1s"], va_res["t+3s"], va_res["t+5s"]
        print(
            f"ep={ep:02d} | tr={tr_sum/n_b:.4f} va={va_loss:.4f} | "
            f"mov_cos 1s:{m1['wm_mov_cos']:.3f} 3s:{m3['wm_mov_cos']:.3f} 5s:{m5['wm_mov_cos']:.3f} | "
            f"peak_err 1s:{m1['wm_peak_err']:.2f}(st {m1['st_peak_err']:.2f}) 3s:{m3['wm_peak_err']:.2f}(st {m3['st_peak_err']:.2f}) "
            f"({time.time()-t0:.1f}s)",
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

    model.load_state_dict(best_state)
    te_loss, te_res = evaluate_wm_sharp(model, te_ld, xx, yy)
    print(f"\n================ [NAVTEST 5s AXIAL-128 PURE-LATENT WM REPORT (n={len(te_ids)})] ================")
    print(f"{'Step':>6} | {'WM_AllL1':>8} {'St_AllL1':>8} | {'WM_MovL1':>8} {'St_MovL1':>8} | {'WM_MovCos':>9} {'St_MovCos':>9} | {'WM_PeakE':>8} {'St_PeakE':>8}")
    for k in range(1, 6):
        r = te_res[f"t+{k}s"]
        print(f"  t+{k}s | {r['wm_all_l1']:8.4f} {r['st_all_l1']:8.4f} | {r['wm_mov_l1']:8.4f} {r['st_mov_l1']:8.4f} | "
              f"{r['wm_mov_cos']:9.4f} {r['st_mov_cos']:9.4f} | {r['wm_peak_err']:8.3f} {r['st_peak_err']:8.3f}")
    (args.output / "wm_report.json").write_text(json.dumps({"navtest_loss": te_loss, "navtest": te_res, "history": history}, indent=2))

    # Plot curves + SAME 3 navtest rollout visual for direct comparison against v1!
    eps = [h["ep"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(eps, [h["tr"] for h in history], "o-", label="train_loss")
    ax[0].plot(eps, [h["va"] for h in history], "s-", label="val_loss")
    ax[0].set_title("Native 128x128 Axial-Window WM Loss"); ax[0].grid(True, alpha=0.3); ax[0].legend()
    for s in ("t+1s", "t+3s", "t+5s"):
        ax[1].plot(eps, [h["va_res"][s]["wm_mov_cos"] for h in history], "o-", label=f"WM {s}")
    ax[1].set_title("Val Moving-Vehicle Cosine Sim"); ax[1].grid(True, alpha=0.3); ax[1].legend()
    fig.tight_layout(); fig.savefig(args.output / "wm_curves.png", dpi=150); plt.close(fig)

    visualize_wm_rollout(model, te_meta, te_cache, args.output / "wm_rollout_visual.png", xx, yy)


if __name__ == "__main__":
    main()
