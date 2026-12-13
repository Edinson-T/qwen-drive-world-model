# QD metric map v1
"""Scheme A v4: Calibrated Focal+Dice (pos_weight=1.0) + History Axial Velocity Block (1-Fold, patience=3, Fast Stride-2, STRICT VAL-ONLY)."""
import argparse
import itertools
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from bev_world_model_axial import AxialWindowBlock
from eval_wm_rm_e2e import official_loss, selection_report
from train import compose
from train_bev_wm import BEV_BOUNDS, make_base_grid, warp_seq
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool
from train_wote_jepa_128 import JointDataset, build_joint_train_index, jepa_latent_loss
from train_wote_jepa_128_v2 import predict_wm_off
from train_wote_jepa_128_v3 import SemJointDataset, focal_bce_with_logits, soft_dice_loss
from wote_jepa_128 import JointWoTEJEPA128, LatentAxialWM128


class LatentAxialWM128V4(LatentAxialWM128):
    """Adds 1 full-axial interaction block on history fusion state to capture >4.1m/step fast vehicle velocities (100% pure latent)."""
    def __init__(self, dim=128, depth=3, heads=4, n_hist=4, max_steps=5, dropout=0.05, grad_ckpt=False):
        super().__init__(dim=dim, depth=depth, heads=heads, n_hist=n_hist, max_steps=max_steps, dropout=dropout, grad_ckpt=grad_ckpt)
        self.hist_axial = AxialWindowBlock(dim=dim, heads=heads, hw=128, win=16, shift=8, dropout=dropout)

    def forward(self, h_hist, steps=5):
        B, T, D, H, W = h_hist.shape
        fh = self.h_comp(h_hist.reshape(B * T, D, H, W)).view(B, T, -1, H, W)
        diffs = [fh[:, t] - fh[:, t - 1] for t in range(1, T)]
        cat = torch.cat([fh[:, t] for t in range(T)] + diffs, dim=1)
        state = self.h_norm(torch.cat((self.h_d1(cat), self.h_d4(cat), self.h_d8(cat)), dim=1))
        if self.training and self.grad_ckpt:
            state = checkpoint(self.hist_axial, state, use_reentrant=False)
        else:
            state = self.hist_axial(state)

        h_curr = h_hist[:, -1]
        preds = []
        for k in range(steps):
            se = self.step_emb[k : k + 1]
            if self.training and self.grad_ckpt:
                h_curr, state = checkpoint(self._step, h_curr, state, se, use_reentrant=False)
            else:
                h_curr, state = self._step(h_curr, state, se)
            preds.append(h_curr)
        return torch.stack(preds, dim=1)


class JointWoTEJEPA128V4(JointWoTEJEPA128):
    def __init__(self, dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4, grad_ckpt=False, **kwargs):
        super().__init__(dim=dim, wm_depth=wm_depth, wm_heads=wm_heads, rm_layers=rm_layers, rm_heads=rm_heads, grad_ckpt=grad_ckpt, **kwargs)
        self.wm = LatentAxialWM128V4(dim=dim, depth=wm_depth, heads=wm_heads, dropout=0.05, grad_ckpt=grad_ckpt)
        self.sem_probe = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 2, kernel_size=1),
        )


def calibrated_sem_distill_loss(model, h0, h_fut, sem0, sem_f_w, sem_f_val, f_m):
    """Calibrated pos_weight=1.0 Focal(gamma=2) + per-step Soft Dice (no red-lane smearing!)."""
    B, K, C, H, W = h_fut.shape
    log0 = model.sem_probe(h0).float()
    m0 = torch.ones((B, 1, H, W), device=h0.device, dtype=torch.float32)
    y0_dyn = (sem0[:, 0:1] > 0.30).float()
    y0_rd = sem0[:, 1:2]
    assert sem0.size(1) == 3 and sem_f_w.size(2) == 3
    mr0 = (sem0[:, 2:3] > .9999).float()
    l0_dyn = focal_bce_with_logits(log0[:, 0:1], y0_dyn, m0, pos_weight=1.0, gamma=2.0) + soft_dice_loss(log0[:, 0:1], y0_dyn, m0)
    rd0 = F.binary_cross_entropy_with_logits(log0[:, 1:2], y0_rd, reduction="none")
    l0_rd = (rd0 * mr0).sum() / mr0.sum().clamp_min(1.) + soft_dice_loss(log0[:, 1:2], y0_rd, mr0)

    logf = model.sem_probe(h_fut.reshape(B * K, C, H, W)).view(B, K, 2, H, W).float()
    mf = sem_f_val * f_m[:, :, None, None, None]
    yf_dyn = (sem_f_w[:, :, 0:1] > 0.30).float()
    yf_rd = sem_f_w[:, :, 1:2]

    lf_dyn_bce = focal_bce_with_logits(logf[:, :, 0:1], yf_dyn, mf, pos_weight=1.0, gamma=2.0)
    lf_dyn_dice = sum(
        soft_dice_loss(logf[:, k, 0:1], yf_dyn[:, k], mf[:, k]) for k in range(K)
    ) / float(K)
    # Channel 2 went through the same ego transform as the target.
    # Discard bilinear samples that blend in invalid source pixels.
    mrf = mf * (sem_f_w[:, :, 2:3] > .9999).float()
    rdf = F.binary_cross_entropy_with_logits(logf[:, :, 1:2], yf_rd, reduction="none")
    lf_rd_bce = (rdf * mrf).sum() / mrf.sum().clamp_min(1.)
    lf_rd_dice = soft_dice_loss(logf[:, :, 1:2], yf_rd, mrf)

    std = torch.sqrt(h_fut.float().var(dim=(0, 1, 3, 4)) + 1e-4)
    l_var = F.relu(0.5 - std).mean()

    l_sem = 0.25 * (l0_dyn + 0.5 * l0_rd) + 1.5 * (lf_dyn_bce + 1.5 * lf_dyn_dice) + 0.5 * (lf_rd_bce + lf_rd_dice)
    return l_sem, l_var


@torch.no_grad()
def eval_val_single_pass(model, loader, xx, yy, collect_vis=False, device="cuda"):
    """Single merged VAL pass: RM predictions + Precision/Recall/Dice + Unconfounded New-Arrival/Departed metrics."""
    model.eval()
    pl_l, ps_l, rl_l, rs_l, ds_l = [], [], [], [], []
    tp, fp, fn = np.zeros(5), np.zeros(5), np.zeros(5)
    arr_hit, arr_tot = np.zeros(5), np.zeros(5)
    dep_clr, dep_tot = np.zeros(5), np.zeros(5)
    top_scenes = []

    for b_idx, batch in enumerate(loader):
        h_raw, h_tf, poses, _, f_tf, f_m = [x.to(device, non_blocking=True).float() for x in batch[:6]]
        sem0 = batch[9].to(device, non_blocking=True).float() / 255.0
        sem_f = batch[10].to(device, non_blocking=True).float() / 255.0
        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
        sem_f_w, sem_f_val = warp_seq(sem_f, f_tf, xx, yy, fill_ref=None)
        mf = (sem_f_val * f_m[:, :, None, None, None]) > 0.5

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_log, r_log, d, h_fut, h0 = model(h_w, poses, wm_steps=5)
            h_seq = torch.cat((h0.unsqueeze(1), h_fut), dim=1)
            log_seq = model.sem_probe(h_seq.reshape(-1, 128, 128, 128)).view(h_seq.shape[0], 6, 2, 128, 128).float()

        pl_l.append(p_log.float().cpu()); ps_l.append(torch.sigmoid(p_log.float()).cpu().numpy())
        rl_l.append(r_log.float().cpu()); rs_l.append(torch.sigmoid(r_log.float()).cpu().numpy())
        ds_l.append(d.float().cpu().numpy())

        pred = (torch.sigmoid(log_seq[:, 1:, 0:1]) > 0.5) & mf
        gt_f = (sem_f_w[:, :, 0:1] > 0.30) & mf
        gt_0 = (sem0[:, None, 0:1] > 0.30)
        new_arr = gt_f & (~gt_0)
        departed = (~gt_f) & gt_0 & mf
        for k in range(5):
            tp[k] += float((pred[:, k] & gt_f[:, k]).sum().item())
            fp[k] += float((pred[:, k] & (~gt_f[:, k])).sum().item())
            fn[k] += float(((~pred[:, k]) & gt_f[:, k]).sum().item())
            arr_hit[k] += float((pred[:, k] & new_arr[:, k]).sum().item())
            arr_tot[k] += float(new_arr[:, k].sum().item())
            dep_clr[k] += float(((~pred[:, k]) & departed[:, k]).sum().item())
            dep_tot[k] += float(departed[:, k].sum().item())

        if collect_vis and b_idx % 25 == 0:
            full5 = (f_m[:, 4] > 0.5).cpu().numpy()
            for i in range(len(full5)):
                if full5[i]:
                    ms = float(new_arr[i, 3].sum().item())
                    if ms > 150:
                        gt_s = torch.cat((sem0[i:i+1].unsqueeze(1), sem_f_w[i:i+1]), dim=1)[0].cpu().numpy()
                        pr_s = torch.sigmoid(log_seq[i]).cpu().numpy()
                        hn_s = h_seq[i].float().norm(dim=1).cpu().numpy()
                        top_scenes.append((ms, gt_s, hn_s, pr_s))

    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / np.maximum(tp + fn, 1.0)
    dice = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1.0)
    arr_r = arr_hit / np.maximum(arr_tot, 1.0)
    dep_c = dep_clr / np.maximum(dep_tot, 1.0)
    metrics = {"prec": prec, "rec": rec, "dice": dice, "arr_rec": arr_r, "dep_clr": dep_c}
    return (torch.cat(pl_l, 0), np.concatenate(ps_l, 0), torch.cat(rl_l, 0), np.concatenate(rs_l, 0), np.concatenate(ds_l, 0), metrics, top_scenes)


def save_vis(top_scenes, out_png: Path):
    top_scenes.sort(key=lambda x: -x[0])
    chosen = top_scenes[:3]
    def render_sem(rd, dyn, valid):
        rd, dyn = np.rot90(rd, k=1), np.rot90(dyn, k=1)
        rgb = np.full((128, 128, 3), 0.14, dtype=np.float32)
        rgb[rd > 0.45] = [0.72, 0.76, 0.80]
        rgb[np.rot90(valid, k=1) < .9999] = [.38, .36, .42]
        rgb[dyn > 0.45] = [1.0, 0.28, 0.12]
        return rgb
    fig, axes = plt.subplots(len(chosen) * 3, 6, figsize=(15, 2.5 * len(chosen) * 3))
    titles = ["t = 0s (Now)", "t = +1s", "t = +2s", "t = +3s", "t = +4s", "t = +5s"]
    for si, (_, gt_s, hn_s, pr_s) in enumerate(chosen):
        for t in range(6):
            r0, r1, r2 = si * 3, si * 3 + 1, si * 3 + 2
            axes[r0, t].imshow(render_sem(gt_s[t, 1], gt_s[t, 0], gt_s[t, 2]))
            axes[r1, t].imshow(np.rot90(hn_s[t], k=1), cmap="inferno")
            axes[r2, t].imshow(render_sem(pr_s[t, 1], pr_s[t, 0], gt_s[t, 2]))
            for rr in (r0, r1, r2):
                axes[rr, t].scatter([64], [100], c="cyan", s=24, marker="*", edgecolors="k", linewidths=0.4)
                axes[rr, t].set_xticks([]); axes[rr, t].set_yticks([])
            if si == 0:
                axes[r0, t].set_title(titles[t], fontsize=10, fontweight="bold")
        axes[si * 3, 0].set_ylabel(f"V{si+1} QD teacher\nRoad+Cars", fontsize=9, fontweight="bold")
        axes[si * 3 + 1, 0].set_ylabel(f"V{si+1} Pure h\nLatent Norm", fontsize=9, fontweight="bold")
        axes[si * 3 + 2, 0].set_ylabel(f"V{si+1} v4 Pred\nRoad+Cars", fontsize=9, fontweight="bold")
    fig.suptitle("Scheme A v4 (VAL-ONLY): Calibrated Focal+Dice + History Axial Velocity (Forward = UP)", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)
    print(f"Saved VAL 5s dynamic rollout visual -> {out_png}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs/wote_jepa_128_v4_metric_v1"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--jepa-weight", type=float, default=1.0)
    ap.add_argument("--sem-weight", type=float, default=1.5)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    tr_cache = Path("outputs/qd_bev_128/train")
    tr_meta = Path("outputs/navsim_rm_10000/cohort_metadata")
    tr_tokens, tr_drives, tr_fields, tr_scores, tr_poses, tr_comp, tr_total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    tr_comp, tr_total = tr_comp.astype(np.float32), tr_total.astype(np.float32)
    tr_risks = risk_targets(tr_comp, tr_total)

    tr_hr, tr_ht, tr_fr, tr_ft, tr_fm, _ = build_joint_train_index(tr_tokens, tr_meta, tr_cache)
    use_m = tr_fm[:, 0] > 0.5
    uniq_d = sorted(set(tr_drives))
    val_drives = set(uniq_d[::5])
    va_ids = np.flatnonzero(use_m & np.isin(tr_drives, list(val_drives)))
    fit_ids_full = np.flatnonzero(use_m & ~np.isin(tr_drives, list(val_drives)))
    fit_ids = fit_ids_full[::args.stride]
    print(f"[Scheme A v4 | 1-Fold, stride={args.stride}, patience={args.patience}, VAL-ONLY] fit={len(fit_ids)}/{len(fit_ids_full)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives, base={tr_total[va_ids,0].mean()*100:.2f})", flush=True)

    fit_ld = DataLoader(SemJointDataset(tr_cache, tr_hr[fit_ids], tr_ht[fit_ids], tr_poses[fit_ids],
                                        tr_fr[fit_ids], tr_ft[fit_ids], tr_fm[fit_ids],
                                        tr_comp[fit_ids], tr_total[fit_ids], tr_risks[fit_ids]),
                        batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_sem_ld = DataLoader(SemJointDataset(tr_cache, tr_hr[va_ids], tr_ht[va_ids], tr_poses[va_ids],
                                           tr_fr[va_ids], tr_ft[va_ids], tr_fm[va_ids],
                                           tr_comp[va_ids], tr_total[va_ids], tr_risks[va_ids]),
                           batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
    va_off_ld = DataLoader(JointDataset(tr_cache, tr_hr[va_ids], tr_ht[va_ids], tr_poses[va_ids]),
                           batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    yr_fit = torch.as_tensor(tr_risks[fit_ids, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()

    # Auto-detect whether grad_ckpt=False fits in 32GB VRAM for ~30% speedup
    torch.manual_seed(42)
    use_ckpt = False
    try:
        m_test = JointWoTEJEPA128V4(dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4, grad_ckpt=False).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_l, r_l, d_l, hf_l, h0_l = m_test(torch.randn(args.batch, 4, 256, 128, 128, device="cuda"),
                                               torch.randn(args.batch, 16, 8, 3, device="cuda"), wm_steps=5)
            (p_l.mean() + hf_l.mean() + m_test.sem_probe(h0_l).mean()).backward()
        del m_test, p_l, r_l, d_l, hf_l, h0_l
        torch.cuda.empty_cache()
        print("[VRAM Check] grad_ckpt=False FITS! Running fast mode.", flush=True)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        use_ckpt = True
        print("[VRAM Check] OOM without grad_ckpt -> falling back to grad_ckpt=True.", flush=True)

    torch.manual_seed(42)
    model = JointWoTEJEPA128V4(dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4, grad_ckpt=use_ckpt).cuda()
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"JointWoTEJEPA128V4 trainable params: {n_p:.2f}M (sem_probe discarded at inference)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    best_va, best_state, bad, hist_log = 1e9, None, 0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        rm_s, jepa_s, sem_s, n_b = 0.0, 0.0, 0.0, 0
        for h_raw, h_tf, poses, f_raw, f_tf, f_m, yc, yt, yr, sem0, sem_f in fit_ld:
            h_raw, h_tf, poses = h_raw.cuda(non_blocking=True).float(), h_tf.cuda(non_blocking=True).float(), poses.cuda(non_blocking=True).float()
            f_raw, f_tf, f_m = f_raw.cuda(non_blocking=True).float(), f_tf.cuda(non_blocking=True).float(), f_m.cuda(non_blocking=True).float()
            yc, yt, yr = yc.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float(), yr.cuda(non_blocking=True).float()
            sem0 = sem0.cuda(non_blocking=True).float() / 255.0
            sem_f = sem_f.cuda(non_blocking=True).float() / 255.0

            z0 = h_raw[:, -1]
            h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
            f_w, f_val = warp_seq(f_raw, f_tf, xx, yy, fill_ref=None)
            sem_f_w, sem_f_val = warp_seq(sem_f, f_tf, xx, yy, fill_ref=None)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, r_log, d, h_fut, h0 = model(h_w, poses, wm_steps=5)
                h_tgt = model.encode_ema_targets(f_w)
                l_rm = official_loss(p_log, r_log, d, yc, yt, yr, pos_w)
                l_jepa = jepa_latent_loss(h_fut.float(), h_tgt.float(), h0.float(), f_val, f_m)
                l_sem, l_var = calibrated_sem_distill_loss(model, h0, h_fut, sem0, sem_f_w, sem_f_val, f_m)
                loss = l_rm + args.jepa_weight * l_jepa + args.sem_weight * l_sem + 0.1 * l_var
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.update_ema()
            rm_s += float(l_rm.item()); jepa_s += float(l_jepa.item()); sem_s += float(l_sem.item()); n_b += 1
        sched.step()

        vpl, vp, vrl, vr, vd, vm, _ = eval_val_single_pass(model, va_sem_ld, xx, yy, collect_vis=False)
        with torch.no_grad():
            va_rm = float(official_loss(
                vpl, vrl, torch.as_tensor(vd),
                torch.as_tensor(tr_comp[va_ids]), torch.as_tensor(tr_total[va_ids]),
                torch.as_tensor(tr_risks[va_ids]), pos_w.cpu(),
            ).item())
        cs = compose(torch.as_tensor(vp)).numpy()
        bl = 0.5 * (cs - cs[:, :1]) + 0.5 * vd
        arg_pdms = float(tr_total[va_ids][np.arange(len(vp)), bl.argmax(1)].mean()) * 100
        nc_ap = average_precision(tr_risks[va_ids, :, 0], vr[:, :, 0]) or 0.0
        dac_ap = average_precision(tr_risks[va_ids, :, 1], vr[:, :, 1]) or 0.0
        ttc_ap = average_precision(tr_risks[va_ids, :, 2], vr[:, :, 2]) or 0.0
        print(
            f"ep={ep:02d} | tr_rm={rm_s/n_b:.3f} jepa={jepa_s/n_b:.3f} sem={sem_s/n_b:.3f} | va_rm={va_rm:.3f} | "
            f"arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) | AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} | "
            f"Dyn@1,3,5s P={vm['prec'][0]:.2f}/{vm['prec'][2]:.2f}/{vm['prec'][4]:.2f} "
            f"R={vm['rec'][0]:.2f}/{vm['rec'][2]:.2f}/{vm['rec'][4]:.2f} "
            f"Dice={vm['dice'][0]:.2f}/{vm['dice'][2]:.2f}/{vm['dice'][4]:.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        hist_log.append({
            "ep": ep, "tr_rm": rm_s/n_b, "jepa": jepa_s/n_b, "sem": sem_s/n_b, "va_rm": va_rm,
            "arg": arg_pdms, "nc_ap": nc_ap, "dac_ap": dac_ap, "ttc_ap": ttc_ap,
            "prec": vm["prec"].tolist(), "rec": vm["rec"].tolist(), "dice": vm["dice"].tolist(),
            "arr_rec": vm["arr_rec"].tolist(), "dep_clr": vm["dep_clr"].tolist(),
        })
        if va_rm < best_va:
            best_va, bad = va_rm, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.output / "joint_v4_fold0.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stop at ep={ep} (best va_rm={best_va:.3f})", flush=True)
                break

    # STRICT VAL-ONLY FINAL REPORT
    model.load_state_dict(best_state)
    _, vp_on, _, vr_on, vd_on, vm, top_scenes = eval_val_single_pass(model, va_sem_ld, xx, yy, collect_vis=True)
    vp_off, vr_off, vd_off = predict_wm_off(model, va_off_ld)

    vtot, vcomp, vscores, vdrives = tr_total[va_ids], tr_comp[va_ids], tr_scores[va_ids], tr_drives[va_ids]
    from p0_policy import calibrate
    pk_on, pk_off, calibration = calibrate(
        (vp_on, vr_on, vd_on), vtot, vcomp, vdrives, "v4 WM ON", paired=(vp_off, vr_off, vd_off))

    print(f"\n================ [Scheme A v4 | STRICT VAL-ONLY REPORT (n={len(va_ids)}, base={vtot[:,0].mean()*100:.3f})] ================")
    for tag, p_, r_, d_, pk in [("WM OFF (Copy h0)", vp_off, vr_off, vd_off, pk_off), ("WM ON  (Scheme A v4)", vp_on, vr_on, vd_on, pk_on)]:
        cs = compose(torch.as_tensor(p_)).numpy()
        bl = 0.5 * (cs - cs[:, :1]) + 0.5 * d_
        r_arg = selection_report(vscores, vdrives, tr_fields, bl.argmax(1))
        r_cal = selection_report(vscores, vdrives, tr_fields, pk)
        nc_ap = average_precision(tr_risks[va_ids, :, 0], r_[:, :, 0])
        dac_ap = average_precision(tr_risks[va_ids, :, 1], r_[:, :, 1])
        ttc_ap = average_precision(tr_risks[va_ids, :, 2], r_[:, :, 2])
        print(f"  {tag:20s} | arg={r_arg['pdms']*100:.3f} (Δ={r_arg['delta_vs_qd']['delta']*100:+.3f}) | "
              f"cal={r_cal['pdms']*100:.3f} (Δ={r_cal['delta_vs_qd']['delta']*100:+.3f}) | "
              f"AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f}")
    print("  Precision @1..5s:", [round(float(x), 3) for x in vm["prec"]])
    print("  Recall    @1..5s:", [round(float(x), 3) for x in vm["rec"]])
    print("  Dice      @1..5s:", [round(float(x), 3) for x in vm["dice"]])
    print("  New-Arrival Recall  @1..5s (Static=0):", [round(float(x), 3) for x in vm["arr_rec"]])
    print("  Departed Clearance  @1..5s (Static=0):", [round(float(x), 3) for x in vm["dep_clr"]])

    (args.output / "val_report.json").write_text(json.dumps({
        "rule": calibration["all_val_fit"]["rule"], "p0": calibration, "best_va_rm": best_va,
        "metrics": {k: v.tolist() for k, v in vm.items()},
        "history": hist_log,
    }, indent=2))
    save_vis(top_scenes, args.output / "val_5s_dyn_rollout.png")


if __name__ == "__main__":
    main()
