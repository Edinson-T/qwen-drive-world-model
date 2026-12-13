# QD metric map v1
"""Scheme A v3: Pure-Latent WoTE/JEPA-128 + Training-Only Frozen-QD Dynamic Vehicle Focal+Dice Distillation (1-Fold, patience=3, STRICT VAL-ONLY)."""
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
from torch.utils.data import DataLoader

from eval_wm_rm_e2e import official_loss, selection_report
from train import compose
from train_bev_wm import BEV_BOUNDS, FUT_OFFSETS, HIST_OFFSETS, make_base_grid, rel_transform, warp_seq
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool
from train_wote_jepa_128 import JointDataset, build_joint_train_index, jepa_latent_loss, predict_joint
from train_wote_jepa_128_v2 import predict_wm_off
from wote_jepa_128 import JointWoTEJEPA128


class SemJointDataset(JointDataset):
    """Wraps JointDataset to also return frozen-QD pseudo-masks [3, 128, 128] uint8 (dynamic agents, road, road validity)."""
    def __init__(self, cache_dir: Path, *args, **kwargs):
        super().__init__(cache_dir, *args, **kwargs)
        self.sem_path = str(cache_dir / "qd_pseudo_sem_metric_v1.npy")
        self.sem_mmap = None

    def __getitem__(self, i):
        base = super().__getitem__(i)
        if self.sem_mmap is None:
            self.sem_mmap = np.load(self.sem_path, mmap_mode="r")
        sem0 = np.array(self.sem_mmap[self.hr[i][-1]], dtype=np.uint8)
        if self.fr is None:
            return (*base, sem0)
        sem_f = np.stack([np.array(self.sem_mmap[r], dtype=np.uint8) for r in self.fr[i]], axis=0)
        return (*base, sem0, sem_f)


class JointWoTEJEPA128V3(JointWoTEJEPA128):
    """Training-only 3x3->1x1 semantic distillation probe (100% discarded at inference -> pure latent RM)."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sem_probe = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 2, kernel_size=1),
        )


def focal_bce_with_logits(logits, targets, mask, pos_weight=12.0, gamma=2.0):
    prob = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = prob * targets + (1.0 - prob) * (1.0 - targets)
    w_cls = 1.0 + (pos_weight - 1.0) * targets
    focal = w_cls * ((1.0 - pt).clamp_min(1e-6) ** gamma) * bce
    return (focal * mask).sum() / mask.sum().clamp_min(1.0)


def soft_dice_loss(logits, targets, mask, eps=1.0):
    prob = torch.sigmoid(logits) * mask
    tgt = targets * mask
    inter = (prob * tgt).sum()
    denom = prob.sum() + tgt.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


def frozen_qd_sem_distill_loss(model, h0, h_fut, sem0, sem_f_w, sem_f_val, f_m):
    """Zero-GT-label Focal+Dice distillation on pure latent h0 & h_fut (t=+1..+5s)."""
    B, K, C, H, W = h_fut.shape
    log0 = model.sem_probe(h0).float()
    m0 = torch.ones((B, 1, H, W), device=h0.device, dtype=torch.float32)
    y0_dyn = (sem0[:, 0:1] > 0.30).float()
    y0_rd = sem0[:, 1:2]
    assert sem0.size(1) == 3 and sem_f_w.size(2) == 3
    mr0 = (sem0[:, 2:3] > .9999).float()
    l0_dyn = focal_bce_with_logits(log0[:, 0:1], y0_dyn, m0, pos_weight=12.0) + soft_dice_loss(log0[:, 0:1], y0_dyn, m0)
    rd0 = F.binary_cross_entropy_with_logits(log0[:, 1:2], y0_rd, reduction="none")
    l0_rd = (rd0 * mr0).sum() / mr0.sum().clamp_min(1.) + soft_dice_loss(log0[:, 1:2], y0_rd, mr0)

    logf = model.sem_probe(h_fut.reshape(B * K, C, H, W)).view(B, K, 2, H, W).float()
    mf = sem_f_val * f_m[:, :, None, None, None]
    yf_dyn = (sem_f_w[:, :, 0:1] > 0.30).float()
    yf_rd = sem_f_w[:, :, 1:2]

    lf_dyn_bce = focal_bce_with_logits(logf[:, :, 0:1], yf_dyn, mf, pos_weight=12.0)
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
def eval_val_dyn_dice(model, loader, xx, yy, device="cuda"):
    """Quantify whether WM actually moves vehicles forward better than Copy-h0 static baseline at t=+1..+5s."""
    model.eval()
    inter_wm = np.zeros(5, dtype=np.float64)
    denom_wm = np.zeros(5, dtype=np.float64)
    inter_cp = np.zeros(5, dtype=np.float64)
    denom_cp = np.zeros(5, dtype=np.float64)
    for batch in loader:
        h_raw, h_tf, poses, _, f_tf, f_m = [x.to(device, non_blocking=True).float() for x in batch[:6]]
        sem0 = batch[9].to(device, non_blocking=True).float() / 255.0
        sem_f = batch[10].to(device, non_blocking=True).float() / 255.0
        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
        sem_f_w, sem_f_val = warp_seq(sem_f, f_tf, xx, yy, fill_ref=None)
        mf = sem_f_val * f_m[:, :, None, None, None]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, h_fut, _ = model(h_w, poses, wm_steps=5)
            logf = model.sem_probe(h_fut.reshape(-1, 128, 128, 128)).view(h_fut.shape[0], 5, 2, 128, 128).float()
        pred = (torch.sigmoid(logf[:, :, 0:1]) > 0.5).float() * mf
        gt = (sem_f_w[:, :, 0:1] > 0.30).float() * mf
        cp = (sem0[:, None, 0:1] > 0.30).float() * mf
        for k in range(5):
            inter_wm[k] += float((pred[:, k] * gt[:, k]).sum().item())
            denom_wm[k] += float((pred[:, k].sum() + gt[:, k].sum()).item())
            inter_cp[k] += float((cp[:, k] * gt[:, k]).sum().item())
            denom_cp[k] += float((cp[:, k].sum() + gt[:, k].sum()).item())
    return (2.0 * inter_wm + 1.0) / (denom_wm + 1.0), (2.0 * inter_cp + 1.0) / (denom_cp + 1.0)


@torch.no_grad()
def visualize_val_dyn_rollout(model, val_drives, meta_dir: Path, cache_dir: Path, out_png: Path, xx, yy):
    """3 moving VAL scenes (zero navtest peeking): Frozen-QD teacher Road+Cars vs Pure Latent h vs v3 sem_probe(h)."""
    model.eval()
    row_map = json.loads((cache_dir / "qd_dense_index.json").read_text())
    mm = np.load(cache_dir / "qd_dense.npy", mmap_mode="r")
    sem_mm = np.load(cache_dir / "qd_pseudo_sem_metric_v1.npy", mmap_mode="r")
    meta = json.loads((meta_dir / "frames_meta.json").read_text())
    by_drive = {}
    for m in meta:
        if m["drive"] in val_drives and m["token"] in row_map:
            by_drive.setdefault(m["drive"], []).append(m)
    cands = []
    for d, items in by_drive.items():
        items.sort(key=lambda x: x["frame_idx"])
        idx_map = {x["frame_idx"]: x for x in items}
        for x in items:
            fi = x["frame_idx"]
            if all((fi + o) in idx_map for o in HIST_OFFSETS + FUT_OFFSETS):
                p0 = idx_map[fi]["ego_pose"]
                p5 = idx_map[fi + FUT_OFFSETS[-1]]["ego_pose"]
                disp = float(np.hypot(p5[0] - p0[0], p5[1] - p0[1]))
                if disp > 15.0:
                    cands.append((disp, d, idx_map, fi))
                    break
    cands.sort(key=lambda t: -t[0])
    chosen = cands[:3]

    def render_sem(rd, dyn, valid):
        rd, dyn = np.rot90(rd, k=1), np.rot90(dyn, k=1)
        rgb = np.full((128, 128, 3), 0.14, dtype=np.float32)
        rgb[rd > 0.45] = [0.72, 0.76, 0.80]
        rgb[np.rot90(valid, k=1) < .9999] = [.38, .36, .42]
        rgb[dyn > 0.45] = [1.0, 0.28, 0.12]
        return rgb

    fig, axes = plt.subplots(len(chosen) * 3, 6, figsize=(15, 2.5 * len(chosen) * 3))
    titles = ["t = 0s (Now)", "t = +1s", "t = +2s", "t = +3s", "t = +4s", "t = +5s"]
    ego_col, ego_row = 64, 128 - 28
    for si, (disp, d, idx_map, fi) in enumerate(chosen):
        p0 = idx_map[fi]["ego_pose"]
        hr = [row_map[idx_map[fi + o]["token"]] for o in HIST_OFFSETS]
        ht = np.stack([rel_transform(p0, idx_map[fi + o]["ego_pose"]) for o in HIST_OFFSETS])
        fr = [row_map[idx_map[fi + o]["token"]] for o in FUT_OFFSETS]
        ft = np.stack([rel_transform(p0, idx_map[fi + o]["ego_pose"]) for o in FUT_OFFSETS])

        h_raw = torch.from_numpy(np.stack([np.array(mm[r], dtype=np.float32) for r in hr])[None]).cuda()
        ht_t = torch.from_numpy(ht[None].astype(np.float32)).cuda()
        ft_t = torch.from_numpy(ft[None].astype(np.float32)).cuda()
        sem0 = torch.from_numpy(np.array(sem_mm[hr[-1]], dtype=np.float32)[None] / 255.0).cuda()
        sem_f = torch.from_numpy(np.stack([np.array(sem_mm[r], dtype=np.float32) for r in fr])[None] / 255.0).cuda()

        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, ht_t, xx, yy, fill_ref=z0)
        sem_f_w, _ = warp_seq(sem_f, ft_t, xx, yy, fill_ref=None)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_hist = model.encode_bev_seq(h_w)
            h0 = h_hist[:, -1]
            h_pred = model.rollout(h_hist, steps=5)
            h_seq = torch.cat((h0.unsqueeze(1), h_pred), dim=1)
            sem_pred = torch.sigmoid(model.sem_probe(h_seq.reshape(6, 128, 128, 128)).float())

        gt_seq = torch.cat((sem0.unsqueeze(1), sem_f_w), dim=1)[0].cpu().numpy()
        pr_seq = sem_pred.cpu().numpy()
        hn_seq = h_seq[0].float().norm(dim=1).cpu().numpy()

        for t in range(6):
            r0, r1, r2 = si * 3, si * 3 + 1, si * 3 + 2
            axes[r0, t].imshow(render_sem(gt_seq[t, 1], gt_seq[t, 0], gt_seq[t, 2]))
            axes[r1, t].imshow(np.rot90(hn_seq[t], k=1), cmap="inferno")
            axes[r2, t].imshow(render_sem(pr_seq[t, 1], pr_seq[t, 0], gt_seq[t, 2]))
            for rr in (r0, r1, r2):
                axes[rr, t].scatter([ego_col], [ego_row], c="cyan", s=24, marker="*", edgecolors="k", linewidths=0.4)
                axes[rr, t].set_xticks([]); axes[rr, t].set_yticks([])
            if si == 0:
                axes[r0, t].set_title(titles[t], fontsize=10, fontweight="bold")
        axes[si * 3, 0].set_ylabel(f"V{si+1} QD teacher\nRoad+Cars", fontsize=9, fontweight="bold")
        axes[si * 3 + 1, 0].set_ylabel(f"V{si+1} Pure h\nLatent Norm", fontsize=9, fontweight="bold")
        axes[si * 3 + 2, 0].set_ylabel(f"V{si+1} v3 Pred\nRoad+Cars", fontsize=9, fontweight="bold")
    fig.suptitle("Scheme A v3 (VAL-ONLY): 5s Frozen-QD Dynamic Vehicle Distillation (Forward = UP)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved VAL 5s dynamic rollout visual -> {out_png}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs/wote_jepa_128_v3_metric_v1"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=8)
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
    fit_ids = np.flatnonzero(use_m & ~np.isin(tr_drives, list(val_drives)))
    print(f"[Scheme A v3 | 1-Fold, patience={args.patience}, VAL-ONLY] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives, base={tr_total[va_ids,0].mean()*100:.2f})", flush=True)

    fit_ld = DataLoader(SemJointDataset(tr_cache, tr_hr[fit_ids], tr_ht[fit_ids], tr_poses[fit_ids],
                                        tr_fr[fit_ids], tr_ft[fit_ids], tr_fm[fit_ids],
                                        tr_comp[fit_ids], tr_total[fit_ids], tr_risks[fit_ids]),
                        batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(JointDataset(tr_cache, tr_hr[va_ids], tr_ht[va_ids], tr_poses[va_ids]),
                       batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
    va_sem_ld = DataLoader(SemJointDataset(tr_cache, tr_hr[va_ids], tr_ht[va_ids], tr_poses[va_ids],
                                           tr_fr[va_ids], tr_ft[va_ids], tr_fm[va_ids],
                                           tr_comp[va_ids], tr_total[va_ids], tr_risks[va_ids]),
                           batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    yr_fit = torch.as_tensor(tr_risks[fit_ids, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()

    torch.manual_seed(42)
    model = JointWoTEJEPA128V3(dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4, grad_ckpt=True).cuda()
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"JointWoTEJEPA128V3 trainable params: {n_p:.2f}M (sem_probe discarded at inference)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    best_va, best_state, bad = 1e9, None, 0
    hist_log = []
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
                l_sem, l_var = frozen_qd_sem_distill_loss(model, h0, h_fut, sem0, sem_f_w, sem_f_val, f_m)
                loss = l_rm + args.jepa_weight * l_jepa + args.sem_weight * l_sem + 0.1 * l_var
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.update_ema()
            rm_s += float(l_rm.item()); jepa_s += float(l_jepa.item()); sem_s += float(l_sem.item()); n_b += 1
        sched.step()

        vpl, vp, vrl, vr, vd = predict_joint(model, va_ld, xx, yy, wm_steps=4)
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
        d_wm, d_cp = eval_val_dyn_dice(model, va_sem_ld, xx, yy)
        print(
            f"ep={ep:02d} | tr_rm={rm_s/n_b:.3f} jepa={jepa_s/n_b:.3f} sem={sem_s/n_b:.3f} | va_rm={va_rm:.3f} | "
            f"arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) | AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} | "
            f"DynDice WM={[round(x,3) for x in d_wm]} vs Static={[round(x,3) for x in d_cp]} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        hist_log.append({
            "ep": ep, "tr_rm": rm_s/n_b, "jepa": jepa_s/n_b, "sem": sem_s/n_b, "va_rm": va_rm,
            "arg": arg_pdms, "nc_ap": nc_ap, "dac_ap": dac_ap, "ttc_ap": ttc_ap,
            "dyn_dice_wm": d_wm.tolist(), "dyn_dice_static": d_cp.tolist(),
        })
        if va_rm < best_va:
            best_va, bad = va_rm, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.output / "joint_v3_fold0.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stop at ep={ep} (best va_rm={best_va:.3f})", flush=True)
                break

    # STRICT VAL-ONLY DIAGNOSTICS (ZERO navtest peeking!)
    model.load_state_dict(best_state)
    _, vp_on, _, vr_on, vd_on = predict_joint(model, va_ld, xx, yy, wm_steps=4)
    vp_off, vr_off, vd_off = predict_wm_off(model, va_ld)
    d_wm, d_cp = eval_val_dyn_dice(model, va_sem_ld, xx, yy)

    vtot, vcomp, vscores, vdrives = tr_total[va_ids], tr_comp[va_ids], tr_scores[va_ids], tr_drives[va_ids]
    from p0_policy import calibrate
    pk_on, pk_off, calibration = calibrate(
        (vp_on, vr_on, vd_on), vtot, vcomp, vdrives, "v3 WM ON", paired=(vp_off, vr_off, vd_off))

    print(f"\n================ [Scheme A v3 | STRICT VAL-ONLY REPORT (n={len(va_ids)}, base={vtot[:,0].mean()*100:.3f})] ================")
    for tag, p_, r_, d_, pk in [("WM OFF (Copy h0)", vp_off, vr_off, vd_off, pk_off), ("WM ON  (Scheme A v3)", vp_on, vr_on, vd_on, pk_on)]:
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
    print(f"  Future Dyn-Vehicle Dice @1..5s | WM={[round(x,3) for x in d_wm]} vs Static Copy-h0={[round(x,3) for x in d_cp]}")

    (args.output / "val_report.json").write_text(json.dumps({
        "rule": calibration["all_val_fit"]["rule"], "p0": calibration, "best_va_rm": best_va,
        "dyn_dice_wm": d_wm.tolist(), "dyn_dice_static": d_cp.tolist(),
        "history": hist_log,
    }, indent=2))
    visualize_val_dyn_rollout(model, val_drives, tr_meta, tr_cache, args.output / "val_5s_dyn_rollout.png", xx, yy)


if __name__ == "__main__":
    main()
