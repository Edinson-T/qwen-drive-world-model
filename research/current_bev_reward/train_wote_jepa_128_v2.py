"""Scheme A v2: Anti-Collapse Dynamic WoTE/JEPA-128 (STRICT VAL-ONLY, ZERO NAVTEST PEEKING)."""
import argparse
import itertools
import json
import pickle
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
from wote_jepa_128 import JointWoTEJEPA128


class JointWoTEJEPA128V2(JointWoTEJEPA128):
    """Adds training-only 1x1 pure-latent Dynamic-Peak Anchor head (discarded at inference!)."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dyn_probe = nn.Conv2d(128, 256, kernel_size=1)


def dynamic_peak_anchor_loss(model, h0, h_fut, z0, f_w, f_val, f_m):
    """
    Pure-latent anti-collapse anchor (zero GT boxes/maps, zero explicit flow):
    ONLY supervises high-energy vehicle peaks & moving-vehicle pixels so static background
    keeps JEPA's viewpoint-invariant road denoising while moving cars CANNOT be erased!
    """
    B, K, C, H, W = f_w.shape
    m = f_val * f_m[:, :, None, None, None]  # [B, K, 1, H, W]
    denom = m.sum().clamp_min(1.0)

    with torch.no_grad():
        # 1) t=0 vehicle peaks (top high-energy pixels in z0)
        z0_norm = torch.linalg.vector_norm(z0, dim=1, keepdim=True)
        z0_mean = z0_norm.mean().clamp_min(1e-3)
        w0 = (z0_norm > 1.25 * z0_mean).float() * (z0_norm / z0_mean).clamp(1.0, 4.0)

        # 2) Future moving-vehicle mask: pixels that BOTH changed from z0 AND/OR hold vehicle peaks
        diff0 = (f_w - z0.unsqueeze(1)).abs().mean(dim=2, keepdim=True)
        mean_d = ((diff0 * m).sum() / denom).clamp_min(1e-4)
        gt_norm = torch.linalg.vector_norm(f_w, dim=2, keepdim=True)
        norm_mean = ((gt_norm * m).sum() / denom).clamp_min(1e-3)
        mov_sel = ((diff0 > 1.3 * mean_d) | (gt_norm > 1.25 * norm_mean)).float()
        wf = m * mov_sel * (1.0 + 2.0 * (diff0 / mean_d).clamp(0.0, 4.0))

    # Anchor h0 vehicle peaks
    z0_rec = model.dyn_probe(h0).float()
    w0_den = w0.sum().clamp_min(1.0)
    l0_l1 = (F.smooth_l1_loss(z0_rec, z0, beta=0.1, reduction="none").mean(1, keepdim=True) * w0).sum() / w0_den
    l0_cos = ((1.0 - F.cosine_similarity(z0_rec, z0, dim=1, eps=1e-6).unsqueeze(1)) * w0).sum() / w0_den
    l0_nrm = (F.smooth_l1_loss(torch.linalg.vector_norm(z0_rec, dim=1, keepdim=True) / z0_mean,
                               z0_norm / z0_mean, beta=0.1, reduction="none") * w0).sum() / w0_den
    loss_0 = l0_l1 + 0.5 * l0_cos + 1.0 * l0_nrm

    # Anchor h_fut moving vehicles (t=1..5s)
    zf_rec = model.dyn_probe(h_fut.reshape(B * K, 128, H, W)).view(B, K, C, H, W).float()
    wf_den = wf.sum().clamp_min(1.0)
    lf_l1 = (F.smooth_l1_loss(zf_rec, f_w, beta=0.1, reduction="none").mean(2, keepdim=True) * wf).sum() / wf_den
    lf_cos = ((1.0 - F.cosine_similarity(zf_rec, f_w, dim=2, eps=1e-6).unsqueeze(2)) * wf).sum() / wf_den
    lf_nrm = (F.smooth_l1_loss(torch.linalg.vector_norm(zf_rec, dim=2, keepdim=True) / norm_mean,
                               gt_norm / norm_mean, beta=0.1, reduction="none") * wf).sum() / wf_den
    loss_f = lf_l1 + 0.5 * lf_cos + 1.0 * lf_nrm

    # VICReg-style channel variance floor on h0 so all 128 channels stay active
    std_h0 = torch.sqrt(h0.float().var(dim=(0, 2, 3), unbiased=False) + 1e-4)
    loss_var = F.relu(0.5 - std_h0).mean()

    return 0.4 * loss_0 + 0.6 * loss_f, loss_var


@torch.no_grad()
def predict_wm_off(model, loader, device="cuda"):
    model.eval()
    ps, rs, ds = [], [], []
    for h_raw, h_tf, poses in loader:
        z0 = h_raw[:, -1].to(device, non_blocking=True).float()
        poses = poses.to(device, non_blocking=True).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h0 = model.encoder(z0, apply_aug=False)
            p_log, r_log, d = model.rm_head(poses, h0.unsqueeze(1).expand(-1, 5, -1, -1, -1))
        ps.append(torch.sigmoid(p_log.float()).cpu().numpy())
        rs.append(torch.sigmoid(r_log.float()).cpu().numpy())
        ds.append(d.float().cpu().numpy())
    return np.concatenate(ps), np.concatenate(rs), np.concatenate(ds)


@torch.no_grad()
def visualize_val_rollout(model, val_drives, meta_dir: Path, cache_dir: Path, out_png: Path, xx, yy):
    """Visualize 3 moving scenes strictly from VAL drives (zero navtest peeking!): GT raw z vs dyn_probe(WM h) & EMA h vs WM h."""
    row_map = json.loads((cache_dir / "qd_dense_index.json").read_text())
    mm = np.load(cache_dir / "qd_dense.npy", mmap_mode="r")
    cands = []
    for p in sorted(meta_dir.glob("*.pkl")):
        drive = p.stem.rsplit("_", 2)[0]
        if drive not in val_drives:
            continue
        log = pickle.load(p.open("rb"))
        for i in range(3, len(log) - 10, 6):
            h_toks = [log[i + d]["token"] for d in HIST_OFFSETS]
            f_toks = [log[i + d]["token"] for d in FUT_OFFSETS]
            if all(t in row_map for t in h_toks + f_toks):
                fr0 = log[i]
                if 3.0 <= np.linalg.norm(fr0["ego_dynamic_state"][:2]) <= 12.0:
                    cands.append(([row_map[t] for t in h_toks], [rel_transform(fr0, log[i+d]) for d in HIST_OFFSETS],
                                  [row_map[t] for t in f_toks], [rel_transform(fr0, log[i+d]) for d in FUT_OFFSETS]))
        if len(cands) >= 40:
            break
    picks = [cands[0], cands[len(cands) // 2], cands[-1]]

    fig, axes = plt.subplots(len(picks) * 2, 6, figsize=(16, 5.4 * len(picks)))
    x0, x1, y0, y1 = BEV_BOUNDS
    ego_col, ego_row = (0.0 - x0) / (x1 - x0) * 128.0, (0.0 - y0) / (y1 - y0) * 128.0
    for s_i, (h_r, h_tf, f_r, f_tf) in enumerate(picks):
        h_raw = torch.from_numpy(np.stack([np.array(mm[r], np.float32) for r in h_r])).unsqueeze(0).cuda()
        f_raw = torch.from_numpy(np.stack([np.array(mm[r], np.float32) for r in f_r])).unsqueeze(0).cuda()
        ht = torch.tensor(h_tf, dtype=torch.float32, device="cuda").unsqueeze(0)
        ft = torch.tensor(f_tf, dtype=torch.float32, device="cuda").unsqueeze(0)
        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, ht, xx, yy, fill_ref=z0)
        f_w, _ = warp_seq(f_raw, ft, xx, yy, fill_ref=z0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_hist = model.encoder(h_w.reshape(4, 256, 128, 128), apply_aug=False).view(1, 4, 128, 128, 128)
            h_pred = model.wm(h_hist, steps=5)
            h0 = h_hist[:, -1]
            z_rec_seq = model.dyn_probe(torch.cat((h0.unsqueeze(1), h_pred), dim=1).reshape(6, 128, 128, 128)).float()
        gt_norm = torch.linalg.vector_norm(torch.cat((z0.unsqueeze(1), f_w), dim=1)[0], dim=1).cpu().numpy()
        pr_norm = torch.linalg.vector_norm(z_rec_seq, dim=1).cpu().numpy()
        vmin, vmax = np.percentile(gt_norm[0], 5), np.percentile(gt_norm[0], 99.5)
        for t_i in range(6):
            for r_off, (arr, lbl) in enumerate(((gt_norm[t_i], "VAL GT z"), (pr_norm[t_i], "v2 Probe(h)"))):
                ax = axes[s_i * 2 + r_off, t_i]
                ax.imshow(np.rot90(arr, k=1), cmap="inferno", vmin=vmin, vmax=vmax)
                ax.plot(127 - ego_row, 127 - ego_col, "*", color="cyan", markersize=7, markeredgecolor="black")
                ax.set_xticks([]); ax.set_yticks([])
                if s_i == 0 and r_off == 0:
                    ax.set_title(f"t = +{t_i}s" if t_i > 0 else "t = 0s (Now)", fontsize=11, fontweight="bold")
                if t_i == 0:
                    ax.set_ylabel(f"V{s_i+1} {lbl}", fontsize=10, fontweight="bold")

    fig.suptitle("Scheme A v2 (VAL-ONLY, Zero Navtest Peeking): 5s Anti-Collapse Dynamic Rollout (Forward=UP)", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)
    print(f"Saved VAL rollout visual -> {out_png}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs/wote_jepa_128_v2"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--jepa-weight", type=float, default=1.5)
    ap.add_argument("--dyn-weight", type=float, default=1.5)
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
    print(f"[Scheme A v2 | VAL-ONLY] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives, base={tr_total[va_ids,0].mean()*100:.2f})", flush=True)

    fit_ld = DataLoader(JointDataset(tr_cache, tr_hr[fit_ids], tr_ht[fit_ids], tr_poses[fit_ids],
                                     tr_fr[fit_ids], tr_ft[fit_ids], tr_fm[fit_ids],
                                     tr_comp[fit_ids], tr_total[fit_ids], tr_risks[fit_ids]),
                        batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(JointDataset(tr_cache, tr_hr[va_ids], tr_ht[va_ids], tr_poses[va_ids]),
                       batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    yr_fit = torch.as_tensor(tr_risks[fit_ids, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()

    torch.manual_seed(42)
    model = JointWoTEJEPA128V2(dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4, grad_ckpt=True).cuda()
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"JointWoTEJEPA128V2 trainable params: {n_p:.2f}M (dyn_probe discarded at inference)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    best_va, best_state, bad = 1e9, None, 0
    hist_log = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        rm_s, jepa_s, dyn_s, n_b = 0.0, 0.0, 0.0, 0
        for h_raw, h_tf, poses, f_raw, f_tf, f_m, yc, yt, yr in fit_ld:
            h_raw, h_tf, poses = h_raw.cuda(non_blocking=True).float(), h_tf.cuda(non_blocking=True).float(), poses.cuda(non_blocking=True).float()
            f_raw, f_tf, f_m = f_raw.cuda(non_blocking=True).float(), f_tf.cuda(non_blocking=True).float(), f_m.cuda(non_blocking=True).float()
            yc, yt, yr = yc.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float(), yr.cuda(non_blocking=True).float()

            z0 = h_raw[:, -1]
            h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
            f_w, f_val = warp_seq(f_raw, f_tf, xx, yy, fill_ref=None)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, r_log, d, h_fut, h0 = model(h_w, poses, wm_steps=5)
                h_tgt = model.encode_ema_targets(f_w)
                l_rm = official_loss(p_log, r_log, d, yc, yt, yr, pos_w)
                l_jepa = jepa_latent_loss(h_fut.float(), h_tgt.float(), h0.float(), f_val, f_m)
                l_dyn, l_var = dynamic_peak_anchor_loss(model, h0, h_fut, z0, f_w, f_val, f_m)
                loss = l_rm + args.jepa_weight * l_jepa + args.dyn_weight * l_dyn + 0.1 * l_var
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.update_ema()
            rm_s += float(l_rm.item()); jepa_s += float(l_jepa.item()); dyn_s += float(l_dyn.item()); n_b += 1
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
        print(f"ep={ep:02d} | tr_rm={rm_s/n_b:.3f} jepa={jepa_s/n_b:.3f} dyn={dyn_s/n_b:.3f} | va_rm={va_rm:.3f} | "
              f"arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) | "
              f"AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} ({time.time()-t0:.1f}s)", flush=True)
        hist_log.append({"ep": ep, "tr_rm": rm_s/n_b, "jepa": jepa_s/n_b, "dyn": dyn_s/n_b, "va_rm": va_rm,
                         "arg": arg_pdms, "nc_ap": nc_ap, "dac_ap": dac_ap, "ttc_ap": ttc_ap})
        if va_rm < best_va:
            best_va, bad = va_rm, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.output / "joint_v2_fold0.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stop at ep={ep} (best va_rm={best_va:.3f})", flush=True)
                break

    # STRICT VAL-ONLY DIAGNOSTICS: WM ON vs WM OFF + VAL Rollout Visual (ZERO navtest peeking!)
    model.load_state_dict(best_state)
    _, vp_on, _, vr_on, vd_on = predict_joint(model, va_ld, xx, yy, wm_steps=4)
    vp_off, vr_off, vd_off = predict_wm_off(model, va_ld)

    vtot, vcomp, vscores, vdrives = tr_total[va_ids], tr_comp[va_ids], tr_scores[va_ids], tr_drives[va_ids]
    from p0_policy import calibrate
    pk_on, pk_off, calibration = calibrate(
        (vp_on, vr_on, vd_on), vtot, vcomp, vdrives, "v2 WM ON", paired=(vp_off, vr_off, vd_off))

    print(f"\n================ [Scheme A v2 | STRICT VAL-ONLY REPORT (n={len(va_ids)}, base={vtot[:,0].mean()*100:.3f})] ================")
    for tag, p_, r_, d_, pk in [("WM OFF (Copy h0)", vp_off, vr_off, vd_off, pk_off), ("WM ON  (Scheme A v2)", vp_on, vr_on, vd_on, pk_on)]:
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

    (args.output / "val_report.json").write_text(json.dumps({"rule": calibration["all_val_fit"]["rule"], "p0": calibration, "best_va_rm": best_va, "history": hist_log}, indent=2))
    visualize_val_rollout(model, val_drives, tr_meta, tr_cache, args.output / "val_rollout_visual.png", xx, yy)


if __name__ == "__main__":
    main()
