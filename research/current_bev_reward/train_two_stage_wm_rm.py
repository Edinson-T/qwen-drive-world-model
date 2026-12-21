"""Two-Stage Pure-Latent WM+RM initialized from 92.69 Rear-Axle Future RM (Zero-Leakage VAL, patience=3)."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import strat6k_future_rm as m
from bev_world_model_axial import AxialWindowBlock
from eval_wm_rm_e2e import official_loss
from train import compose
from train_bev_wm import BEV_BOUNDS, make_base_grid, warp_seq
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool
from train_wote_jepa_128 import JointDataset, build_joint_train_index, jepa_latent_loss
from wote_jepa_128 import LatentAxialWM128


class LatentAxialWM128HistAxial(LatentAxialWM128):
    """LatentAxialWM128 + 1 history axial block for >4.1m/step fast vehicle velocity."""
    def __init__(self, dim=128, depth=3, heads=4, grad_ckpt=False):
        super().__init__(dim=dim, depth=depth, heads=heads, dropout=0.05, grad_ckpt=grad_ckpt)
        self.hist_axial = AxialWindowBlock(dim=dim, heads=heads, hw=128, win=16, shift=8, dropout=0.05)

    def forward(self, h_hist, steps=4):
        B, T, D, H, W = h_hist.shape
        fh = self.h_comp(h_hist.reshape(B * T, D, H, W)).view(B, T, -1, H, W)
        diffs = [fh[:, t] - fh[:, t - 1] for t in range(1, T)]
        cat = torch.cat([fh[:, t] for t in range(T)] + diffs, dim=1)
        state = self.hist_axial(self.h_norm(torch.cat((self.h_d1(cat), self.h_d4(cat), self.h_d8(cat)), dim=1)))
        h_curr, preds = h_hist[:, -1], []
        for k in range(steps):
            h_curr, state = self._step(h_curr, state, self.step_emb[k : k + 1])
            preds.append(h_curr)
        return torch.stack(preds, dim=1)


@torch.no_grad()
def eval_rm_modes(enc, wm, rm_head, loader, xx, yy, va_y, va_c, va_r, va_drv, title):
    enc.eval(); wm.eval(); rm_head.eval()
    modes = ["OFF", "WM_ON", "ORACLE"]
    P, R, D = {k: [] for k in modes}, {k: [] for k in modes}, {k: [] for k in modes}
    for h_raw, h_tf, poses, f_raw, f_tf, f_m, _, _, _ in loader:
        h_raw, h_tf, poses = h_raw.cuda(non_blocking=True).float(), h_tf.cuda(non_blocking=True).float(), poses.cuda(non_blocking=True).float()
        f_raw, f_tf, f_m = f_raw.cuda(non_blocking=True).float(), f_tf.cuda(non_blocking=True).float(), f_m.cuda(non_blocking=True).float()
        B = h_raw.shape[0]
        h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=h_raw[:, -1])
        f_w, f_val = warp_seq(f_raw[:, :4].contiguous(), f_tf[:, :4].contiguous(), xx, yy, fill_ref=None)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_hist = enc(h_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
            h0 = h_hist[:, -1]
            h_wm = wm(h_hist, steps=4)
            h_gt = enc(f_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
            v = (f_val * f_m[:, :4, None, None, None]).to(h_gt.dtype)
            h_orc = h_gt * v + h0.unsqueeze(1) * (1.0 - v)
            seqs = {
                "OFF": h0.unsqueeze(1).repeat(1, 5, 1, 1, 1),
                "WM_ON": torch.cat((h0.unsqueeze(1), h_wm), dim=1),
                "ORACLE": torch.cat((h0.unsqueeze(1), h_orc), dim=1),
            }
            for k in modes:
                pl, rl, d = rm_head(poses, seqs[k])
                P[k].append(torch.sigmoid(pl.float()).cpu().numpy())
                R[k].append(torch.sigmoid(rl.float()).cpu().numpy())
                D[k].append(d.float().cpu().numpy())
    print(f"\n========== [{title} | Zero-Leakage VAL n={len(va_y)}, base={va_y[:,0].mean()*100:.3f}] ==========", flush=True)
    pks = {}
    for k in modes:
        p, r, d = np.concatenate(P[k]), np.concatenate(R[k]), np.concatenate(D[k])
        cs = compose(torch.as_tensor(p)).numpy()
        pk_pol = policy(p, r, d, 0.25, 0.01, 0.10)
        pk_fhd = m.pick(p, r)
        pk_arg = (0.5 * (cs - cs[:, :1]) + 0.5 * d).argmax(1)
        pks[k] = (pk_pol, pk_fhd, pk_arg)
        ii = np.arange(len(va_y))
        aps = [average_precision(va_r[:, :, j], r[:, :, j]) or 0.0 for j in range(3)]
        print(f"  {k:7s} | Pol={va_y[ii,pk_pol].mean()*100:.3f} FHard={va_y[ii,pk_fhd].mean()*100:.3f} Arg={va_y[ii,pk_arg].mean()*100:.3f} | AP nc={aps[0]:.3f} dac={aps[1]:.3f} ttc={aps[2]:.3f}", flush=True)
    for tag, idx in [("Policy(0.25,0.01,0.10)", 0), ("F_Hard(p,r)", 1)]:
        rep_wm = m.report(va_y, va_c, va_drv, pks["OFF"][idx], pks["WM_ON"][idx])
        rep_or = m.report(va_y, va_c, va_drv, pks["OFF"][idx], pks["ORACLE"][idx])
        print(f"  [{tag}] WM_ON - OFF: {rep_wm['future_minus_current']['delta']:+.3f} CI={[round(x,3) for x in rep_wm['future_minus_current']['ci95']]} | ORACLE - OFF: {rep_or['future_minus_current']['delta']:+.3f} CI={[round(x,3) for x in rep_or['future_minus_current']['ci95']]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs/two_stage_wm_rm_v1"))
    ap.add_argument("--rm-ckpt", type=Path, default=Path("outputs/strat6k_future_rm_rear_axle/best.pt"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--wm-epochs", type=int, default=14)
    ap.add_argument("--ft-epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resume-wm", type=Path, default=None)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # Strictly align VAL drives with stratified_6k split.npz val drives -> ZERO leakage with 92.69 Future RM!
    s6k = np.load(m.OLD / "split.npz")
    s6k_val_drives = set(str(d) for d in s6k["drives"][s6k["val"]])

    tr_cache = Path("outputs/qd_bev_128/train")
    tr_meta = Path("outputs/navsim_rm_10000/cohort_metadata")
    tok, drv, _, _, poses, comp, total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    poses, comp, total = np.asarray(poses, np.float32), np.asarray(comp, np.float32), np.asarray(total, np.float32)
    risks = risk_targets(comp, total)
    hr, ht, fr, ft, fm, _ = build_joint_train_index(tok, tr_meta, tr_cache)
    use_m = fm[:, 3] > 0.5  # full 4s future available

    drv_str = np.asarray(drv).astype(str)
    va_ids = np.flatnonzero(use_m & np.isin(drv_str, list(s6k_val_drives)))
    fit_ids_full = np.flatnonzero(use_m & ~np.isin(drv_str, list(s6k_val_drives)))
    fit_ids = fit_ids_full[::args.stride]
    print(f"[Two-Stage WM+RM | ZERO-LEAKAGE] fit={len(fit_ids)}/{len(fit_ids_full)} ({len(set(drv_str[fit_ids]))}d), val={len(va_ids)} ({len(set(drv_str[va_ids]))}d, base={total[va_ids,0].mean()*100:.3f})", flush=True)
    assert len(va_ids) > 100 and not (set(drv_str[fit_ids]) & set(drv_str[va_ids]))

    mk_ds = lambda ids: JointDataset(tr_cache, hr[ids], ht[ids], poses[ids], fr[ids], ft[ids], fm[ids], comp[ids], total[ids], risks[ids])
    fit_ld = DataLoader(mk_ds(fit_ids), batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(mk_ds(va_ids), batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    # Load 92.69 Rear-Axle Future RM (encoder + rm_head)
    base_rm = m.UpgradedCurrentRMFull().cuda()
    base_rm.load_state_dict(torch.load(args.rm_ckpt, map_location="cpu", weights_only=True))
    enc = base_rm.encoder
    rm_head = base_rm.rm_head
    for p in enc.parameters():
        p.requires_grad_(False)
    enc.eval()

    torch.manual_seed(42)
    wm = LatentAxialWM128HistAxial(dim=128, depth=3, heads=4, grad_ckpt=False).cuda()
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    # ================= STAGE 1: Train Pure-Latent WM in Frozen 92.69 h-space =================
    if args.resume_wm and args.resume_wm.is_file():
        best_wm_state = torch.load(args.resume_wm, map_location="cpu", weights_only=True)
        print(f"\n--- STAGE 1 SKIPPED: Loaded {args.resume_wm} ---", flush=True)
        args.wm_epochs = 0
    else:
        print("\n--- STAGE 1: Pure-Latent WM Alignment in Frozen 92.69 h-Space ---", flush=True)
    opt_wm = torch.optim.AdamW(wm.parameters(), lr=4e-4, weight_decay=1e-2)
    sched_wm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wm, T_max=args.wm_epochs, eta_min=1e-5)
    best_wm_va, bad = 1e9, 0
    if args.wm_epochs > 0: best_wm_state = None

    for ep in range(1, args.wm_epochs + 1):
        t0 = time.time()
        wm.train()
        tr_l, n = 0.0, 0
        for h_raw, h_tf, _, f_raw, f_tf, f_m, _, _, _ in fit_ld:
            h_raw, h_tf = h_raw.cuda(non_blocking=True).float(), h_tf.cuda(non_blocking=True).float()
            f_raw, f_tf, f_m = f_raw.cuda(non_blocking=True).float(), f_tf.cuda(non_blocking=True).float(), f_m.cuda(non_blocking=True).float()
            B = h_raw.shape[0]
            h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=h_raw[:, -1])
            f_w, f_val = warp_seq(f_raw[:, :4].contiguous(), f_tf[:, :4].contiguous(), xx, yy, fill_ref=None)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_hist = enc(h_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
                h_gt = enc(f_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
            opt_wm.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_pred = wm(h_hist, steps=4)
                loss = jepa_latent_loss(h_pred.float(), h_gt.float(), h_hist[:, -1].float(), f_val, f_m[:, :4], motion_boost=3.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.5)
            opt_wm.step()
            tr_l += float(loss.item()); n += 1
        sched_wm.step()

        # VAL WM loss + copy-h0 baseline loss
        wm.eval()
        va_l, va_cp, vn = 0.0, 0.0, 0
        with torch.no_grad():
            for h_raw, h_tf, _, f_raw, f_tf, f_m, _, _, _ in va_ld:
                h_raw, h_tf = h_raw.cuda(non_blocking=True).float(), h_tf.cuda(non_blocking=True).float()
                f_raw, f_tf, f_m = f_raw.cuda(non_blocking=True).float(), f_tf.cuda(non_blocking=True).float(), f_m.cuda(non_blocking=True).float()
                B = h_raw.shape[0]
                h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=h_raw[:, -1])
                f_w, f_val = warp_seq(f_raw[:, :4].contiguous(), f_tf[:, :4].contiguous(), xx, yy, fill_ref=None)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_hist = enc(h_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
                    h_gt = enc(f_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
                    h_pred = wm(h_hist, steps=4)
                h0 = h_hist[:, -1].float()
                va_l += float(jepa_latent_loss(h_pred.float(), h_gt.float(), h0, f_val, f_m[:, :4], motion_boost=3.0).item())
                va_cp += float(jepa_latent_loss(h0.unsqueeze(1).repeat(1, 4, 1, 1, 1), h_gt.float(), h0, f_val, f_m[:, :4], motion_boost=3.0).item())
                vn += 1
        va_l /= vn; va_cp /= vn
        print(f"[S1 WM] ep={ep:02d} tr={tr_l/n:.4f} va={va_l:.4f} (Copy-h0={va_cp:.4f}, gain={va_cp-va_l:+.4f}) ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_wm_va:
            best_wm_va, bad = va_l, 0
            best_wm_state = {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()}
            torch.save(best_wm_state, args.output / "wm_stage1.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[S1 WM] Early stop at ep={ep} (best va={best_wm_va:.4f})", flush=True)
                break

    wm.load_state_dict(best_wm_state)
    eval_rm_modes(enc, wm, rm_head, va_ld, xx, yy, total[va_ids], comp[va_ids], risks[va_ids], drv_str[va_ids],
                  "STAGE 1 ZERO-SHOT PLUG-IN (Frozen 92.69 RM)")

    # ================= STAGE 2: Scheduled Sampling Adaptation of RM Head + WM =================
    print("\n--- STAGE 2: Scheduled Sampling Fine-Tune (50%->100% WM Pred) ---", flush=True)
    yr_fit = torch.as_tensor(risks[fit_ids, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()
    opt_ft = torch.optim.AdamW([
        {"params": rm_head.parameters(), "lr": 1e-4},
        {"params": wm.parameters(), "lr": 5e-5},
    ], weight_decay=2e-2)
    sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=args.ft_epochs, eta_min=1e-5)

    best_ft_va, best_ft_state, bad = 1e9, None, 0
    for ep in range(1, args.ft_epochs + 1):
        t0 = time.time()
        p_wm = min(1.0, 0.5 + 0.5 * (ep - 1) / max(1, args.ft_epochs - 2))
        wm.train(); rm_head.train()
        tr_rm, n = 0.0, 0
        for h_raw, h_tf, b_poses, f_raw, f_tf, f_m, yc, yt, yr in fit_ld:
            h_raw, h_tf, b_poses = h_raw.cuda(non_blocking=True).float(), h_tf.cuda(non_blocking=True).float(), b_poses.cuda(non_blocking=True).float()
            f_raw, f_tf, f_m = f_raw.cuda(non_blocking=True).float(), f_tf.cuda(non_blocking=True).float(), f_m.cuda(non_blocking=True).float()
            yc, yt, yr = yc.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float(), yr.cuda(non_blocking=True).float()
            B = h_raw.shape[0]
            h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=h_raw[:, -1])
            f_w, f_val = warp_seq(f_raw[:, :4].contiguous(), f_tf[:, :4].contiguous(), xx, yy, fill_ref=None)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_hist = enc(h_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
                h_gt = enc(f_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
                h0 = h_hist[:, -1]
                v = (f_val * f_m[:, :4, None, None, None]).to(h_gt.dtype)
                h_orc = h_gt * v + h0.unsqueeze(1) * (1.0 - v)
            opt_ft.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_pred = wm(h_hist, steps=4)
                use_wm = (torch.rand(B, 1, 1, 1, 1, device="cuda") < p_wm).to(h_pred.dtype)
                h_mix = use_wm * h_pred + (1.0 - use_wm) * h_orc
                h_seq = torch.cat((h0.unsqueeze(1), h_mix), dim=1)
                pl, rl, d = rm_head(b_poses, h_seq)
                l_rm = official_loss(pl, rl, d, yc, yt, yr, pos_w)
                l_wm = jepa_latent_loss(h_pred.float(), h_gt.float(), h0.float(), f_val, f_m[:, :4], motion_boost=3.0)
                loss = l_rm + 1.0 * l_wm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(rm_head.parameters()) + list(wm.parameters()), 1.5)
            opt_ft.step()
            tr_rm += float(l_rm.item()); n += 1
        sched_ft.step()

        # VAL WM_ON RM loss
        wm.eval(); rm_head.eval()
        vpl, vrl, vd = [], [], []
        with torch.no_grad():
            for h_raw, h_tf, b_poses, _, _, _, _, _, _ in va_ld:
                h_raw, h_tf, b_poses = h_raw.cuda(non_blocking=True).float(), h_tf.cuda(non_blocking=True).float(), b_poses.cuda(non_blocking=True).float()
                B = h_raw.shape[0]
                h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=h_raw[:, -1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_hist = enc(h_w.reshape(B * 4, 256, 128, 128), apply_aug=False).view(B, 4, 128, 128, 128)
                    h_seq = torch.cat((h_hist[:, -1:].clone(), wm(h_hist, steps=4)), dim=1)
                    pl, rl, d = rm_head(b_poses, h_seq)
                vpl.append(pl.float().cpu()); vrl.append(rl.float().cpu()); vd.append(d.float().cpu())
        va_rm_l = float(official_loss(torch.cat(vpl), torch.cat(vrl), torch.cat(vd),
                                      torch.from_numpy(comp[va_ids]), torch.from_numpy(total[va_ids]),
                                      torch.from_numpy(risks[va_ids]), pos_w.cpu()).item())
        print(f"[S2 FT p_wm={p_wm:.2f}] ep={ep:02d} tr_rm={tr_rm/n:.3f} va_rm={va_rm_l:.3f} ({time.time()-t0:.1f}s)", flush=True)
        if va_rm_l < best_ft_va:
            best_ft_va, bad = va_rm_l, 0
            best_ft_state = {
                "wm": {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()},
                "rm_head": {k: v.detach().cpu().clone() for k, v in rm_head.state_dict().items()},
            }
            torch.save(best_ft_state, args.output / "two_stage_best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[S2 FT] Early stop at ep={ep} (best va_rm={best_ft_va:.3f})", flush=True)
                break

    wm.load_state_dict(best_ft_state["wm"])
    rm_head.load_state_dict(best_ft_state["rm_head"])
    eval_rm_modes(enc, wm, rm_head, va_ld, xx, yy, total[va_ids], comp[va_ids], risks[va_ids], drv_str[va_ids],
                  "STAGE 2 AFTER SCHEDULED SAMPLING")


if __name__ == "__main__":
    main()
