"""Phase 2A E2E check: (1) Visualize 5s WM rollout on navtest; (2) Train & eval WM -> RM on FULL 12,146 navtest."""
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import argparse
from bev_world_model_axial import Axial128BEVWorldModel
from model_v2 import TrajectoryBEVRewardV2
from oracle_reward import compare
from train import compose, objective
from train_bev_wm import BEV_BOUNDS, FUT_OFFSETS, HIST_OFFSETS, make_base_grid, rel_transform, warp_seq
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool

FUTURE_SECONDS = (1.0, 2.0, 3.0, 4.0)


def selection_report(scores, drives, fields, picks):
    ids = np.arange(len(picks))
    sel = scores[ids, picks]
    si = fields.index("score")
    base_s, pick_s = scores[:, 0, si], sel[:, si]
    diff = pick_s - base_s
    sw = picks != 0
    return {
        "pdms": float(pick_s.mean()),
        "delta_vs_qd": compare(diff, drives),
        "submetrics": {f: float(sel[:, i].mean()) for i, f in enumerate(fields)},
        "switched": int(sw.sum()),
        "switch_wins": int((sw & (diff > 1e-6)).sum()),
        "switch_losses": int((sw & (diff < -1e-6)).sum()),
        "wrong_cost": float(-np.minimum(diff, 0.0).mean()),
        "gross_win": float(np.maximum(diff, 0.0).mean()),
    }


def build_hist_for_pool(tokens, meta_dir: Path, cache_dir: Path):
    """For EVERY pool token, return [N, 4] hist_rows, [N, 4, 4] hist_tf, and [N] full_hist4_flag."""
    row_map = json.loads((cache_dir / "qd_dense_index.json").read_text())
    tok_to_pool = {t: i for i, t in enumerate(tokens)}
    N = len(tokens)
    hist_rows = np.zeros((N, 4), dtype=np.int64)
    hist_tf = np.zeros((N, 4, 4), dtype=np.float32)
    hist_tf[..., 0] = 1.0
    full_h4 = np.zeros(N, dtype=bool)
    filled = np.zeros(N, dtype=bool)

    for p in sorted(meta_dir.glob("*.pkl")):
        log = pickle.load(p.open("rb"))
        for i, fr0 in enumerate(log):
            tok0 = fr0["token"]
            if tok0 not in tok_to_pool or tok0 not in row_map:
                continue
            pid = tok_to_pool[tok0]
            avail = []
            ok_all = True
            for d in HIST_OFFSETS:
                j = i + d
                if 0 <= j < len(log) and log[j]["token"] in row_map:
                    avail.append((row_map[log[j]["token"]], rel_transform(fr0, log[j])))
                else:
                    avail.append(None)
                    ok_all = False
            first_ok = next(x for x in avail if x is not None)
            for t_idx, x in enumerate(avail):
                r, tf = first_ok if x is None else x
                hist_rows[pid, t_idx] = r
                hist_tf[pid, t_idx] = tf
            full_h4[pid] = ok_all
            filled[pid] = True
    assert filled.all(), f"Missing {(~filled).sum()} pool tokens in metadata/cache"
    return hist_rows, hist_tf, full_h4


@torch.no_grad()
def visualize_wm_rollout(wm, te_meta: Path, te_cache: Path, out_png: Path, xx, yy):
    """Plot 3 high-motion navtest scenes: GT Future vs WM Predicted Future (t=0..5s) L2-norm heatmaps."""
    row_map = json.loads((te_cache / "qd_dense_index.json").read_text())
    mm = np.load(te_cache / "qd_dense.npy", mmap_mode="r")
    cands = []
    for p in sorted(te_meta.glob("*.pkl")):
        log = pickle.load(p.open("rb"))
        for i in range(3, len(log) - 10, 6):
            h_toks = [log[i + d]["token"] for d in HIST_OFFSETS]
            f_toks = [log[i + d]["token"] for d in FUT_OFFSETS]
            if all(t in row_map for t in h_toks + f_toks):
                fr0 = log[i]
                h_r = [row_map[t] for t in h_toks]
                f_r = [row_map[t] for t in f_toks]
                h_tf = [rel_transform(fr0, log[i + d]) for d in HIST_OFFSETS]
                f_tf = [rel_transform(fr0, log[i + d]) for d in FUT_OFFSETS]
                # Score motion by ego displacement + scene spread
                v0 = np.linalg.norm(fr0["ego_dynamic_state"][:2])
                if 3.0 <= v0 <= 12.0:
                    cands.append((p.stem, h_r, h_tf, f_r, f_tf))
        if len(cands) >= 60:
            break
    picks = [cands[0], cands[len(cands) // 2], cands[-1]]

    fig, axes = plt.subplots(len(picks) * 2, 6, figsize=(16, 5.4 * len(picks)))
    x0, x1, y0, y1 = BEV_BOUNDS
    ego_col = (0.0 - x0) / (x1 - x0) * 128.0
    ego_row = (0.0 - y0) / (y1 - y0) * 128.0

    for s_i, (stem, h_r, h_tf, f_r, f_tf) in enumerate(picks):
        h_raw = torch.from_numpy(np.stack([np.array(mm[r], np.float32) for r in h_r])).unsqueeze(0).cuda()
        f_raw = torch.from_numpy(np.stack([np.array(mm[r], np.float32) for r in f_r])).unsqueeze(0).cuda()
        ht = torch.tensor(h_tf, dtype=torch.float32, device="cuda").unsqueeze(0)
        ft = torch.tensor(f_tf, dtype=torch.float32, device="cuda").unsqueeze(0)
        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, ht, xx, yy, fill_ref=z0)
        f_w, f_val = warp_seq(f_raw, ft, xx, yy, fill_ref=z0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = wm(h_w, steps=5).float()

        gt_seq = torch.cat((z0.unsqueeze(1), f_w), dim=1)[0]      # [6, 256, 128, 128]
        pr_seq = torch.cat((z0.unsqueeze(1), pred), dim=1)[0]
        gt_norm = torch.linalg.vector_norm(gt_seq, dim=1).cpu().numpy()
        pr_norm = torch.linalg.vector_norm(pr_seq, dim=1).cpu().numpy()
        vmin, vmax = np.percentile(gt_norm[0], 5), np.percentile(gt_norm[0], 99.5)

        for t_i in range(6):
            for r_off, (arr, lbl) in enumerate(((gt_norm[t_i], "GT Future"), (pr_norm[t_i], "WM Pred"))):
                ax = axes[s_i * 2 + r_off, t_i]
                # Rotate 90 deg CCW so forward (+x) points UP
                img = np.rot90(arr, k=1)
                ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax)
                ax.plot(127 - ego_row, 127 - ego_col, "*", color="cyan", markersize=7, markeredgecolor="black")
                ax.set_xticks([]); ax.set_yticks([])
                if s_i == 0 and r_off == 0:
                    ax.set_title(f"t = +{t_i}s" if t_i > 0 else "t = 0s (Now)", fontsize=11, fontweight="bold")
                if t_i == 0:
                    ax.set_ylabel(f"S{s_i+1} {lbl}", fontsize=10, fontweight="bold")

    fig.suptitle("Navtest 5s Pure-Latent BEV World Model Rollout (L2-Norm Vehicle Activity, Forward=UP)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"Saved 5s rollout visualization -> {out_png}", flush=True)


class HistRMDataset(Dataset):
    def __init__(self, cache_dir: Path, hist_rows, hist_tf, poses, comp=None, total=None, risks=None):
        self.path = str(cache_dir / "qd_dense.npy")
        self.mmap = None
        self.hr = hist_rows
        self.ht = hist_tf
        self.poses = poses
        self.comp = comp
        self.total = total
        self.risks = risks

    def __len__(self):
        return len(self.hr)

    def __getitem__(self, i):
        if self.mmap is None:
            self.mmap = np.load(self.path, mmap_mode="r")
        h_bev = np.stack([np.array(self.mmap[r], dtype=np.float16) for r in self.hr[i]], axis=0)
        item = [h_bev, self.ht[i], self.poses[i]]
        if self.comp is not None:
            item.extend([self.comp[i], self.total[i], self.risks[i]])
        return tuple(item)


def official_loss(p_logits, r_logits, p_delta, y_comp, y_total, y_risk, pos_weight):
    base = objective(p_logits, y_comp, y_total, 0.3)
    d_true = y_total - y_total[:, :1]
    delta_l = F.smooth_l1_loss(p_delta.float(), d_true, beta=0.05) * 15.0
    rk = r_logits.float()[:, 1:]
    tg = y_risk[:, 1:]
    bce = F.binary_cross_entropy_with_logits(rk, tg, pos_weight=pos_weight, reduction="none")
    pred_gain = compose(p_logits.float().sigmoid()).detach()
    hard_score = (pred_gain[:, 1:] - pred_gain[:, :1]).masked_fill(~tg.bool().any(-1), -torch.inf)
    hard = hard_score.topk(3, dim=1).indices
    mask = torch.zeros_like(hard_score, dtype=torch.bool).scatter_(1, hard, True) & hard_score.isfinite()
    risk_l = 0.6 * (bce * (1.0 + mask[..., None].to(bce.dtype))).mean()
    return base + delta_l + risk_l


@torch.no_grad()
def predict_e2e(wm, rm, loader, xx, yy, device="cuda"):
    wm.eval(); rm.eval()
    pl_all, ps_all, rl_all, rs_all, ds_all = [], [], [], [], []
    for batch in loader:
        h_raw = batch[0].to(device, non_blocking=True).float()
        h_tf = batch[1].to(device, non_blocking=True).float()
        poses = batch[2].to(device, non_blocking=True).float()
        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_fut = wm(h_w, steps=4)
            p_log, r_log, d = rm(
                poses, z0, future_bev=pred_fut, future_seconds=FUTURE_SECONDS,
                return_risk=True, return_delta=True,
            )
            d = d.squeeze(-1)
        pl_all.append(p_log.float().cpu())
        ps_all.append(torch.sigmoid(p_log.float()).cpu().numpy())
        rl_all.append(r_log.float().cpu())
        rs_all.append(torch.sigmoid(r_log.float()).cpu().numpy())
        ds_all.append(d.float().cpu().numpy())
    return (
        torch.cat(pl_all, 0), np.concatenate(ps_all, 0),
        torch.cat(rl_all, 0), np.concatenate(rs_all, 0),
        np.concatenate(ds_all, 0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm-type", choices=["proto", "axial"], default="proto")
    ap.add_argument("--wm-dir", type=Path, default=Path("outputs/bev_wm_proto_5s"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip-vis", action="store_true")
    args = ap.parse_args()
    out_dir = args.wm_dir
    tr_cache, te_cache = Path("outputs/qd_bev_128/train"), Path("outputs/qd_bev_128/test")
    tr_meta, te_meta = Path("outputs/navsim_rm_10000/cohort_metadata"), Path("outputs/navsim_navtest_current_bev/cohort_metadata")

    if args.wm_type == "axial":
        wm = Axial128BEVWorldModel(dim=128, depth=4, heads=4, grad_ckpt=False).cuda().eval()
    else:
        from bev_world_model import PureLatentBEVWorldModel
        wm = PureLatentBEVWorldModel().cuda().eval()
    wm.load_state_dict(torch.load(out_dir / "wm_fold0.pt", map_location="cpu", weights_only=True))
    for p in wm.parameters():
        p.requires_grad_(False)
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    # (1) 10-second 5s visual rollout
    if not args.skip_vis:
        visualize_wm_rollout(wm, te_meta, te_cache, out_dir / "wm_rollout_visual.png", xx, yy)

    # (2) E2E WM -> RM (same zero-leakage Fold 0 val_drives as WM training!)
    tr_tokens, tr_drives, tr_fields, tr_scores, tr_poses, tr_comp, tr_total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    te_tokens, te_drives, te_fields, te_scores, te_poses, te_comp, te_total = read_pool(Path("outputs/navsim_frenet_v2_smooth_navtest"))
    tr_comp, tr_total = tr_comp.astype(np.float32), tr_total.astype(np.float32)
    te_comp, te_total = te_comp.astype(np.float32), te_total.astype(np.float32)
    tr_risks = risk_targets(tr_comp, tr_total)
    te_risks = risk_targets(te_comp, te_total)

    tr_hr, tr_ht, tr_full_h4 = build_hist_for_pool(tr_tokens, tr_meta, tr_cache)
    te_hr, te_ht, te_full_h4 = build_hist_for_pool(te_tokens, te_meta, te_cache)

    # Match EXACT Fold 0 val_drives from train_bev_wm.py (strict zero leakage for BOTH WM and RM)
    uniq_d = sorted(set(tr_drives))
    val_drives = set(uniq_d[::5])
    # Use full-hist4 train scenes for clean fast WM->RM training (~4,737 total: ~3,800 fit, ~937 val)
    tr_use = tr_full_h4
    va_ids = np.flatnonzero(tr_use & np.isin(tr_drives, list(val_drives)))
    fit_ids = np.flatnonzero(tr_use & ~np.isin(tr_drives, list(val_drives)))
    print(f"\n[E2E WM->RM Fold 0] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives) | navtest FULL={len(te_tokens)} (full_h4={te_full_h4.sum()})", flush=True)

    fit_ld = DataLoader(HistRMDataset(tr_cache, tr_hr[fit_ids], tr_ht[fit_ids], tr_poses[fit_ids], tr_comp[fit_ids], tr_total[fit_ids], tr_risks[fit_ids]),
                        batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(HistRMDataset(tr_cache, tr_hr[va_ids], tr_ht[va_ids], tr_poses[va_ids], tr_comp[va_ids], tr_total[va_ids], tr_risks[va_ids]),
                       batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(HistRMDataset(te_cache, te_hr, te_ht, te_poses),
                       batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    yr_fit = torch.as_tensor(tr_risks[fit_ids, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()

    torch.manual_seed(42)
    rm = TrajectoryBEVRewardV2(
        hidden=128, layers=2, heads=4, dropout=0.15, in_channels=256,
        bev_bounds=BEV_BOUNDS, bev_dropout=0.15, bev_noise=0.05,
    ).cuda()
    opt = torch.optim.AdamW(rm.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-5)

    best_va, best_state, bad = 1e9, None, 0
    for ep in range(1, 16):
        t0 = time.time()
        rm.train()
        tr_loss, n_b = 0.0, 0
        for h_raw, h_tf, poses, yc, yt, yr in fit_ld:
            h_raw = h_raw.cuda(non_blocking=True).float()
            h_tf = h_tf.cuda(non_blocking=True).float()
            poses = poses.cuda(non_blocking=True).float()
            yc, yt, yr = yc.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float(), yr.cuda(non_blocking=True).float()
            z0 = h_raw[:, -1]
            h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_fut = wm(h_w, steps=4)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, r_log, d = rm(
                    poses, z0, future_bev=pred_fut, future_seconds=FUTURE_SECONDS,
                    return_risk=True, return_delta=True,
                )
                d = d.squeeze(-1)
                loss = official_loss(p_log, r_log, d, yc, yt, yr, pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        vpl, vp, vrl, vr, vd = predict_e2e(wm, rm, va_ld, xx, yy)
        with torch.no_grad():
            va_loss = float(official_loss(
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
        print(f"ep={ep:02d} | tr={tr_loss/n_b:.3f} va={va_loss:.3f} | arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) | AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} ({time.time()-t0:.1f}s)", flush=True)
        if va_loss < best_va:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in rm.state_dict().items()}
            torch.save(best_state, out_dir / "rm_with_wm_fold0.pt")
        else:
            bad += 1
            if bad >= 4:
                print(f"Early stop at ep={ep} (best va={best_va:.3f})", flush=True)
                break

    rm.load_state_dict(best_state)
    _, vp, _, vr, vd = predict_e2e(wm, rm, va_ld, xx, yy)
    best_rule, best_obj = (0.5, 0.01, 0.05), -1e9
    vtot, vcomp = tr_total[va_ids], tr_comp[va_ids]
    ids_v = np.arange(len(vtot))
    base_nc, base_dac = vcomp[:, 0, 0].mean(), vcomp[:, 0, 1].mean()
    for w_r, mg, cap in itertools.product((0.0, 0.25, 0.5, 1.0), (0.0, 0.005, 0.01, 0.02, 0.04), (0.03, 0.05, 0.10, 0.20)):
        pk = policy(vp, vr, vd, w_r, mg, cap)
        if vcomp[ids_v, pk, 0].mean() < base_nc - 0.005 or vcomp[ids_v, pk, 1].mean() < base_dac - 0.005:
            continue
        gain = float((vtot[ids_v, pk] - vtot[:, 0]).mean())
        if gain > best_obj:
            best_obj, best_rule = gain, (w_r, mg, cap)

    _, tp, _, tr_, td = predict_e2e(wm, rm, te_ld, xx, yy)
    cs = compose(torch.as_tensor(tp)).numpy()
    bl = 0.5 * (cs - cs[:, :1]) + 0.5 * td
    pk_arg = bl.argmax(1)
    pk_cal = policy(tp, tr_, td, *best_rule)

    out_summary = {"rule": {"w_risk": best_rule[0], "margin": best_rule[1], "risk_cap": best_rule[2], "val_delta": best_obj}}
    for sub_name, mask in [("FULL_12146 (90.569 BASE)", np.ones(len(te_tokens), dtype=bool)),
                           ("FULL_HIST4_6888", te_full_h4)]:
        m_ids = np.flatnonzero(mask)
        base_r = selection_report(te_scores[m_ids], te_drives[m_ids], te_fields, np.zeros(len(m_ids), dtype=np.int64))
        arg_r = selection_report(te_scores[m_ids], te_drives[m_ids], te_fields, pk_arg[m_ids])
        cal_r = selection_report(te_scores[m_ids], te_drives[m_ids], te_fields, pk_cal[m_ids])
        ap = {
            "nc": average_precision(te_risks[m_ids, :, 0], tr_[m_ids, :, 0]),
            "dac": average_precision(te_risks[m_ids, :, 1], tr_[m_ids, :, 1]),
            "ttc": average_precision(te_risks[m_ids, :, 2], tr_[m_ids, :, 2]),
            "sev": average_precision(te_risks[m_ids, :, 3], tr_[m_ids, :, 3]),
        }
        print(f"\n================ [E2E WM->RM | {sub_name} (n={len(m_ids)})] ================")
        print(f"Baseline: PDMS={base_r['pdms']*100:.3f} | NC={base_r['submetrics']['no_at_fault_collisions']*100:.3f} DAC={base_r['submetrics']['drivable_area_compliance']*100:.3f} EP={base_r['submetrics']['ego_progress']*100:.3f} TTC={base_r['submetrics']['time_to_collision_within_bound']*100:.3f}")
        print(f"OOF Rule: w_risk={best_rule[0]} margin={best_rule[1]} risk_cap={best_rule[2]} (val Δ={best_obj*100:+.3f})")
        for mode, rep in (("argmax", arg_r), ("calibrated", cal_r)):
            sm = rep["submetrics"]
            ci = rep["delta_vs_qd"]["ci_95"]
            print(f"  {mode:10s} | PDMS={rep['pdms']*100:.3f} (Δ={rep['delta_vs_qd']['delta']*100:+.3f} [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}])"
                  f" | NC={sm['no_at_fault_collisions']*100:.3f} DAC={sm['drivable_area_compliance']*100:.3f}"
                  f" EP={sm['ego_progress']*100:.3f} TTC={sm['time_to_collision_within_bound']*100:.3f}"
                  f" | win={rep['gross_win']*100:+.3f} loss={-rep['wrong_cost']*100:+.3f} sw={rep['switched']} ({rep['switch_wins']}W/{rep['switch_losses']}L)")
        print(f"  AUPRC: nc={ap['nc']:.3f} dac={ap['dac']:.3f} ttc={ap['ttc']:.3f} sev={ap['sev']:.3f}")
        out_summary[sub_name] = {"baseline": base_r, "argmax": arg_r, "calibrated": cal_r, "auprc": ap}

    (out_dir / "e2e_wm_rm_navtest.json").write_text(json.dumps(out_summary, indent=2))
    print(f"\nSaved E2E report -> {out_dir / 'e2e_wm_rm_navtest.json'}", flush=True)


if __name__ == "__main__":
    main()
