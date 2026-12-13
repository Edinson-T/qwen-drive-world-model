"""Train & eval Scheme A (WoTE/JEPA Unified Native-128x128 Joint WM + RM) on FULL 12,146 navtest."""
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eval_wm_rm_e2e import build_hist_for_pool, official_loss, selection_report
from train import compose
from train_bev_wm import BEV_BOUNDS, FUT_OFFSETS, HIST_OFFSETS, make_base_grid, rel_transform, warp_seq
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool
from wote_jepa_128 import JointWoTEJEPA128


def build_joint_train_index(tokens, meta_dir: Path, cache_dir: Path):
    """For every train pool token, align hist4 + optional step-masked future 1..5s."""
    row_map = json.loads((cache_dir / "qd_dense_index.json").read_text())
    tok_to_pool = {t: i for i, t in enumerate(tokens)}
    N = len(tokens)
    hr = np.zeros((N, 4), dtype=np.int64)
    ht = np.zeros((N, 4, 4), dtype=np.float32); ht[..., 0] = 1.0
    fr = np.zeros((N, 5), dtype=np.int64)
    ft = np.zeros((N, 5, 4), dtype=np.float32); ft[..., 0] = 1.0
    fm = np.zeros((N, 5), dtype=np.float32)
    has_h4 = np.zeros(N, dtype=bool)
    filled = np.zeros(N, dtype=bool)

    for p in sorted(meta_dir.glob("*.pkl")):
        log = pickle.load(p.open("rb"))
        for i, fr0 in enumerate(log):
            tok0 = fr0["token"]
            if tok0 not in tok_to_pool or tok0 not in row_map:
                continue
            pid = tok_to_pool[tok0]
            avail, ok_h = [], True
            for d in HIST_OFFSETS:
                j = i + d
                if 0 <= j < len(log) and log[j]["token"] in row_map:
                    avail.append((row_map[log[j]["token"]], rel_transform(fr0, log[j])))
                else:
                    avail.append(None); ok_h = False
            first_ok = next(x for x in avail if x is not None)
            for ti, x in enumerate(avail):
                r, tf = first_ok if x is None else x
                hr[pid, ti] = r; ht[pid, ti] = tf
            has_h4[pid] = ok_h

            for fi, d in enumerate(FUT_OFFSETS):
                j = i + d
                if j < len(log) and log[j]["token"] in row_map:
                    fr[pid, fi] = row_map[log[j]["token"]]
                    ft[pid, fi] = rel_transform(fr0, log[j])
                    fm[pid, fi] = 1.0
                else:
                    fr[pid, fi] = row_map[tok0]
                    ft[pid, fi] = [1.0, 0.0, 0.0, 0.0]
                    fm[pid, fi] = 0.0
            filled[pid] = True
    assert filled.all(), f"Missing {(~filled).sum()} train pool tokens"
    return hr, ht, fr, ft, fm, has_h4


class JointDataset(Dataset):
    def __init__(self, cache_dir: Path, hr, ht, poses, fr=None, ft=None, fm=None, comp=None, total=None, risks=None):
        self.path = str(cache_dir / "qd_dense.npy")
        self.mmap = None
        self.hr, self.ht, self.poses = hr, ht, poses
        self.fr, self.ft, self.fm = fr, ft, fm
        self.comp, self.total, self.risks = comp, total, risks

    def __len__(self):
        return len(self.hr)

    def __getitem__(self, i):
        if self.mmap is None:
            self.mmap = np.load(self.path, mmap_mode="r")
        h_bev = np.stack([np.array(self.mmap[r], dtype=np.float16) for r in self.hr[i]], axis=0)
        if self.fr is None:
            return h_bev, self.ht[i], self.poses[i]
        f_bev = np.stack([np.array(self.mmap[r], dtype=np.float16) for r in self.fr[i]], axis=0)
        return h_bev, self.ht[i], self.poses[i], f_bev, self.ft[i], self.fm[i], self.comp[i], self.total[i], self.risks[i]


def jepa_latent_loss(h_pred, h_tgt, h0, valid_mask, step_mask, motion_boost=3.0):
    """JEPA stop-grad future latent alignment on valid FOV pixels (covers t=1..5s)."""
    m = valid_mask * step_mask[:, :, None, None, None]
    denom = m.sum().clamp_min(1.0)
    with torch.no_grad():
        diff0 = (h_tgt - h0.unsqueeze(1)).abs().mean(dim=2, keepdim=True)
        mean_d = (diff0 * m).sum() / denom
        w = m * (1.0 + motion_boost * (diff0 / mean_d.clamp_min(1e-4)).clamp(0.0, 5.0))
    w_denom = w.sum().clamp_min(1.0)
    l1 = (F.smooth_l1_loss(h_pred, h_tgt, beta=0.1, reduction="none").mean(dim=2, keepdim=True) * w).sum() / w_denom
    cos = ((1.0 - F.cosine_similarity(h_pred, h_tgt, dim=2, eps=1e-6).unsqueeze(2)) * w).sum() / w_denom
    return l1 + 0.5 * cos


@torch.no_grad()
def predict_joint(model, loader, xx, yy, wm_steps=4, device="cuda"):
    model.eval()
    pl_all, ps_all, rl_all, rs_all, ds_all = [], [], [], [], []
    for batch in loader:
        h_raw = batch[0].to(device, non_blocking=True).float()
        h_tf = batch[1].to(device, non_blocking=True).float()
        poses = batch[2].to(device, non_blocking=True).float()
        z0 = h_raw[:, -1]
        h_w, _ = warp_seq(h_raw, h_tf, xx, yy, fill_ref=z0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_log, r_log, d, _, _ = model(h_w, poses, wm_steps=wm_steps)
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
    ap.add_argument("--output", type=Path, default=Path("outputs/wote_jepa_128_v1"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--jepa-weight", type=float, default=2.0)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    tr_cache, te_cache = Path("outputs/qd_bev_128/train"), Path("outputs/qd_bev_128/test")
    tr_meta, te_meta = Path("outputs/navsim_rm_10000/cohort_metadata"), Path("outputs/navsim_navtest_current_bev/cohort_metadata")

    tr_tokens, tr_drives, tr_fields, tr_scores, tr_poses, tr_comp, tr_total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    te_tokens, te_drives, te_fields, te_scores, te_poses, te_comp, te_total = read_pool(Path("outputs/navsim_frenet_v2_smooth_navtest"))
    tr_comp, tr_total = tr_comp.astype(np.float32), tr_total.astype(np.float32)
    te_comp, te_total = te_comp.astype(np.float32), te_total.astype(np.float32)
    tr_risks, te_risks = risk_targets(tr_comp, tr_total), risk_targets(te_comp, te_total)

    tr_hr, tr_ht, tr_fr, tr_ft, tr_fm, tr_h4 = build_joint_train_index(tr_tokens, tr_meta, tr_cache)
    te_hr, te_ht, te_h4 = build_hist_for_pool(te_tokens, te_meta, te_cache)

    # Use all train frames with at least +1s future (6,554) so EVERY batch supervises both JEPA + RM cleanly
    use_m = tr_fm[:, 0] > 0.5
    uniq_d = sorted(set(tr_drives))
    val_drives = set(uniq_d[::5])
    va_ids = np.flatnonzero(use_m & np.isin(tr_drives, list(val_drives)))
    fit_ids = np.flatnonzero(use_m & ~np.isin(tr_drives, list(val_drives)))
    print(f"[WoTE/JEPA-128 Fold 0] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives) | navtest FULL={len(te_tokens)}", flush=True)

    fit_ld = DataLoader(JointDataset(tr_cache, tr_hr[fit_ids], tr_ht[fit_ids], tr_poses[fit_ids],
                                     tr_fr[fit_ids], tr_ft[fit_ids], tr_fm[fit_ids],
                                     tr_comp[fit_ids], tr_total[fit_ids], tr_risks[fit_ids]),
                        batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(JointDataset(tr_cache, tr_hr[va_ids], tr_ht[va_ids], tr_poses[va_ids]),
                       batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(JointDataset(te_cache, te_hr, te_ht, te_poses),
                       batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    yr_fit = torch.as_tensor(tr_risks[fit_ids, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()

    torch.manual_seed(42)
    model = JointWoTEJEPA128(dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4, grad_ckpt=True).cuda()
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"JointWoTEJEPA128 trainable params: {n_p:.2f}M", flush=True)

    # 1-second startup shape check
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _p, _r, _d, _hf, _h0 = model(torch.zeros(2, 4, 256, 128, 128, device="cuda"), torch.zeros(2, 16, 8, 3, device="cuda"), wm_steps=5)
        assert _p.shape == (2, 16, 5) and _r.shape == (2, 16, 4) and _d.shape == (2, 16) and _hf.shape == (2, 5, 128, 128, 128)
    print("Startup shape check PASSED!", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    best_va, best_state, bad = 1e9, None, 0
    hist_log = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        rm_sum, jepa_sum, n_b = 0.0, 0.0, 0
        for h_raw, h_tf, poses, f_raw, f_tf, f_m, yc, yt, yr in fit_ld:
            h_raw = h_raw.cuda(non_blocking=True).float()
            h_tf = h_tf.cuda(non_blocking=True).float()
            poses = poses.cuda(non_blocking=True).float()
            f_raw = f_raw.cuda(non_blocking=True).float()
            f_tf = f_tf.cuda(non_blocking=True).float()
            f_m = f_m.cuda(non_blocking=True).float()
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
                loss = l_rm + args.jepa_weight * l_jepa
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.update_ema()
            rm_sum += float(l_rm.item())
            jepa_sum += float(l_jepa.item())
            n_b += 1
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
        print(f"ep={ep:02d} | tr_rm={rm_sum/n_b:.3f} tr_jepa={jepa_sum/n_b:.3f} va_rm={va_rm:.3f} | "
              f"arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) | "
              f"AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} ({time.time()-t0:.1f}s)", flush=True)
        hist_log.append({"ep": ep, "tr_rm": rm_sum / n_b, "tr_jepa": jepa_sum / n_b, "va_rm": va_rm,
                         "arg": arg_pdms, "nc_ap": nc_ap, "dac_ap": dac_ap, "ttc_ap": ttc_ap})
        if va_rm < best_va:
            best_va, bad = va_rm, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.output / "joint_fold0.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stop at ep={ep} (best va_rm={best_va:.3f})", flush=True)
                break

    model.load_state_dict(best_state)
    _, vp, _, vr, vd = predict_joint(model, va_ld, xx, yy, wm_steps=4)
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

    _, tp, _, tr_, td = predict_joint(model, te_ld, xx, yy, wm_steps=4)
    cs = compose(torch.as_tensor(tp)).numpy()
    bl = 0.5 * (cs - cs[:, :1]) + 0.5 * td
    pk_arg = bl.argmax(1)
    pk_cal = policy(tp, tr_, td, *best_rule)

    out_summary = {"rule": {"w_risk": best_rule[0], "margin": best_rule[1], "risk_cap": best_rule[2], "val_delta": best_obj}, "history": hist_log}
    for sub_name, mask in [("FULL_12146 (90.569 BASE)", np.ones(len(te_tokens), dtype=bool)), ("FULL_HIST4_6888", te_h4)]:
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
        print(f"\n================ [Scheme A WoTE/JEPA-128 | {sub_name} (n={len(m_ids)})] ================")
        print(f"Baseline: PDMS={base_r['pdms']*100:.3f} | NC={base_r['submetrics']['no_at_fault_collisions']*100:.3f} DAC={base_r['submetrics']['drivable_area_compliance']*100:.3f} EP={base_r['submetrics']['ego_progress']*100:.3f} TTC={base_r['submetrics']['time_to_collision_within_bound']*100:.3f}")
        print(f"OOF Rule: w_risk={best_rule[0]} margin={best_rule[1]} risk_cap={best_rule[2]} (val Δ={best_obj*100:+.3f})")
        for mode, rep in (("argmax", arg_r), ("calibrated", cal_r)):
            sm = rep["submetrics"]
            ci = rep["delta_vs_qd"]["ci_95"]
            print(f"  {mode:10s} | PDMS={rep['pdms']*100:.3f} (Δ={rep['delta_vs_qd']['delta']*100:+.3f} [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}])"
                  f" | NC={sm['no_at_fault_collisions']*100:.3f} DAC={sm['drivable_area_compliance']*100:.3f}"
                  f" EP={sm['ego_progress']*100:.3f} TTC={sm['time_to_collision_within_bound']*100:.3f}"
                  f" Comf={sm['comfort']*100:.3f}"
                  f" | win={rep['gross_win']*100:+.3f} loss={-rep['wrong_cost']*100:+.3f} sw={rep['switched']} ({rep['switch_wins']}W/{rep['switch_losses']}L)")
        print(f"  AUPRC: nc={ap['nc']:.3f} dac={ap['dac']:.3f} ttc={ap['ttc']:.3f} sev={ap['sev']:.3f}")
        out_summary[sub_name] = {"baseline": base_r, "argmax": arg_r, "calibrated": cal_r, "auprc": ap}

    (args.output / "navtest_results.json").write_text(json.dumps(out_summary, indent=2))
    print(f"\nSaved Scheme A report -> {args.output / 'navtest_results.json'}", flush=True)


if __name__ == "__main__":
    main()
