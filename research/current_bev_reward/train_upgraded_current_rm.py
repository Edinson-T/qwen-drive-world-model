"""4-min benchmark: Upgraded RM Backbone (SharedBEVEncoder128 + accel/jerk + TTC probes) + Risk-Aware Multi-Task Loss on 162-drive stratified_6k."""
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
from torch.utils.data import DataLoader, Dataset

from eval_wm_rm_e2e import official_loss, selection_report
from train import compose
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool
from wote_jepa_128 import SharedBEVEncoder128, TrajectoryRewardHead128


class CurrentPoolDataset(Dataset):
    def __init__(self, cache_dir: Path, rows, poses, comp=None, total=None, risks=None):
        self.path = str(cache_dir / "qd_dense.npy")
        self.mmap = None
        self.rows, self.poses = rows, poses
        self.comp, self.total, self.risks = comp, total, risks

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mmap is None:
            self.mmap = np.load(self.path, mmap_mode="r")
        bev = np.array(self.mmap[self.rows[i]], dtype=np.float16)
        if self.comp is None:
            return bev, self.poses[i]
        return bev, self.poses[i], self.comp[i], self.total[i], self.risks[i]


class UpgradedCurrentRMFull(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SharedBEVEncoder128(in_channels=256, dim=128, bev_dropout=0.15, bev_noise=0.05)
        self.rm_head = TrajectoryRewardHead128(dim=128, layers=2, heads=4, dropout=0.15)

    def forward(self, bev0, poses):
        h0 = self.encoder(bev0, apply_aug=self.training)
        return self.rm_head(poses, h0.unsqueeze(1))  # comp_logits, risk_logits, delta


@torch.no_grad()
def predict_all(model, loader, device="cuda"):
    model.eval()
    pl_all, ps_all, rl_all, rs_all, ds_all = [], [], [], [], []
    for batch in loader:
        bev = batch[0].to(device, non_blocking=True).float()
        poses = batch[1].to(device, non_blocking=True).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_log, r_log, d = model(bev, poses)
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
    out = Path("outputs/upgraded_current_rm_strat6k")
    out.mkdir(parents=True, exist_ok=True)

    tr_dir, tr_cache = Path("outputs/navsim_stratified_6k"), Path("outputs/qd_bev_128/stratified_6k")
    te_dir, te_cache = Path("outputs/navsim_frenet_v2_smooth_navtest"), Path("outputs/qd_bev_128/test")

    tr_tokens, tr_drives, tr_fields, tr_scores, tr_poses, tr_comp, tr_total = read_pool(tr_dir)
    te_tokens, te_drives, te_fields, te_scores, te_poses, te_comp, te_total = read_pool(te_dir)
    tr_comp, tr_total = tr_comp.astype(np.float32), tr_total.astype(np.float32)
    te_comp, te_total = te_comp.astype(np.float32), te_total.astype(np.float32)
    tr_risks, te_risks = risk_targets(tr_comp, tr_total), risk_targets(te_comp, te_total)

    tr_idx = json.loads((tr_cache / "qd_dense_index.json").read_text())
    te_idx = json.loads((te_cache / "qd_dense_index.json").read_text())
    tr_rows = np.array([tr_idx[t] for t in tr_tokens], dtype=np.int64)
    te_rows = np.array([te_idx[t] for t in te_tokens], dtype=np.int64)

    uniq_d = sorted(set(tr_drives))
    val_drives = set(uniq_d[::5])
    va_ids = np.flatnonzero(np.isin(tr_drives, list(val_drives)))
    fit_ids = np.flatnonzero(~np.isin(tr_drives, list(val_drives)))
    print(f"[Upgraded Current RM + Risk-Aware Loss | 162-drive] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives)", flush=True)

    fit_ld = DataLoader(CurrentPoolDataset(tr_cache, tr_rows[fit_ids], tr_poses[fit_ids], tr_comp[fit_ids], tr_total[fit_ids], tr_risks[fit_ids]),
                        batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(CurrentPoolDataset(tr_cache, tr_rows[va_ids], tr_poses[va_ids]), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(CurrentPoolDataset(te_cache, te_rows, te_poses), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    yr_fit = torch.as_tensor(tr_risks[fit_ids, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()

    torch.manual_seed(42)
    model = UpgradedCurrentRMFull().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)

    best_va, best_state, bad = 1e9, None, 0
    hist = []
    for ep in range(1, 21):
        t0 = time.time()
        model.train()
        tr_sum, n_b = 0.0, 0
        for bev, poses, yc, yt, yr in fit_ld:
            bev, poses = bev.cuda(non_blocking=True).float(), poses.cuda(non_blocking=True).float()
            yc, yt, yr = yc.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float(), yr.cuda(non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, r_log, d = model(bev, poses)
                loss = official_loss(p_log, r_log, d, yc, yt, yr, pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(loss.item()); n_b += 1
        sched.step()

        vpl, vp, vrl, vr, vd = predict_all(model, va_ld)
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
        print(f"ep={ep:02d} | tr={tr_sum/n_b:.3f} va={va_loss:.3f} | arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) | AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} ({time.time()-t0:.1f}s)", flush=True)
        hist.append({"ep": ep, "tr": tr_sum / n_b, "va": va_loss, "arg": arg_pdms, "nc_ap": nc_ap, "dac_ap": dac_ap, "ttc_ap": ttc_ap})
        if va_loss < best_va:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, out / "rm_fold0.pt")
        else:
            bad += 1
            if bad >= 4:
                print(f"Early stop at ep={ep} (best va={best_va:.3f})", flush=True)
                break

    model.load_state_dict(best_state)
    _, vp, _, vr, vd = predict_all(model, va_ld)
    vtot, vcomp = tr_total[va_ids], tr_comp[va_ids]
    ids_v = np.arange(len(vtot))
    base_nc, base_dac = vcomp[:, 0, 0].mean(), vcomp[:, 0, 1].mean()
    best_rule, best_obj = (0.5, 0.01, 0.05), -1e9
    for w_r, mg, cap in itertools.product((0.0, 0.25, 0.5, 1.0), (0.0, 0.005, 0.01, 0.02, 0.04), (0.03, 0.05, 0.10, 0.20)):
        pk = policy(vp, vr, vd, w_r, mg, cap)
        if vcomp[ids_v, pk, 0].mean() < base_nc - 0.005 or vcomp[ids_v, pk, 1].mean() < base_dac - 0.005:
            continue
        gain = float((vtot[ids_v, pk] - vtot[:, 0]).mean())
        if gain > best_obj:
            best_obj, best_rule = gain, (w_r, mg, cap)

    _, tp, _, tr_, td = predict_all(model, te_ld)
    cs = compose(torch.as_tensor(tp)).numpy()
    bl = 0.5 * (cs - cs[:, :1]) + 0.5 * td
    pk_arg = bl.argmax(1)
    pk_cal = policy(tp, tr_, td, *best_rule)

    print(f"\n================ [Upgraded Current RM (162-drive) | FULL 12,146 NAVTEST (90.569 BASE)] ================")
    print(f"OOF Rule: w_risk={best_rule[0]} margin={best_rule[1]} risk_cap={best_rule[2]} (val Δ={best_obj*100:+.3f})")
    res_json = {"rule": {"w_risk": best_rule[0], "margin": best_rule[1], "risk_cap": best_rule[2], "val_delta": best_obj}, "history": hist}
    for mode, pk in (("argmax", pk_arg), ("calibrated", pk_cal)):
        r = selection_report(te_scores, te_drives, te_fields, pk)
        sm, ci = r["submetrics"], r["delta_vs_qd"]["ci_95"]
        print(f"  {mode:10s} | PDMS={r['pdms']*100:.3f} (Δ={r['delta_vs_qd']['delta']*100:+.3f} [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]) | "
              f"NC={sm['no_at_fault_collisions']*100:.3f} DAC={sm['drivable_area_compliance']*100:.3f} "
              f"EP={sm['ego_progress']*100:.3f} TTC={sm['time_to_collision_within_bound']*100:.3f} Comf={sm['comfort']*100:.3f} | "
              f"win={r['gross_win']*100:+.3f} loss={-r['wrong_cost']*100:+.3f} sw={r['switched']} ({r['switch_wins']}W/{r['switch_losses']}L)")
        res_json[mode] = r
    ap = {k: average_precision(te_risks[:, :, i], tr_[:, :, i]) for i, k in enumerate(("nc", "dac", "ttc", "sev"))}
    print(f"  AUPRC: nc={ap['nc']:.3f} dac={ap['dac']:.3f} ttc={ap['ttc']:.3f} sev={ap['sev']:.3f}")
    res_json["auprc"] = ap
    (out / "navtest_results.json").write_text(json.dumps(res_json, indent=2))


if __name__ == "__main__":
    main()
