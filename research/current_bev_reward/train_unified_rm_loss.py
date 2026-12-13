"""4-min test: Unified 2-Head RM Loss (Listwise KL + Delta SmoothL1 + Severe-Drop Risk, scalar-only for NAVSIM & Waymo RFS)."""
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eval_wm_rm_e2e import selection_report
from train_current_qd_oof import average_precision
from train_scale import read_pool
from wote_jepa_128 import SharedBEVEncoder128, TrajectoryRewardHead128


class ScalarPoolDataset(Dataset):
    def __init__(self, cache_dir: Path, rows, poses, total=None):
        self.path = str(cache_dir / "qd_dense.npy")
        self.mmap = None
        self.rows, self.poses, self.total = rows, poses, total

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mmap is None:
            self.mmap = np.load(self.path, mmap_mode="r")
        bev = np.array(self.mmap[self.rows[i]], dtype=np.float16)
        return (bev, self.poses[i]) if self.total is None else (bev, self.poses[i], self.total[i])


class Unified2HeadRM(nn.Module):
    """Exact same upgraded RM backbone, outputting ONLY 2 scalar-driven heads: delta_hat [B,16] + severe_risk_logit [B,16]."""
    def __init__(self):
        super().__init__()
        self.encoder = SharedBEVEncoder128(in_channels=256, dim=128, bev_dropout=0.15, bev_noise=0.05)
        self.rm_head = TrajectoryRewardHead128(dim=128, layers=2, heads=4, dropout=0.15)

    def forward(self, bev0, poses):
        h0 = self.encoder(bev0, apply_aug=self.training)
        _, r_logits, delta = self.rm_head(poses, h0.unsqueeze(1))
        delta_hat = delta - delta[:, :1]       # delta_hat[:, 0] == 0 by construction
        sev_logit = r_logits[:, :, 3]          # single scalar tail-risk logit [B, 16]
        return delta_hat, sev_logit


def unified_rm_loss(delta_hat, sev_logit, y_total, pos_w, tau=0.05, severe_thr=0.10):
    """Domain-agnostic 2-head loss using ONLY scalar total score S (PDMS on NAVSIM / RFS on Waymo)."""
    d_true = y_total - y_total[:, :1]
    y_sev = (d_true < -severe_thr + 1e-8).float()

    # 1) Listwise Softmax KL (top-1 preference ordering)
    log_p = F.log_softmax(delta_hat.float() / tau, dim=-1)
    q = F.softmax(y_total.float() / tau, dim=-1)
    kl_l = F.kl_div(log_p, q, reduction="batchmean")

    # 2) Calibrated relative gain magnitude (in true PDMS/RFS units)
    delta_l = F.smooth_l1_loss(delta_hat.float()[:, 1:], d_true[:, 1:], beta=0.05)

    # 3) Positive-weighted + hard-negative severe-drop tail-risk BCE
    rk, tg = sev_logit.float()[:, 1:], y_sev[:, 1:]
    bce = F.binary_cross_entropy_with_logits(rk, tg, pos_weight=pos_w, reduction="none")
    hard_score = delta_hat.float()[:, 1:].detach().masked_fill(tg < 0.5, -torch.inf)
    hard_idx = hard_score.topk(3, dim=1).indices
    hard_mask = torch.zeros_like(hard_score, dtype=torch.bool).scatter_(1, hard_idx, True) & hard_score.isfinite()
    risk_l = (bce * (1.0 + hard_mask.to(bce.dtype))).mean()

    total = kl_l + 5.0 * delta_l + 1.0 * risk_l
    return total, float(kl_l.item()), float(delta_l.item()), float(risk_l.item())


def unified_policy(delta_hat, sev_prob, w_risk, margin, risk_cap):
    utility = delta_hat - w_risk * sev_prob
    viable = (utility > margin) & (sev_prob <= risk_cap)
    viable[:, 0] = True
    utility[:, 0] = 0.0
    return np.where(viable, utility, -np.inf).argmax(1)


@torch.no_grad()
def predict_unified(model, loader, device="cuda"):
    model.eval()
    dl_all, rl_all, rp_all = [], [], []
    for batch in loader:
        bev = batch[0].to(device, non_blocking=True).float()
        poses = batch[1].to(device, non_blocking=True).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dh, rl = model(bev, poses)
        dl_all.append(dh.float().cpu())
        rl_all.append(rl.float().cpu())
        rp_all.append(torch.sigmoid(rl.float()).cpu().numpy())
    return torch.cat(dl_all, 0), torch.cat(rl_all, 0), np.concatenate(rp_all, 0)


def main():
    out = Path("outputs/unified_rm_loss_strat6k")
    out.mkdir(parents=True, exist_ok=True)

    tr_dir, tr_cache = Path("outputs/navsim_stratified_6k"), Path("outputs/qd_bev_128/stratified_6k")
    te_dir, te_cache = Path("outputs/navsim_frenet_v2_smooth_navtest"), Path("outputs/qd_bev_128/test")

    tr_tokens, tr_drives, tr_fields, tr_scores, tr_poses, _, tr_total = read_pool(tr_dir)
    te_tokens, te_drives, te_fields, te_scores, te_poses, _, te_total = read_pool(te_dir)
    tr_total, te_total = tr_total.astype(np.float32), te_total.astype(np.float32)

    tr_idx = json.loads((tr_cache / "qd_dense_index.json").read_text())
    te_idx = json.loads((te_cache / "qd_dense_index.json").read_text())
    tr_rows = np.array([tr_idx[t] for t in tr_tokens], dtype=np.int64)
    te_rows = np.array([te_idx[t] for t in te_tokens], dtype=np.int64)

    uniq_d = sorted(set(tr_drives))
    val_drives = set(uniq_d[::5])
    va_ids = np.flatnonzero(np.isin(tr_drives, list(val_drives)))
    fit_ids = np.flatnonzero(~np.isin(tr_drives, list(val_drives)))
    print(f"[Unified 2-Head RM Loss | 162-drive] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives)", flush=True)

    fit_ld = DataLoader(ScalarPoolDataset(tr_cache, tr_rows[fit_ids], tr_poses[fit_ids], tr_total[fit_ids]), batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(ScalarPoolDataset(tr_cache, tr_rows[va_ids], tr_poses[va_ids]), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(ScalarPoolDataset(te_cache, te_rows, te_poses), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    y_sev_fit = ((tr_total[fit_ids] - tr_total[fit_ids, :1]) < -0.10 + 1e-8)[:, 1:]
    pos_w = torch.tensor([(1.0 - y_sev_fit).sum() / max(y_sev_fit.sum(), 1.0)], dtype=torch.float32).clamp(1.0, 12.0).cuda()

    torch.manual_seed(42)
    model = Unified2HeadRM().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)

    best_va, best_state, bad = 1e9, None, 0
    for ep in range(1, 21):
        t0 = time.time()
        model.train()
        tr_sum, n_b = 0.0, 0
        for bev, poses, yt in fit_ld:
            bev, poses, yt = bev.cuda(non_blocking=True).float(), poses.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dh, rl = model(bev, poses)
                loss, _, _, _ = unified_rm_loss(dh, rl, yt, pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(loss.item()); n_b += 1
        sched.step()

        vd_t, vr_t, vr_p = predict_unified(model, va_ld)
        with torch.no_grad():
            va_loss, v_kl, v_dl, v_rk = unified_rm_loss(vd_t, vr_t, torch.as_tensor(tr_total[va_ids]), pos_w.cpu())
            va_loss = float(va_loss.item())
        vd = vd_t.numpy()
        arg_pdms = float(tr_total[va_ids][np.arange(len(vd)), vd.argmax(1)].mean()) * 100
        y_sev_va = ((tr_total[va_ids] - tr_total[va_ids, :1]) < -0.10 + 1e-8).astype(np.float32)
        sev_ap = average_precision(y_sev_va[:, 1:], vr_p[:, 1:]) or 0.0
        print(f"ep={ep:02d} | tr={tr_sum/n_b:.3f} va={va_loss:.3f} (kl={v_kl:.3f} dl={v_dl:.4f} rk={v_rk:.3f}) | arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) | sev_AP={sev_ap:.3f} ({time.time()-t0:.1f}s)", flush=True)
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
    vd_t, _, vr_p = predict_unified(model, va_ld)
    vd = vd_t.numpy()
    vtot = tr_total[va_ids]
    ids_v = np.arange(len(vtot))

    # Purely scalar-based zero-leakage OOF calibration on val: maximize (gain - 1.0 * wrong_cost)
    best_rule, best_obj = (0.25, 0.02, 0.10), -1e9
    for w_r, mg, cap in itertools.product((0.0, 0.1, 0.25, 0.5, 1.0), (0.005, 0.01, 0.02, 0.03, 0.04, 0.05), (0.05, 0.10, 0.15, 0.20, 0.30)):
        pk = unified_policy(vd, vr_p, w_r, mg, cap)
        diff = vtot[ids_v, pk] - vtot[:, 0]
        obj = float(diff.mean()) - 1.0 * float(-np.minimum(diff, 0.0).mean())
        if obj > best_obj:
            best_obj, best_rule = obj, (w_r, mg, cap)

    td_t, _, tr_p = predict_unified(model, te_ld)
    td = td_t.numpy()
    pk_arg = td.argmax(1)
    pk_cal = unified_policy(td, tr_p, *best_rule)
    y_sev_te = ((te_total - te_total[:, :1]) < -0.10 + 1e-8).astype(np.float32)
    te_sev_ap = average_precision(y_sev_te[:, 1:], tr_p[:, 1:])

    print(f"\n================ [Unified 2-Head RM Loss (162d) | FULL 12,146 NAVTEST (90.569 BASE)] ================")
    print(f"OOF Scalar Rule: w_risk={best_rule[0]} margin={best_rule[1]} risk_cap={best_rule[2]} (val obj={best_obj*100:+.3f}) | Navtest Sev_AP={te_sev_ap:.3f}")
    for mode, pk in (("argmax", pk_arg), ("calibrated", pk_cal)):
        r = selection_report(te_scores, te_drives, te_fields, pk)
        sm, ci = r["submetrics"], r["delta_vs_qd"]["ci_95"]
        print(f"  {mode:10s} | PDMS={r['pdms']*100:.3f} (Δ={r['delta_vs_qd']['delta']*100:+.3f} [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]) | "
              f"NC={sm['no_at_fault_collisions']*100:.3f} DAC={sm['drivable_area_compliance']*100:.3f} "
              f"EP={sm['ego_progress']*100:.3f} TTC={sm['time_to_collision_within_bound']*100:.3f} Comf={sm['comfort']*100:.3f} | "
              f"win={r['gross_win']*100:+.3f} loss={-r['wrong_cost']*100:+.3f} sw={r['switched']} ({r['switch_wins']}W/{r['switch_losses']}L)")


if __name__ == "__main__":
    main()
