"""Step 1 clean check: Current QD (t=0) vs Oracle Future QD (t=0..4s, ego-warped to t=0)."""
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pyquaternion import Quaternion
from torch.utils.data import DataLoader, Dataset

from model_v2 import TrajectoryBEVRewardV2
from oracle_reward import compare
from train import compose, objective
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool

BEV_BOUNDS = (-14.336, 51.2, -32.768, 32.768)
FUTURE_STEPS = (2, 4, 6, 8)          # +1, +2, +3, +4s at 2 Hz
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
    }


def build_seq_index(tokens, meta_dir: Path, cache_dir: Path):
    row_map = json.loads((cache_dir / "qd_dense_index.json").read_text())
    tok_to_pool = {t: i for i, t in enumerate(tokens)}

    pool_ids, seq_rows, rel_tf = [], [], []
    for p in sorted(meta_dir.glob("*.pkl")):
        log = pickle.load(p.open("rb"))
        for i, fr in enumerate(log):
            tok = fr["token"]
            if tok not in tok_to_pool or tok not in row_map:
                continue
            if i + FUTURE_STEPS[-1] >= len(log):
                continue
            f_toks = [log[i + d]["token"] for d in FUTURE_STEPS]
            if not all(ft in row_map for ft in f_toks):
                continue

            p0 = np.asarray(fr["ego2global_translation"][:2], dtype=np.float64)
            y0 = Quaternion(*fr["ego2global_rotation"]).yaw_pitch_roll[0]
            tfs = []
            for d in FUTURE_STEPS:
                fk = log[i + d]
                pk = np.asarray(fk["ego2global_translation"][:2], dtype=np.float64)
                yk = Quaternion(*fk["ego2global_rotation"]).yaw_pitch_roll[0]
                dpsi = y0 - yk
                ck, sk = np.cos(yk), np.sin(yk)
                dp = p0 - pk
                dtx = ck * dp[0] + sk * dp[1]
                dty = -sk * dp[0] + ck * dp[1]
                tfs.append([np.cos(dpsi), np.sin(dpsi), dtx, dty])

            pool_ids.append(tok_to_pool[tok])
            seq_rows.append([row_map[tok]] + [row_map[ft] for ft in f_toks])
            rel_tf.append(tfs)

    return (
        np.asarray(pool_ids, dtype=np.int64),
        np.asarray(seq_rows, dtype=np.int64),
        np.asarray(rel_tf, dtype=np.float32),
    )


def make_base_grid(h=128, w=128, bounds=BEV_BOUNDS, device="cuda"):
    x0, x1, y0, y1 = bounds
    dx, dy = (x1 - x0) / w, (y1 - y0) / h
    xs = torch.linspace(x0 + dx / 2, x1 - dx / 2, w, device=device)
    ys = torch.linspace(y0 + dy / 2, y1 - dy / 2, h, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return xx, yy


def warp_future_batch(bev0, fut, rel_tf, xx, yy, bounds=BEV_BOUNDS):
    """Warp future BEVs [B, K, C, H, W] to t=0 ego frame; fill out-of-FOV behind ego with bev0."""
    x0, x1, y0, y1 = bounds
    B, K, C, H, W = fut.shape
    c = rel_tf[..., 0].view(B * K, 1, 1)
    s = rel_tf[..., 1].view(B * K, 1, 1)
    tx = rel_tf[..., 2].view(B * K, 1, 1)
    ty = rel_tf[..., 3].view(B * K, 1, 1)

    xk = c * xx.unsqueeze(0) - s * yy.unsqueeze(0) + tx
    yk = s * xx.unsqueeze(0) + c * yy.unsqueeze(0) + ty
    u = 2.0 * (xk - x0) / (x1 - x0) - 1.0
    v = 2.0 * (yk - y0) / (y1 - y0) - 1.0
    grid = torch.stack((u, v), dim=-1).to(fut.dtype)
    warped = F.grid_sample(
        fut.reshape(B * K, C, H, W), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    ).view(B, K, C, H, W)
    valid = ((u >= -1.0) & (u <= 1.0) & (v >= -1.0) & (v <= 1.0)).view(B, K, 1, H, W).to(fut.dtype)
    return warped * valid + bev0.unsqueeze(1) * (1.0 - valid)


class SeqBEVDataset(Dataset):
    def __init__(self, cache_dir: Path, seq_rows, rel_tf, poses, comp=None, total=None, risks=None, use_future=True):
        self.path = str(cache_dir / "qd_dense.npy")
        self.mmap = None
        self.seq_rows = seq_rows
        self.rel_tf = rel_tf
        self.poses = poses
        self.comp = comp
        self.total = total
        self.risks = risks
        self.use_future = use_future

    def __len__(self):
        return len(self.seq_rows)

    def __getitem__(self, i):
        if self.mmap is None:
            self.mmap = np.load(self.path, mmap_mode="r")
        rows = self.seq_rows[i]
        bev0 = np.array(self.mmap[rows[0]], dtype=np.float16)
        item = [bev0, self.poses[i]]
        if self.use_future:
            fut = np.stack([np.array(self.mmap[r], dtype=np.float16) for r in rows[1:]], axis=0)
            item.extend([fut, self.rel_tf[i]])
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
def predict(model, loader, use_future, xx, yy, device="cuda"):
    model.eval()
    pl_all, ps_all, rl_all, rs_all, ds_all = [], [], [], [], []
    for batch in loader:
        bev0 = batch[0].to(device, non_blocking=True).float()
        poses = batch[1].to(device, non_blocking=True).float()
        fut = None
        if use_future:
            fut_raw = batch[2].to(device, non_blocking=True).float()
            tf = batch[3].to(device, non_blocking=True).float()
            fut = warp_future_batch(bev0, fut_raw, tf, xx, yy)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_log, r_log, d = model(
                poses, bev0, future_bev=fut, future_seconds=FUTURE_SECONDS if use_future else None,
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


def fit_and_eval(tag, use_future, tr_pack, va_pack, te_pack, xx, yy, device="cuda"):
    print(f"\n================ [{tag}] ================", flush=True)
    tr_ds = SeqBEVDataset(tr_pack["cache"], tr_pack["rows"], tr_pack["tf"], tr_pack["poses"],
                          tr_pack["comp"], tr_pack["total"], tr_pack["risks"], use_future=use_future)
    va_ds = SeqBEVDataset(va_pack["cache"], va_pack["rows"], va_pack["tf"], va_pack["poses"],
                          va_pack["comp"], va_pack["total"], va_pack["risks"], use_future=use_future)
    te_ds = SeqBEVDataset(te_pack["cache"], te_pack["rows"], te_pack["tf"], te_pack["poses"],
                          use_future=use_future)

    tr_ld = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    # Positive class weights on fit split (same as official train_history / train_current_qd_oof)
    yr_fit = torch.as_tensor(tr_pack["risks"][:, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).to(device)

    torch.manual_seed(42)
    model = TrajectoryBEVRewardV2(
        hidden=128, layers=2, heads=4, dropout=0.15, in_channels=256,
        bev_bounds=BEV_BOUNDS, bev_dropout=0.15, bev_noise=0.05,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)

    best_va, best_state, bad = 1e9, None, 0
    for ep in range(1, 21):
        t0 = time.time()
        model.train()
        tr_loss, n_b = 0.0, 0
        for batch in tr_ld:
            bev0 = batch[0].to(device, non_blocking=True).float()
            poses = batch[1].to(device, non_blocking=True).float()
            idx = 2
            fut = None
            if use_future:
                fut_raw = batch[2].to(device, non_blocking=True).float()
                tf = batch[3].to(device, non_blocking=True).float()
                fut = warp_future_batch(bev0, fut_raw, tf, xx, yy)
                idx = 4
            yc, yt, yr = [b.to(device, non_blocking=True).float() for b in batch[idx:idx + 3]]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, r_log, d = model(
                    poses, bev0, future_bev=fut, future_seconds=FUTURE_SECONDS if use_future else None,
                    return_risk=True, return_delta=True,
                )
                d = d.squeeze(-1)
                loss = official_loss(p_log, r_log, d, yc, yt, yr, pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        vpl, vp, vrl, vr, vd = predict(model, va_ld, use_future, xx, yy, device)
        with torch.no_grad():
            va_loss = float(official_loss(
                vpl, vrl, torch.as_tensor(vd),
                torch.as_tensor(va_pack["comp"]), torch.as_tensor(va_pack["total"]),
                torch.as_tensor(va_pack["risks"]), pos_w.cpu(),
            ).item())
        cs = compose(torch.as_tensor(vp)).numpy()
        bl = 0.5 * (cs - cs[:, :1]) + 0.5 * vd
        arg_pdms = float(va_pack["total"][np.arange(len(vp)), bl.argmax(1)].mean()) * 100
        nc_ap = average_precision(va_pack["risks"][:, :, 0], vr[:, :, 0]) or 0.0
        dac_ap = average_precision(va_pack["risks"][:, :, 1], vr[:, :, 1]) or 0.0
        ttc_ap = average_precision(va_pack["risks"][:, :, 2], vr[:, :, 2]) or 0.0
        print(f"ep={ep:02d} | tr={tr_loss/n_b:.3f} va={va_loss:.3f} | arg={arg_pdms:.2f}(base {va_pack['total'][:,0].mean()*100:.2f}) | AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} ({time.time()-t0:.1f}s)", flush=True)
        if va_loss < best_va:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                print(f"Early stop at ep={ep} (best va={best_va:.3f})", flush=True)
                break

    model.load_state_dict(best_state)
    _, vp, _, vr, vd = predict(model, va_ld, use_future, xx, yy, device)
    best_rule, best_obj = (0.5, 0.01, 0.05), -1e9
    vtot, vcomp = va_pack["total"], va_pack["comp"]
    ids_v = np.arange(len(vtot))
    base_nc, base_dac = vcomp[:, 0, 0].mean(), vcomp[:, 0, 1].mean()
    for w_r, mg, cap in itertools.product((0.0, 0.25, 0.5, 1.0), (0.0, 0.005, 0.01, 0.02, 0.04), (0.03, 0.05, 0.10, 0.20, 0.35)):
        pk = policy(vp, vr, vd, w_r, mg, cap)
        if vcomp[ids_v, pk, 0].mean() < base_nc - 0.005 or vcomp[ids_v, pk, 1].mean() < base_dac - 0.005:
            continue
        gain = float((vtot[ids_v, pk] - vtot[:, 0]).mean())
        if gain > best_obj:
            best_obj, best_rule = gain, (w_r, mg, cap)

    _, tp, _, tr_, td = predict(model, te_ld, use_future, xx, yy, device)
    cs = compose(torch.as_tensor(tp)).numpy()
    bl = 0.5 * (cs - cs[:, :1]) + 0.5 * td
    pk_arg = bl.argmax(1)
    pk_cal = policy(tp, tr_, td, *best_rule)

    te_rep_arg = selection_report(te_pack["scores"], te_pack["drives"], te_pack["fields"], pk_arg)
    te_rep_cal = selection_report(te_pack["scores"], te_pack["drives"], te_pack["fields"], pk_cal)
    ap = {
        "nc": average_precision(te_pack["risks"][:, :, 0], tr_[:, :, 0]),
        "dac": average_precision(te_pack["risks"][:, :, 1], tr_[:, :, 1]),
        "ttc": average_precision(te_pack["risks"][:, :, 2], tr_[:, :, 2]),
        "sev": average_precision(te_pack["risks"][:, :, 3], tr_[:, :, 3]),
    }
    print(f"OOF Locked Rule: w_risk={best_rule[0]} margin={best_rule[1]} risk_cap={best_rule[2]} (val Δ={best_obj*100:+.3f})")
    for mode, rep in (("argmax", te_rep_arg), ("calibrated", te_rep_cal)):
        sm = rep["submetrics"]
        ci = rep["delta_vs_qd"]["ci_95"]
        print(f"  {mode:10s} | PDMS={rep['pdms']*100:.3f} (Δ={rep['delta_vs_qd']['delta']*100:+.3f} [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}])"
              f" | NC={sm['no_at_fault_collisions']*100:.3f} DAC={sm['drivable_area_compliance']*100:.3f}"
              f" EP={sm['ego_progress']*100:.3f} TTC={sm['time_to_collision_within_bound']*100:.3f}"
              f" | sw={rep['switched']} (win={rep['switch_wins']} loss={rep['switch_losses']})", flush=True)
    print(f"  NAVTEST AUPRC: nc={ap['nc']:.3f} dac={ap['dac']:.3f} ttc={ap['ttc']:.3f} sev={ap['sev']:.3f}", flush=True)


def main():
    tr_tokens, tr_drives, tr_fields, tr_scores, tr_poses, tr_comp, tr_total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    te_tokens, te_drives, te_fields, te_scores, te_poses, te_comp, te_total = read_pool(Path("outputs/navsim_frenet_v2_smooth_navtest"))
    tr_comp, tr_total = tr_comp.astype(np.float32), tr_total.astype(np.float32)
    te_comp, te_total = te_comp.astype(np.float32), te_total.astype(np.float32)
    tr_risks = risk_targets(tr_comp, tr_total)
    te_risks = risk_targets(te_comp, te_total)

    tr_cache, te_cache = Path("outputs/qd_bev_128/train"), Path("outputs/qd_bev_128/test")
    tr_ids, tr_rows, tr_tf = build_seq_index(tr_tokens, Path("outputs/navsim_rm_10000/cohort_metadata"), tr_cache)
    te_ids, te_rows, te_tf = build_seq_index(te_tokens, Path("outputs/navsim_navtest_current_bev/cohort_metadata"), te_cache)
    print(f"Matched complete 4s sequences: train={len(tr_ids)}, navtest={len(te_ids)}", flush=True)

    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")
    uniq_d = sorted(set(tr_drives[tr_ids]))
    val_drives = set(uniq_d[::5])
    va_m = np.array([tr_drives[i] in val_drives for i in tr_ids])
    fit_m = ~va_m
    print(f"Train Fold 0 split: fit={fit_m.sum()} ({len(uniq_d)-len(val_drives)} drives), val={va_m.sum()} ({len(val_drives)} drives)", flush=True)

    def pack(cache, ids, rows, tf, poses, comp, total, risks, scores=None, drives=None, fields=None):
        d = dict(cache=cache, rows=rows, tf=tf, poses=poses[ids], comp=comp[ids], total=total[ids], risks=risks[ids])
        if scores is not None:
            d["scores"] = scores[ids]
            d["drives"] = drives[ids]
            d["fields"] = fields
        return d

    tr_pack = pack(tr_cache, tr_ids[fit_m], tr_rows[fit_m], tr_tf[fit_m], tr_poses, tr_comp, tr_total, tr_risks)
    va_pack = pack(tr_cache, tr_ids[va_m], tr_rows[va_m], tr_tf[va_m], tr_poses, tr_comp, tr_total, tr_risks)
    te_pack = pack(te_cache, te_ids, te_rows, te_tf, te_poses, te_comp, te_total, te_risks, te_scores, te_drives, te_fields)

    base_rep = selection_report(te_pack["scores"], te_pack["drives"], te_pack["fields"], np.zeros(len(te_ids), dtype=np.int64))
    sm = base_rep["submetrics"]
    print(f"\n[NAVTEST 2,944 BASELINE] PDMS={base_rep['pdms']*100:.3f} | Oracle={te_pack['total'].max(1).mean()*100:.3f}"
          f" | NC={sm['no_at_fault_collisions']*100:.3f} DAC={sm['drivable_area_compliance']*100:.3f}"
          f" EP={sm['ego_progress']*100:.3f} TTC={sm['time_to_collision_within_bound']*100:.3f}", flush=True)

    fit_and_eval("A. Current QD (t=0 only)", False, tr_pack, va_pack, te_pack, xx, yy)
    fit_and_eval("B. Oracle Future QD (t=0..4s warped + FOV fill)", True, tr_pack, va_pack, te_pack, xx, yy)


if __name__ == "__main__":
    main()
