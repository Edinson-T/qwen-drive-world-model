"""5-Fold Drive-level OOF training & calibration for pure-latent Current QD BEV Reward Model."""
import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from evaluate_expanded import selection_report
from model_v2 import TrajectoryBEVRewardV2
from oracle_reward import compare
from train import compose
RISK_DAMAGE = np.array([0.50, 0.50, 0.25, 0.35], dtype=np.float32)  # NC, DAC, TTC, Severe


def average_precision(label, score):
    y = label.ravel()
    x = score.ravel()
    if not y.any():
        return None
    ids = np.argsort(-x, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(x[ids])), len(ids) - 1]
    tp = np.cumsum(y[ids])[last]
    return float((np.diff(np.r_[0, tp]) * tp / (last + 1)).sum() / tp[-1])


def policy(components, risks, delta_pred, w_risk, margin, risk_cap, delta_std=None, beta_std=0.0):
    comp_score = compose(torch.as_tensor(components)).numpy()
    est_gain = 0.5 * (comp_score - comp_score[:, :1]) + 0.5 * delta_pred
    if delta_std is not None and beta_std > 0.0:
        est_gain = est_gain - beta_std * delta_std
    risk_penalty = (risks * RISK_DAMAGE).sum(axis=-1)
    utility = est_gain - w_risk * risk_penalty
    viable = (utility > margin) & (risks.max(axis=-1) <= risk_cap)
    viable[:, 0] = True
    utility[:, 0] = 0.0
    return np.where(viable, utility, -np.inf).argmax(1)
from train_history import risk_targets
from train_scale import SAFETY, read_pool


class QDBEVDataset(Dataset):
    """Worker-safe lazy mmap reader for large (e.g. 128x128) qd_dense.npy (+ optional train-only aux GT)."""

    def __init__(self, cache_dir: Path, rows: np.ndarray, indices: np.ndarray, aux_gt_path: Path | None = None):
        self.npy_path = str(cache_dir / "qd_dense.npy")
        self.aux_gt_path = str(aux_gt_path) if aux_gt_path is not None else None
        self.rows = rows[indices]
        self.indices = indices
        self._mm = None
        self._gt = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = np.load(self.npy_path, mmap_mode="r")
        bev = torch.from_numpy(np.array(self._mm[self.rows[i]], copy=True))
        if self.aux_gt_path is None:
            return int(self.indices[i]), bev
        if self._gt is None:
            self._gt = np.load(self.aux_gt_path, mmap_mode="r")
        gt0 = torch.from_numpy(np.array(self._gt[self.indices[i], 0], copy=True))  # [8, 128, 128] uint8
        return int(self.indices[i]), bev, gt0


def aux_bev_loss(aux_logits: torch.Tensor, gt_u8: torch.Tensor) -> torch.Tensor:
    """Dense pixel-level BEV map + occupancy shaping loss (training-only, discarded at inference)."""
    aux = aux_logits.float()
    gt = gt_u8.float() / 255.0
    # Binary occupancy (0:veh, 1:ped, 2:oth) + drivable road (6)
    bin_idx = (0, 1, 2, 6)
    bin_logits = aux[:, bin_idx]
    bin_gt = (gt[:, bin_idx] > 0.5).float()
    pw = aux.new_tensor([6.0, 10.0, 6.0, 1.0]).view(1, 4, 1, 1)
    bce = F.binary_cross_entropy_with_logits(bin_logits, bin_gt, pos_weight=pw)
    # Soft Dice on road (ch 6) and vehicles (ch 0) for razor-sharp boundaries
    probs = bin_logits.sigmoid()
    inter = (probs[:, [0, 3]] * bin_gt[:, [0, 3]]).sum(dim=(0, 2, 3))
    denom = probs[:, [0, 3]].sum(dim=(0, 2, 3)) + bin_gt[:, [0, 3]].sum(dim=(0, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    # Continuous EDT channels (3, 4, 5, 7)
    edt_idx = (3, 4, 5, 7)
    edt_l1 = F.smooth_l1_loss(aux[:, edt_idx].sigmoid(), gt[:, edt_idx], beta=0.05)
    return bce + 0.5 * dice + 2.0 * edt_l1


def load_cache_rows(cache_dir: Path, tokens: list[str]) -> np.ndarray:
    index = json.loads((cache_dir / "qd_dense_index.json").read_text())
    missing = [t for t in tokens if t not in index]
    if missing:
        raise KeyError(f"{len(missing)} tokens missing in {cache_dir / 'qd_dense_index.json'} (e.g. {missing[:3]})")
    return np.asarray([index[t] for t in tokens], dtype=np.int64)


def make_drive_folds(drives, disagreement, n_folds=5):
    """Balanced drive-disjoint K-fold split (zero drive leakage across folds)."""
    unique = sorted(set(drives))
    stats = []
    for d in unique:
        m = drives == d
        stats.append((int(disagreement[m].sum()), int(m.sum()), d))
    stats.sort(reverse=True)
    fold_drives = [[] for _ in range(n_folds)]
    fold_unsafe = [0] * n_folds
    fold_total = [0] * n_folds
    for u, n, d in stats:
        k = min(range(n_folds), key=lambda f: (fold_unsafe[f], fold_total[f]))
        fold_drives[k].append(d)
        fold_unsafe[k] += u
        fold_total[k] += n
    return [np.flatnonzero(np.isin(drives, fd)) for fd in fold_drives], fold_drives


def reward_loss_parts(logits, risk, delta_pred, components, risk_tgt, official, pos_weight):
    logits = logits.float()
    risk = risk.float()[:, 1:]
    delta_pred = delta_pred.float()[:, 1:]
    risk_tgt = risk_tgt[:, 1:]

    comp_w = logits.new_tensor([2.0, 2.0, 1.0, 1.5, 0.5])
    spread = (components.amax(1) - components.amin(1))[:, None]
    comp_loss = (
        F.binary_cross_entropy_with_logits(logits, components, reduction="none")
        * (1.0 + 2.0 * spread) * comp_w
    ).mean()

    score = compose(logits.sigmoid())
    true_diff = official[:, :, None] - official[:, None, :]
    pred_diff = score[:, :, None] - score[:, None, :]
    strength = torch.where(true_diff.abs() >= 0.01, true_diff.abs(), 0.0)
    strength = strength / strength.sum((1, 2), keepdim=True).clamp_min(1e-6)
    margin_gap = F.relu(true_diff.abs() - true_diff.sign() * pred_diff)
    rank_loss = (margin_gap * strength).sum((1, 2)).mean()

    true_delta = official[:, 1:] - official[:, :1]
    comp_delta = score[:, 1:] - score[:, :1]
    severe_w = 1.0 + 0.5 * (true_delta < -0.10).float()
    delta_loss = (F.smooth_l1_loss(delta_pred, true_delta, beta=0.02, reduction="none") * severe_w).mean()
    comp_delta_loss = (F.smooth_l1_loss(comp_delta, true_delta, beta=0.02, reduction="none") * severe_w).mean()

    bce_risk = F.binary_cross_entropy_with_logits(risk, risk_tgt, pos_weight=pos_weight, reduction="none")
    hard_score = delta_pred.detach().masked_fill(~risk_tgt.bool().any(-1), -torch.inf)
    hard = hard_score.topk(3, dim=1).indices
    mask = torch.zeros_like(hard_score, dtype=torch.bool).scatter_(1, hard, True) & hard_score.isfinite()
    risk_loss = (bce_risk * (1.0 + mask[..., None].to(bce_risk.dtype))).mean()

    total_loss = comp_loss + 2.0 * rank_loss + 6.0 * comp_delta_loss + 10.0 * delta_loss + 0.8 * risk_loss
    parts = {
        "total": total_loss,
        "comp": comp_loss.detach(),
        "rank": (2.0 * rank_loss).detach(),
        "delta": (6.0 * comp_delta_loss + 10.0 * delta_loss).detach(),
        "risk": (0.8 * risk_loss).detach(),
    }
    return total_loss, parts


def save_fold_monitor(out_dir: Path, fold_idx: int, curve: list[dict], val_base_pdms: float):
    csv_path = out_dir / f"fold{fold_idx}_metrics.csv"
    keys = list(curve[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(curve)

    ep = [r["epoch"] for r in curve]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=130)

    ax = axes[0, 0]
    ax.plot(ep, [r["tr_total"] for r in curve], "o-", label="train_total")
    ax.plot(ep, [r["va_total"] for r in curve], "s-", label="val_total")
    ax.set_title(f"Fold {fold_idx} Total Loss (Train vs Val)")
    ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3); ax.legend()

    ax = axes[0, 1]
    for k in ("va_comp", "va_rank", "va_delta", "va_risk"):
        ax.plot(ep, [r[k] for r in curve], "o-", label=k)
    ax.set_title("Val Decomposed Losses (Weighted)")
    ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3); ax.legend()

    ax = axes[1, 0]
    ax.plot(ep, [r["pair_acc"] for r in curve], "o-", label="val pair_acc")
    ax.plot(ep, [r["d_corr"] for r in curve], "s-", label="val delta_corr (r)")
    ax.plot(ep, [r["arg_pdms"] for r in curve], "^-", label=f"val argmax PDMS (base={val_base_pdms:.3f})")
    ax.axhline(val_base_pdms, color="gray", ls="--", alpha=0.6)
    ax.set_title("Learning Quality: Ranking / Correlation / Argmax")
    ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3); ax.legend()

    ax = axes[1, 1]
    for k in ("nc_ap", "dac_ap", "ttc_ap", "sev_ap"):
        ax.plot(ep, [r[k] for r in curve], "o-", label=k)
    ax.set_title("Val Risk Head AUPRC")
    ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3); ax.legend()

    plt.tight_layout()
    plt.savefig(out_dir / f"fold{fold_idx}_curves.png")
    plt.close(fig)


@torch.inference_mode()
def forecast_fold(model, poses, cache_dir: Path, rows: np.ndarray, ids: np.ndarray, device,
                  batch=16, num_workers=4,
                  labels_gpu=None, risk_gpu=None, official_gpu=None, pos_weight=None):
    model.eval()
    loader = DataLoader(
        QDBEVDataset(cache_dir, rows, ids),
        batch_size=batch,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    ys, rs, ds = [], [], []
    part_buf = {k: [] for k in ("total", "comp", "rank", "delta", "risk")}
    for idx_t, bev_cpu in loader:
        chosen = idx_t.numpy()
        bev = bev_cpu.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, r, d = model(
                poses[chosen].to(device, non_blocking=True),
                bev,
                return_risk=True,
                return_delta=True,
            )
            if labels_gpu is not None:
                _, parts = reward_loss_parts(
                    logits, r, d, labels_gpu[chosen], risk_gpu[chosen], official_gpu[chosen], pos_weight
                )
                for k in part_buf:
                    part_buf[k].append(float(parts[k].detach()))
        r_prob = r.float().sigmoid().cpu().numpy()
        r_prob[:, 0] = 0.0
        ys.append(logits.float().sigmoid().cpu().numpy())
        rs.append(r_prob)
        ds.append(d.float().cpu().numpy())
    val_parts = {k: float(np.mean(v)) for k, v in part_buf.items()} if part_buf["total"] else None
    return np.concatenate(ys), np.concatenate(rs), np.concatenate(ds), val_parts


def compute_val_quality(p, d, val_total):
    comp_score = compose(torch.as_tensor(p)).numpy()
    blended = 0.5 * (comp_score - comp_score[:, :1]) + 0.5 * d
    i, j = np.triu_indices(16, 1)
    true_pair = val_total[:, i] - val_total[:, j]
    unequal = np.abs(true_pair) > 1e-8
    pair_acc = float((((np.sign(true_pair) * np.sign(blended[:, i] - blended[:, j]) + 1) / 2) * unequal).sum() / unequal.sum())
    true_d = (val_total[:, 1:] - val_total[:, :1]).ravel()
    pred_d = blended[:, 1:].ravel()
    d_corr = float(np.corrcoef(true_d, pred_d)[0, 1]) if np.std(pred_d) > 1e-8 else 0.0
    arg_pdms = float(val_total[np.arange(len(val_total)), blended.argmax(1)].mean())
    return pair_acc, d_corr, arg_pdms


def train_fold(fold_idx, fit_ids, val_ids, args, data):
    _, _, poses, label, total, risk, _, cache_dir, rows = data
    device = "cuda"
    seed = args.base_seed + fold_idx
    ckpt_path = args.output / f"reward_fold{fold_idx}.pt"

    torch.manual_seed(seed)
    model = TrajectoryBEVRewardV2(
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
        bev_bounds=tuple(args.bev_bounds),
        bev_dropout=args.bev_dropout,
        bev_noise=args.bev_noise,
        aux_channels=8 if args.aux_gt is not None else 0,
    ).to(device)
    if ckpt_path.exists() and not args.overwrite:
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
        p, r, d, _ = forecast_fold(model, poses, cache_dir, rows, val_ids, device, args.batch, args.num_workers)
        return model.eval(), (p, r, d), None

    labels_gpu = torch.from_numpy(label).float().to(device)
    official_gpu = torch.from_numpy(total).float().to(device)
    risk_gpu = torch.from_numpy(risk).to(device)

    pos = risk_gpu[fit_ids, 1:].mean((0, 1)).clamp_min(1e-3)
    pos_weight = ((1.0 - pos) / pos).sqrt().clamp(1.0, 4.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        QDBEVDataset(cache_dir, rows, fit_ids, aux_gt_path=args.aux_gt),
        batch_size=args.batch,
        shuffle=True,
        generator=gen,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    val_total = total[val_ids]
    val_base_pdms = float(val_total[:, 0].mean())
    best_score = -1e9
    best_epoch = 0
    stale = 0
    curve = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_buf = {k: [] for k in ("total", "comp", "rank", "delta", "risk")}
        t0 = time.perf_counter()
        aux_buf = []
        for batch_items in train_loader:
            if args.aux_gt is not None:
                idx_t, bev_cpu, gt_cpu = batch_items
            else:
                idx_t, bev_cpu = batch_items
                gt_cpu = None
            ids = idx_t.numpy()
            bev = bev_cpu.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if gt_cpu is not None:
                    logits, r, d, aux_l = model(
                        poses[ids].to(device, non_blocking=True),
                        bev,
                        return_risk=True,
                        return_delta=True,
                        return_aux=True,
                    )
                else:
                    logits, r, d = model(
                        poses[ids].to(device, non_blocking=True),
                        bev,
                        return_risk=True,
                        return_delta=True,
                    )
                    aux_l = None
                loss, parts = reward_loss_parts(
                    logits, r, d, labels_gpu[ids], risk_gpu[ids], official_gpu[ids], pos_weight
                )
                if aux_l is not None and args.aux_weight > 0:
                    al = aux_bev_loss(aux_l, gt_cpu.to(device, non_blocking=True))
                    loss = loss + args.aux_weight * al
                    aux_buf.append(float(al.detach()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k in tr_buf:
                tr_buf[k].append(float(parts[k].detach()))
        sched.step()

        p, r, d, va_parts = forecast_fold(
            model, poses, cache_dir, rows, val_ids, device, args.batch, args.num_workers,
            labels_gpu, risk_gpu, official_gpu, pos_weight,
        )
        nc_ap = average_precision(risk[val_ids, 1:, 0], r[:, 1:, 0]) or 0.0
        dac_ap = average_precision(risk[val_ids, 1:, 1], r[:, 1:, 1]) or 0.0
        ttc_ap = average_precision(risk[val_ids, 1:, 2], r[:, 1:, 2]) or 0.0
        sev_ap = average_precision(risk[val_ids, 1:, 3], r[:, 1:, 3]) or 0.0
        pair_acc, d_corr, arg_pdms = compute_val_quality(p, d, val_total)
        sel_score = 0.35 * nc_ap + 0.35 * ttc_ap + 0.20 * sev_ap + 0.10 * dac_ap - 0.10 * va_parts["total"]

        row = {
            "epoch": epoch,
            "lr": float(opt.param_groups[0]["lr"]),
            "tr_total": float(np.mean(tr_buf["total"])),
            "tr_comp": float(np.mean(tr_buf["comp"])),
            "tr_rank": float(np.mean(tr_buf["rank"])),
            "tr_delta": float(np.mean(tr_buf["delta"])),
            "tr_risk": float(np.mean(tr_buf["risk"])),
            "va_total": va_parts["total"],
            "va_comp": va_parts["comp"],
            "va_rank": va_parts["rank"],
            "va_delta": va_parts["delta"],
            "va_risk": va_parts["risk"],
            "pair_acc": pair_acc,
            "d_corr": d_corr,
            "arg_pdms": arg_pdms,
            "nc_ap": nc_ap, "dac_ap": dac_ap, "ttc_ap": ttc_ap, "sev_ap": sev_ap,
            "sel_score": sel_score,
            "seconds": time.perf_counter() - t0,
        }
        curve.append(row)
        aux_str = f" aux={np.mean(aux_buf):.3f}" if aux_buf else ""
        print(
            f"f{fold_idx} ep={epoch:02d} | loss tr={row['tr_total']:.3f}{aux_str} va={row['va_total']:.3f} "
            f"(c={row['va_comp']:.2f} rk={row['va_rank']:.2f} dl={row['va_delta']:.2f} rs={row['va_risk']:.2f}) | "
            f"acc={pair_acc*100:.1f}% r={d_corr:.3f} arg={arg_pdms*100:.2f}(base {val_base_pdms*100:.2f}) | "
            f"AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} sev={sev_ap:.3f} ({row['seconds']:.1f}s)",
            flush=True,
        )
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            stale += 1
        save_fold_monitor(args.output, fold_idx, curve, val_base_pdms)
        if args.patience > 0 and stale >= args.patience:
            print(f'[early stop] fold={fold_idx} stopped at ep={epoch} (best ep={best_epoch})', flush=True)
            break

    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
    model = model.to(device).eval()
    p, r, d, _ = forecast_fold(model, poses, cache_dir, rows, val_ids, device, args.batch, args.num_workers)
    return model, (p, r, d), {"fold": fold_idx, "seed": seed, "best_epoch": best_epoch, "best_sel_score": best_score, "curve": curve}


def calibrate_oof(p, r, d, total, drives, disagreement, risk_penalty_mult=1.5, max_safe_drop=0.003):
    baseline = total[:, 0]
    row = np.arange(len(total))
    rules = [{
        "w_risk": 0.0, "margin": 1.0, "risk_cap": 0.0, "beta_std": 0.0,
        "delta": compare(np.zeros_like(baseline), drives),
        "wrong_cost": 0.0, "gross_win": 0.0, "switches": 0, "safety_disagreement_delta": 0.0,
    }]
    for w_risk, margin, risk_cap in itertools.product(
        (0.0, 0.05, 0.10, 0.15, 0.25, 0.5, 1.0, 1.5, 2.5),
        (0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05),
        (0.01, 0.02, 0.03, 0.05, 0.08, 0.15, 0.30, 1.0),
    ):
        picked = policy(p, r, d, w_risk, margin, risk_cap)
        delta = total[row, picked] - baseline
        safe_delta = float(delta[disagreement].mean()) if disagreement.any() else 0.0
        if safe_delta < -max_safe_drop:
            continue
        rules.append({
            "w_risk": w_risk, "margin": margin, "risk_cap": risk_cap, "beta_std": 0.0,
            "delta": compare(delta, drives),
            "wrong_cost": float(-np.minimum(delta, 0).mean()),
            "gross_win": float(np.maximum(delta, 0).mean()),
            "switches": int((picked != 0).sum()),
            "safety_disagreement_delta": safe_delta,
        })
    return max(
        rules,
        key=lambda x: (x["delta"]["ci_95"][0] - risk_penalty_mult * x["wrong_cost"], -x["wrong_cost"], x["delta"]["delta"]),
    )


def evaluate_ensemble(models, data_dir: Path, cache_dir: Path, rule: dict, train_drives: set[str],
                      batch=16, num_workers=4):
    tokens, drives, fields, scores, poses, components, total = read_pool(data_dir)
    assert not set(drives) & train_drives, "Drive leakage detected between train and eval!"
    components = components.astype(np.float32)
    total = total.astype(np.float32)
    rows = load_cache_rows(cache_dir, tokens)
    ids = np.arange(len(tokens))

    ps, rs, ds = [], [], []
    for m in models:
        p, r, d, _ = forecast_fold(m, poses, cache_dir, rows, ids, "cuda", batch, num_workers)
        ps.append(p)
        rs.append(r)
        ds.append(d)
    p_ens, r_ens, d_ens = np.mean(ps, axis=0), np.mean(rs, axis=0), np.mean(ds, axis=0)

    comp_score = compose(torch.as_tensor(p_ens)).numpy()
    blended = 0.5 * (comp_score - comp_score[:, :1]) + 0.5 * d_ens
    i, j = np.triu_indices(16, 1)
    true_pair = total[:, i] - total[:, j]
    unequal = np.abs(true_pair) > 1e-8
    pair_acc = float((((np.sign(true_pair) * np.sign(blended[:, i] - blended[:, j]) + 1) / 2) * unequal).sum() / unequal.sum())

    safety_vals = scores[:, :, [fields.index(k) for k in SAFETY]]
    disagreement = ((safety_vals.max(axis=1) - safety_vals.min(axis=1)) > 1e-8).any(axis=1)
    risks = risk_targets(components, total)[:, 1:]

    picks = {
        "argmax": blended.argmax(axis=1),
        "calibrated": policy(p_ens, r_ens, d_ens, rule["w_risk"], rule["margin"], rule["risk_cap"]),
    }
    report = {
        "windows": len(tokens),
        "drives": len(set(drives)),
        "safety_disagreement_windows": int(disagreement.sum()),
        "baseline_pdms": float(total[:, 0].mean()),
        "oracle_pdms": float(total.max(axis=1).mean()),
        "pairwise_accuracy": pair_acc,
        "risk_auprc": {
            k: average_precision(risks[..., n], r_ens[:, 1:, n])
            for n, k in enumerate((*SAFETY, "severe_pdms"))
        },
        "rule": rule,
    }
    for name, pick in picks.items():
        rec = selection_report(total, scores, fields, pick, drives)
        rec["gross_win_contribution"] = float(np.maximum(total[ids, pick] - total[:, 0], 0).mean())
        rec["safety_disagreement_pdms"] = float(total[ids, pick][disagreement].mean())
        rec["candidate_pick_counts"] = np.bincount(pick, minlength=16).tolist()
        report[name] = rec
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bev-bounds", type=float, nargs=4, default=[-51.2, 51.2, -51.2, 51.2])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--bev-dropout", type=float, default=0.0)
    parser.add_argument("--bev-noise", type=float, default=0.0)
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--aux-gt", type=Path, default=None)
    parser.add_argument("--aux-weight", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--risk-penalty-mult", type=float, default=1.5)
    parser.add_argument("--max-safe-drop", type=float, default=0.003)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-data", type=Path)
    parser.add_argument("--eval-cache", type=Path)
    parser.add_argument("--eval-output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)

    tokens, drives, fields, scores, poses, labels, total = read_pool(args.data)
    train_drives = set(drives)

    if args.eval_only:
        locked = json.loads((args.output / "locked.json").read_text())
        cfg = dict(locked["model_cfg"])
        cfg.setdefault("bev_bounds", [-51.2, 51.2, -51.2, 51.2])
        models = []
        for k in range(locked["folds"]):
            m = TrajectoryBEVRewardV2(**cfg).cuda().eval()
            m.load_state_dict(torch.load(args.output / f"reward_fold{k}.pt", weights_only=True, map_location="cpu"))
            models.append(m)
        res = evaluate_ensemble(
            models, args.eval_data, args.eval_cache, locked["calibration"],
            train_drives, args.batch, args.num_workers,
        )
        out_path = args.eval_output or (args.output / "eval_results.json")
        out_path.write_text(json.dumps(res, indent=2, allow_nan=False))
        print(json.dumps({
            "baseline_pdms": res["baseline_pdms"],
            "oracle_pdms": res["oracle_pdms"],
            "pairwise_accuracy": res["pairwise_accuracy"],
            "argmax_pdms": res["argmax"]["pdms"],
            "argmax_delta": res["argmax"]["delta_vs_qd"],
            "calibrated_pdms": res["calibrated"]["pdms"],
            "calibrated_delta": res["calibrated"]["delta_vs_qd"],
            "wrong_cost": res["calibrated"]["wrong_switch_cost"],
            "gross_win": res["calibrated"]["gross_win_contribution"],
            "switches": res["calibrated"]["switched"],
            "safety_disagreement_pdms": res["calibrated"]["safety_disagreement_pdms"],
            "candidate_pick_counts": res["calibrated"]["candidate_pick_counts"],
            "risk_auprc": res["risk_auprc"],
        }, indent=2), flush=True)
        return

    labels = labels.astype(np.float32)
    total = total.astype(np.float32)
    risks = risk_targets(labels, total)
    safety_vals = scores[:, :, [fields.index(k) for k in SAFETY]]
    disagreement = ((safety_vals.max(axis=1) - safety_vals.min(axis=1)) > 1e-8).any(axis=1)
    rows = load_cache_rows(args.cache, tokens)
    data = (tokens, drives, poses, labels, total, risks, disagreement, args.cache, rows)

    fold_val_ids, fold_drives = make_drive_folds(drives, disagreement, args.folds)
    all_ids = np.arange(len(tokens))
    oof_p = np.zeros((len(tokens), 16, 5), dtype=np.float32)
    oof_r = np.zeros((len(tokens), 16, 4), dtype=np.float32)
    oof_d = np.zeros((len(tokens), 16), dtype=np.float32)

    n_run = args.max_folds if args.max_folds > 0 else args.folds
    models, histories = [], []
    for k, val_ids in enumerate(fold_val_ids[:n_run]):
        fit_ids = np.setdiff1d(all_ids, val_ids)
        print(f"=== Fold {k}/{args.folds}: fit={len(fit_ids)}, val={len(val_ids)}, drives={len(fold_drives[k])} ===", flush=True)
        model, (vp, vr, vd), hist = train_fold(k, fit_ids, val_ids, args, data)
        models.append(model)
        oof_p[val_ids], oof_r[val_ids], oof_d[val_ids] = vp, vr, vd
        if hist is not None:
            histories.append(hist)

    cal_ids = np.concatenate(fold_val_ids[:n_run])
    rule = calibrate_oof(oof_p[cal_ids], oof_r[cal_ids], oof_d[cal_ids], total[cal_ids], drives[cal_ids], disagreement[cal_ids],
                         risk_penalty_mult=args.risk_penalty_mult, max_safe_drop=args.max_safe_drop)
    oof_auprc = {
        k: average_precision(risks[cal_ids, 1:, n], oof_r[cal_ids, 1:, n])
        for n, k in enumerate((*SAFETY, "severe_pdms"))
    }
    locked = {
        "folds": n_run,
        "base_seed": args.base_seed,
        "model_cfg": {
            "hidden": args.hidden,
            "layers": args.layers,
            "dropout": args.dropout,
            "bev_bounds": list(args.bev_bounds),
            "bev_dropout": args.bev_dropout,
            "bev_noise": args.bev_noise,
            "aux_channels": 8 if args.aux_gt is not None else 0,
        },
        "calibration": rule,
        "oof_risk_auprc": oof_auprc,
        "histories": histories,
    }
    (args.output / "locked.json").write_text(json.dumps(locked, indent=2, allow_nan=False))
    print("OOF CALIBRATED RULE (10,000 windows):", json.dumps(rule, indent=2), flush=True)
    print("OOF RISK AUPRC:", json.dumps(oof_auprc, indent=2), flush=True)

    if args.eval_data and args.eval_cache:
        res = evaluate_ensemble(models, args.eval_data, args.eval_cache, rule, train_drives, args.batch, args.num_workers)
        out_path = args.eval_output or (args.output / "dev_results.json")
        out_path.write_text(json.dumps(res, indent=2, allow_nan=False))
        print("EVAL SUMMARY:", json.dumps({
            "pdms": res["calibrated"]["pdms"],
            "delta_vs_qd": res["calibrated"]["delta_vs_qd"],
            "wrong_cost": res["calibrated"]["wrong_switch_cost"],
            "gross_win": res["calibrated"]["gross_win_contribution"],
            "switches": res["calibrated"]["switched"],
            "candidate_pick_counts": res["calibrated"]["candidate_pick_counts"],
            "risk_auprc": res["risk_auprc"],
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()