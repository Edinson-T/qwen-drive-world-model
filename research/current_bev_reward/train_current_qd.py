"""Train and evaluate pure-latent Current QD BEV Reward Model (no history frames)."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_expanded import selection_report
from model_v2 import TrajectoryBEVRewardV2
from oracle_reward import compare
from train import compose
from train_history import risk_targets
from train_scale import SAFETY, read_pool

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


class CurrentQDCache:
    """Strictly t=0 current QD BEV latent cache (no historical frames)."""

    def __init__(self, cache_dir: Path, tokens: list[str]):
        index = json.loads((cache_dir / "qd_dense_index.json").read_text())
        self.qd = np.load(cache_dir / "qd_dense.npy", mmap_mode="r")
        missing = [t for t in tokens if t not in index]
        if missing:
            raise ValueError(f"Missing {len(missing)} current QD latents, e.g. {missing[0]}")
        self.rows = np.asarray([index[t] for t in tokens], dtype=np.int64)

    def inputs(self, ids, device):
        return torch.from_numpy(np.array(self.qd[self.rows[ids]], copy=True)).to(device)


class QDBEVDataset(Dataset):
    def __init__(self, cache_path: Path, rows: np.ndarray, indices: np.ndarray):
        self.npy_path = str(cache_path / "qd_dense.npy")
        self.rows = rows[indices]
        self.indices = indices
        self._mm = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = np.load(self.npy_path, mmap_mode="r")
        return int(self.indices[i]), torch.from_numpy(np.array(self._mm[self.rows[i]], copy=True))


def asymmetric_reward_loss(logits, risk, delta_pred, components, risk_tgt, official, pos_weight):
    logits = logits.float()
    risk = risk.float()[:, 1:]
    delta_pred = delta_pred.float()[:, 1:]
    risk_tgt = risk_tgt[:, 1:]

    # 1) Safety-weighted component BCE
    comp_w = logits.new_tensor([2.0, 2.0, 1.0, 1.5, 0.5])
    spread = (components.amax(1) - components.amin(1))[:, None]
    comp_loss = (
        F.binary_cross_entropy_with_logits(logits, components, reduction="none")
        * (1.0 + 2.0 * spread) * comp_w
    ).mean()

    # 2) Bounded margin ranking loss (prevents score-gap inflation)
    score = compose(logits.sigmoid())
    true_diff = official[:, :, None] - official[:, None, :]
    pred_diff = score[:, :, None] - score[:, None, :]
    strength = torch.where(true_diff.abs() >= 0.01, true_diff.abs(), 0.0)
    strength = strength / strength.sum((1, 2), keepdim=True).clamp_min(1e-6)
    margin_gap = F.relu(true_diff.abs() - true_diff.sign() * pred_diff)
    rank_loss = (margin_gap * strength).sum((1, 2)).mean()

    # 3) Asymmetric delta losses on both delta_head and composed score
        # 3) Unbiased delta regression (let risk_head + w_risk handle risk aversion)
    true_delta = official[:, 1:] - official[:, :1]
    comp_delta = score[:, 1:] - score[:, :1]
    severe_w = 1.0 + 0.5 * (true_delta < -0.10).float()
    delta_loss = (F.smooth_l1_loss(delta_pred, true_delta, beta=0.02, reduction="none") * severe_w).mean()
    comp_delta_loss = (F.smooth_l1_loss(comp_delta, true_delta, beta=0.02, reduction="none") * severe_w).mean()

    # 4) Risk head + hard-negative mining
    bce_risk = F.binary_cross_entropy_with_logits(risk, risk_tgt, pos_weight=pos_weight, reduction="none")
    hard_score = delta_pred.detach().masked_fill(~risk_tgt.bool().any(-1), -torch.inf)
    hard = hard_score.topk(3, dim=1).indices
    mask = torch.zeros_like(hard_score, dtype=torch.bool).scatter_(1, hard, True) & hard_score.isfinite()
    risk_loss = (bce_risk * (1.0 + mask[..., None].to(bce_risk.dtype))).mean()

    return comp_loss + 2.0 * rank_loss + 6.0 * comp_delta_loss + 10.0 * delta_loss + 0.8 * risk_loss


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
    return np.where(viable, utility, -np.inf).argmax(axis=1)


def calibrate(p, r, d, labels, drives, delta_std=None):
    baseline = labels[:, 0]
    row = np.arange(len(labels))
    rules = [{
        "w_risk": 0.0, "margin": (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.06), "risk_cap": 0.0, "beta_std": 0.0,
        "delta": compare(np.zeros_like(baseline), drives),
        "wrong_cost": 0.0, "switches": 0,
    }]
    betas = (0.0, 0.5, 1.0, 1.5) if delta_std is not None else (0.0,)
    for w_risk, margin, risk_cap, beta_std in itertools.product(
        (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 3.0, 5.0),
        (0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10),
        (0.015, 0.020, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35, 1.0),
        betas,
    ):
        picked = policy(p, r, d, w_risk, margin, risk_cap, delta_std=delta_std, beta_std=beta_std)
        delta = labels[row, picked] - baseline
        rules.append({
            "w_risk": w_risk, "margin": margin, "risk_cap": risk_cap, "beta_std": beta_std,
            "delta": compare(delta, drives),
            "wrong_cost": float(-np.minimum(delta, 0).mean()),
            "switches": int((picked != 0).sum()),
        })
    return max(rules, key=lambda x: (x["delta"]["ci_95"][0] - 2.0 * x["wrong_cost"], -x["wrong_cost"], x["delta"]["delta"]))


@torch.inference_mode()
def forecast(model, poses, cache, ids, device, batch=16):
    """改动点 1：返回 (components, risk, delta) 三元组，并把候选 0 风险清零。"""
    model.eval()
    ys, rs, ds = [], [], []
    for start in range(0, len(ids), batch):
        chosen = ids[start:start + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, r, d = model(
                poses[chosen].to(device),
                cache.inputs(chosen, device),
                return_risk=True,
                return_delta=True,
            )
        r_prob = r.float().sigmoid().cpu().numpy()
        r_prob[:, 0] = 0.0
        ys.append(y.float().sigmoid().cpu().numpy())
        rs.append(r_prob)
        ds.append(d.float().cpu().numpy())
    return np.concatenate(ys), np.concatenate(rs), np.concatenate(ds)


def ensemble_forecast(models, poses, cache, ids, device, batch=16):
    ps, rs, ds = [], [], []
    for model in models:
        p, r, d = forecast(model, poses, cache, ids, device, batch)
        ps.append(p)
        rs.append(r)
        ds.append(d)
    p_ens = np.mean(ps, axis=0)
    r_ens = np.mean(rs, axis=0)
    d_ens = np.mean(ds, axis=0)
    d_std = np.std(ds, axis=0) if len(ds) > 1 else None
    return p_ens, r_ens, d_ens, d_std


def train_one_seed(seed, args, data, splits):
    tokens, drives, poses, label, total, risk, disagreement, cache = data
    fit, tune, _ = splits
    device = "cuda"

    # 快速迭代模式：保留 100% 安全分歧窗口 + 30% 安全窗口，单轮 ~40 秒
    rng = np.random.default_rng(seed)
    if args.fast:
        unsafe_fit = fit[disagreement[fit]]
        safe_fit = fit[~disagreement[fit]]
        keep_safe = rng.choice(safe_fit, size=max(1, int(0.3 * len(safe_fit))), replace=False)
        fit_use = np.sort(np.concatenate((unsafe_fit, keep_safe)))
        print(f"[seed={seed} fast] fit={len(fit_use)} (unsafe={len(unsafe_fit)}, safe={len(keep_safe)})", flush=True)
    else:
        fit_use = fit

    ckpt_path = args.output / f"reward_seed{seed}.pt"
    torch.manual_seed(seed)
    model = TrajectoryBEVRewardV2(hidden=args.hidden, layers=args.layers, dropout=args.dropout).to(device)
    if ckpt_path.exists() and not args.overwrite:
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
        return model, None

    labels = torch.from_numpy(label).float().to(device)
    official = torch.from_numpy(total).float().to(device)
    target = torch.from_numpy(risk).to(device)

    # 改动点 2：pos_weight 上限从 12 降到 4 + 从头训 15 epoch + Cosine LR
    pos = target[fit_use, 1:].mean((0, 1)).clamp_min(1e-3)
    positive_weight = ((1.0 - pos) / pos).sqrt().clamp(1.0, 4.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best = None
    learning = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(fit_use)
        losses = []
        started = time.perf_counter()
        for ids in np.array_split(order, max(1, int(np.ceil(len(order) / args.batch)))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, r, d = model(
                    poses[ids].to(device),
                    cache.inputs(ids, device),
                    return_risk=True,
                    return_delta=True,
                )
                loss = asymmetric_reward_loss(
                    logits, r, d, labels[ids], target[ids], official[ids], positive_weight
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
        sched.step()

        # 改动点 3：在 tune 上用保守探针 + NC/TTC AUPRC 选 checkpoint
        p, r, d = forecast(model, poses, cache, tune, device, args.batch)
        hold = total[tune]
        pick = policy(p, r, d, w_risk=1.0, margin=0.01, risk_cap=0.12)
        delta_val = hold[np.arange(len(hold)), pick] - hold[:, 0]
        lower = compare(delta_val, drives[tune])["ci_95"][0]
        wrong_cost = float(-np.minimum(delta_val, 0).mean())
        nc_ap = average_precision(risk[tune, 1:, 0], r[:, 1:, 0]) or 0.0
        ttc_ap = average_precision(risk[tune, 1:, 2], r[:, 1:, 2]) or 0.0
        row = {
            "epoch": epoch,
            "net_gain": float(delta_val.mean()),
            "lower_bound": float(lower),
            "wrong_cost": wrong_cost,
            "switches": int((pick != 0).sum()),
            "nc_auprc": nc_ap,
            "ttc_auprc": ttc_ap,
            "loss": float(torch.stack(losses).mean()),
            "seconds": time.perf_counter() - started,
        }
        learning.append(row)
        key = (lower, row["net_gain"], -wrong_cost, nc_ap + ttc_ap)
        print(f"seed={seed} {row}", flush=True)
        if best is None or key > best[0]:
            best = (key, epoch)
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
    return model.to(device), {"seed": seed, "best_epoch": best[1], "learning": learning}


def evaluate_split(models, data_dir: Path, cache_dir: Path, rule: dict, train_drives: set[str], batch=16):
    tokens, drives, fields, scores, poses, components, total = read_pool(data_dir)
    assert not set(drives) & train_drives, "Drive leakage detected between train and eval!"
    components = components.astype(np.float32)
    total = total.astype(np.float32)
    cache = CurrentQDCache(cache_dir, tokens)
    ids = np.arange(len(tokens))

    p, r, d, d_std = ensemble_forecast(models, poses, cache, ids, "cuda", batch)
    comp_score = compose(torch.as_tensor(p)).numpy()
    blended = 0.5 * (comp_score - comp_score[:, :1]) + 0.5 * d

    i, j = np.triu_indices(16, 1)
    true_pair = total[:, i] - total[:, j]
    unequal = np.abs(true_pair) > 1e-8
    pair_acc = float((((np.sign(true_pair) * np.sign(blended[:, i] - blended[:, j]) + 1) / 2) * unequal).sum() / unequal.sum())

    safety_vals = scores[:, :, [fields.index(k) for k in SAFETY]]
    disagreement = ((safety_vals.max(axis=1) - safety_vals.min(axis=1)) > 1e-8).any(axis=1)
    risks = risk_targets(components, total)[:, 1:]

    picks = {
        "argmax": blended.argmax(axis=1),
        "calibrated": policy(
            p, r, d,
            w_risk=rule["w_risk"],
            margin=rule["margin"],
            risk_cap=rule["risk_cap"],
            delta_std=d_std,
            beta_std=rule.get("beta_std", 0.0),
        ),
    }
    report = {
        "windows": len(tokens),
        "drives": len(set(drives)),
        "safety_disagreement_windows": int(disagreement.sum()),
        "baseline_pdms": float(total[:, 0].mean()),
        "oracle_pdms": float(total.max(axis=1).mean()),
        "pairwise_accuracy": pair_acc,
        "risk_auprc": {
            k: average_precision(risks[..., n], r[:, 1:, n])
            for n, k in enumerate((*SAFETY, "severe_pdms"))
        },
        "rule": rule,
    }
    for name, pick in picks.items():
        rec = selection_report(total, scores, fields, pick, drives)
        rec["gross_win_contribution"] = float(np.maximum(total[ids, pick] - total[:, 0], 0).mean())
        rec["safety_disagreement_pdms"] = float(total[ids, pick][disagreement].mean())
        report[name] = rec
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Train pool dir (pool.npz + training_split.json)")
    parser.add_argument("--cache", type=Path, required=True, help="Train QD cache dir (qd_dense.npy + index)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fast", action="store_true", help="Keep 100% unsafe + 30% safe fit windows")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-data", type=Path)
    parser.add_argument("--eval-cache", type=Path)
    parser.add_argument("--eval-output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)

    split = json.loads((args.data / "training_split.json").read_text())
    train_drives = {d for part in split.values() for d in part["drives"]}

    if args.eval_only:
        locked = json.loads((args.output / "locked.json").read_text())
        cfg = locked["model_cfg"]
        models = []
        for s in locked["seeds"]:
            m = TrajectoryBEVRewardV2(**cfg).cuda().eval()
            m.load_state_dict(torch.load(args.output / f"reward_seed{s}.pt", weights_only=True, map_location="cpu"))
            models.append(m)
        res = evaluate_split(models, args.eval_data, args.eval_cache, locked["calibration"], train_drives, args.batch)
        out_path = args.eval_output or (args.output / "eval_results.json")
        out_path.write_text(json.dumps(res, indent=2, allow_nan=False))
        print(json.dumps({
            "pdms": res["calibrated"]["pdms"],
            "delta_vs_qd": res["calibrated"]["delta_vs_qd"],
            "wrong_cost": res["calibrated"]["wrong_switch_cost"],
            "gross_win": res["calibrated"]["gross_win_contribution"],
            "safety_disagreement_pdms": res["calibrated"]["safety_disagreement_pdms"],
            "risk_auprc": res["risk_auprc"],
        }, indent=2), flush=True)
        return

    tokens, drives, fields, scores, poses, labels, total = read_pool(args.data)
    split_drives = [set(split[k]["drives"]) for k in ("fit", "tune", "calibration")]
    assert not any(a & b for a, b in itertools.combinations(split_drives, 2))
    ids = tuple(np.flatnonzero(np.isin(drives, list(group))) for group in split_drives)
    labels = labels.astype(np.float32)
    total = total.astype(np.float32)
    risks = risk_targets(labels, total)
    safety_vals = scores[:, :, [fields.index(k) for k in SAFETY]]
    disagreement = ((safety_vals.max(axis=1) - safety_vals.min(axis=1)) > 1e-8).any(axis=1)
    cache = CurrentQDCache(args.cache, tokens)
    data = (tokens, drives, poses, labels, total, risks, disagreement, cache)

    models, histories = [], []
    for seed in args.seeds:
        model, hist = train_one_seed(seed, args, data, ids)
        models.append(model)
        if hist is not None:
            histories.append(hist)

    cal = ids[2]
    p_cal, r_cal, d_cal, d_std_cal = ensemble_forecast(models, poses, cache, cal, "cuda", args.batch)
    rule = calibrate(p_cal, r_cal, d_cal, total[cal], drives[cal], delta_std=d_std_cal)
    locked = {
        "seeds": args.seeds,
        "fast": args.fast,
        "model_cfg": {"hidden": args.hidden, "layers": args.layers, "dropout": args.dropout},
        "calibration": rule,
        "histories": histories,
    }
    (args.output / "locked.json").write_text(json.dumps(locked, indent=2, allow_nan=False))
    print("CALIBRATED RULE:", json.dumps(rule, indent=2), flush=True)

    if args.eval_data and args.eval_cache:
        res = evaluate_split(models, args.eval_data, args.eval_cache, rule, train_drives, args.batch)
        out_path = args.eval_output or (args.output / "dev_results.json")
        out_path.write_text(json.dumps(res, indent=2, allow_nan=False))
        print("EVAL SUMMARY:", json.dumps({
            "pdms": res["calibrated"]["pdms"],
            "delta_vs_qd": res["calibrated"]["delta_vs_qd"],
            "wrong_cost": res["calibrated"]["wrong_switch_cost"],
            "gross_win": res["calibrated"]["gross_win_contribution"],
            "risk_auprc": res["risk_auprc"],
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()