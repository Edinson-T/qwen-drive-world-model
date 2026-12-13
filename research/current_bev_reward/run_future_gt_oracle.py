"""Oracle Future GT BEV (t=0,1,2,3,4s) vs Current GT BEV (t=0) on TrajectoryBEVRewardV2."""
import argparse
import json
import lzma
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shapely
import torch
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from scipy.ndimage import distance_transform_edt

from evaluate_expanded import selection_report
from model_v2 import TrajectoryBEVRewardV2
from oracle_reward import classes, rotation, yaw
from train import compose
from train_current_qd import average_precision, policy
from train_current_qd_oof import calibrate_oof, make_drive_folds, reward_loss
from train_history import risk_targets
from train_scale import SAFETY, read_pool

FUTURE_STEPS = (0, 2, 4, 6, 8)  # 2 Hz keyframes -> t = 0, +1, +2, +3, +4 s
FUTURE_SECONDS = (1.0, 2.0, 3.0, 4.0)
GRID_RES = 0.8  # 128 x 128 covers [-51.2, +51.2] m
CENTERS_128 = -51.2 + (np.arange(128, dtype=np.float64) + 0.5) * GRID_RES
GX_128, GY_128 = np.meshgrid(CENTERS_128, CENTERS_128)  # indexing='xy': W=x, H=y
MAP_LAYERS = [
    SemanticMapLayer.ROADBLOCK,
    SemanticMapLayer.INTERSECTION,
    SemanticMapLayer.DRIVABLE_AREA,
    SemanticMapLayer.CARPARK_AREA,
]


def _encode_road_64(cache_path, current):
    with lzma.open(cache_path, "rb") as stream:
        drivable_map = pickle.load(stream).drivable_area_map
    indices = drivable_map.get_indices_of_map_type(MAP_LAYERS)
    if indices:
        polygons = shapely.union_all([drivable_map[drivable_map.tokens[i]] for i in indices])
        coords = np.stack((GX_128, GY_128), axis=-1) @ rotation(-yaw(current))
        coords += current["ego2global_translation"][:2]
        road_128 = shapely.intersects_xy(polygons, coords[..., 0], coords[..., 1])
    else:
        road_128 = np.zeros((128, 128), dtype=bool)
    road_edt = (
        np.exp(-distance_transform_edt(~road_128) / 3.75).astype(np.float32)
        if road_128.any() else np.zeros((128, 128), dtype=np.float32)
    )
    road_64 = road_128.astype(np.float32).reshape(64, 2, 64, 2).mean(axis=(1, 3))
    edt_64 = road_edt.reshape(64, 2, 64, 2).mean(axis=(1, 3))
    return np.stack((road_64, edt_64), axis=0)


def _render_dynamic_64(frame, current):
    boxes = np.asarray(frame["anns"]["gt_boxes"])
    names = frame["anns"]["gt_names"]
    heading = yaw(current)
    center = (
        np.asarray(frame["ego2global_translation"][:2]) - current["ego2global_translation"][:2]
    ) @ rotation(heading)
    relative_yaw = yaw(frame) - heading
    occ = np.zeros((3, 128, 128), dtype=np.uint8)
    for box, name in zip(boxes, names):
        if name == "ego" or not np.isfinite(box[:7]).all() or min(box[3:5]) <= 0:
            continue
        xy = box[:2] @ rotation(-relative_yaw) + center
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * box[3:5] / 2.0
        corners = corners @ rotation(-(box[6] + relative_yaw)) + xy
        pix = (corners + 51.2) / GRID_RES - 0.5
        if pix[:, 0].max() < 0 or pix[:, 0].min() >= 128 or pix[:, 1].max() < 0 or pix[:, 1].min() >= 128:
            continue
        cv2.fillConvexPoly(occ[classes.get(name, 2)], np.rint(pix * 16).astype(np.int32), 1, shift=4)
    edt = np.stack([
        np.exp(-distance_transform_edt(~ch.astype(bool)) / 5.0).astype(np.float32)
        if ch.any() else np.zeros((128, 128), dtype=np.float32)
        for ch in occ
    ], axis=0)
    stacked = np.concatenate((occ.astype(np.float32), edt), axis=0)  # [6, 128, 128]
    return stacked.reshape(6, 64, 2, 64, 2).max(axis=(2, 4))


def _build_log_worker(task):
    meta_root, log, items = task
    frames = pickle.loads((meta_root / "cohort_metadata" / f"{log}.pkl").read_bytes())
    results = []
    clamped = 0
    for row_idx, token, spec in items:
        i = spec["index"]
        current = frames[i]
        assert current["token"] == token
        road_64 = _encode_road_64(spec["cache"], current)  # [2, 64, 64]
        seq = np.empty((len(FUTURE_STEPS), 8, 64, 64), dtype=np.uint8)
        for t_idx, step in enumerate(FUTURE_STEPS):
            j = i + step
            if j >= len(frames):
                j = len(frames) - 1
                clamped += 1
            dyn_64 = _render_dynamic_64(frames[j], current)  # [6, 64, 64]
            full = np.concatenate((dyn_64, road_64), axis=0)
            seq[t_idx] = np.rint(np.clip(full, 0.0, 1.0) * 255.0).astype(np.uint8)
        results.append((row_idx, seq))
    return results, clamped


def ensure_future_gt_cache(cache_file: Path, meta_root: Path, tokens: list[str], workers: int = 16):
    if cache_file.exists():
        arr = np.load(cache_file, mmap_mode="r")
        assert arr.shape == (len(tokens), len(FUTURE_STEPS), 8, 64, 64)
        print(f"Reusing existing Future GT BEV cache: {cache_file} {arr.shape}", flush=True)
        return
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    index = json.loads((meta_root / "cohort_index.json").read_text())
    groups = {}
    for row_idx, token in enumerate(tokens):
        spec = index[token]
        groups.setdefault(spec["log"], []).append((row_idx, token, spec))
    tmp = cache_file.with_suffix(".partial.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(tokens), len(FUTURE_STEPS), 8, 64, 64))
    done, total_clamped = 0, 0
    t0 = time.perf_counter()
    tasks = [(meta_root, log, items) for log, items in groups.items()]
    with ProcessPoolExecutor(workers) as pool:
        for batch, clamped in pool.map(_build_log_worker, tasks):
            for row_idx, seq in batch:
                mm[row_idx] = seq
            done += len(batch)
            total_clamped += clamped
            if done % 1000 < len(batch) or done == len(tokens):
                print(f"Built Future GT BEV {done}/{len(tokens)} ({time.perf_counter()-t0:.1f}s, clamped={total_clamped})", flush=True)
    mm.flush()
    del mm
    tmp.replace(cache_file)


class FutureGTCache:
    def __init__(self, cache_file: Path, use_future: bool):
        self.data = np.load(cache_file, mmap_mode="r")
        self.use_future = use_future

    def inputs(self, ids, device):
        arr = torch.from_numpy(np.array(self.data[ids], copy=True)).to(device, dtype=torch.float32).div_(255.0)
        if not self.use_future:
            return {"bev": arr[:, 0]}
        return {"bev": arr[:, 0], "future_bev": arr[:, 1:], "future_seconds": FUTURE_SECONDS}


@torch.inference_mode()
def forecast_fold(model, poses, cache, ids, device, batch=16,
                  labels_gpu=None, risk_gpu=None, official_gpu=None, pos_weight=None):
    model.eval()
    ys, rs, ds, losses = [], [], [], []
    for start in range(0, len(ids), batch):
        chosen = ids[start:start + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, r, d = model(
                poses[chosen].to(device),
                **cache.inputs(chosen, device),
                return_risk=True,
                return_delta=True,
            )
            if labels_gpu is not None:
                loss = reward_loss(
                    logits, r, d, labels_gpu[chosen], risk_gpu[chosen], official_gpu[chosen], pos_weight
                )
                losses.append(float(loss.detach()))
        r_prob = r.float().sigmoid().cpu().numpy()
        r_prob[:, 0] = 0.0
        ys.append(logits.float().sigmoid().cpu().numpy())
        rs.append(r_prob)
        ds.append(d.float().cpu().numpy())
    val_loss = float(np.mean(losses)) if losses else None
    return np.concatenate(ys), np.concatenate(rs), np.concatenate(ds), val_loss


def train_fold(fold_idx, fit_ids, val_ids, args, data):
    _, _, poses, label, total, risk, _, cache = data
    device = "cuda"
    seed = args.base_seed + fold_idx
    ckpt_path = args.output / f"reward_fold{fold_idx}.pt"

    torch.manual_seed(seed)
    model = TrajectoryBEVRewardV2(hidden=args.hidden, layers=args.layers, dropout=args.dropout, in_channels=8).to(device)
    if ckpt_path.exists() and not args.overwrite:
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
        p, r, d, _ = forecast_fold(model, poses, cache, val_ids, device, args.batch)
        return model.eval(), (p, r, d), None

    labels_gpu = torch.from_numpy(label).float().to(device)
    official_gpu = torch.from_numpy(total).float().to(device)
    risk_gpu = torch.from_numpy(risk).to(device)
    pos = risk_gpu[fit_ids, 1:].mean((0, 1)).clamp_min(1e-3)
    pos_weight = ((1.0 - pos) / pos).sqrt().clamp(1.0, 4.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    rng = np.random.default_rng(seed)

    best_score, best_epoch = -1e9, 0
    curve = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(fit_ids)
        train_losses = []
        t0 = time.perf_counter()
        for ids in np.array_split(order, max(1, int(np.ceil(len(order) / args.batch)))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, r, d = model(
                    poses[ids].to(device), **cache.inputs(ids, device),
                    return_risk=True, return_delta=True,
                )
                loss = reward_loss(
                    logits, r, d, labels_gpu[ids], risk_gpu[ids], official_gpu[ids], pos_weight
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(loss.detach())
        sched.step()

        p, r, d, val_loss = forecast_fold(
            model, poses, cache, val_ids, device, args.batch,
            labels_gpu, risk_gpu, official_gpu, pos_weight,
        )
        nc_ap = average_precision(risk[val_ids, 1:, 0], r[:, 1:, 0]) or 0.0
        dac_ap = average_precision(risk[val_ids, 1:, 1], r[:, 1:, 1]) or 0.0
        ttc_ap = average_precision(risk[val_ids, 1:, 2], r[:, 1:, 2]) or 0.0
        sev_ap = average_precision(risk[val_ids, 1:, 3], r[:, 1:, 3]) or 0.0
        sel_score = 0.35 * nc_ap + 0.35 * ttc_ap + 0.20 * sev_ap + 0.10 * dac_ap - 0.10 * val_loss
        row = {
            "epoch": epoch, "train_loss": float(torch.stack(train_losses).mean()), "val_loss": val_loss,
            "nc_ap": nc_ap, "dac_ap": dac_ap, "ttc_ap": ttc_ap, "sev_ap": sev_ap,
            "sel_score": sel_score, "seconds": time.perf_counter() - t0,
        }
        curve.append(row)
        print(f"fold={fold_idx} ep={epoch:02d} tr={row['train_loss']:.3f} va={val_loss:.3f} "
              f"nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} sev={sev_ap:.3f} ({row['seconds']:.1f}s)",
              flush=True)
        if sel_score > best_score:
            best_score, best_epoch = sel_score, epoch
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
    model = model.to(device).eval()
    p, r, d, _ = forecast_fold(model, poses, cache, val_ids, device, args.batch)
    return model, (p, r, d), {"fold": fold_idx, "seed": seed, "best_epoch": best_epoch, "best_sel_score": best_score, "curve": curve}


def evaluate_ensemble(models, data_dir: Path, cache_file: Path, use_future: bool, rule: dict, train_drives: set[str], batch=16):
    tokens, drives, fields, scores, poses, components, total = read_pool(data_dir)
    assert not set(drives) & train_drives, "Drive leakage detected!"
    components = components.astype(np.float32)
    total = total.astype(np.float32)
    cache = FutureGTCache(cache_file, use_future=use_future)
    ids = np.arange(len(tokens))

    ps, rs, ds = [], [], []
    for m in models:
        p, r, d, _ = forecast_fold(m, poses, cache, ids, "cuda", batch)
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
        "use_future": use_future,
        "windows": len(tokens),
        "drives": len(set(drives)),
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
        report[name] = rec
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--train-meta", type=Path, required=True)
    parser.add_argument("--train-gt-cache", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--eval-meta", type=Path, required=True)
    parser.add_argument("--eval-gt-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--current-only", action="store_true", help="Use only t=0 GT BEV (no future)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    use_future = not args.current_only
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)

    tokens, drives, fields, scores, poses, labels, total = read_pool(args.train_data)
    eval_tokens, _, _, _, _, _, _ = read_pool(args.eval_data)
    ensure_future_gt_cache(args.train_gt_cache, args.train_meta, tokens, args.workers)
    ensure_future_gt_cache(args.eval_gt_cache, args.eval_meta, eval_tokens, args.workers)

    labels = labels.astype(np.float32)
    total = total.astype(np.float32)
    risks = risk_targets(labels, total)
    safety_vals = scores[:, :, [fields.index(k) for k in SAFETY]]
    disagreement = ((safety_vals.max(axis=1) - safety_vals.min(axis=1)) > 1e-8).any(axis=1)
    cache = FutureGTCache(args.train_gt_cache, use_future=use_future)
    data = (tokens, drives, poses, labels, total, risks, disagreement, cache)

    fold_val_ids, fold_drives = make_drive_folds(drives, disagreement, args.folds)
    all_ids = np.arange(len(tokens))
    oof_p = np.zeros((len(tokens), 16, 5), dtype=np.float32)
    oof_r = np.zeros((len(tokens), 16, 4), dtype=np.float32)
    oof_d = np.zeros((len(tokens), 16), dtype=np.float32)

    models, histories = [], []
    for k, val_ids in enumerate(fold_val_ids):
        fit_ids = np.setdiff1d(all_ids, val_ids)
        print(f"=== [{'FUTURE' if use_future else 'CURRENT'} GT] Fold {k}/{args.folds}: fit={len(fit_ids)}, val={len(val_ids)} ===", flush=True)
        model, (vp, vr, vd), hist = train_fold(k, fit_ids, val_ids, args, data)
        models.append(model)
        oof_p[val_ids], oof_r[val_ids], oof_d[val_ids] = vp, vr, vd
        if hist is not None:
            histories.append(hist)

    rule = calibrate_oof(oof_p, oof_r, oof_d, total, drives, disagreement, risk_penalty_mult=1.5, max_safe_drop=0.003)
    oof_auprc = {k: average_precision(risks[:, 1:, n], oof_r[:, 1:, n]) for n, k in enumerate((*SAFETY, "severe_pdms"))}
    locked = {
        "use_future": use_future, "folds": args.folds,
        "model_cfg": {"hidden": args.hidden, "layers": args.layers, "dropout": args.dropout, "in_channels": 8},
        "calibration": rule, "oof_risk_auprc": oof_auprc, "histories": histories,
    }
    (args.output / "locked.json").write_text(json.dumps(locked, indent=2, allow_nan=False))
    print("OOF CALIBRATED RULE:", json.dumps(rule, indent=2), flush=True)

    res = evaluate_ensemble(models, args.eval_data, args.eval_gt_cache, use_future, rule, set(drives), args.batch)
    (args.output / "navtest_v2_results.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    print("\n=== NAVTEST (90.569 BASELINE) SUMMARY ===", flush=True)
    for mode in ("argmax", "calibrated"):
        s = res[mode]["submetrics"]
        d = res[mode]["delta_vs_qd"]
        print(
            f"{mode:10s} | PDMS={s['score']*100:.3f} (Δ={d['delta']*100:+.3f} "
            f"[{d['ci_95'][0]*100:+.3f}, {d['ci_95'][1]*100:+.3f}]) | "
            f"NC={s['no_at_fault_collisions']*100:.3f} DAC={s['drivable_area_compliance']*100:.3f} "
            f"EP={s['ego_progress']*100:.3f} TTC={s['time_to_collision_within_bound']*100:.3f} | "
            f"win={res[mode]['gross_win_contribution']*100:+.3f} loss={-res[mode]['wrong_switch_cost']*100:+.3f} "
            f"sw={res[mode]['switched']}",
            flush=True,
        )
    print("RISK AUPRC:", json.dumps(res["risk_auprc"], indent=2), flush=True)


if __name__ == "__main__":
    main()