"""128x128 Cropped Current GT (t=0) vs Future GT (t=0,1,2,3,4s) on Smooth Frenet Pool."""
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
from train_current_qd_oof import (
    average_precision,
    calibrate_oof,
    compute_val_quality,
    make_drive_folds,
    policy,
    reward_loss_parts,
)
from train_history import risk_targets
from train_scale import SAFETY, read_pool

FUTURE_STEPS = (0, 2, 4, 6, 8)  # 2 Hz -> t = 0, +1, +2, +3, +4 s
FUTURE_SECONDS = (1.0, 2.0, 3.0, 4.0)
X_MIN, X_MAX = -14.336, 51.200
Y_MIN, Y_MAX = -32.768, 32.768
BEV_BOUNDS = (X_MIN, X_MAX, Y_MIN, Y_MAX)
GRID_RES = 0.512  # 128 * 0.512 = 65.536 m (exact match with cropped 128x128 QD BEV)

CX = X_MIN + (np.arange(128, dtype=np.float64) + 0.5) * GRID_RES
CY = Y_MIN + (np.arange(128, dtype=np.float64) + 0.5) * GRID_RES
GX, GY = np.meshgrid(CX, CY)  # indexing='xy': H=y, W=x
MAP_LAYERS = [
    SemanticMapLayer.ROADBLOCK,
    SemanticMapLayer.INTERSECTION,
    SemanticMapLayer.DRIVABLE_AREA,
    SemanticMapLayer.CARPARK_AREA,
]


def _encode_road_128(cache_path, current):
    with lzma.open(cache_path, "rb") as stream:
        drivable_map = pickle.load(stream).drivable_area_map
    indices = drivable_map.get_indices_of_map_type(MAP_LAYERS)
    if indices:
        polygons = shapely.union_all([drivable_map[drivable_map.tokens[i]] for i in indices])
        coords = np.stack((GX, GY), axis=-1) @ rotation(-yaw(current))
        coords += current["ego2global_translation"][:2]
        road = shapely.intersects_xy(polygons, coords[..., 0], coords[..., 1])
    else:
        road = np.zeros((128, 128), dtype=bool)
    road_edt = (
        np.exp(-distance_transform_edt(~road) / (3.0 / GRID_RES)).astype(np.float32)
        if road.any() else np.zeros((128, 128), dtype=np.float32)
    )
    return np.stack((road.astype(np.float32), road_edt), axis=0)


def _render_dynamic_128(frame, current):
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
        pix = np.column_stack(((corners[:, 0] - X_MIN) / GRID_RES - 0.5,
                               (corners[:, 1] - Y_MIN) / GRID_RES - 0.5))
        if pix[:, 0].max() < 0 or pix[:, 0].min() >= 128 or pix[:, 1].max() < 0 or pix[:, 1].min() >= 128:
            continue
        cv2.fillConvexPoly(occ[classes.get(name, 2)], np.rint(pix * 16).astype(np.int32), 1, shift=4)
    edt = np.stack([
        np.exp(-distance_transform_edt(~ch.astype(bool)) / (4.0 / GRID_RES)).astype(np.float32)
        if ch.any() else np.zeros((128, 128), dtype=np.float32)
        for ch in occ
    ], axis=0)
    return np.concatenate((occ.astype(np.float32), edt), axis=0)  # [6, 128, 128]


def _build_log_worker(task):
    meta_root, log, items = task
    frames = pickle.loads((meta_root / "cohort_metadata" / f"{log}.pkl").read_bytes())
    results = []
    for row_idx, token, spec in items:
        i = spec["index"]
        current = frames[i]
        assert current["token"] == token
        road = _encode_road_128(spec["cache"], current)  # [2, 128, 128]
        seq = np.empty((len(FUTURE_STEPS), 8, 128, 128), dtype=np.uint8)
        for t_idx, step in enumerate(FUTURE_STEPS):
            j = min(i + step, len(frames) - 1)
            dyn = _render_dynamic_128(frames[j], current)  # [6, 128, 128]
            seq[t_idx] = np.rint(np.clip(np.concatenate((dyn, road), axis=0), 0.0, 1.0) * 255.0).astype(np.uint8)
        results.append((row_idx, seq))
    return results


def ensure_gt_cache(meta_root: Path, tokens: list[str], out_path: Path, workers: int = 16):
    if out_path.is_file():
        print(f"[cache] Reusing {out_path}", flush=True)
        return np.load(out_path, mmap_mode="r")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    index = json.loads((meta_root / "cohort_index.json").read_text())
    groups = {}
    for row_idx, tok in enumerate(tokens):
        spec = index[tok]
        groups.setdefault(spec["log"], []).append((row_idx, tok, spec))
    tmp = out_path.with_suffix(".partial.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(tokens), len(FUTURE_STEPS), 8, 128, 128))
    tasks = [(meta_root, log, items) for log, items in groups.items()]
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_build_log_worker, tasks):
            for row_idx, seq in res:
                mm[row_idx] = seq
            done += len(res)
            if done % 1000 < len(res) or done == len(tokens):
                print(f"[render 128x128 GT] {done}/{len(tokens)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    mm.flush()
    del mm
    tmp.replace(out_path)
    return np.load(out_path, mmap_mode="r")


def _forward_batch(model, poses_b, gt_u8_b, current_only, device):
    x = torch.from_numpy(np.array(gt_u8_b, copy=True)).to(device, non_blocking=True).float().div_(255.0)
    bev = x[:, 0]
    fut = None if current_only else x[:, 1:]
    fsec = None if current_only else FUTURE_SECONDS
    return model(poses_b.to(device, non_blocking=True), bev, fut, fsec, return_risk=True, return_delta=True)


@torch.inference_mode()
def forecast(model, poses, gt_mm, ids, current_only, device, batch=16,
             labels_gpu=None, risk_gpu=None, official_gpu=None, pos_weight=None):
    model.eval()
    ys, rs, ds = [], [], []
    part_buf = {k: [] for k in ("total", "comp", "rank", "delta", "risk")}
    for start in range(0, len(ids), batch):
        chosen = ids[start:start + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, r, d = _forward_batch(model, poses[chosen], gt_mm[chosen], current_only, device)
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
    va_parts = {k: float(np.mean(v)) for k, v in part_buf.items()} if part_buf["total"] else None
    return np.concatenate(ys), np.concatenate(rs), np.concatenate(ds), va_parts


def run_mode(name, current_only, args, train_data, test_data):
    out_dir = args.output / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens, drives, fields, scores, poses, labels, total, risks, dis, gt_tr = train_data
    t_tokens, t_drives, t_fields, t_scores, t_poses, t_labels, t_total, t_risks, t_dis, gt_te = test_data
    device = "cuda"

    fold_val_ids, fold_drives = make_drive_folds(drives, dis, args.folds)
    n_run = args.max_folds if args.max_folds > 0 else args.folds
    all_ids = np.arange(len(tokens))
    oof_p = np.zeros((len(tokens), 16, 5), dtype=np.float32)
    oof_r = np.zeros((len(tokens), 16, 4), dtype=np.float32)
    oof_d = np.zeros((len(tokens), 16), dtype=np.float32)

    labels_gpu = torch.from_numpy(labels).float().to(device)
    official_gpu = torch.from_numpy(total).float().to(device)
    risk_gpu = torch.from_numpy(risks).to(device)

    models = []
    for k, val_ids in enumerate(fold_val_ids[:n_run]):
        fit_ids = np.setdiff1d(all_ids, val_ids)
        ckpt = out_dir / f"reward_fold{k}.pt"
        torch.manual_seed(42 + k)
        model = TrajectoryBEVRewardV2(
            hidden=128, layers=2, dropout=args.dropout, in_channels=8, bev_bounds=BEV_BOUNDS
        ).to(device)
        if not ckpt.exists():
            pos = risk_gpu[fit_ids, 1:].mean((0, 1)).clamp_min(1e-3)
            pos_weight = ((1.0 - pos) / pos).sqrt().clamp(1.0, 4.0)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
            rng = np.random.default_rng(42 + k)
            val_total = total[val_ids]
            val_base = float(val_total[:, 0].mean())
            best_sel = -1e9
            print(f"\n=== [{name}] Fold {k}/{args.folds}: fit={len(fit_ids)}, val={len(val_ids)} ===", flush=True)
            for ep in range(1, args.epochs + 1):
                model.train()
                order = rng.permutation(fit_ids)
                tr_losses = []
                t0 = time.perf_counter()
                for ids_b in np.array_split(order, max(1, int(np.ceil(len(order) / args.batch)))):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, r, d = _forward_batch(model, poses[ids_b], gt_tr[ids_b], current_only, device)
                        loss, _ = reward_loss_parts(
                            logits, r, d, labels_gpu[ids_b], risk_gpu[ids_b], official_gpu[ids_b], pos_weight
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    tr_losses.append(float(loss.detach()))
                sched.step()
                p, r, d, vp = forecast(
                    model, poses, gt_tr, val_ids, current_only, device, args.batch,
                    labels_gpu, risk_gpu, official_gpu, pos_weight,
                )
                nc_ap = average_precision(risks[val_ids, 1:, 0], r[:, 1:, 0]) or 0.0
                dac_ap = average_precision(risks[val_ids, 1:, 1], r[:, 1:, 1]) or 0.0
                ttc_ap = average_precision(risks[val_ids, 1:, 2], r[:, 1:, 2]) or 0.0
                sev_ap = average_precision(risks[val_ids, 1:, 3], r[:, 1:, 3]) or 0.0
                acc, corr, arg_pdms = compute_val_quality(p, d, val_total)
                sel = 0.35 * nc_ap + 0.35 * ttc_ap + 0.20 * sev_ap + 0.10 * dac_ap - 0.10 * vp["total"]
                print(
                    f"[{name} f{k}] ep={ep:02d} | tr={np.mean(tr_losses):.3f} va={vp['total']:.3f} "
                    f"(c={vp['comp']:.2f} rk={vp['rank']:.2f} dl={vp['delta']:.2f} rs={vp['risk']:.2f}) | "
                    f"acc={acc*100:.1f}% r={corr:.3f} arg={arg_pdms*100:.2f}(base {val_base*100:.2f}) | "
                    f"AP nc={nc_ap:.3f} dac={dac_ap:.3f} ttc={ttc_ap:.3f} sev={sev_ap:.3f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                if sel > best_sel:
                    best_sel = sel
                    torch.save(model.state_dict(), ckpt)
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"))
        model = model.to(device).eval()
        p, r, d, _ = forecast(model, poses, gt_tr, val_ids, current_only, device, args.batch)
        oof_p[val_ids], oof_r[val_ids], oof_d[val_ids] = p, r, d
        models.append(model)

    cal_ids = np.concatenate(fold_val_ids[:n_run])
    rule = calibrate_oof(
        oof_p[cal_ids], oof_r[cal_ids], oof_d[cal_ids],
        total[cal_ids], drives[cal_ids], dis[cal_ids],
        risk_penalty_mult=0.0, max_safe_drop=0.01,
    )

    # Evaluate on 12,146 navtest
    t_ids = np.arange(len(t_tokens))
    ps, rs, ds = [], [], []
    for m in models:
        p, r, d, _ = forecast(m, t_poses, gt_te, t_ids, current_only, device, batch=32)
        ps.append(p); rs.append(r); ds.append(d)
    p_ens, r_ens, d_ens = np.mean(ps, axis=0), np.mean(rs, axis=0), np.mean(ds, axis=0)
    comp_s = compose(torch.as_tensor(p_ens)).numpy()
    blended = 0.5 * (comp_s - comp_s[:, :1]) + 0.5 * d_ens

    sub_names = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
                 "time_to_collision_within_bound", "comfort")
    sub_idx = [t_fields.index(s) for s in sub_names]
    picks = {
        "argmax": blended.argmax(axis=1),
        "calibrated": policy(p_ens, r_ens, d_ens, rule["w_risk"], rule["margin"], rule["risk_cap"]),
    }
    print(f"\n================ [{name}] NAVTEST (90.569 BASELINE, Smooth Frenet) ================")
    print("OOF Rule:", json.dumps({k: rule[k] for k in ("w_risk", "margin", "risk_cap", "switches")}))
    for mname, pk in picks.items():
        rec = selection_report(t_total, t_scores, t_fields, pk, t_drives)
        win = float(np.maximum(t_total[t_ids, pk] - t_total[:, 0], 0).mean()) * 100
        loss = float(-np.minimum(t_total[t_ids, pk] - t_total[:, 0], 0).mean()) * 100
        sub = [float(t_scores[t_ids, pk, j].mean()) * 100 for j in sub_idx]
        ci = rec["delta_vs_qd"]["ci_95"]
        print(
            f"  {mname:10s} | PDMS={rec['pdms']*100:.3f} (Δ={rec['delta_vs_qd']['delta']*100:+.3f} "
            f"[{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]) | NC={sub[0]:.3f} DAC={sub[1]:.3f} EP={sub[2]:.3f} "
            f"TTC={sub[3]:.3f} Comf={sub[4]:.3f} | win=+{win:.3f} loss=-{loss:.3f} sw={rec['switched']}"
        )
        if mname == "calibrated":
            print("  pick_counts:", np.bincount(pk, minlength=16).tolist())
    auprc = {k: round(average_precision(t_risks[:, 1:, n], r_ens[:, 1:, n]) or 0.0, 4)
             for n, k in enumerate((*SAFETY, "severe_pdms"))}
    print("  RISK AUPRC:", auprc, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--train-meta", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--test-meta", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-folds", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)

    tr = read_pool(args.train_data)
    te = read_pool(args.test_data)
    gt_tr = ensure_gt_cache(args.train_meta, tr[0], args.cache_dir / "train_gt_128_seq5.npy", args.workers)
    gt_te = ensure_gt_cache(args.test_meta, te[0], args.cache_dir / "test_gt_128_seq5.npy", args.workers)

    def pack(tup, gt_mm):
        tokens, drives, fields, scores, poses, labels, total = tup
        labels, total = labels.astype(np.float32), total.astype(np.float32)
        risks = risk_targets(labels, total)
        svals = scores[:, :, [fields.index(k) for k in SAFETY]]
        dis = ((svals.max(1) - svals.min(1)) > 1e-8).any(1)
        return (tokens, drives, fields, scores, poses, labels, total, risks, dis, gt_mm)

    train_data, test_data = pack(tr, gt_tr), pack(te, gt_te)
    run_mode("current_gt_128", True, args, train_data, test_data)
    run_mode("future_gt_128", False, args, train_data, test_data)


if __name__ == "__main__":
    main()