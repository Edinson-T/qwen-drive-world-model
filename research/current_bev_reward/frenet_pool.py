"""Generate Frenet candidates and compare their official NAVSIM v2 scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np


PERTURBATIONS = (
    (0.25, 0.0), (0.60, 0.0), (0.82, 0.0), (1.12, 0.0), (1.28, 0.0),
    (1.00, -1.4), (1.00, -0.8), (1.00, -0.4), (1.00, 0.4), (1.00, 0.8), (1.00, 1.4),
    (0.75, -0.8), (0.75, 0.8), (1.12, -0.6), (1.12, 0.6),
)


def _min_jerk(tau: np.ndarray) -> np.ndarray:
    t = np.clip(tau, 0.0, 1.0)
    return 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5


def build_frenet_candidates(base_traj: np.ndarray, horizon_steps: int = 40) -> np.ndarray:
    """Convert [T, 3] poses at 10 Hz into [16, T, 3] float32 candidates."""
    base = np.asarray(base_traj, dtype=np.float64)
    if base.ndim != 2 or base.shape[1] != 3 or not len(base) or not np.isfinite(base).all() or horizon_steps <= 0:
        raise ValueError("Expected finite nonempty [T, 3] poses and a positive horizon")
    xy0 = np.vstack([np.zeros((1, 2)), base[:, :2]])
    dxy = np.diff(xy0, axis=0)
    ds = np.linalg.norm(dxy, axis=-1)
    s = np.cumsum(ds)
    s_end = float(s[-1])
    moving = ds > 0.05
    tx = np.where(moving, dxy[:, 0] / np.maximum(ds, 1e-6), np.cos(base[:, 2]))
    ty = np.where(moving, dxy[:, 1] / np.maximum(ds, 1e-6), np.sin(base[:, 2]))
    nx, ny = -ty, tx
    tau = np.arange(1, len(base) + 1, dtype=np.float64) / float(horizon_steps)
    mj = _min_jerk(tau)
    r = np.clip(tau / 0.5, 0.0, 1.0)
    smooth = 3.0 * r**2 - 2.0 * r**3
    s_nodes = np.concatenate(([0.0], s))
    out = [base.copy()]
    for alpha, lat in PERTURBATIONS:
        if s_end < 1.5 and alpha > 1.0:
            creep = (2.5 if alpha < 1.2 else 5.0) * mj
            h0 = float(base[0, 2])
            x_new, y_new = creep * np.cos(h0), creep * np.sin(h0)
            s_cur = creep
        else:
            ds_new = ds * np.maximum(1.0 + (alpha - 1.0) * smooth, 0.0)
            s_target = np.cumsum(ds_new)
            s_clamped = np.minimum(s_target, s_end)
            extra = np.maximum(s_target - s_end, 0.0)
            x_new = np.interp(s_clamped, s_nodes, xy0[:, 0]) + extra * tx[-1]
            y_new = np.interp(s_clamped, s_nodes, xy0[:, 1]) + extra * ty[-1]
            s_cur = s_target
        if lat != 0.0:
            shift = lat * mj * np.clip(s_cur / 3.0, 0.0, 1.0)
            x_new = x_new + shift * nx
            y_new = y_new + shift * ny
        xy_new = np.column_stack((x_new, y_new))
        dxy_new = np.diff(np.vstack([np.zeros((1, 2)), xy_new]), axis=0)
        step_len = np.linalg.norm(dxy_new, axis=-1)
        heading_new = np.where(step_len > 0.08, np.arctan2(dxy_new[:, 1], dxy_new[:, 0]), base[:, 2])
        heading_new = np.arctan2(np.sin(heading_new), np.cos(heading_new))
        out.append(np.column_stack((x_new, y_new, heading_new)))
    return np.stack(out, axis=0).astype(np.float32)


def rows(path):
    with path.open() as stream:
        return {row["token"]: row for row in map(json.loads, stream)}


def metrics(scores, fields):
    pdms = scores[..., fields.index("score")]
    dac = scores[:, 1:, fields.index("drivable_area_compliance")] < 1
    nc = scores[:, 1:, fields.index("no_at_fault_collisions")] < 1
    return np.column_stack((pdms.max(1), pdms[:, 1:].mean(1), dac.mean(1), nc.mean(1), (dac | nc).mean(1)))


def main():
    from pool_cache import score_shard

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    index = json.loads((args.data / "cohort_index.json").read_text())
    base = rows(args.predictions / "baseline_0.jsonl") | rows(args.predictions / "baseline_1.jsonl")
    official = rows(args.predictions / "official_scores.jsonl")
    with np.load(args.data / "pool.npz") as anchor:
        tokens = anchor["tokens"].tolist()
        fields = anchor["fields"].tolist()
        old = anchor["scores"]
        old_first = anchor["poses"][:, 0]
    if len(tokens) != 12146 or set(tokens) != set(index) or set(tokens) != set(base) or set(tokens) != set(official):
        raise ValueError("Expected the identical 12,146 v2 navtest tokens in all four artifacts")
    official_first = np.array([official[t]["scores"][0]["score"] for t in tokens])
    np.testing.assert_allclose(old[:, 0, fields.index("score")], official_first, rtol=0, atol=1e-12)
    if round(official_first.mean()*100, 3) != 90.569 or round(metrics(old, fields)[:, 0].mean()*100, 3) != 94.012:
        raise ValueError("Expected v2 candidate 0 PDMS 90.569 and Anchor Oracle PDMS 94.012")
    poses, records = [], []
    for token in tokens:
        row = base[token]
        pool = build_frenet_candidates(np.asarray(row["trajectories"])[0])
        poses.append(pool[:, 4:40:5].copy())
        records.append(dict(token=token, scene_token=row["scene_token"], trajectories=pool))
    poses = np.stack(poses)
    np.testing.assert_array_equal(poses[:, 0], old_first)

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cohort_cache").symlink_to((args.data / "cohort_cache").resolve(), target_is_directory=True)
    jobs = [(args.output, i, records[i::args.workers]) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as executor:
        scored = {}
        for path in executor.map(score_shard, jobs):
            scored.update(rows(path))
    new = np.array([[[item[k] for k in fields] for item in scored[t]["scores"]] for t in tokens])
    np.testing.assert_allclose(new[:, 0], old[:, 0], rtol=0, atol=1e-12)
    segments = [index[t]["log"] for t in tokens]
    drives = np.array([log.rsplit("_", 2)[0] for log in segments])
    old_metrics, new_metrics = metrics(old, fields), metrics(new, fields)
    by_drive = [new_metrics[drives == d] - old_metrics[drives == d] for d in np.unique(drives)]
    sums = np.stack([x.sum(0) for x in by_drive])
    counts = np.array([len(x) for x in by_drive])
    draws = np.random.default_rng(42).integers(len(counts), size=(5000, len(counts)))
    intervals = np.quantile(sums[draws].sum(1) / counts[draws].sum(1, keepdims=True), [0.025, 0.975], axis=0)
    names = ("oracle_pdms", "alternative_mean_pdms", "dac_violation_pct", "nc_violation_pct", "either_violation_pct")
    summary = {
        "windows": len(tokens), "drives": len(counts), "candidate_0_pdms": official_first.mean()*100,
        "metrics": {name: {
            "anchor": float(old_metrics[:, i].mean()*100),
            "frenet": float(new_metrics[:, i].mean()*100),
            "delta": float((new_metrics[:, i] - old_metrics[:, i]).mean()*100),
            "paired_delta_ci95": (intervals[:, i]*100).tolist(),
        } for i, name in enumerate(names)},
    }
    np.savez(args.output / "pool.npz", tokens=tokens, poses=poses, scores=new, fields=fields, segments=segments)
    (args.output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
