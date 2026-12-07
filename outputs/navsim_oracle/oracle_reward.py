"""Current-versus-logged-future Reward evaluation on fixed QD candidates."""
import json
import lzma
import pickle
from pathlib import Path

import cv2
import numpy as np
import shapely
import torch
from pyquaternion import Quaternion
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from scipy.ndimage import distance_transform_edt
from torch import nn

root = Path(__file__).resolve().parent
x_min, y_min = -24, -48
height, width = 96, 128
map_x, map_y = np.meshgrid(np.arange(width) + x_min, np.arange(height) + y_min)
classes = {"vehicle": 0, "pedestrian": 1, "bicycle": 1}
shape = (height, width)
footprint_x, footprint_y = np.meshgrid((-1.0, 0.5, 2.0, 3.5), (-0.9, 0.0, 0.9))


def yaw(frame):
    return Quaternion(*frame["ego2global_rotation"]).yaw_pitch_roll[0]


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def occupancy(frame, current, detections=None):
    if detections is None:
        boxes = np.asarray(frame["anns"]["gt_boxes"])
        names = frame["anns"]["gt_names"]
    else:
        boxes, names = detections
    heading = yaw(current)
    center = (np.asarray(frame["ego2global_translation"][:2]) - current["ego2global_translation"][:2]) @ rotation(heading)
    relative_yaw = yaw(frame) - heading
    grid = np.zeros((3, *shape), np.uint8)
    for box, name in zip(boxes, names):
        if name == "ego" or not np.isfinite(box[:7]).all() or min(box[3:5]) <= 0:
            continue
        xy = box[:2] @ rotation(-relative_yaw) + center
        corners = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * box[3:5] / 2
        corners = corners @ rotation(-(box[6] + relative_yaw)) + xy - (x_min, y_min)
        if corners[:,0].max() < 0 or corners[:,0].min() >= width or corners[:,1].max() < 0 or corners[:,1].min() >= height:
            continue
        cv2.fillConvexPoly(grid[classes.get(name, 2)], np.rint(corners * 16).astype(np.int32), 1, shift=4)
    return grid


def encode_map(cache, frame):
    # PDM's drivable-area cache is computed from the current map and ego state.
    drivable_map = cache.drivable_area_map
    layers = [
        SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
        SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA,
    ]
    indices = drivable_map.get_indices_of_map_type(layers)
    polygons = shapely.union_all([drivable_map[drivable_map.tokens[i]] for i in indices])
    coords = np.stack((map_x, map_y), axis=-1) @ rotation(-yaw(frame))
    coords += frame["ego2global_translation"][:2]
    return shapely.intersects_xy(polygons, coords[..., 0], coords[..., 1])


def encode_dynamic(occupancy_grid):
    return np.stack([
        np.exp(-distance_transform_edt(~channel.astype(bool)) / 3).astype(np.float32)
        if channel.any() else np.zeros(shape, np.float32)
        for channel in occupancy_grid
    ])


def shared_candidate_features(poses, drivable, initial_speed):
    c, s = np.cos(poses[..., 2, None]), np.sin(poses[..., 2, None])
    fx, fy = footprint_x.ravel(), footprint_y.ravel()
    x = poses[..., 0, None] + fx * c - fy * s
    y = poses[..., 1, None] + fx * s + fy * c
    ix, iy = np.rint(x - x_min).astype(int), np.rint(y - y_min).astype(int)
    valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    ix, iy = ix.clip(0, width-1), iy.clip(0, height-1)
    known = valid.sum(axis=-1)
    coverage = (drivable[iy, ix] & valid).sum(axis=-1) / np.maximum(known, 1)
    grid_coverage = known / valid.shape[-1]
    trajectory = poses / np.array([50, 20, np.pi])
    path = np.diff(np.pad(poses[..., :2], ((0,0), (1,0), (0,0))), axis=1)
    speed = np.linalg.norm(path, axis=-1) * 2
    features = np.concatenate((trajectory.reshape(len(poses), -1), speed / 20, coverage, grid_coverage,
                               np.full((len(poses),1), initial_speed / 20)), axis=1)
    return features, (ix, iy, valid)


def scene_features(base, query, latent):
    ix, iy, valid = query
    samples = latent[np.arange(8)[None, :, None], :, iy, ix] * valid[..., None]
    known = np.maximum(valid.sum(axis=2, keepdims=True), 1)
    mean = samples.sum(axis=2) / known
    return np.concatenate((base, samples.max(axis=2).reshape(len(base), -1),
                           mean.reshape(len(base), -1)), axis=1).astype(np.float32)


def prediction_rows(filename):
    with (root / filename).open() as source:
        return {r["token"]:r for r in map(json.loads, source)}


def build_features(index_by_token, score_rows, baseline, extras):
    examples = []
    logs = {}
    for row in score_rows:
        token = row["token"]
        spec = index_by_token[token]
        log_name = spec["log"]
        if log_name not in logs:
            with (root / "cohort_metadata" / (log_name + ".pkl")).open("rb") as source:
                logs[log_name] = pickle.load(source)
        frames = logs[log_name]
        index = spec["index"]
        frame = frames[index]
        assert frame["token"] == token
        with lzma.open(spec["cache"], "rb") as source:
            cache = pickle.load(source)
        poses = np.asarray(baseline[token]["trajectories"] + extras[token]["trajectories"])[:,4:40:5]
        base, query = shared_candidate_features(poses, encode_map(cache, frame), baseline[token]["initial_speed"])
        current = encode_dynamic(occupancy(frame, frame))
        future = np.stack([encode_dynamic(occupancy(f, frame)) for f in frames[index+1:index+9]])
        assert future.shape == (8, 3, *shape)
        examples.append((scene_features(base, query, np.repeat(current[None], 8, axis=0)),
                         scene_features(base, query, future)))
    return np.asarray(examples, dtype=np.float32)


def fit_reward(features, targets, mask):
    torch.manual_seed(42)
    x = torch.from_numpy(features)
    y = torch.from_numpy(targets)
    mu = x[mask].mean(dim=(0, 1, 2))
    scale = x[mask].std(dim=(0, 1, 2)).clamp_min(0.03)
    x = (x - mu) / scale
    model = nn.Sequential(nn.Linear(x.shape[-1], 48), nn.SiLU(), nn.Linear(48, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    train_x, train_y = x[mask], y[mask, None, :].expand(-1, 2, -1)
    order = torch.Generator().manual_seed(42)
    for _ in range(50):
        for batch in torch.randperm(len(train_x), generator=order).split(24):
            target = train_y[batch]
            prediction = model(train_x[batch]).squeeze(-1)
            error = prediction - target
            # Scene-centered regression fits pairwise candidate-score differences.
            loss = (error - error.mean(dim=-1, keepdim=True)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        choices = model(x).squeeze(-1).argmax(dim=-1).numpy()
    return choices, {"model": model.state_dict(), "feature_mean": mu, "feature_scale": scale}


def compare(deltas, logs):
    unique = np.unique(logs)
    sums = np.array([deltas[logs == log].sum() for log in unique])
    counts = np.array([(logs == log).sum() for log in unique])
    interval = None
    if len(unique) >= 2:
        rng = np.random.default_rng(42)
        indices = rng.integers(len(unique), size=(5000, len(unique)))
        interval = np.quantile(sums[indices].sum(axis=1)/counts[indices].sum(axis=1), [.025, .975]).tolist()
    return {"delta": float(deltas.mean()), "ci_95": interval}


def main():
    index = json.loads((root / "cohort_index.json").read_text())
    rows = json.loads((root / "cohort_candidate_gate.json").read_text())["scenes"]
    score_fields = tuple(rows[0]["scores"][0])
    scores = np.asarray([[[metric[k] for k in score_fields] for metric in row["scores"]] for row in rows])
    score_index = score_fields.index("score")
    train = np.array([index[row["token"]]["split"] == "train" for row in rows])
    logs = np.array([index[row["token"]]["log"] for row in rows])
    if len(set(logs[train])) < 2 or len(set(logs[~train])) < 2:
        raise ValueError("Both splits need at least two separate logs.")
    features = build_features(index, rows, prediction_rows("cohort_baseline.jsonl"), prediction_rows("cohort_extra_candidates.jsonl"))
    np.savez_compressed(root / "oracle_reward_features.npz", features=features,
                        tokens=np.array([row["token"] for row in rows]))
    choices, checkpoint = fit_reward(features, scores[..., score_index].astype(np.float32), train)
    torch.save(checkpoint, root / "oracle_reward.pt")
    n = np.arange(len(rows))
    policies = {
        "qd_baseline": scores[:,0],
        "current_gt_reward": scores[n, choices[:,0]],
        "oracle_future_reward": scores[n, choices[:,1]],
        "official_candidate_bound": scores[n, np.argmax(scores[..., score_index], axis=1)],
    }
    result = {}
    for split, mask in (("train", train), ("dev", ~train)):
        metrics = {name: dict(zip(score_fields, values[mask].mean(axis=0).tolist())) for name, values in policies.items()}
        for name, values in policies.items():
            metrics[name]["delta_pdms_vs_baseline"] = compare(
                (values - policies["qd_baseline"])[mask, score_index], logs[mask])
        metrics["oracle_future_reward"]["delta_pdms_vs_current"] = compare(
            (policies["oracle_future_reward"] - policies["current_gt_reward"])[mask, score_index], logs[mask])
        result[split] = {"windows": int(mask.sum()), "logs": len(set(logs[mask])), "methods": metrics}
    oracle = result["dev"]["methods"]["oracle_future_reward"]
    baseline = result["dev"]["methods"]["qd_baseline"]
    current = result["dev"]["methods"]["current_gt_reward"]
    comparisons = [oracle["delta_pdms_vs_baseline"], oracle["delta_pdms_vs_current"]]
    result["gate"] = {
        "minimum_pdms_gain": 0.003,
        "max_nc_or_dac_drop_vs_either_comparator": 0.005,
        "passed": all(item["delta"] >= 0.003 and item["ci_95"][0] > 0 for item in comparisons) and all(
            oracle[key] >= comparator[key] - 0.005
            for key in ("no_at_fault_collisions", "drivable_area_compliance")
            for comparator in (baseline, current)
        ),
    }
    selection = [{
        "token": row["token"],
        "log": index[row["token"]]["log"],
        "split": index[row["token"]]["split"],
        "baseline_index": 0,
        "current_index": int(choices[i, 0]),
        "oracle_index": int(choices[i, 1]),
        "upper_bound_index": int(row["upper_bound_index"]),
    } for i, row in enumerate(rows)]
    (root / "oracle_reward_selection.json").write_text(json.dumps(selection, indent=2))
    (root / "oracle_reward_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
