"""Score Smooth Frenet 16-candidate pool for stratified training cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from frenet_pool import build_frenet_candidates, rows
from pool_cache import score_shard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    root = args.data
    index = json.loads((root / "cohort_index.json").read_text())
    base = rows(root / "baseline_0.jsonl")
    tokens = [t for t in index if t in base]
    assert len(tokens) == len(index) >= 5900, f"Unexpected count: tokens={len(tokens)}, index={len(index)}"

    poses, records = [], []
    for t in tokens:
        row = base[t]
        pool = build_frenet_candidates(np.asarray(row["trajectories"])[0])
        poses.append(pool[:, 4:40:5].copy())
        records.append(dict(token=t, scene_token=row["scene_token"], trajectories=pool))
    poses = np.stack(poses)

    jobs = [(root, i, records[i :: args.workers]) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as ex:
        scored = {}
        for path in ex.map(score_shard, jobs):
            scored.update(rows(path))

    fields = list(scored[tokens[0]]["scores"][0].keys())
    scores = np.array([[[item[k] for k in fields] for item in scored[t]["scores"]] for t in tokens])
    segments = np.array([index[t]["log"] for t in tokens])
    np.savez(root / "pool.npz", tokens=tokens, poses=poses, scores=scores, fields=fields, segments=segments)
    s_idx = fields.index("score")
    print(
        f"DONE! {len(tokens)} windows | Baseline={scores[:,0,s_idx].mean()*100:.3f} "
        f"| Smooth Frenet Oracle={scores[...,s_idx].max(1).mean()*100:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
