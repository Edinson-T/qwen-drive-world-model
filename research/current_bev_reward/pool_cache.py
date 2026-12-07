"""Generate the unchanged Anchor Offset pool and resumable official score labels."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eval_navsim_candidate_gate import score_candidates
from qwen_drive_anchored.anchors import AnchorBank, select_anchor_ids


def json_lines(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                yield json.loads(line)


def score_shard(job):
    root, shard, records = job
    path = root/f"official_part_{shard}.jsonl"
    completed = {row["token"]:row for row in json_lines(path)}
    relevant = {r["token"] for r in records}
    if not set(completed) <= relevant:
        raise ValueError(f"{path} belongs to a different candidate shard")
    pending = (r for r in records if r["token"] not in completed)
    with path.open("w") as stream:
        stream.writelines(json.dumps(row)+"\n" for row in completed.values())
        for i,row in enumerate(score_candidates(pending,root/"cohort_cache",num_candidates=16),len(completed)+1):
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            if i%50==0:
                stream.flush()
                print(f"Shard {shard}: {i}/{len(records)}",flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--anchor-root",type=Path)
    args = parser.parse_args()
    root = args.data
    prior = args.anchor_root or root.parent/"navsim_anchor_offset"
    bank = AnchorBank.load(prior/"anchor_bank.npz")
    scale = json.loads((prior/"train_scale_selection.json").read_text())["selected"]
    center = bank.physical.astype(np.float64).mean(axis=0)
    nav_map = (1,0,2,3)
    index = json.loads((root/"cohort_index.json").read_text())
    base = {r["token"]:r for n in range(2) for r in json_lines(root/f"baseline_{n}.jsonl")}
    scenes = {r["meta_info"]["token"]:r["trajectory"]["ego_status"] for r in json_lines(root/"cohort_scenes.jsonl")}
    assert set(index)==set(base)==set(scenes)
    tokens = list(index)
    reuse = {}
    if args.reuse:
        old_base = {r["token"]:r["trajectories"] for r in json_lines(args.reuse/"cohort_baseline.jsonl")}
        old_rows = json.loads((args.reuse/"cohort_candidate_gate.json").read_text())["scenes"]
        reuse = {r["token"]:r for r in old_rows if r["token"] in base and
                 old_base[r["token"]]==base[r["token"]]["trajectories"]}

    poses, todo = [], []
    for key in tokens:
        row = base[key]
        first = np.asarray(row["trajectories"],dtype=np.float64)
        nav = nav_map[int(np.argmax(scenes[key]["driving_command"]))]
        speed = int(np.digitize(row["initial_speed"],bank.speed_edges[1:-1]))
        ids = select_anchor_ids(bank,15,nav_command=nav,speed_bin=speed)
        shifted = first + scale*(bank.physical[ids]-center)
        shifted[...,2] = np.arctan2(np.sin(shifted[...,2]),np.cos(shifted[...,2]))
        pool = np.concatenate((first,shifted)).astype(np.float32)
        assert pool.shape==(16,50,3) and np.isfinite(pool).all()
        poses.append(pool[:,4:40:5].copy())
        if key not in reuse:
            todo.append({"token":key,"scene_token":row["scene_token"],"trajectories":pool})
    print(f"Reused official scores for {len(reuse)} windows; computing {len(todo)}",flush=True)
    shards = [(root,i,todo[i::args.workers]) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as workers:
        for path in workers.map(score_shard,shards):
            for row in json_lines(path):
                assert row["token"] not in reuse
                reuse[row["token"]] = row
    assert set(reuse)==set(tokens) and all(row["baseline_index"]==0 for row in reuse.values())
    fields = list(reuse[tokens[0]]["scores"][0])
    scores = np.asarray([[[m[k] for k in fields] for m in reuse[t]["scores"]] for t in tokens])
    with (root/"pool.partial").open("wb") as stream:
        np.savez(stream,tokens=tokens,poses=np.stack(poses),scores=scores,fields=fields,
                 segments=np.asarray([index[t]["log"] for t in tokens]))
    (root/"pool.partial").replace(root/"pool.npz")
    print(f"Official scoring complete for {len(tokens)} windows",flush=True)


if __name__ == "__main__":
    main()
