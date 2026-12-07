"""Preserve the 3,000-window pool and extend it using official navtrain metadata."""
import argparse
import heapq
import json
import pickle
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from plan_eval import CAMERAS, drive, stable_order, valid_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old, heldout, out = args.previous, args.heldout, args.output
    cfg = OmegaConf.load(old/"navsim-v1.1/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml")
    tokens = set(cfg.tokens)
    original = json.loads((old/"cohort.json").read_text())
    keep = {key:spec for key,spec in original.items() if spec["split"]=="train"}
    assert sum(len(s["indices"]) for s in keep.values()) == 3000
    excluded = {drive(log) for log in json.loads((heldout/"cohort.json").read_text())}
    assert not excluded & {drive(log) for log in keep}
    starts = json.loads((old/"camera_shard_starts.json").read_text())
    shards = {Path(path).parts[3]:int(shard) for shard,path in starts.items() if path}
    old_dev = {log for log,spec in original.items() if spec["split"]=="dev"}
    eligible = {log for log in cfg.log_names if log in shards and drive(log) not in excluded and log not in old_dev}
    eligible.update(keep)
    data = out/"cohort_metadata"
    data.mkdir(parents=True,exist_ok=True)
    valid = {}
    caches = (data,old/"cohort_metadata",heldout/"cohort_metadata")
    for log in stable_order(eligible):
        cache = next((p/f"{log}.pkl" for p in caches if (p/f"{log}.pkl").is_file()),None)
        if cache is not None:
            dest = data/cache.name
            if not dest.exists():
                dest.symlink_to(cache.resolve())
            valid[log] = valid_indices(pickle.loads(cache.read_bytes()),tokens,min_separation=1)
    pending = eligible-set(valid)
    print(f"Metadata reused for {len(valid)} segments; scanning for {len(pending)}",flush=True)
    with tarfile.open(old/"downloads/openscene_metadata_trainval.tgz","r|gz") as archive:
        for member in archive:
            log = Path(member.name).stem
            if not member.name.endswith(".pkl") or log not in pending:
                continue
            raw = archive.extractfile(member).read()
            valid[log] = valid_indices(pickle.loads(raw),tokens,min_separation=1)
            (data/f"{log}.pkl").write_bytes(raw)
            pending.remove(log)
            if not pending:
                break
    selected = {log: list(keep.get(log,{}).get("indices",[])) for log in valid}
    options = {log:[i for i in inds if i not in selected[log]]
               for log,inds in valid.items()}
    active = {log for log in valid if selected[log] or options[log]}
    groups = defaultdict(list)
    for log in stable_order(active):
        groups[drive(log)].append(log)
    n = sum(map(len,selected.values()))
    quotas = {log:len(selected[log]) for log in active}
    capacities = {log:quotas[log]+len(options[log]) for log in active}
    print(f"Capacity {sum(capacities.values())} windows across {len(active)} segments and {len(groups)} drives",flush=True)
    assert sum(capacities.values())>=10000
    order = {k:i for i,k in enumerate(stable_order(groups))}
    heap = [(sum(quotas[l] for l in logs),order[d],d) for d,logs in groups.items()
            if any(quotas[l]<capacities[l] for l in logs)]
    heapq.heapify(heap)
    for _ in range(n,10000):
        count, rank, d = heapq.heappop(heap)
        logs = groups[d]
        log = min((l for l in logs if quotas[l]<capacities[l]),key=quotas.get)
        quotas[log] += 1
        if any(quotas[l]<capacities[l] for l in logs):
            heapq.heappush(heap,(count+1,rank,d))
    cohort = {}
    for log in sorted(quotas):
        fixed = selected[log]
        count = quotas[log]-len(fixed)
        opts = options[log]
        picked = sorted(fixed+[opts[i] for i in ((np.arange(count)+.5)*len(opts)/max(1,count)).astype(int)])
        if not picked:
            continue
        frames = pickle.loads((data/f"{log}.pkl").read_bytes())
        images = set()
        for i in picked:
            images.update(frames[j]["cams"][cam]["data_path"] for j in range(i-3,i+1) for cam in CAMERAS)
            images.update(cam["data_path"] for cam in frames[i]["cams"].values())
        cohort[log] = {"indices":picked,"frames":sorted(images),"shard":shards.get(log,keep.get(log,{}).get("shard")), "split":"train"}
    assert sum(len(s["indices"]) for s in cohort.values())==10000
    (out/"cohort_timing_exclusions.json").write_text("[]\n")
    (out/"cohort.json").write_text(json.dumps(cohort))
    print(f"Locked 10,000 windows, {len(cohort)} segments, {len({drive(s) for s in cohort})} drives",flush=True)


if __name__=="__main__":
    main()
