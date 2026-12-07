"""Plan a fresh NAVSIM navtrain evaluation cohort before seeing any predictions."""
import argparse
import hashlib
import json
import pickle
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")


def stable_order(items):
    return sorted(items, key=lambda value: hashlib.sha256(value.encode()).hexdigest())


def drive(log):
    return log.rsplit("_", 2)[0]


def valid_indices(frames, tokens, min_separation=2):
    selected = []
    steps = np.arange(-3, 11)
    for i in range(3, len(frames) - 10):
        frame = frames[i]
        if (frame["token"] not in tokens or not frame["roadblock_ids"] or
                len(frame["cams"]) != 8 or (selected and i - selected[-1] < min_separation)):
            continue
        elapsed = (np.array([frames[i+j]["timestamp"] for j in steps])-frame["timestamp"])/1e6
        if (np.abs(elapsed-steps*.5) < .07).all():
            selected.append(i)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=1200)
    parser.add_argument("--cached-metadata", action="store_true")
    parser.add_argument("--keep-planned", action="store_true")
    args = parser.parse_args()
    root, dest = args.source, args.output
    metadata = dest/"cohort_metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    old = json.loads((root/"cohort_index.json").read_text())
    bank = json.loads((root.parent/"navsim_anchor_offset/anchor_bank_provenance.json").read_text())
    blocked = {drive(row["log"]) for row in old.values()} | {drive(x) for x in bank["fit_logs"]}
    historical = sorted(p for p in root.parent.glob("navsim*/cohort_index.json")
                        if "navtest" not in p.parent.name and p.parent != dest)
    for path in historical:
        blocked.update(drive(row["log"]) for row in json.loads(path.read_text()).values())
    cfg = OmegaConf.load(root/"navsim-v1.1/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml")
    tokens = set(cfg.tokens) - set(old) - set(bank["fit_tokens"])
    starts = json.loads((root/"camera_shard_starts.json").read_text())
    locations = {Path(path).parts[3]:int(shard) for shard,path in starts.items() if path}
    available = {log for log in cfg.log_names if log in locations and drive(log) not in blocked}
    eligible_segments = len(available)
    valid = {}
    if args.cached_metadata:
        for log in stable_order(available):
            cached = metadata/f"{log}.pkl"
            if cached.is_file():
                indices = valid_indices(pickle.loads(cached.read_bytes()), tokens)
                if indices:
                    valid[log] = indices
    else:
        with tarfile.open(root/"downloads/openscene_metadata_trainval.tgz", "r|gz") as archive:
            for member in archive:
                log = Path(member.name).stem
                if not member.name.endswith(".pkl") or log not in available:
                    continue
                data = archive.extractfile(member).read()
                indices = valid_indices(pickle.loads(data), tokens)
                if indices:
                    (metadata/f"{log}.pkl").write_bytes(data)
                    valid[log] = indices
                    print(f"Eligible {len(valid)}/{eligible_segments}: {log}, {len(indices)} windows", flush=True)
                available.remove(log)
                if not available:
                    break
    target = min(args.windows, sum(map(len, valid.values())))
    if target < 1000:
        raise ValueError(f"Only {target} eligible windows, expand the camera archive index")
    # Balance quotas first across physical drives, then across each drive's segments.
    logs_by_drive = defaultdict(list)
    for log in stable_order(valid):
        logs_by_drive[drive(log)].append(log)
    drives = stable_order(logs_by_drive)
    prior = json.loads((dest/"cohort.json").read_text()) if args.keep_planned else {}
    kept = {log: list(prior.get(log, {}).get("indices", [])) for log in valid}
    for log in kept:
        assert set(kept[log]) <= set(valid[log])
    quotas = {log:len(kept[log]) for log in valid}
    assert sum(quotas.values()) <= target
    for _ in range(sum(quotas.values()),target):
        group = min(
            (key for key in drives if any(quotas[l] < len(valid[l]) for l in logs_by_drive[key])),
            key=lambda key:sum(quotas[l] for l in logs_by_drive[key]))
        log = min((l for l in logs_by_drive[group] if quotas[l] < len(valid[l])),
                  key=quotas.get)
        quotas[log] += 1
    cohort = {}
    for log, quota in quotas.items():
        if not quota:
            continue
        picked = sorted(kept[log])
        if picked:
            while len(picked) < quota:
                options = set(valid[log])-set(picked)
                picked.append(max(options,key=lambda i:(min(abs(i-j) for j in picked),-i)))
            picked.sort()
        else:
            picked = [valid[log][j] for j in ((np.arange(quota)+.5)*len(valid[log])/quota).astype(int)]
        frames = pickle.loads((metadata/f"{log}.pkl").read_bytes())
        images = set()
        for i in picked:
            images.update(frames[j]["cams"][cam]["data_path"] for j in range(i-3,i+1) for cam in CAMERAS)
            images.update(cam["data_path"] for cam in frames[i]["cams"].values())
        cohort[log] = {"indices":picked,"frames":sorted(images),"shard":locations[log],"split":"dev"}
    assert sum(len(row["indices"]) for row in cohort.values()) == target
    assert not {drive(log) for log in cohort} & blocked
    (dest/"cohort.json").write_text(json.dumps(cohort))
    (dest/"excluded_drives.json").write_text(json.dumps(sorted(blocked)))
    (dest/"cohort_timing_exclusions.json").write_text("[]\n")
    (dest/"reusable_baselines.jsonl").touch()
    print(f"Frozen {target} windows in {len(cohort)} segments and {len(drives)} drives", flush=True)


if __name__ == "__main__":
    main()
