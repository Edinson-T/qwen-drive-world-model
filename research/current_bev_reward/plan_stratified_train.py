"""Build a compact, full-drive stratified navtrain cohort (e.g., 6,000 windows across all 162 drives)."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import pickle
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np
from omegaconf import OmegaConf

from oracle_reward import rotation, yaw
from plan_eval import CAMERAS, drive, stable_order, valid_indices

BASE_URL = (
    "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
    "openscene-v1.1/openscene_sensor_trainval_camera"
)
# Target mix across 4 physical difficulty buckets
BUCKET_RATIOS = {"dense": 0.30, "turn": 0.30, "fast": 0.25, "slow": 0.15}


def classify_window(frames, i):
    """Classify window (log, i) using pure metadata (no planner needed)."""
    cur = frames[i]
    fut = frames[i + 8]  # +4.0s at 2 Hz
    h0 = yaw(cur)
    dxy = (np.asarray(fut["ego2global_translation"][:2]) - np.asarray(cur["ego2global_translation"][:2])) @ rotation(h0)
    dyaw = np.arctan2(np.sin(yaw(fut) - h0), np.cos(yaw(fut) - h0))
    turn_deg = abs(float(np.degrees(dyaw)))
    dyn = np.asarray(cur["ego_dynamic_state"], dtype=np.float64)
    speed = float(np.hypot(dyn[0], dyn[1]))

    if float(dxy[1]) > 3.5 or np.degrees(dyaw) > 15.0:
        maneuver = "left"
    elif float(dxy[1]) < -3.5 or np.degrees(dyaw) < -15.0:
        maneuver = "right"
    else:
        maneuver = "straight"

    # Count nearby dynamic agents in ego forward corridor
    boxes = np.asarray(cur["anns"]["gt_boxes"])
    names = cur["anns"]["gt_names"]
    near_veh = 0
    near_vru = 0
    for box, name in zip(boxes, names):
        if name == "ego" or not np.isfinite(box[:2]).all():
            continue
        x, y = float(box[0]), float(box[1])
        if -5.0 <= x <= 35.0 and abs(y) <= 12.0:
            if name in ("pedestrian", "bicycle"):
                near_vru += 1
            elif name == "vehicle":
                near_veh += 1

    # Priority bucket assignment
    if maneuver != "straight" or turn_deg > 15.0:
        bucket = "turn"
    elif near_vru >= 1 or near_veh >= 3:
        bucket = "dense"
    elif speed < 2.0:
        bucket = "slow"
    elif speed >= 10.0:
        bucket = "fast"
    else:
        bucket = "dense" if near_veh >= 1 else "turn"
    return bucket, maneuver, speed


def run_plan(args):
    old = args.oracle_dir
    out = args.output
    meta_dir = out / "cohort_metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(
        old / "navsim-v1.1/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml"
    )
    tokens = set(cfg.tokens)
    all_logs = set(cfg.log_names)

    # Reuse already-extracted metadata pkls where available, extract remaining from local .tgz
    reuse_dirs = [meta_dir, old / "cohort_metadata", Path("outputs/navsim_rm_10000/cohort_metadata")]
    have = set()
    for log in sorted(all_logs):
        hit = next((d / f"{log}.pkl" for d in reuse_dirs if (d / f"{log}.pkl").is_file()), None)
        if hit is not None:
            dest = meta_dir / f"{log}.pkl"
            if not dest.exists():
                dest.symlink_to(hit.resolve())
            have.add(log)

    missing_meta = all_logs - have
    if missing_meta:
        print(f"Reused {len(have)} metadata pkls; extracting {len(missing_meta)} from local .tgz ...", flush=True)
        tgz = old / "downloads/openscene_metadata_trainval.tgz"
        with tarfile.open(tgz, "r|gz") as archive:
            for member in archive:
                log = Path(member.name).stem
                if not member.name.endswith(".pkl") or log not in missing_meta:
                    continue
                (meta_dir / f"{log}.pkl").write_bytes(archive.extractfile(member).read())
                missing_meta.remove(log)
                if not missing_meta:
                    break
    assert not missing_meta, f"Missing {len(missing_meta)} metadata pkls in tgz"

    # Scan all segments with min_separation (default 8 = 4.0s at 2Hz) to eliminate consecutive clones
    candidates = []  # (drive, log, idx, bucket, maneuver, speed)
    by_drive_seg = defaultdict(lambda: defaultdict(list))
    t0 = time.perf_counter()
    for log in stable_order(all_logs):
        frames = pickle.loads((meta_dir / f"{log}.pkl").read_bytes())
        inds = valid_indices(frames, tokens, min_separation=args.min_sep)
        drv = drive(log)
        for i in inds:
            bucket, maneuver, speed = classify_window(frames, i)
            rec = (drv, log, i, bucket, maneuver, speed)
            candidates.append(rec)
            by_drive_seg[drv][log].append(rec)
    print(
        f"Scanned {len(all_logs)} segments ({len(by_drive_seg)} drives) in {time.perf_counter()-t0:.1f}s -> "
        f"{len(candidates)} valid spaced candidates (min_sep={args.min_sep*0.5:.1f}s)",
        flush=True,
    )

    # Stratified round-robin selection:
    # 1) Balance across all 162 physical drives -> 2) spread across each drive's segments -> 3) hit target bucket mix
    target_n = min(args.windows, len(candidates))
    target_counts = {b: int(round(target_n * r)) for b, r in BUCKET_RATIOS.items()}
    bucket_counts = Counter()
    drive_counts = Counter()
    seg_counts = Counter()
    picked_by_log = defaultdict(list)

    # Index remaining items per (drive, bucket) and per drive
    avail_by_db = defaultdict(list)
    rng = np.random.default_rng(args.seed)
    for drv, seg_map in by_drive_seg.items():
        for log, recs in seg_map.items():
            order = rng.permutation(len(recs))
            for k in order:
                rec = recs[k]
                avail_by_db[(drv, rec[3])].append(rec)

    drives_list = stable_order(by_drive_seg.keys())
    # Round-robin pick: always serve the drive with fewest picked windows so far,
    # preferring whichever bucket is most under-represented relative to target_counts
    for _ in range(target_n):
        # Bucket priority by remaining deficit ratio
        bucket_order = sorted(
            BUCKET_RATIOS.keys(),
            key=lambda b: bucket_counts[b] / max(target_counts[b], 1),
        )
        # Choose drive with fewest selected windows that still has any candidate
        chosen = None
        for drv in sorted(drives_list, key=lambda d: (drive_counts[d], d)):
            for b in bucket_order:
                pool = avail_by_db[(drv, b)]
                if pool:
                    # Pick from least-used segment in this drive
                    best_pos = min(range(len(pool)), key=lambda j: (seg_counts[pool[j][1]], j))
                    chosen = pool.pop(best_pos)
                    break
            if chosen is not None:
                break
        if chosen is None:
            break
        drv, log, idx, bucket, maneuver, speed = chosen
        picked_by_log[log].append((idx, bucket, maneuver, speed))
        drive_counts[drv] += 1
        seg_counts[log] += 1
        bucket_counts[bucket] += 1

    # Build cohort.json compatible with prepare_cohort.py
    cohort = {}
    maneuver_counts = Counter()
    all_images = set()
    for log in sorted(picked_by_log):
        items = sorted(picked_by_log[log], key=lambda x: x[0])
        inds = [x[0] for x in items]
        for _, _, m, _ in items:
            maneuver_counts[m] += 1
        frames = pickle.loads((meta_dir / f"{log}.pkl").read_bytes())
        images = set()
        for i in inds:
            # 3 front cameras x 4 history frames (for QD planner) + 8 current cameras (for 128x128 BEV)
            images.update(frames[j]["cams"][cam]["data_path"] for j in range(i - 3, i + 1) for cam in CAMERAS)
            images.update(cam["data_path"] for cam in frames[i]["cams"].values())
        all_images.update(images)
        cohort[log] = {"indices": inds, "frames": sorted(images), "split": "train"}

    # Check how many images are already cached locally
    local_roots = [Path("outputs/navsim_rm_10000/sensors"), old / "sensors"]
    reusable = sum(1 for rel in all_images if any((r / rel).is_file() for r in local_roots))

    report = {
        "windows": sum(len(v["indices"]) for v in cohort.values()),
        "physical_drives": len(drive_counts),
        "total_navtrain_drives": len(by_drive_seg),
        "segments": len(cohort),
        "min_separation_sec": args.min_sep * 0.5,
        "min_windows_per_drive": min(drive_counts.values()),
        "max_windows_per_drive": max(drive_counts.values()),
        "buckets": dict(bucket_counts),
        "maneuvers": dict(maneuver_counts),
        "unique_images_needed": len(all_images),
        "images_already_local": reusable,
        "images_to_stream": len(all_images) - reusable,
    }
    (out / "cohort_timing_exclusions.json").write_text("[]\n")
    (out / "cohort.json").write_text(json.dumps(cohort))
    (out / "stratification_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== STRATIFIED COHORT REPORT ===")
    print(json.dumps(report, indent=2), flush=True)


def run_fetch(args):
    out = args.output
    sensors = out / "sensors"
    sensors.mkdir(parents=True, exist_ok=True)
    done_dir = out / "shard_done"
    done_dir.mkdir(parents=True, exist_ok=True)

    cohort = json.loads((out / "cohort.json").read_text())
    wanted = {f for spec in cohort.values() for f in spec["frames"]}

    # 1) Reuse local images via symlinks first
    local_roots = [Path("outputs/navsim_rm_10000/sensors"), args.oracle_dir / "sensors"]
    reused = 0
    missing = set()
    for rel in wanted:
        dest = sensors / rel
        if dest.is_file():
            continue
        hit = next((r / rel for r in local_roots if (r / rel).is_file()), None)
        if hit is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.symlink_to(hit.resolve())
            reused += 1
        else:
            missing.add(rel)
    print(f"[fetch] total={len(wanted)}, reused_local={reused}, remaining_to_download={len(missing)}", flush=True)
    if not missing:
        print("[fetch] All images already present!", flush=True)
        return

    # 2) Stream OpenScene trainval camera shards 0..199 once in parallel, saving ONLY needed JPGs
    missing_frozen = frozenset(missing)
    pending_shards = [s for s in range(200) if not (done_dir / f"{s:03d}.ok").is_file()]
    print(f"[fetch] Streaming {len(pending_shards)}/200 shards with {args.workers} threads ...", flush=True)

    def fetch_one(shard):
        url = f"{BASE_URL}/openscene_sensor_trainval_camera_{shard}.tgz?download=true"
        saved = 0
        for attempt in range(4):
            try:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=90) as stream:
                    with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1024 * 1024) as archive:
                        for entry in archive:
                            if not entry.isfile():
                                continue
                            parts = PurePosixPath(entry.name).parts
                            if len(parts) < 4:
                                continue
                            key = "/".join(parts[3:])
                            if key not in missing_frozen:
                                continue
                            dest = sensors / key
                            if dest.is_file():
                                continue
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            data = archive.extractfile(entry).read()
                            tmp = dest.with_suffix(f".s{shard}.tmp")
                            tmp.write_bytes(data)
                            tmp.replace(dest)
                            saved += 1
                (done_dir / f"{shard:03d}.ok").write_text(str(saved))
                return shard, saved
            except (OSError, EOFError, tarfile.TarError) as exc:
                print(f"[shard {shard:03d}] retry {attempt+1}: {exc}", flush=True)
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Failed shard {shard}")

    t0 = time.perf_counter()
    completed = 0
    total_saved = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for shard, saved in ex.map(fetch_one, pending_shards):
            completed += 1
            total_saved += saved
            if completed % 10 == 0 or completed == len(pending_shards):
                dt = (time.perf_counter() - t0) / 60.0
                print(f"[fetch] {completed}/{len(pending_shards)} shards done | saved={total_saved} imgs ({dt:.1f}m)", flush=True)

    still_missing = sorted(f for f in wanted if not (sensors / f).is_file())
    (out / "indexed_cohort_missing.json").write_text(json.dumps(still_missing, indent=2))
    print(f"[fetch] Finished! still_missing={len(still_missing)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-dir", type=Path, default=Path("outputs/navsim_oracle"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=6000)
    parser.add_argument("--min-sep", type=int, default=8, help="Min spacing in 2Hz frames (8 = 4.0s)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        run_fetch(args)
    else:
        run_plan(args)


if __name__ == "__main__":
    main()