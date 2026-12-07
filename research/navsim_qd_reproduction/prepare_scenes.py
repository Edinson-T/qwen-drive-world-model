"""Reconstruct NAVSIM Qwen-Drive scenes from token-matched original nuPlan records."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import pickle
import sqlite3

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from scipy.signal import savgol_filter


POSE_SQL = """
SELECT lp.token, lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz,
       ep.vx, ep.vy, ep.acceleration_x, ep.acceleration_y
FROM lidar_pc lp JOIN ego_pose ep ON ep.token=lp.ego_pose_token
ORDER BY lp.timestamp
"""


def load_log(path):
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        records = db.execute(POSE_SQL).fetchall()
    if not records:
        raise ValueError(f"No original ego data in {path}")
    tokens = {bytes(r[0]).hex():i for i,r in enumerate(records)}
    time = np.array([r[1] for r in records],dtype=np.int64)
    values = np.asarray([r[2:] for r in records],dtype=np.float64)
    headings = np.array([Quaternion(*q).yaw_pitch_roll[0] for q in values[:,2:6]])
    if not np.all(np.diff(time)>0):
        raise ValueError(f"Duplicated or unordered lidar timestamps in {path}")
    return tokens,time,values,headings


def nearest(timestamps, targets):
    upper = np.searchsorted(timestamps,targets).clip(1,len(timestamps)-1)
    lower = upper-1
    return np.where(np.abs(timestamps[upper]-targets)<np.abs(timestamps[lower]-targets),upper,lower)


def relative_vectors(vectors, heading):
    c,s = np.cos(heading),np.sin(heading)
    x,y = vectors.T
    return np.column_stack((c*x-s*y,s*x+c*y))


@lru_cache(maxsize=16384)
def image_size(path):
    with Image.open(path) as image:
        return image.size


def prepare(row, anchor, index, time, values, headings, prompt, sensors, counters):
    token = row["meta_info"]["token"]
    t0 = time[index]
    if t0!=anchor["timestamp"]:
        raise ValueError(f"{token}: token matches with different lidar timestamp")
    np.testing.assert_allclose(values[index,:2],anchor["ego2global_translation"][:2],rtol=0,atol=1e-5)
    np.testing.assert_allclose(values[index,6:],anchor["ego_dynamic_state"],rtol=0,atol=1e-5)
    target = t0+np.arange(-15,51)*100_000
    chosen = nearest(time,target)
    offsets = np.abs(time[chosen]-target)
    if chosen[15]!=index or not np.all(np.diff(chosen)>0) or offsets.max()>50_000:
        raise ValueError(f"{token}: original data cannot cover the nominal 10 Hz grid ({offsets.max()} us)")
    counters["max_lidar_grid_error_us"] = max(counters["max_lidar_grid_error_us"],int(offsets.max()))
    counters["windows_over_15ms"] += int(offsets.max()>15_000)
    origin_yaw = headings[index]
    heading = np.unwrap(headings[chosen])-origin_yaw
    heading = np.arctan2(np.sin(heading),np.cos(heading))
    xy = relative_vectors(values[chosen,:2]-values[index,:2],-origin_yaw)
    pose = np.column_stack((xy,heading))
    velocity = relative_vectors(values[chosen,6:8],heading)
    acceleration = relative_vectors(values[chosen,8:10],heading)
    # Use the devkit's documented extractor defaults on each temporal segment separately.
    history_acc = savgol_filter(acceleration[:16],8,2,axis=0).round(8)
    future_acc = savgol_filter(acceleration[16:],8,2,axis=0).round(8)
    yaw_rate = np.diff(np.unwrap(heading)) / (np.diff(time[chosen])*1e-6)
    guard = bool(
        np.max(np.abs(yaw_rate))>1.2 or max(np.linalg.norm(history_acc,axis=1).max(),
                                             np.linalg.norm(future_acc,axis=1).max())>9.8)
    counters["documented_motion_guard_flagged"] += guard
    trajectory = row["trajectory"]
    trajectory.update(hist_traj_10hz=pose[:16].tolist(),hist_vel_10hz=velocity[:16].tolist(),
                      hist_acc_10hz=history_acc.tolist(),future_traj_10hz=pose[16:].tolist(),
                      future_vel_10hz=velocity[16:].tolist(),future_acc_10hz=future_acc.tolist(),
                      future_valid_mask_10hz=[True]*50)
    trajectory["ego_status"]["ego_velocity"] = velocity[15].tolist()
    trajectory["ego_status"]["ego_acceleration"] = history_acc[-1].tolist()
    images = [item for item in row["messages"][0]["content"] if "image" in item]
    assert len(images)==12
    for i,img in enumerate(images):
        height = 720 if i%4==3 else 320
        width,source_height = image_size(sensors/img["image"])
        img["resized_width"] = round(height*width/source_height)
        img["resized_height"] = height
    command = row["messages"][0]["content"][-1]["text"].rsplit("[",1)[1]
    waypoints = [line.split(":")[0]+": ("+", ".join(f"{p:.4f}" for p in pose[idx])+");"
                 for line,idx in zip(prompt[2:6],(0,5,10,15))]
    row["messages"][0]["content"][-1]["text"] = "\n".join(
        (*prompt[:2],*waypoints,prompt[-1].split("[")[0]+"["+command))
    row["meta_info"]["cam_order"] = [label for label in ("<FRONT VIEW>","<FRONT LEFT VIEW>","<FRONT RIGHT VIEW>")
                                      for _ in range(4)]
    row["meta_info"]["motion_guard_flagged"] = guard
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--nuplan",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--demo",type=Path,required=True)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--logs",type=Path)
    args = parser.parse_args()
    index = json.loads((args.source/"cohort_index.json").read_text())
    if args.logs:
        logs = set(json.loads(args.logs.read_text()))
        index = {t:spec for t,spec in index.items() if spec["log"] in logs}
    demo = json.loads(next(args.demo.open()))
    prompt = demo["messages"][0]["content"][-1]["text"].splitlines()
    assert len(prompt)==7
    counters = Counter()
    seen = set()
    previous = None
    temp = args.output.with_suffix(".partial")
    with (args.source/"cohort_scenes.jsonl").open() as source,temp.open("w") as out:
        for line in source:
            row = json.loads(line)
            token = row["meta_info"]["token"]
            spec = index.get(token)
            if spec is None:
                continue
            log = spec["log"]
            path = args.nuplan/f"{log}.db"
            if args.limit is not None and not path.is_file():
                continue
            if log!=previous:
                keys,times,values,yaw = load_log(path)
                metadata = pickle.loads((args.source/"cohort_metadata"/f"{log}.pkl").read_bytes())
                previous = log
                print(f"Matched {log}",flush=True)
            assert token not in seen and metadata[spec["index"]]["token"]==token
            serialized = prepare(row,metadata[spec["index"]],keys[token],times,values,yaw,prompt,
                                 args.source/"sensors",counters)
            out.write(json.dumps(serialized,allow_nan=False)+"\n")
            seen.add(token)
            if args.limit and len(seen)==args.limit:
                break
    if args.limit is None and seen!=set(index):
        raise ValueError(f"Expected {len(index)} official keys, built {len(seen)}")
    if not seen:
        raise ValueError("No matching original nuPlan logs available")
    counters["windows"] = len(seen)
    args.output.with_name(args.output.stem+"_audit.json").write_text(json.dumps(counters,indent=2))
    temp.replace(args.output)
    print(dict(counters),flush=True)


if __name__=="__main__":
    main()
