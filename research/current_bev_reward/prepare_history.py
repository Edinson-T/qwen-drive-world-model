"""Build timestamp-checked history manifests and optional GT fields in source ego frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
import pickle

import numpy as np

from gt_bev_cache import cols, rows, valid
from oracle_reward import encode_map, occupancy, rotation, yaw


def history_log(task):
    log, records, source, output, build_gt = task
    frames = pickle.loads((source/"cohort_metadata"/f"{log}.pkl").read_bytes())
    result={}
    cameras={}
    for token,row in records:
        i=row["index"]
        current=frames[i]
        assert current["token"]==token and i>=3
        indices=(i,i-3,i-2,i-1)
        history=[frames[j] for j in indices]
        seconds=(np.asarray([f["timestamp"] for f in history])-current["timestamp"])/1e6
        if seconds[0]!=0 or not (np.diff(seconds[1:])>0).all() or not (seconds[1:]<0).all():
            raise ValueError(f"{token}: invalid causal history {seconds.tolist()}")
        timing=np.abs(seconds-np.array([0,-1.5,-1.,-.5]))<.125
        yaws=np.array([yaw(f) for f in history])
        theta=yaws-yaws[0]
        xy=(np.asarray([f["ego2global_translation"][:2] for f in history])-
            current["ego2global_translation"][:2])@rotation(yaws[0])
        poses=np.column_stack((xy,np.arctan2(np.sin(theta),np.cos(theta))))
        result[token]={"frames":[f["token"] for f in history],"seconds":seconds.tolist(),
                       "offsets":poses.tolist(),"timing":timing.tolist()}
        for frame,n,eligible in zip(history,indices,timing):
            if eligible:
                cameras[frame["token"]]={"log":log,"index":n}
        cache_path=output/"gt_history"/f"{token}.npy"
        if not build_gt or cache_path.exists():
            continue
        alternate=source/"gt_bev"/f"{token}.npy"
        with lzma.open(row["cache"],"rb") as stream:
            metric=pickle.load(stream)
        fields=[]
        for j,(f,eligible) in enumerate(zip(history,timing)):
            if j==0 and alternate.is_file():
                fields.append(np.load(alternate))
                continue
            if not eligible:
                fields.append(np.zeros((5,64,64),dtype=np.uint8))
                continue
            road=encode_map(metric,f)
            raster=np.concatenate((occupancy(f,f),road[None]),axis=0)
            fields.append(np.concatenate((raster[:,rows,cols]*valid,valid[None])).astype(np.uint8))
        temp=cache_path.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.save(stream,np.stack(fields))
        temp.replace(cache_path)
    return result,cameras


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--manifests-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"gt_history").mkdir(exist_ok=True)
    index=json.loads((args.source/"cohort_index.json").read_text())
    groups={}
    for token,row in index.items():
        groups.setdefault(row["log"],[]).append((token,row))
    manifest={}
    cameras={}
    tasks=((log,records,args.source,args.output,not args.manifests_only) for log,records in groups.items())
    with ProcessPoolExecutor(12) as executor:
        for i,(windows,frames) in enumerate(executor.map(history_log,tasks),1):
            manifest.update(windows)
            cameras.update(frames)
            if i%16==0:
                print(f"{i}/{len(groups)} log segments, {len(manifest)} windows checked",flush=True)
    assert set(manifest)==set(index)
    for name,value in (("history",manifest),("frame_index",cameras)):
        tmp=args.output/f"{name}.partial"
        tmp.write_text(json.dumps(value))
        tmp.replace(args.output/f"{name}.json")
    full=sum(all(v["timing"]) for v in manifest.values())
    print(f"{len(manifest)} windows, {full} have 4 valid times, {len(cameras)} unique frames",flush=True)


if __name__=="__main__":
    main()
