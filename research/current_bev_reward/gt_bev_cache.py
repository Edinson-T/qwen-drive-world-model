"""Reproject existing current GT occupancy/map channels to the QD BEV grid."""
import argparse
import json
import lzma
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from oracle_reward import encode_map, occupancy, shape, x_min, y_min

centers = -51.2+(np.arange(64)+.5)*1.6
cols, rows = np.meshgrid(np.rint(centers-x_min).astype(int), np.rint(centers-y_min).astype(int))
valid = (cols>=0)&(cols<shape[1])&(rows>=0)&(rows<shape[0])
cols, rows = cols.clip(0,shape[1]-1),rows.clip(0,shape[0]-1)


def build(job):
    root, log, items = job
    cache_dir = root/"gt_bev"
    pending = [(token,spec) for token,spec in items if not (cache_dir/f"{token}.npy").exists()]
    if pending:
        frames = pickle.loads((root/"cohort_metadata"/f"{log}.pkl").read_bytes())
        for token,spec in pending:
            frame = frames[spec["index"]]
            assert frame["token"]==token
            with lzma.open(spec["cache"],"rb") as stream:
                road = encode_map(pickle.load(stream),frame)
            maps = np.concatenate((occupancy(frame,frame),road[None]),axis=0)
            field = np.concatenate((maps[:,rows,cols]*valid,valid[None])).astype(np.uint8)
            path = cache_dir/f"{token}.npy"
            with path.with_suffix(".partial").open("wb") as stream:
                np.save(stream,field)
            path.with_suffix(".partial").replace(path)
    return len(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    root = args.data
    (root/"gt_bev").mkdir(exist_ok=True)
    index = json.loads((root/"cohort_index.json").read_text())
    groups = {}
    for token,spec in index.items():
        groups.setdefault(spec["log"],[]).append((token,spec))
    count = 0
    with ProcessPoolExecutor(args.workers) as workers:
        for n in workers.map(build,((root,l,r) for l,r in groups.items())):
            count += n
            print(f"GT BEV {count}/{len(index)}",flush=True)


if __name__ == "__main__":
    main()
