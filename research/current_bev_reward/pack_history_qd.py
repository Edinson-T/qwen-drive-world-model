"""Pack validated token-addressable latents into a shared CPU-memory-mapped array."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    out=args.data
    source=json.loads((out/"frame_index.json").read_text())
    unavailable=set(json.loads((out/"qd_unavailable_history.json").read_text()))
    tokens=[t for t in source if t not in unavailable]
    files=out/"qd_latents"
    if not all((files/f"{t}.npz").is_file() for t in tokens):
        raise ValueError("Frozen export incomplete")
    if (out/"qd_dense_index.json").exists() and (out/"qd_dense.npy").exists():
        assert list(json.loads((out/"qd_dense_index.json").read_text()))==tokens
        return
    temp=out/"qd_dense.partial"
    result=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float16,shape=(len(tokens),256,64,64))
    for j,t in enumerate(tokens):
        with np.load(files/f"{t}.npz") as record:
            feature=record["bev_embed"]
        if feature.shape!=(256,64,64) or not np.isfinite(feature).all() or not feature.any():
            raise ValueError(f"Invalid frozen spatial latent {t}")
        result[j]=feature
        if (j+1)%1000==0:
            print(f"Packed {j+1}/{len(tokens)}",flush=True)
    result.flush()
    del result
    temp.replace(out/"qd_dense.npy")
    temporary=out/"qd_dense_index.partial"
    temporary.write_text(json.dumps({t:i for i,t in enumerate(tokens)}))
    temporary.replace(out/"qd_dense_index.json")


if __name__=="__main__":
    main()
