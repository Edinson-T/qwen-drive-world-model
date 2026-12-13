"""Export lossless cropped 128x128 QD BEV directly into qd_dense.npy memmap (half peak disk, resumable)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from export_qd_128 import COL_SLICE, NativeFrame, ROW_SLICE
from qwen_drive import QwenDriveForPlanning
from qwen_drive_perception import QwenDrivePerception
from qwen_drive_perception.dataset import PerceptionProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    src, out = args.source, args.output
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / "cohort_index.json").read_text())
    tokens = list(index.keys())
    n = len(tokens)
    tok2row = {t: i for i, t in enumerate(tokens)}

    npy_path = out / "qd_dense.npy"
    mask_path = out / "done_mask.npy"
    idx_path = out / "qd_dense_index.json"
    if npy_path.is_file() and mask_path.is_file():
        mm = np.lib.format.open_memmap(npy_path, mode="r+")
        done_mask = np.load(mask_path)
        assert mm.shape == (n, 256, 128, 128) and len(done_mask) == n
    else:
        mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float16, shape=(n, 256, 128, 128))
        done_mask = np.zeros(n, dtype=bool)
        np.save(mask_path, done_mask)
        idx_path.write_text(json.dumps(tok2row))

    groups = {}
    todo = 0
    for tok, spec in index.items():
        if not done_mask[tok2row[tok]]:
            groups.setdefault(spec["log"], []).append((tok, spec["index"], tok2row[tok]))
            todo += 1
    print(f"[direct 128x128] total={n}, already_done={n-todo}, remaining={todo}", flush=True)
    if todo == 0:
        return

    model_root = Path(__file__).resolve().parents[2] / "Qwen-Drive-1.0-4B"
    planning = QwenDriveForPlanning.from_pretrained(model_root, dtype=torch.bfloat16, attn_implementation="sdpa")
    vlm = planning.vlm
    del planning.planning_expert
    perception = QwenDrivePerception.from_pretrained(model_root / "perception", dtype=torch.bfloat16).cuda().eval()
    processor = PerceptionProcessor(AutoTokenizer.from_pretrained(model_root))
    perception.attach(vlm.cuda().eval(), processor)
    roots = (src / "sensors",)

    def read_one(raw):
        with torch.inference_mode():
            return processor(NativeFrame(raw, roots), device="cpu")

    done = 0
    t0 = time.perf_counter()
    with torch.inference_mode(), ThreadPoolExecutor(2) as reader:
        for log in sorted(groups):
            meta = pickle.loads((src / "cohort_metadata" / f"{log}.pkl").read_bytes())
            items = [(tok, meta[j], row_i) for tok, j, row_i in groups[log]]
            pending = reader.submit(read_one, items[0][1])
            for k, (tok, raw, row_i) in enumerate(items):
                assert raw["token"] == tok
                inputs, metadata = pending.result()
                if k + 1 < len(items):
                    pending = reader.submit(read_one, items[k + 1][1])
                res = perception.infer(
                    {key: val.cuda(non_blocking=True) for key, val in inputs.items()},
                    metadata,
                    latent_only=True,
                    latent_size=(200, 200),
                    latent_channels=None,
                )
                crop = np.ascontiguousarray(res["bev_embed"][:, ROW_SLICE, COL_SLICE])
                if crop.shape != (256, 128, 128) or not np.isfinite(crop).all() or not crop.any():
                    raise ValueError(f"Invalid cropped latent for {tok}")
                mm[row_i] = crop
                done_mask[row_i] = True
                done += 1
                if done % 100 == 0 or done == todo:
                    mm.flush()
                    np.save(mask_path, done_mask)
                    rate = (time.perf_counter() - t0) / done
                    eta = rate * (todo - done) / 60.0
                    print(f"[direct 128x128] {done}/{todo} ({rate:.3f}s/fr, ETA {eta:.1f}m)", flush=True)
    mm.flush()
    np.save(mask_path, done_mask)
    idx_path.write_text(json.dumps(tok2row))
    print(f"[direct 128x128] ALL DONE -> {npy_path}", flush=True)


if __name__ == "__main__":
    main()
