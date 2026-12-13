"""Export lossless cropped 128x128 current-frame QD BEV latents (0.512 m/cell)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer

from prepare_qd_history import CAMERAS
from qwen_drive import QwenDriveForPlanning
from qwen_drive_perception import QwenDrivePerception
from qwen_drive_perception.dataset import PerceptionFrame, PerceptionProcessor

# Native 200x200 covers [-51.2, +51.2]m at 0.512m/cell.
# Row (H=y): 36:164 -> [-32.768, +32.768]m; Col (W=x): 72:200 -> [-14.336, +51.200]m
ROW_SLICE = slice(36, 164)
COL_SLICE = slice(72, 200)


class NativeFrame(PerceptionFrame):
    def __init__(self, frame, roots):
        self.frame = frame
        self.roots = roots
        self.token = frame["token"]
        self.dataset_type = "nuplan"
        self.cam_order = list(CAMERAS)
        self.content = []
        names = ("FRONT", "FRONT RIGHT", "RIGHT", "BACK RIGHT", "BACK", "BACK LEFT", "LEFT", "FRONT LEFT")
        for camera, name in zip(self.cam_order, names):
            self.content.extend(({"text": f"<{name} VIEW>"}, {"image": camera}))
        self.content.append({"text": "Analyze the current driving scene."})
        for field in ("cam_intrinsic", "sensor2lidar_rotation", "sensor2lidar_translation"):
            setattr(self, field, np.stack([frame["cams"][camera][field] for camera in self.cam_order]))
        self.lidar2ego = np.asarray(frame["lidar2ego"])

    def image(self, camera):
        path = self.frame["cams"][camera]["data_path"]
        source = next(folder / path for folder in self.roots if (folder / path).is_file())
        with Image.open(source) as image:
            return image.convert("RGB")

    def img_metas(self, **kwargs):
        result = super().img_metas(**kwargs)
        result["box_coord_system"] = "native_ego"
        return result


def pack_frames(source: Path, out: Path):
    index = json.loads((source / "cohort_index.json").read_text())
    tokens = list(index.keys())
    frames_dir = out / "frames"
    missing = [t for t in tokens if not (frames_dir / f"{t}.npy").is_file()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} frame .npy files (e.g. {missing[:3]})")
    tmp = out / "qd_dense.partial.npy"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(tokens), 256, 128, 128))
    t0 = time.perf_counter()
    for i, t in enumerate(tokens):
        arr = np.load(frames_dir / f"{t}.npy")
        if arr.shape != (256, 128, 128) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid latent for {t}: shape={arr.shape}")
        mm[i] = arr
        if (i + 1) % 1000 == 0 or (i + 1) == len(tokens):
            print(f"[pack] {i+1}/{len(tokens)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    mm.flush()
    del mm
    tmp.replace(out / "qd_dense.npy")
    idx_tmp = out / "qd_dense_index.partial.json"
    idx_tmp.write_text(json.dumps({t: i for i, t in enumerate(tokens)}))
    idx_tmp.replace(out / "qd_dense_index.json")
    print(f"[pack] Done -> {out / 'qd_dense.npy'}", flush=True)


def export_shard(args):
    torch.set_num_threads(2)
    source, out = args.source, args.output
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((source / "cohort_index.json").read_text())

    # 按 log 分组并按 shard 切分，减少 pkl 重复加载
    groups = {}
    for token, spec in index.items():
        groups.setdefault(spec["log"], []).append((token, spec["index"]))
    logs = sorted(groups.keys())[args.shard_index :: args.num_shards]
    todo_groups = []
    total_todo = 0
    for log in logs:
        pending = [(t, idx) for t, idx in groups[log] if not (frames_dir / f"{t}.npy").is_file()]
        if pending:
            todo_groups.append((log, pending))
            total_todo += len(pending)
    print(f"[shard {args.shard_index}/{args.num_shards}] {total_todo} frames remaining", flush=True)
    if total_todo == 0:
        return

    model_root = Path(__file__).resolve().parents[2] / "Qwen-Drive-1.0-4B"
    planning = QwenDriveForPlanning.from_pretrained(model_root, dtype=torch.bfloat16, attn_implementation="sdpa")
    vlm = planning.vlm
    del planning.planning_expert
    perception = QwenDrivePerception.from_pretrained(model_root / "perception", dtype=torch.bfloat16).cuda().eval()
    processor = PerceptionProcessor(AutoTokenizer.from_pretrained(model_root))
    perception.attach(vlm.cuda().eval(), processor)

    roots = tuple([source / "sensors"] + [Path(p) for p in args.extra_sensor_root])

    def read_one(raw):
        with torch.inference_mode():
            return processor(NativeFrame(raw, roots), device="cpu")

    def write_one(path: Path, arr: np.ndarray):
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, arr)
        tmp.replace(path)

    done = 0
    t0 = time.perf_counter()
    with torch.inference_mode(), ThreadPoolExecutor(2) as reader, ThreadPoolExecutor(2) as writer:
        for log, entries in todo_groups:
            meta = pickle.loads((source / "cohort_metadata" / f"{log}.pkl").read_bytes())
            items = [(t, meta[j]) for t, j in entries]
            pending = reader.submit(read_one, items[0][1])
            write_fut = None
            for k, (token, raw) in enumerate(items):
                assert raw["token"] == token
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
                full = res["bev_embed"]  # [256, 200, 200] float16
                crop = np.ascontiguousarray(full[:, ROW_SLICE, COL_SLICE])  # [256, 128, 128]
                if crop.shape != (256, 128, 128) or not np.isfinite(crop).all() or not crop.any():
                    raise ValueError(f"Invalid cropped latent for {token}")
                if write_fut is not None:
                    write_fut.result()
                write_fut = writer.submit(write_one, frames_dir / f"{token}.npy", crop)
                done += 1
                if done % 100 == 0 or done == total_todo:
                    dt = time.perf_counter() - t0
                    rate = dt / done
                    eta = rate * (total_todo - done) / 60.0
                    print(f"[shard {args.shard_index}] {done}/{total_todo} ({rate:.3f}s/fr, ETA {eta:.1f}m)", flush=True)
            if write_fut is not None:
                write_fut.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="e.g. outputs/navsim_rm_10000")
    parser.add_argument("--output", type=Path, required=True, help="e.g. outputs/qd_bev_128/train")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--extra-sensor-root", type=str, nargs="*", default=[])
    parser.add_argument("--pack", action="store_true", help="Pack frames/*.npy into qd_dense.npy")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.pack:
        pack_frames(args.source, args.output)
    else:
        export_shard(args)


if __name__ == "__main__":
    main()