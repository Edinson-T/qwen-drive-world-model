"""Export four causal native QD BEV frames for fixed RFS candidates."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..waymo.export_latents import _infer_frame, _load_models
from ..waymo.pack_waymo import _write_teacher_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--vlm", type=Path, default=Path("Qwen-Drive-1.0-4B"))
    parser.add_argument("--perception", type=Path, default=Path("Qwen-Drive-1.0-4B/perception"))
    args = parser.parse_args()
    import e2e_proto

    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    indices = np.linspace(0, len(rows) - 1, min(args.limit, len(rows)), dtype=int)
    model, processor, _ = _load_models(args)
    for index in indices:
        row = rows[index]
        records = {round(record["time_seconds"], 3): (i, record)
                   for i, record in enumerate(row["records"])}
        for seconds in (-1.5, -1.0, -0.5, 0.0):
            i, record = records[seconds]
            key = f"{row['scene']}-{record['frame']}"
            output = args.output / f"{row['token']}_{seconds:+.1f}.npz"
            if output.exists():
                continue
            payload = e2e_proto.read_record(
                Path(record["shard"]), record["byte_offset"], record["byte_length"]
            )
            frame = e2e_proto.parse_e2ed_frame(payload)
            if frame.context_name != key:
                raise ValueError(f"Frame identity mismatch: {key}")
            with TemporaryDirectory(dir=args.output) as folder:
                path = Path(folder)
                _write_teacher_frame(path, frame, payload)
                result = _infer_frame(model, processor, path, device=args.device,
                                      latent_size=(200, 200), latent_channels=None)
            latent = result["bev_feat"]
            if latent.shape != (256, 200, 200) or not np.isfinite(latent).all():
                raise ValueError(f"Invalid native feature: {latent.shape}")
            temporary = output.with_suffix(".tmp.npz")
            np.savez(temporary, latent=latent, seconds=seconds, frame=key,
                     pose=row["estimated_history_ego_poses"][i])
            temporary.replace(output)
        print(f"Exported {row['token']}", flush=True)


if __name__ == "__main__":
    main()
