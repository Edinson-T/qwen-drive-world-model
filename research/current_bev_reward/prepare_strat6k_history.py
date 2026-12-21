"""Append-only navtrain history BEVs (-1.5s, -1.0s, -0.5s, 0.0s) for 162-drive 6k windows."""
import json, os, pickle, shutil, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from prepare_qd_history import CAMERAS
from plan_stratified_train import run_fetch
from train_bev_wm import rel_transform

base = Path("outputs/qd_bev_128/stratified_6k")
fut_dir = base.with_name("stratified_6k_future")
tr10k_dir = base.with_name("train")
src = Path("outputs/navsim_stratified_6k")
out = base.with_name("stratified_6k_history")
work = out / "source"
G = 2**30


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Set CUDA_VISIBLE_DEVICES=0"
    work.mkdir(parents=True, exist_ok=True)
    split = np.load("outputs/rm_loss_strat6k_v1/split.npz")
    tokens = split["tokens"].tolist()
    fit, val = split["fit"], split["val"]
    assert (len(tokens), len(fit), len(val)) == (6000, 4748, 1252)
    assert not set(split["drives"][fit]) & set(split["drives"][val])

    # Existing caches: source 0=stratified_6k, 1=stratified_6k_future, 2=train_10k, 3=new history cache
    cur = json.loads((base / "qd_dense_index.json").read_text())
    fut = json.loads((fut_dir / "qd_dense_index.json").read_text()) if (fut_dir / "qd_dense_index.json").is_file() else {}
    tr10k = json.loads((tr10k_dir / "qd_dense_index.json").read_text()) if (tr10k_dir / "qd_dense_index.json").is_file() else {}
    assert np.load(base / "done_mask.npy").all()
    if fut:
        assert np.load(fut_dir / "done_mask.npy").all()

    idx = json.loads((src / "cohort_index.json").read_text())
    groups = defaultdict(list)
    for i, t in enumerate(tokens):
        rec = idx[t]
        assert rec["split"] == "train"
        groups[rec["log"]].append((i, rec["index"]))

    meta = work / "cohort_metadata"
    if not meta.exists():
        meta.symlink_to((src / "cohort_metadata").resolve(), target_is_directory=True)
    assert meta.resolve() == (src / "cohort_metadata").resolve()

    hist_new = {}
    cohort = {}
    seq = np.empty((6000, 4), dtype="U64")   # [-1.5s, -1.0s, -0.5s, 0.0s]
    tf = np.empty((6000, 4, 4), dtype=np.float32)

    for count, log in enumerate(sorted(groups), 1):
        with (meta / (log + ".pkl")).open("rb") as f:
            frames = pickle.load(f)
        images = set()
        for i, j in groups[log]:
            a = frames[j]
            assert a["token"] == tokens[i]
            assert j >= 3, (log, j)
            for k, off in enumerate((-3, -2, -1, 0)):
                b = frames[j + off]
                t = b["token"]
                assert abs((b["timestamp"] - a["timestamp"]) / 1e6 - off * 0.5) < 0.07, (log, j, off)
                seq[i, k] = t
                tf[i, k] = rel_transform(a, b)
                if t in cur or t in fut or t in tr10k or t in hist_new:
                    continue
                hist_new[t] = dict(log=log, index=j + off, split="train")
                for cam in CAMERAS:
                    rel = b["cams"][cam]["data_path"]
                    assert not Path(rel).is_absolute() and ".." not in Path(rel).parts
                    images.add(rel)
        if images:
            cohort[log] = {"frames": sorted(images)}
        del frames
        if count % 500 == 0:
            print("Metadata", count, "/", len(groups), flush=True)

    assert np.isfinite(tf).all()
    assert not set(seq[fit].ravel()) & set(seq[val].ravel())
    new = {t: i for i, t in enumerate(hist_new)}
    for path, obj in [(work / "cohort_index.json", hist_new), (work / "cohort.json", cohort), (out / "qd_dense_index.json", new)]:
        if path.exists():
            assert list(json.loads(path.read_text()).items()) == list(obj.items()), path
        elif path.parent == work:
            save(path, obj)

    dense = out / "qd_dense.npy"
    mask = out / "done_mask.npy"
    if dense.exists():
        assert mask.exists() and (out / "qd_dense_index.json").exists(), "Incomplete cache header"
    else:
        assert not mask.exists()

    missing = 0
    roots = [src / "sensors", Path("outputs/navsim_rm_10000/sensors"), Path("outputs/navsim_oracle/sensors")]
    for item in cohort.values():
        for rel in item["frames"]:
            dest = work / "sensors" / rel
            if dest.is_file():
                continue
            hit = next((r / rel for r in roots if (r / rel).is_file()), None)
            if hit is None:
                missing += 1
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(hit.resolve())

    def space(additional=0):
        used = dense.stat().st_blocks * 512 if dense.exists() else 0
        required = max(0, len(new) * 8388608 - used) + additional
        free = shutil.disk_usage(out).free
        print(f"Free {free/G:.1f} GiB | estimated additional {required/G:.1f} GiB", flush=True)
        if free < required + 10 * G:
            raise RuntimeError("Insufficient estimated free space including 10 GiB reserve")

    report = dict(
        windows=len(tokens), fit=len(fit), val=len(val),
        hist_offsets_s=[-1.5, -1.0, -0.5, 0.0],
        new_unique_frames=len(new), missing_images_at_start=missing,
        source_0=str(base), source_1=str(fut_dir), source_2=str(tr10k_dir), source_3=str(out),
        transform="t0 ego to hist ego [cos,sin,dx,dy]",
    )
    print(report, flush=True)
    save(out / "plan.json", report)
    space(missing * 512 * 1024)
    if missing:
        run_fetch(SimpleNamespace(output=work, oracle_dir=Path("outputs/navsim_oracle"), workers=6))
    missing_files = [r for x in cohort.values() for r in x["frames"] if not (work / "sensors" / r).is_file()]
    if missing_files:
        raise RuntimeError(f"Missing {len(missing_files)} images: {missing_files[:3]}")
    space()

    subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("export_qd_128_direct.py")),
                    "--source", str(work), "--output", str(out)], check=True)

    assert json.loads((out / "qd_dense_index.json").read_text()) == new
    done = np.load(mask)
    assert done.shape == (len(new),) and done.all()
    arr = np.load(dense, mmap_mode="r")
    assert arr.shape == (len(new), 256, 128, 128) and arr.dtype == np.float16

    def locate(t):
        if t in cur: return 0, cur[t]
        if t in fut: return 1, fut[t]
        if t in tr10k: return 2, tr10k[t]
        return 3, new[t]

    locs = [locate(t) for t in seq.flat]
    source = np.array([x[0] for x in locs], dtype=np.uint8).reshape(seq.shape)
    rows = np.array([x[1] for x in locs], dtype=np.int64).reshape(seq.shape)
    np.savez_compressed(out / "sequences_hist.npz", tokens=seq, source=source, rows=rows, rel_tf=tf, fit=fit, val=val)
    report.update(complete=True, shape=list(arr.shape), dtype=str(arr.dtype))
    save(out / "summary.json", report)
    print("DONE", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
