"""Append-only export of the 5,726 missing navtest history BEVs using OpenScene test_camera shards 0..31."""
import concurrent.futures, json, os, pickle, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path
import numpy as np
from prepare_qd_history import CAMERAS
from train_scale import read_pool

BASE_URL = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_test_camera"
base = Path("outputs/qd_bev_128/test")
src = Path("outputs/navsim_navtest_current_bev")
out = Path("outputs/qd_bev_128/test_history")
work = out / "source"
G = 2**30


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def fetch_test_shards(needed_rel_set, sensors_dir: Path, done_dir: Path, workers=6):
    done_dir.mkdir(parents=True, exist_ok=True)
    pending = [s for s in range(32) if not (done_dir / f"{s:02d}.ok").is_file()]
    print(f"[fetch-test] Need {len(needed_rel_set)} JPGs across {len(pending)}/32 test shards (workers={workers})...", flush=True)
    t0 = time.time()

    def fetch_one(shard):
        url = f"{BASE_URL}/openscene_sensor_test_camera_{shard}.tgz?download=true"
        for attempt in range(4):
            saved = 0
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "qwen-drive-navtest-hist/1.0"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    with tarfile.open(fileobj=resp, mode="r|gz") as tar:
                        for member in tar:
                            if not member.isfile():
                                continue
                            # member.name looks like openscene-v1.1/sensor_blobs/test/<log>/<CAM>/<file>.jpg
                            parts = Path(member.name).parts
                            if len(parts) < 3:
                                continue
                            rel = "/".join(parts[-3:])
                            if rel not in needed_rel_set:
                                continue
                            dest = sensors_dir / rel
                            if dest.is_file():
                                continue
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            fobj = tar.extractfile(member)
                            if fobj is None:
                                continue
                            tmp = dest.with_suffix(f".s{shard}.tmp")
                            with open(tmp, "wb") as wf:
                                shutil.copyfileobj(fobj, wf)
                            tmp.replace(dest)
                            saved += 1
                (done_dir / f"{shard:02d}.ok").write_text(str(saved))
                return shard, saved
            except Exception as exc:
                print(f"[test shard {shard:02d}] retry {attempt+1}: {exc}", flush=True)
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"Failed test shard {shard}")

    total_saved, completed = 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for shard, saved in ex.map(fetch_one, pending):
            completed += 1
            total_saved += saved
            print(f"[fetch-test] shard {shard:02d} done ({completed}/{len(pending)}) | +{saved} imgs (total={total_saved}, {(time.time()-t0)/60:.1f}m)", flush=True)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Set CUDA_VISIBLE_DEVICES=0"
    work.mkdir(parents=True, exist_ok=True)
    tok, *_ = read_pool(Path("outputs/navsim_frenet_v2_smooth_navtest"))
    tok_set = set(str(t) for t in tok)
    have = set(json.loads((base / "qd_dense_index.json").read_text()).keys())

    meta = work / "cohort_metadata"
    if not meta.exists():
        meta.symlink_to((src / "cohort_metadata").resolve(), target_is_directory=True)

    hist_new, cohort = {}, {}
    for p in sorted(meta.glob("*.pkl")):
        log = p.stem
        frames = pickle.load(p.open("rb"))
        images = set()
        for i, a in enumerate(frames):
            if str(a["token"]) not in tok_set:
                continue
            for off in (-3, -2, -1):
                if i + off < 0:
                    continue
                b = frames[i + off]
                bt = str(b["token"])
                if bt in have or bt in hist_new:
                    continue
                hist_new[bt] = dict(log=log, index=i + off, split="test")
                for cam in CAMERAS:
                    images.add(b["cams"][cam]["data_path"])
        if images:
            cohort[log] = {"frames": sorted(images)}

    print(f"Navtest missing history unique frames: {len(hist_new)}", flush=True)
    save(work / "cohort_index.json", hist_new)
    save(work / "cohort.json", cohort)

    sroot = src / "sensors"
    needed_download = set()
    for item in cohort.values():
        for rel in item["frames"]:
            dest = work / "sensors" / rel
            if dest.is_file():
                continue
            hit = sroot / rel
            if hit.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(hit.resolve())
            else:
                needed_download.add(rel)

    if needed_download:
        fetch_test_shards(needed_download, work / "sensors", out / "shard_done", workers=6)
    still = [rel for item in cohort.values() for rel in item["frames"] if not (work / "sensors" / rel).is_file()]
    if still:
        raise RuntimeError(f"Still missing {len(still)} JPGs (e.g. {still[:3]})")

    free = shutil.disk_usage(out).free
    req = len(hist_new) * 8388608
    print(f"Free {free/G:.1f} GiB | required {req/G:.1f} GiB", flush=True)
    if free < req + 10 * G:
        raise RuntimeError("Insufficient free space")

    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).with_name("export_qd_128_direct.py")),
         "--source", str(work), "--output", str(out)],
        check=True,
    )
    done = np.load(out / "done_mask.npy")
    assert done.shape == (len(hist_new),) and done.all()
    shutil.rmtree(work / "sensors", ignore_errors=True)
    print(f"DONE exporting {len(hist_new)} navtest history BEVs -> {out}", flush=True)


if __name__ == "__main__":
    main()
