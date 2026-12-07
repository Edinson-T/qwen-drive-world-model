"""Reuse frozen latents and retrieve only missing historical surround cameras."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import pickle
import tarfile
import time
import urllib.request


CAMERAS=("CAM_F0","CAM_R0","CAM_R1","CAM_R2","CAM_B0","CAM_L2","CAM_L1","CAM_L0")
BASE="https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1"


def fetch_shard(args):
    subtype, shard, missing, output = args
    if not missing:
        return
    stem=f"openscene_sensor_{subtype}_camera"
    url=f"{BASE}/{stem}/{stem}_{shard}.tgz?download=true"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=75) as stream:
                with tarfile.open(fileobj=stream,mode="r|gz",bufsize=1024**2) as archive:
                    for m in archive:
                        parts=PurePosixPath(m.name).parts
                        key="/".join(parts[-3:])
                        if not m.isfile() or key not in missing:
                            continue
                        dest=output/key
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        temp=dest.with_suffix(f".{shard}.partial")
                        if not dest.exists():
                            with archive.extractfile(m) as value:
                                temp.write_bytes(value.read())
                            temp.replace(dest)
                        missing.remove(key)
                        if not missing:
                            break
            print(f"{subtype} shard {shard}: {len(missing)} images unresolved",flush=True)
            return
        except (OSError,EOFError,tarfile.TarError) as exc:
            print(f"{subtype} shard {shard}, retry {attempt+1}: {exc}",flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(f"Unable to read {url}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--cached",type=Path,nargs="+",required=True)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    source,out=args.source,args.output
    index=json.loads((out/"frame_index.json").read_text())
    windows=json.loads((out/"history.json").read_text())
    required_current=set(windows)
    assert required_current<=set(index)
    cohort=json.loads((source/"cohort.json").read_text())
    past_pool=out/"qd_latents"
    past_pool.mkdir(exist_ok=True)
    images_dir=out/"history_sensors"
    images_dir.mkdir(exist_ok=True)
    jobs={}
    missing=defaultdict(set)
    sensors=(source/"sensors",images_dir)
    groups=defaultdict(list)
    for token,row in index.items():
        dest=past_pool/f"{token}.npz"
        existing=next((x/f"{token}.npz" for x in args.cached if (x/f"{token}.npz").is_file()),None)
        if existing and not dest.exists():
            dest.symlink_to(existing.resolve())
        if not dest.exists():
            groups[row["log"]].append((token,row["index"]))
    for log,entries in groups.items():
        metadata=pickle.loads((source/"cohort_metadata"/f"{log}.pkl").read_bytes())
        for token,n in entries:
            frame=metadata[n]
            assert token==frame["token"]
            if not set(CAMERAS)<=set(frame["cams"]):
                if token in required_current:
                    raise ValueError(f"{token}: current frame missing camera metadata")
                continue
            paths=[frame["cams"][key]["data_path"] for key in CAMERAS]
            values=[p for p in paths if not any((d/p).is_file() for d in sensors)]
            missing[cohort[log].get("shard")].update(values)
            jobs[token]={"log":log,"index":n,"paths":paths}
    print(json.dumps({"unique":len(index),"cached":len(index)-sum(map(len,groups.values())),
                      "inference_required":len(jobs),"camera_files_missing":sum(map(len,missing.values()))}),flush=True)
    if args.audit_only:
        return
    if args.test:
        target=set().union(*missing.values())
        requests=(("test",i,set(target),images_dir) for i in range(32)) if target else []
    else:
        requests=(("trainval",i,paths,images_dir) for i,paths in missing.items() if paths)
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(fetch_shard,requests))
    ready={t:r for t,r in jobs.items() if all(any((d/f).is_file() for d in sensors) for f in r["paths"])}
    unresolved=set(index)-set(ready)-{p.stem for p in past_pool.glob("*.npz")}
    if unresolved&required_current:
        raise ValueError(f"Missing current latent inputs for {len(unresolved&required_current)} windows")
    print(f"Scheduled {len(ready)} new frames; {len(unresolved)} historical frames masked",flush=True)
    for filename,value in (("qd_unavailable_history",sorted(unresolved)),("qd_export_manifest",ready)):
        temp=out/f"{filename}.partial"
        temp.write_text(json.dumps(value))
        temp.replace(out/f"{filename}.json")


if __name__=="__main__":
    main()
