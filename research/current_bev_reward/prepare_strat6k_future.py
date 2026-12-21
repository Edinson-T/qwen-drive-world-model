"""Append-only navtrain future BEVs, referenced alongside the original 6k cache."""
import json, os, pickle, shutil, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from prepare_qd_history import CAMERAS
from plan_stratified_train import run_fetch
from train_bev_wm import rel_transform

base = Path("outputs/qd_bev_128/stratified_6k")
src = Path("outputs/navsim_stratified_6k")
out = base.with_name("stratified_6k_future")
work = out/"source"
G = 2**30

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0"
    work.mkdir(parents=True, exist_ok=True)
    split = np.load("outputs/rm_loss_strat6k_v1/split.npz")
    tokens = split["tokens"].tolist()
    fit,val = split["fit"],split["val"]
    assert (len(tokens),len(fit),len(val))==(6000,4748,1252)
    assert not set(split["drives"][fit]) & set(split["drives"][val])
    cur = json.loads((base/"qd_dense_index.json").read_text())
    assert np.load(base/"done_mask.npy").all()
    assert np.array_equal([cur[t] for t in tokens],split["rows"])
    idx = json.loads((src/"cohort_index.json").read_text())
    groups = defaultdict(list)
    for i,t in enumerate(tokens):
        rec = idx[t]
        assert rec["split"]=="train"
        groups[rec["log"]].append((i,rec["index"]))
    meta = work/"cohort_metadata"
    if not meta.exists():
        meta.symlink_to((src/"cohort_metadata").resolve(),target_is_directory=True)
    assert meta.resolve()==(src/"cohort_metadata").resolve()
    future = {}
    cohort = {}
    seq = np.empty((6000,5),dtype="U64")
    seq[:,0] = tokens
    tf = np.empty((6000,4,4),dtype=np.float32)
    for count,log in enumerate(sorted(groups),1):
        with (meta/(log+".pkl")).open("rb") as f:
            frames = pickle.load(f)
        images = set()
        for i,j in groups[log]:
            a = frames[j]
            assert a["token"]==tokens[i]
            for k in range(1,5):
                b = frames[j+2*k]
                t = b["token"]
                assert abs((b["timestamp"]-a["timestamp"])/1e6-k)<.07, (log,j,k)
                seq[i,k] = t
                tf[i,k-1] = rel_transform(a,b)
                if t in cur or t in future:
                    continue
                future[t] = dict(log=log,index=j+2*k,split="train")
                for cam in CAMERAS:
                    rel = b["cams"][cam]["data_path"]
                    assert not Path(rel).is_absolute() and ".." not in Path(rel).parts
                    images.add(rel)
        if images:
            cohort[log] = {"frames":sorted(images)}
        del frames
        if count%500==0:
            print("Metadata",count,"/",len(groups))
    assert np.isfinite(tf).all()
    assert not set(seq[fit].ravel()) & set(seq[val].ravel())
    new = {t:i for i,t in enumerate(future)}
    for path, obj in [(work/"cohort_index.json",future),(work/"cohort.json",cohort),(out/"qd_dense_index.json",new)]:
        if path.exists():
            assert list(json.loads(path.read_text()).items())==list(obj.items()), path
        elif path.parent==work:
            save(path,obj)
    dense = out/"qd_dense.npy"
    mask = out/"done_mask.npy"
    if dense.exists():
        assert mask.exists() and (out/"qd_dense_index.json").exists(), "Incomplete cache header"
    else:
        assert not mask.exists()
    missing = 0
    roots = [src/"sensors",Path("outputs/navsim_rm_10000/sensors"),Path("outputs/navsim_oracle/sensors")]
    for item in cohort.values():
        for rel in item["frames"]:
            dest = work/"sensors"/rel
            if dest.is_file():
                continue
            hit = next((r/rel for r in roots if (r/rel).is_file()),None)
            if hit is None:
                missing += 1
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.symlink_to(hit.resolve())
    def space(additional=0):
        used = dense.stat().st_blocks*512 if dense.exists() else 0
        required = max(0,len(new)*8388608-used)+additional
        free = shutil.disk_usage(out).free
        print(f"Free {free/G:.1f} GiB | estimated additional {required/G:.1f} GiB")
        if free < required+10*G:
            raise RuntimeError("Insufficient estimated free space including 10 GiB reserve")
    report = dict(windows=len(tokens),fit=len(fit),val=len(val),future_offsets_s=[1,2,3,4],
                  new_unique_frames=len(new),missing_images_at_start=missing,
                  source_0=str(base),source_1=str(out),transform="t0 ego to future ego [cos,sin,dx,dy]")
    print(report)
    save(out/"plan.json",report)
    space(missing*512*1024)
    if missing:
        run_fetch(SimpleNamespace(output=work,oracle_dir=Path("outputs/navsim_oracle"),workers=6))
    missing_files = [r for x in cohort.values() for r in x["frames"] if not (work/"sensors"/r).is_file()]
    if missing_files:
        raise RuntimeError(f"Missing {len(missing_files)} images: {missing_files[:3]}")
    space()
    subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("export_qd_128_direct.py")),
                    "--source",str(work),"--output",str(out)],check=True)
    assert json.loads((out/"qd_dense_index.json").read_text())==new
    done = np.load(mask)
    assert done.shape==(len(new),) and done.all()
    arr = np.load(dense,mmap_mode="r")
    assert arr.shape==(len(new),256,128,128) and arr.dtype==np.float16
    source = np.array([t not in cur for t in seq.flat],dtype=np.uint8).reshape(seq.shape)
    rows = np.array([cur[t] if t in cur else new[t] for t in seq.flat]).reshape(seq.shape)
    np.savez_compressed(out/"sequences.npz",tokens=seq,source=source,rows=rows,rel_tf=tf,fit=fit,val=val)
    report.update(complete=True,shape=list(arr.shape),dtype=str(arr.dtype))
    save(out/"summary.json",report)
    print("DONE",out/"summary.json")
if __name__=="__main__":
    main()
