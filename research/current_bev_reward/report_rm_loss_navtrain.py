"""Paired validation summaries for rm_loss_navtrain. No fitting or test data."""
import argparse
import json
import numpy as np
import torch
from rm_loss_navtrain import ROOT, ARMS
from p0_policy import stats, calibrate, picks
from train import compose


def report(path):
    a = np.load(path/"split.npz",allow_pickle=False)
    y,c,drives = a["total"],a["comp"],a["drives"]
    ids = np.arange(len(y))
    assert not set(drives)&set(a["fit_drives"])
    ud,di = np.unique(drives,return_inverse=True)
    draws = np.random.default_rng(42).integers(len(ud),size=(10000,len(ud)))
    sizes = np.bincount(di)[draws].sum(1)
    def paired(d):
        diff = np.asarray(d,dtype=float)*100
        sums = np.bincount(di,weights=diff)
        lo,hi = np.percentile(sums[draws].sum(1)/sizes,[2.5,97.5])
        return [float(diff.mean()),float(lo),float(hi)]
    result = dict(n=len(y),drives=len(ud),fit=len(a["fit"]),
        fit_drives=len(np.unique(a["fit_drives"])),expert_n=int(a["expert_fit"].sum()),
        tokens=len(np.unique(a["tokens"])),future_valid=a["fm"].mean(0).tolist(),
        baseline=float(y[:,0].mean(dtype=float)*100),arms={})
    print(path, "QD",round(result["baseline"],4),"windows",len(y),"drives",len(ud))
    print("arm/selector       PDMS    vs QD     gain    cost    switches   severe  added NC/DAC  Δ vs official component [95% CI]")
    ref = {}
    for arm in ARMS:
        dest = path/arm
        if not (dest/"done.json").is_file():
            continue
        meta = json.loads((dest/"done.json").read_text())
        pfile = np.load(dest/"pred.npz",allow_pickle=False)
        assert np.array_equal(a["val"],pfile["val"])
        p,r,d,im = (pfile[k] for k in ("p","risk","delta","im"))
        assert np.isfinite(p).all() and p.shape==c.shape
        s = compose(torch.from_numpy(p)).numpy()
        # Common selector for all arms. No fitting of evaluation weights.
        rules = {"component":s.argmax(1)}
        if arm.endswith("_im"):
            nc,dac,ep,ttc,comf = p.astype(float).transpose(2,0,1)
            def log(z):
                return np.log(np.maximum(z,1e-12))
            rules["wote_style"] = (.1*log(im)+.5*log(nc)+.5*log(dac)+log(5*ep+5*ttc+2*comf)).argmax(1)
        if arm.startswith("official"):
            rules["blend"] = (.5*(s-s[:,:1])+.5*d).argmax(1)
            rules["fixed_old"] = picks((p,r,d),(.25,.02,.1))
            rules["p0"],_,cal = calibrate((p,r,d),y,c,drives,arm)
            meta["calibration"] = cal
        if arm=="official":
            baseline_pk = rules["component"]
        hist = json.loads((dest/"history.json").read_text())
        assert len(hist)==meta["epochs"]
        meta["val_bce"] = hist[meta["best_epoch"]-1]["val_bce"]
        meta["selectors"] = {}
        ref[arm] = y[ids,rules["component"]].astype(float)
        print(f"{arm} best={meta['best_epoch']}/{meta['epochs']} steps={meta['steps']} val_bce={meta['val_bce']:.6f} seconds={meta['elapsed']:.1f}")
        for rule,pk in rules.items():
            sel = y[ids,pk].astype(float)
            row = stats(y,c,pk)
            old,new = c[:,0],c[ids,pk]
            row["failed_added"] = ((new[:,:2]<1)&(old[:,:2]==1)).sum(0).tolist()
            row["failed_fixed"] = ((old[:,:2]<1)&(new[:,:2]==1)).sum(0).tolist()
            row["vs_qd"] = paired(sel-y[:,0])
            row["vs_ref"] = paired(sel-ref["official"])
            row["vs_own_component"] = paired(sel-ref[arm])
            row["drive_deltas"] = [float((sel-ref["official"])[di==k].mean()*100) for k in range(len(ud))]
            row["disagree"] = int((pk!=baseline_pk).sum())
            meta["selectors"][rule] = row
            print(f"{rule:16s} {row['pdms']:8.4f} {row['delta']:+7.3f} {row['gain']:7.3f} {row['cost']:7.3f} "
                  f"{row['switches']:7d} {row['severe']:8d} {str(row['failed_added']):>11s}  "
                  f"{row['vs_ref'][0]:+.3f} [{row['vs_ref'][1]:+.3f}, {row['vs_ref'][2]:+.3f}]")
        result["arms"][arm]=meta
    result["contrasts"]={}
    for left,right in (("bce_im","bce"),("official_im","official"),("bce","official"),("bce_im","official_im")):
        if left in ref and right in ref:
            ci = paired(ref[left]-ref[right])
            result["contrasts"][left+" minus "+right]=ci
            print(left,"-",right,np.round(ci,3))
    (path/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("oracle","off"),default="oracle")
    parser.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()
    report(ROOT/f"{args.mode}_s{args.seed}")
