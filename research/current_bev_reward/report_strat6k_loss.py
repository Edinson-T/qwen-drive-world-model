"""Paired comparisons on the stratified navtrain val drives only."""
import json
import numpy as np
import torch
from strat6k_loss_ablation import OUT, SEEDS, ARMS
from train import compose
from p0_policy import stats


def main():
    torch.set_num_threads(2)
    split = np.load(OUT/"split.npz")
    val,fit = split["val"],split["fit"]
    y,c = split["total"].astype(float),split["comp"].astype(float)
    drives = split["drives"][val]
    ud,di = np.unique(drives,return_inverse=True)
    assert len(ud)==33 and not set(ud)&set(split["drives"][fit])
    assert len(np.unique(split["tokens"]))==len(fit)+len(val)==6000
    ids = np.arange(len(y))
    draws = np.random.default_rng(42).integers(len(ud),size=(10000,len(ud)))
    sizes = np.bincount(di)[draws].sum(1)
    def ci(a,b):
        diff = 100*(a-b)
        ds = np.bincount(di,weights=diff.mean(0))
        lo,hi = np.percentile(ds[draws].sum(1)/sizes,[2.5,97.5])
        return dict(delta=float(diff.mean()),ci95=[float(lo),float(hi)],
                    seed_delta=diff.mean(1).tolist(),positive_drives=int((ds>0).sum()))
    result = dict(fit=len(fit),val=len(val),fit_drives=len(np.unique(split["drives"][fit])),
                  val_drives=len(ud),base=float(y[:,0].mean()*100),
                  pool_oracle=float(y.max(1).mean()*100),baseline_failures=(c[:,0,:2]<1).sum(0).tolist())
    print(result)
    all_runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            path = OUT/f"{arm}_s{seed}"
            meta = json.loads((path/"done.json").read_text())
            assert meta["steps"]==149*meta["epochs"]
            assert meta["best_epoch"]==1+np.argmin([r["val_bce"] for r in meta["history"]])
            state = torch.load(path/"best.pt",map_location="cpu",weights_only=True)
            assert all(torch.isfinite(t).all() for t in state.values())
            all_runs[path] = meta
    result["steps"] = sum(m["steps"] for m in all_runs.values())
    result["elapsed"] = sum(m["elapsed"] for m in all_runs.values())
    print("steps, seconds",result["steps"],result["elapsed"])
    for protocol in ("best","epoch_5"):
        if protocol=="epoch_5" and min(m["epochs"] for m in all_runs.values())<5:
            continue
        values = {}
        rec = {}
        for arm in ARMS:
            rows,sc = [],[]
            for seed in SEEDS:
                path = OUT/f"{arm}_s{seed}"
                meta = all_runs[path]
                ep = meta["best_epoch"] if protocol=="best" else 5
                score = np.load(path/f"scores_{ep:02d}.npy")
                if protocol=="best":
                    with np.load(path/"pred.npz") as f:
                        assert np.allclose(compose(torch.from_numpy(f["p"])).numpy(),score)
                assert np.isfinite(score).all() and score.shape == y.shape
                pk = score.argmax(1)
                row = stats(y,c,pk)
                row.update(seed=seed,selected=ep,epochs=meta["epochs"],steps=meta["steps"])
                row["introduced"] = ((c[ids,pk,:2]<1)&(c[:,0,:2]==1)).sum(0).tolist()
                row["fixed"] = ((c[ids,pk,:2]==1)&(c[:,0,:2]<1)).sum(0).tolist()
                rows.append(row)
                sc.append(y[ids,pk])
                print(protocol,arm,seed,ep,meta["epochs"],round(row["pdms"],4),row["introduced"],row["fixed"])
            values[arm] = np.stack(sc)
            avg = {k:float(np.mean([r[k] for r in rows])) for k in
                   ("pdms","gain","cost","nc_pp","dac_pp","switches","severe")}
            rec[arm]=dict(runs=rows,mean=avg,vs_qd=ci(values[arm],y[:,0]))
            print(arm,avg,rec[arm]["vs_qd"])
        rec["bce_minus_official"]=ci(values["bce"],values["official"])
        result[protocol]=rec
        print("paired",rec["bce_minus_official"])
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
