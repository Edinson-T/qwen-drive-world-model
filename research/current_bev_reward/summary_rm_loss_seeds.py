"""Summarize paired seeds on the fixed E1 validation cohort. No retraining."""
import json
import numpy as np
import torch
from rm_loss_navtrain import ROOT
from train import compose
from p0_policy import stats


def main():
    a = np.load(ROOT/"oracle_s42/split.npz")
    y,c = a["total"].astype(float),a["comp"].astype(float)
    i = np.arange(len(y))
    drv, di = np.unique(a["drives"],return_inverse=True)
    draws = np.random.default_rng(42).integers(len(drv),size=(10000,len(drv)))
    masks = {"all":i>=0, "full4":a["fm"].all(1)}
    report = {"baseline":float(100*y[:,0].mean()),"subsets":{}, "arms":{}, "contrasts":{}}
    for sub,m in masks.items():
        report["subsets"][sub]=dict(n=int(m.sum()),drives=len(np.unique(di[m])),
                                    baseline=float(100*y[m,0].mean()))
    print(report["subsets"])
    def ci(diff,mask):
        # Average over matched seeds first. Never count the same drive three times.
        score = 100*diff.mean(0)
        sizes = np.bincount(di,weights=mask)[draws].sum(1)
        s = np.bincount(di,weights=mask*score)[draws].sum(1)
        lo,hi = np.percentile(s[sizes>0]/sizes[sizes>0],[2.5,97.5])
        return dict(mean=float(score[mask].mean()),ci95=[float(lo),float(hi)],
                    by_seed=(100*diff[:,mask].mean(1)).tolist())
    values = {}
    for mode,arm in [("oracle","official"),("oracle","bce"),("off","bce"),("off","official")]:
        name = f"{mode}_{arm}"
        rows = []
        scores = []
        for seed in (42,43,44):
            root = ROOT/f"{mode}_s{seed}"
            dest = root/arm
            if not (dest/"done.json").exists() and name=="off_official":
                continue
            meta = json.loads((dest/"done.json").read_text())
            split = np.load(root/"split.npz")
            for key in ("tokens","drives","comp","total","val","fit","fm"):
                assert np.array_equal(a[key],split[key])
            assert meta["seed"]==seed and meta["arm"]==arm and meta["mode"]==mode
            assert meta["steps"]==293*meta["epochs"]
            pred = np.load(dest/"pred.npz")
            assert np.array_equal(pred["val"],a["val"])
            pk = compose(torch.as_tensor(pred["p"])).argmax(1).numpy()
            score = y[i,pk]
            row = stats(y,c,pk)
            row.update(meta)
            row["nc_dac_added"]=((c[i,pk,:2]<1)&(c[:,0,:2]==1)).sum(0).tolist()
            row["nc_dac_fixed"]=((c[i,pk,:2]==1)&(c[:,0,:2]<1)).sum(0).tolist()
            rows.append(row)
            scores.append(score)
        values[name]=np.stack(scores)
        report["arms"][name]=rows
        print(name)
        for r in rows:
            print(r["seed"],"ep",r["best_epoch"],"/",r["epochs"],r["steps"],
                  round(r["pdms"],4),r["nc_dac_added"],r["nc_dac_fixed"],round(r["dac_pp"],3))
        print("mean",np.round([np.mean([r[k] for r in rows]) for k in
                   ["pdms","gain","cost","nc_pp","dac_pp","severe"]],4))
    values["qd"]=np.broadcast_to(y[:,0],values["oracle_bce"].shape)
    pairs = [("oracle_bce","oracle_official"), ("oracle_bce","off_bce"),
             ("oracle_bce","qd"), ("oracle_official","qd"), ("off_bce","qd")]
    if len(values["off_official"])==3:
        pairs += [("off_bce","off_official"),("oracle_official","off_official")]
        values["oracle_change"]=values["oracle_bce"]-values["oracle_official"]
        values["off_change"]=values["off_bce"]-values["off_official"]
        pairs.append(("oracle_change","off_change"))
    for left,right in pairs:
        name = f"{left} - {right}"
        diff = values[left]-values[right]
        result = {k:ci(diff,m) for k,m in masks.items()}
        report["contrasts"][name]=result
        print(name, np.round(result["all"]["by_seed"],3),
              np.round([result["all"]["mean"],*result["all"]["ci95"]],3))
    (ROOT/"seeds.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
