"""Use only saved validation outputs. Compare losses at the same component selector."""
import json
import numpy as np
import torch
from rm_loss_navtrain import ROOT
from train import compose


def main():
    base = np.load(ROOT/"oracle_s42/split.npz")
    y = base["total"].astype(float)
    c = base["comp"].astype(float)
    ids = np.arange(len(y))
    _, inv = np.unique(base["drives"],return_inverse=True)
    n = inv.max()+1
    boot = np.random.default_rng(42).integers(n,size=(10000,n))
    results = {}
    values = {}

    def ci(diff, mask):
        counts = np.bincount(inv,weights=mask,minlength=n)[boot].sum(1)
        sums = np.bincount(inv,weights=100*diff*mask,minlength=n)[boot].sum(1)
        lo,hi = np.percentile(sums[counts>0]/counts[counts>0],[2.5,97.5])
        return [float(100*diff[mask].mean()),float(lo),float(hi)]

    def contrast(label,diff):
        results[label] = {"all":ci(diff,ids>=0),"full4":ci(diff,base["fm"].all(1)),
                          "drive_wins":int((np.bincount(inv,weights=diff)>0).sum())}
        print(label,np.round(results[label]["all"],3),"full4",np.round(results[label]["full4"],3),
              "drive wins",results[label]["drive_wins"])

    for mode in ("oracle","off"):
        root = ROOT/f"{mode}_s42"
        data = np.load(root/"split.npz")
        for key in ("tokens","drives","comp","total","val","fit"):
            assert np.array_equal(data[key],base[key])
        for arm in ("official","bce"):
            assert (root/arm/"done.json").exists()
            pred = np.load(root/arm/"pred.npz")
            assert np.array_equal(pred["val"],base["val"])
            pk = compose(torch.as_tensor(pred["p"])).argmax(1).numpy()
            values[mode,arm] = y[ids,pk]
            dc = c[ids,pk]-c[:,0]
            fixed = (dc[:,:2]==0).all(1)
            ep_gain = 100*(dc[:,2]*fixed*c[:,0,0]*c[:,0,1]).mean()*5/12
            print(mode,arm,"EP",round(ep_gain,3),"net NC/DAC pp",np.round(100*dc[:,:2].mean(0),3))
            contrast(mode+"_"+arm+" vs QD",values[mode,arm]-y[:,0])
        contrast(mode+" BCE minus official",values[mode,"bce"]-values[mode,"official"])
    for arm in ("official","bce"):
        contrast(arm+" oracle minus off",values["oracle",arm]-values["off",arm])
    (ROOT/"paired.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
