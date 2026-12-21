"""Current RM reference sensitivity on stratified navtrain validation only."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_scale import read_pool
from train_upgraded_current_rm import UpgradedCurrentRMFull, CurrentPoolDataset


def interval(x, drives):
    ids, inv = np.unique(drives, return_inverse=True)
    if len(ids) < 2:
        return np.nan, np.nan
    draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
    means = np.bincount(inv, weights=x)[draws].sum(1) / np.bincount(inv)[draws].sum(1)
    return np.percentile(means, [2.5, 97.5])


def report(a, ctrl, c, val, drives):
    err = np.abs(ctrl - a[:, 0])
    print("A. Non-reference permutation | NC DAC")
    print("MAE", err.mean((0, 1)), "MAX", err.max((0, 1)))
    ref = a[:, 0, 0]
    other = a[:, 1:, 0].mean(1)
    print("B. QD reference effect (ref - nonref), drive bootstrap 95% CI")
    for k, name in enumerate(("NC", "DAC")):
        for label, mask in (("all", np.ones(len(c), bool)), ("pass", c[:,0,k]==1),
                            ("fail", c[:,0,k]<1)):
            if not mask.any():
                continue
            x, y = ref[mask,k], other[mask,k]
            lo, hi = interval(x-y, drives[mask])
            print(f"{name} {label} n={len(x)} drives={len(np.unique(drives[mask]))} "
                  f"ref={x.mean():.5f} other={y.mean():.5f} "
                  f"diff={(x-y).mean():+.5f} [{lo:+.5f},{hi:+.5f}]")
    safe = (c[:,:,:2] == 1).all(-1)
    print("C. Rescuable | frame GT_NC GT_DAC NC_ref NC_other DAC_ref DAC_other")
    for i in np.flatnonzero(~safe[:,0] & safe.any(1)):
        print(val[i], *[f"{v:.5f}" for v in (*c[i,0,:2],ref[i,0],other[i,0],ref[i,1],other[i,1])])
    print("D. All candidates | descriptive, candidate weighted")
    j = np.arange(a.shape[1])
    own = a[:,j,j]
    rest = (a.sum(1, dtype=float)-own)/(len(j)-1)
    for k, name in enumerate(("NC","DAC")):
        fail = c[:,:,k]<1
        for label, mask in (("all", np.ones_like(fail)), ("pass", ~fail),
                            ("fail", fail), ("fail_nonQD", fail & (j!=0))):
            if mask.any():
                x, y = own[:,:,k][mask], rest[:,:,k][mask]
                print(f"{name} {label} n={len(x)} ref={x.mean():.5f} other={y.mean():.5f} "
                      f"diff={(x-y).mean():+.5f} median={np.median(x-y):+.5f}")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    root = Path("outputs/rm_loss_strat6k_v1")
    run = root/"official_s42"
    cache = Path("outputs/qd_bev_128/stratified_6k")
    s = np.load(root/"split.npz")
    old = np.load(run/"pred.npz")["p"][:,:,:2]
    tokens, _, _, _, poses, comp, _ = read_pool(Path("outputs/navsim_stratified_6k"))
    val, c = s["val"], s["comp"]
    drives = s["drives"][val]
    assert len(val)==1252 and len(np.unique(drives))==33
    assert not set(drives).intersection(s["drives"][s["fit"]])
    assert np.array_equal(np.asarray(tokens).astype(str), s["tokens"])
    assert np.allclose(comp[val], c) and poses.shape[1]==16
    ds = CurrentPoolDataset(cache,s["rows"][val],poses[val])
    loader = DataLoader(ds,batch_size=32,shuffle=False,num_workers=2,pin_memory=True)
    model = UpgradedCurrentRMFull()
    model.load_state_dict(torch.load(run/"best.pt",map_location="cpu",weights_only=True))
    model.cuda().eval()
    orders = []
    for j in range(16):
        order = list(range(16))
        order[0],order[j] = order[j],order[0]
        orders.append(order)
    orders.append([0]+list(range(15,0,-1)))
    # Each permutation is its own inverse. Restore physical candidate order.
    orders = [torch.tensor(o,device="cuda") for o in orders]
    batches = []
    for step,(bev,pose) in enumerate(loader,1):
        pose = pose.cuda().float()
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            h = model.encoder(bev.cuda().float(),apply_aug=False).unsqueeze(1)
            preds = []
            for order in orders:
                logits = model.rm_head(pose[:,order],h)[0]
                preds.append(logits.float().sigmoid()[:,order,:2])
        batches.append(torch.stack(preds,1).cpu().numpy())
        if step%10==0 or step==len(loader):
            print(f"Batch {step}/{len(loader)}")
    arr = np.concatenate(batches)
    a, ctrl = arr[:,:16], arr[:,16]
    assert np.isfinite(arr).all() and old.shape==a[:,0].shape
    err = np.abs(a[:,0]-old)
    print(f"Reproduction MAE={err.mean():.8f} MAX={err.max():.8f}")
    assert err.mean()<1e-3, "Cached prediction mismatch"
    report(a,ctrl,c,val,drives)
    out = root/"p0_reference_bias_s42.npz"
    np.savez_compressed(out,predictions=a,control=ctrl,val=val,drives=drives,comp=c)
    print("Saved",out)


if __name__ == "__main__":
    main()
