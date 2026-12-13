"""Current-only, navtrain-only ablation on the 162-drive stratified cache."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from train_upgraded_current_rm import UpgradedCurrentRMFull, CurrentPoolDataset, predict_all
from train_scale import read_pool
from train_history import risk_targets
from train import compose
from eval_wm_rm_e2e import official_loss
from p0_policy import stats

OUT = Path("outputs/rm_loss_strat6k_v1")
CACHE = Path("outputs/qd_bev_128/stratified_6k")
POOL = Path("outputs/navsim_stratified_6k")
SEEDS = (42,43,44)
ARMS = ("official","bce")


def train(seed, arm, fit_data, val_data, target, weights, dest):
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"done.json").is_file():
        return
    torch.manual_seed(seed)
    model = UpgradedCurrentRMFull().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=20,eta_min=1e-5)
    def loader(ds,shuffle):
        return DataLoader(ds,batch_size=32,shuffle=shuffle,num_workers=4,pin_memory=True,
                          persistent_workers=True,generator=torch.Generator().manual_seed(seed))
    tr,va = loader(fit_data,True),loader(val_data,False)
    best,bad,history,steps = float("inf"),0,[],0
    start = time.monotonic()
    for epoch in range(1,21):
        model.train()
        running = torch.zeros((),device="cuda")
        for batch in tr:
            bev,poses,c,y,r = [x.cuda(non_blocking=True).float() for x in batch]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                p,rlog,d = model(bev,poses)
                if arm=="official":
                    loss = official_loss(p,rlog,d,c,y,r,weights)
                else:
                    loss = 5*F.binary_cross_entropy_with_logits(p.float(),c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            running += loss.detach()
            steps += 1
        schedule.step()
        pl,p,_,r,d = predict_all(model,va)
        crit = F.binary_cross_entropy_with_logits(pl.float(),target).item()
        assert np.isfinite(crit)
        score = compose(torch.as_tensor(p)).numpy()
        history.append(dict(epoch=epoch,steps=steps,val_bce=crit,train_loss=running.item()/len(tr)))
        np.save(dest/f"scores_{epoch:02d}.npy",score)
        print(seed,arm,epoch,round(crit,6),flush=True)
        if crit < best:
            best,bad,best_ep = crit,0,epoch
            torch.save(model.state_dict(),dest/"best.pt")
            pred = dict(p=p)
            if arm=="official":
                pred.update(delta=d,risk=r)
            np.savez_compressed(dest/"pred.npz",**pred)
        else:
            bad += 1
        if bad >= 3:
            break
    out = dict(arm=arm,seed=seed,epochs=epoch,best_epoch=best_ep,steps=steps,
               elapsed=time.monotonic()-start,history=history)
    (dest/"done.json").write_text(json.dumps(out,indent=2,allow_nan=False))


def main():
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1
    tokens,drv,_,_,poses,c,y = read_pool(POOL)
    c,y = c.astype("f"),y.astype("f")
    idx = json.loads((CACHE/"qd_dense_index.json").read_text())
    rows = np.array([idx[t] for t in tokens])
    assert len(set(rows))==len(tokens)==6000
    assert np.load(CACHE/"done_mask.npy")[rows].all()
    held = np.isin(drv,sorted(set(drv))[::5])
    fit,val = np.flatnonzero(~held),np.flatnonzero(held)
    assert (len(fit),len(val),len(set(drv[fit])),len(set(drv[val])))==(4748,1252,129,33)
    assert not set(drv[fit])&set(drv[val])
    OUT.mkdir(exist_ok=True)
    split = dict(fit=fit,val=val,tokens=np.asarray(tokens).astype(str),drives=drv.astype(str),
                 comp=c[val],total=y[val],rows=rows)
    if (OUT/"split.npz").exists():
        with np.load(OUT/"split.npz") as prev:
            assert all(np.array_equal(prev[k],v) for k,v in split.items())
    else:
        np.savez_compressed(OUT/"split.npz",**split)
    print("fit",len(fit),"val",len(val),"steps/epoch",(len(fit)+31)//32,"QD",y[val,0].mean()*100,flush=True)
    risks = risk_targets(c,y)
    z = torch.as_tensor(risks[fit,1:])
    weights = ((1-z).sum((0,1))/z.sum((0,1)).clamp_min(1)).clamp(1,12).cuda()
    tr = CurrentPoolDataset(CACHE,rows[fit],poses[fit],c[fit],y[fit],risks[fit])
    va = CurrentPoolDataset(CACHE,rows[val],poses[val])
    for seed in SEEDS:
        for arm in ARMS:
            train(seed,arm,tr,va,torch.from_numpy(c[val]),weights,OUT/f"{arm}_s{seed}")


if __name__=="__main__":
    main()
