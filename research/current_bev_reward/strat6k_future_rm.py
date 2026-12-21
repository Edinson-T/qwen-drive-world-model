"""One-fold Oracle Future QD RM. The milestone command requires a locked validation run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from train import compose
from train_history import risk_targets
from train_scale import read_pool
from train_upgraded_current_rm import UpgradedCurrentRMFull
from eval_wm_rm_e2e import official_loss
from verify_oracle_future_qd import make_base_grid, warp_future_batch, build_seq_index

BASE = Path("outputs/qd_bev_128")
FUT = BASE/"stratified_6k_future"
OLD = Path("outputs/rm_loss_strat6k_v1")
OUT = Path("outputs/strat6k_future_rm_s42")
POLICY = dict(name="F_Hard", margin=.01, risk_cap=.10, safety_floor_pp=-.2)
MICRO = 8


def save(name, value):
    path = OUT/name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Frames(Dataset):
    def __init__(self, roots, src, rows, tf, poses):
        self.maps = [np.load(r/"qd_dense.npy", mmap_mode="r") for r in roots]
        self.src, self.rows = src, rows
        self.tf, self.poses = tf.astype("f"), poses.float()
        assert rows.shape == src.shape == (len(poses),5)
        assert tf.shape == (len(poses),4,4) and np.isfinite(tf).all()
        assert src.min() >= 0 and src.max() < len(roots)
        for k,m in enumerate(self.maps):
            assert m.shape[1:] == (256,128,128) and m.dtype == np.float16
            ids = rows[src==k]
            assert ((ids>=0)&(ids<len(m))).all()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        return (np.stack([self.maps[k][j] for k,j in zip(self.src[i],self.rows[i])]),
                self.tf[i],self.poses[i],int(i))


def forward(model,batch,grid,current=False):
    x,tf,poses,_ = batch
    x = x.cuda().float()
    poses = poses.cuda()
    if not current:
        future = warp_future_batch(x[:,0],x[:,1:],tf.cuda(),*grid)
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        if current:
            return model(x[:,0],poses)
        z = torch.cat((x[:,:1],future),1)
        h = model.encoder(z.flatten(0,1),apply_aug=model.training)
        return model.rm_head(poses,h.unflatten(0,(len(x),5)))


@torch.inference_mode()
def predict(model,loader,grid,current=False):
    model.eval()
    out = []
    for batch in loader:
        p,r,_ = forward(model,batch,grid,current)
        out.append((p.float().cpu(), r.float().cpu()))
    logits, risk = [torch.cat(a) for a in zip(*out)]
    assert torch.isfinite(logits).all() and torch.isfinite(risk).all()
    return logits, logits.sigmoid().numpy(),risk.sigmoid().numpy()


def pick(p,r):
    score = compose(torch.from_numpy(p)).numpy()
    ok = (score-score[:,:1]>POLICY["margin"]) & (r.max(-1)<=POLICY["risk_cap"])
    ok[:,0] = True
    return np.where(ok,score,-np.inf).argmax(1)


def report(y,c,drives,cur,fut):
    ix = np.arange(len(y))
    safe = (c[:,:,:2]==1).all(-1)
    rescuable = (~safe[:,0]) & safe.any(1)
    ud,di = np.unique(drives,return_inverse=True)
    draws = np.random.default_rng(42).integers(len(ud),size=(10000,len(ud)))
    sizes = np.bincount(di)[draws].sum(1)
    def pair(a,b):
        d = 100*(a.astype(float)-b)
        boot = np.bincount(di,weights=d)[draws].sum(1)/sizes
        return dict(delta=float(d.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist())
    def metrics(pk):
        v = y[ix,pk]
        change = 100*(c[ix,pk].astype(float)-c[:,0]).mean(0)
        return dict(pdms=float(100*v.mean(dtype=float)),vs_qd=pair(v,y[:,0]),
                    nc_pp=float(change[0]),dac_pp=float(change[1]),
                    safety_ok=bool(min(change[:2])>=POLICY["safety_floor_pp"]),
                    switches=int((pk!=0).sum()),new_unsafe=int((safe[:,0]&~safe[ix,pk]).sum()),
                    rescued=int((rescuable & safe[ix,pk]).sum()),drop_gt_10=int((v-y[:,0]<-.1).sum()))
    return dict(frames=len(y),drives=len(ud),rescuable=int(rescuable.sum()),
                qd=float(100*y[:,0].mean(dtype=float)),oracle=float(100*y.max(1).mean(dtype=float)),
                current=metrics(cur),future=metrics(fut),future_minus_current=pair(y[ix,fut],y[ix,cur]),
                bootstrap="paired by drive, seed 42, 10000 draws; PDMS points")


def train():
    if not (FUT/"summary.json").is_file() or not json.loads((FUT/"summary.json").read_text())["complete"]:
        raise SystemExit("Future cache incomplete. Wait for prepare_strat6k_future.py DONE.")
    if (OUT/"locked.json").exists() or (OUT/"navtest.json").exists():
        raise SystemExit("Run already locked. Refusing to overwrite.")
    tokens,drv,_,_,poses,c,y = read_pool(Path("outputs/navsim_stratified_6k"))
    c,y = c.astype("f"),y.astype("f")
    seq = np.load(FUT/"sequences.npz")
    s = np.load(OLD/"split.npz")
    fit,val = s["fit"],s["val"]
    assert np.array_equal(tokens,s["tokens"]) and np.array_equal(tokens,seq["tokens"][:,0])
    assert np.array_equal(drv,s["drives"]) and np.array_equal(c[val],s["comp"])
    assert np.array_equal(y[val],s["total"]) and np.array_equal(seq["rows"][:,0],s["rows"])
    assert np.array_equal(seq["fit"],fit) and np.array_equal(seq["val"],val)
    assert (len(fit),len(val),len(set(drv[fit])),len(set(drv[val])))==(4748,1252,129,33)
    assert not set(drv[fit]).intersection(drv[val])
    assert not set(seq["tokens"][fit].flat).intersection(seq["tokens"][val].flat)
    roots = [BASE/"stratified_6k",FUT]
    for k,root in enumerate(roots):
        index = json.loads((root/"qd_dense_index.json").read_text())
        mask = seq["source"]==k
        assert np.load(root/"done_mask.npy").all()
        assert np.array_equal([index[t] for t in seq["tokens"][mask]],seq["rows"][mask])
    ds = Frames(roots,seq["source"],seq["rows"],seq["rel_tf"],poses)
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(42)
    model = UpgradedCurrentRMFull().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=20,eta_min=1e-5)
    gen = torch.Generator().manual_seed(42)
    va = DataLoader(torch.utils.data.Subset(ds,val.tolist()),batch_size=MICRO,num_workers=0)
    grid = make_base_grid()
    risk = torch.from_numpy(risk_targets(c,y))
    z = risk[fit,1:]
    weights = ((1-z).sum((0,1))/z.sum((0,1)).clamp_min(1)).clamp(1,12).cuda()
    targets = (torch.from_numpy(c),torch.from_numpy(y),risk)
    cur_run = OLD/"official_s42"
    cached = np.load(cur_run/"pred.npz")
    cur = pick(cached["p"],cached["risk"])
    assert abs(y[val][np.arange(len(val)),cur].mean(dtype=float)*100-94.883)<.001
    best,bad,history = float("inf"),0,[]
    for ep in range(1,21):
        t = time.monotonic()
        model.train()
        order = fit[torch.randperm(len(fit),generator=gen).numpy()]
        loader = DataLoader(torch.utils.data.Subset(ds,order.tolist()),batch_size=MICRO,num_workers=0)
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((),device="cuda")
        for j,batch in enumerate(loader):
            ids = batch[-1]
            size = min(32,len(fit)-(j//4)*32)
            p,r,d = forward(model,batch,grid)
            with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                loss = official_loss(p,r,d,*(x[ids].cuda() for x in targets),weights)
            (loss*(len(ids)/size)).backward()
            total += loss.detach()*len(ids)
            if (j+1)%4==0 or j+1==len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (j+1)%100==0:
                print(f"epoch {ep} | microbatch {j+1}/{len(loader)}")
        scheduler.step()
        logits,p,r = predict(model,va,grid)
        crit = F.binary_cross_entropy_with_logits(logits,targets[0][val]).item()
        row = dict(epoch=ep,train_loss=total.item()/len(fit),val_bce=crit,seconds=time.monotonic()-t)
        history.append(row)
        print(row)
        save("history.json",history)
        if crit < best:
            best,bad,best_ep = crit,0,ep
            torch.save(model.state_dict(),OUT/"best.pt")
            np.savez_compressed(OUT/"pred.npz",p=p,risk=r,val=val)
        else:
            bad += 1
            if bad>=3:
                break
    pred = np.load(OUT/"pred.npz")
    rep = report(y[val],c[val],drv[val],cur,pick(pred["p"],pred["risk"]))
    config = dict(seed=42,fold=0,patience=3,early_stop="val component BCE",best_epoch=best_ep,
                  loss="official_loss",microbatch=MICRO,effective_batch=32,fit=4748,fit_drives=129,
                  policy=POLICY,current_sha=sha(cur_run/"best.pt"),future_sha=sha(OUT/"best.pt"),
                  script_sha=sha(Path(__file__)),protocol="Oracle QD +1..4s, subset 2944 only",val=rep)
    save("val.json",config)
    print(json.dumps(rep,indent=2))
    if rep["future"]["safety_ok"]:
        save("locked.json",config)
        print("Validation gate passed. No navtest data accessed.")
    else:
        print("Validation NC or DAC dropped by more than 0.2 pp. No navtest lock created.")


def milestone():
    if not (OUT/"locked.json").exists() or (OUT/"navtest.json").exists():
        raise SystemExit("Missing validation lock or milestone already saved.")
    lock = json.loads((OUT/"locked.json").read_text())
    current = OLD/"official_s42/best.pt"
    assert lock["policy"]==POLICY and lock["script_sha"]==sha(Path(__file__))
    assert sha(current)==lock["current_sha"] and sha(OUT/"best.pt")==lock["future_sha"]
    tokens,drv,_,_,poses,c,y = read_pool(Path("outputs/navsim_frenet_v2_smooth_navtest"))
    root = BASE/"test"
    ids,rows,tf = build_seq_index(tokens,Path("outputs/navsim_navtest_current_bev/cohort_metadata"),root)
    if len(set(ids))!=2944 or len(ids)!=2944 or abs(y[ids,0].mean(dtype=float)*100-90.147)>.001:
        raise RuntimeError("Historical 2944-frame subset not reproduced. Stop.")
    assert not set(drv[ids]).intersection(np.load(OLD/"split.npz")["drives"])
    ds = Frames([root],np.zeros_like(rows),rows,tf,poses[ids])
    loader = DataLoader(ds,batch_size=MICRO,num_workers=0)
    grid = make_base_grid()
    model = UpgradedCurrentRMFull().cuda()
    picks = []
    for path,is_current in [(current,True),(OUT/"best.pt",False)]:
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        _,p,r = predict(model,loader,grid,current=is_current)
        picks.append(pick(p,r))
    rep = report(y[ids],c[ids],drv[ids],*picks)
    save("navtest.json",dict(protocol=lock["protocol"],policy=POLICY,results=rep))
    print(json.dumps(rep,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["train","navtest"])
    stage = parser.parse_args().stage
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0":
        raise SystemExit("Set CUDA_VISIBLE_DEVICES=0")
    torch.set_num_threads(2)
    if stage=="train":
        train()
    else:
        milestone()
