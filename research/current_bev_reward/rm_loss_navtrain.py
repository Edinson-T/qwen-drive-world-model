"""Paired RM loss ablation on E1 navtrain, no simulator or WM."""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from e1_oracle_vs_off_rm import build_seq
from eval_wm_rm_e2e import official_loss
from train import compose
from train_bev_wm import make_base_grid, BEV_BOUNDS, rel_transform
from train_history import risk_targets
from train_scale import read_pool
from train_wote_jepa_128 import build_joint_train_index
from wote_jepa_128 import JointWoTEJEPA128

ROOT = Path("outputs/rm_loss_navtrain_v1")
CACHE = Path("outputs/qd_bev_128/train")
META = Path("outputs/navsim_rm_10000/cohort_metadata")
POOL = Path("outputs/navsim_frenet_v2_smooth_train")
ARMS = ("official", "bce", "bce_im", "official_im")


def expert_labels(tokens, poses, ids):
    # Match the eight 2 Hz future rear-axle positions in the current ego frame.
    wanted = {tokens[i]: i for i in ids}
    xy = np.full((len(tokens),8,2),np.nan,dtype=np.float32)
    for path in sorted(META.glob("*.pkl")):
        with path.open("rb") as f:
            log = pickle.load(f)
        for n,raw in enumerate(log):
            i = wanted.get(raw["token"])
            if i is None or n+8 >= len(log):
                continue
            seq = log[n+1:n+9]
            if any(abs((r["timestamp"]-raw["timestamp"])/1e6-j*.5)>.15
                   for j,r in enumerate(seq,1)):
                continue
            xy[i] = [rel_transform(r,raw)[2:] for r in seq]
    valid = np.isfinite(xy).all((1,2))
    dist = np.linalg.norm((poses[:,:,:,:2]-np.nan_to_num(xy)[:,None]).reshape(len(tokens),16,-1),axis=2)
    q = torch.softmax(-torch.from_numpy(dist).float(),dim=1).numpy()
    q[~valid] = 0
    return q,valid


class Frames(Dataset):
    def __init__(self, ids, rows):
        self.ids, self.rows = ids,rows
        self.mm = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,k):
        if self.mm is None:
            self.mm = np.load(CACHE/"qd_dense.npy",mmap_mode="r")
        i = self.ids[k]
        return i, self.mm[self.rows[i]]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def main(args):
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1
    print(torch.cuda.get_device_name(0), flush=True)
    tok,drv,_,_,poses,c,y = read_pool(POOL)
    c,y = c.astype("f"),y.astype("f")
    hr,_,fr,ft,fm,_ = build_joint_train_index(tok,META,CACHE)
    eligible = fm[:,0]>.5
    held = np.isin(drv, sorted(set(drv))[::5])
    fit = np.flatnonzero(eligible & ~held)[::2]
    val = np.flatnonzero(eligible & held)
    assert (len(fit),len(val))==(2340,1874) and not set(drv[fit]) & set(drv[val])
    with np.load("outputs/e1_oracle_vs_off/diagnostic_oracle.npz") as ref:
        assert np.array_equal(val,ref["val_idx"]) and np.allclose(y[val],ref["total"])
    poses = np.asarray(poses,dtype="f")
    q,valid = expert_labels(tok,poses,fit)
    print("fit, val, drives, expert:",len(fit),len(val),len(set(drv[fit])),len(set(drv[val])),valid[fit].sum(),flush=True)
    assert valid[fit].mean()>.95
    rows = np.column_stack((hr[:,-1],fr[:,:4])) if args.mode=="oracle" else hr[:,-1:]
    out = ROOT / f"{args.mode}_s{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"split.npz",fit=fit,val=val,drives=drv[val].astype(str),
                        tokens=np.asarray(tok)[val].astype(str),comp=c[val],total=y[val],
                        fm=fm[val,:4],expert_fit=valid[fit],fit_drives=drv[fit].astype(str))
    tf,mask,pose,comp,total,risk,expert = [torch.as_tensor(a,device="cuda",dtype=torch.float32)
        for a in (ft[:,:4],fm[:,:4],poses,c,y,risk_targets(c,y),q)]
    r = risk[fit,1:]
    pos = ((1-r).sum((0,1))/r.sum((0,1)).clamp_min(1)).clamp(1,12)
    xx,yy = make_base_grid(128,128,BEV_BOUNDS,"cuda")
    for arm in args.arms:
        dest = out/arm
        dest.mkdir(exist_ok=True)
        if (dest/"done.json").exists():
            print("Already completed",dest,flush=True)
            continue
        torch.manual_seed(args.seed)
        model = JointWoTEJEPA128(grad_ckpt=False).cuda()
        model.wm.requires_grad_(False)
        # Same extra readout and initialization in every arm. No auxiliary gradient without IM.
        with torch.random.fork_rng(devices=[0]):
            model.im = torch.nn.Linear(128,1).cuda()
        features = []
        def capture(_,inputs):
            features[:] = [inputs[0]]
        model.rm_head.comp_head.register_forward_pre_hook(capture)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params,lr=3e-4,weight_decay=.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=14,eta_min=1e-5)
        def loader(ids,shuffle):
            return DataLoader(Frames(ids,rows),batch_size=8,num_workers=3,pin_memory=True,
                shuffle=shuffle,prefetch_factor=1,persistent_workers=True,
                generator=torch.Generator().manual_seed(args.seed))
        tr,va = loader(fit,True),loader(val,False)
        def forward(i,b):
            x = b.cuda(non_blocking=True).float()
            seq = build_seq(model,x[:,:1],None,x[:,1:],tf[i],mask[i],args.mode,xx,yy,model.training)
            pl,rl,d = model.rm_head(pose[i],seq)
            im = model.im(features.pop()).squeeze(-1)
            return pl.float(),rl.float(),d.float(),im.float()
        history = []
        best,bad,steps = float("inf"),0,0
        t0 = time.monotonic()
        for ep in range(1,15):
            start = time.monotonic()
            model.train()
            running = torch.zeros((),device="cuda")
            for i,b in tr:
                i = i.cuda(non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                    pl,rl,d,im = forward(i,b)
                    if arm.startswith("official"):
                        loss = official_loss(pl,rl,d,comp[i],total[i],risk[i],pos)
                    else:
                        loss = 5*F.binary_cross_entropy_with_logits(pl,comp[i])
                    if arm.endswith("_im"):
                        target = expert[i]
                        loss = loss-(target*im.log_softmax(1)).sum()/target.sum().clamp_min(1.)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.5,error_if_nonfinite=True)
                opt.step()
                running += loss.detach()
                steps += 1
            sched.step()
            model.eval()
            batches = []
            with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                for i,b in va:
                    batches.append(tuple(x.cpu() for x in forward(i.cuda(non_blocking=True),b)))
            pl,rl,d,im = (torch.cat(a) for a in zip(*batches))
            criterion = F.binary_cross_entropy_with_logits(pl,torch.from_numpy(c[val])).item()
            p = pl.sigmoid()
            pk = compose(p).argmax(1).numpy()
            score = y[val,pk].mean()*100
            row = dict(epoch=ep,train=running.item()/len(tr),val_bce=criterion,
                       pdms=float(score),steps=steps,seconds=time.monotonic()-start)
            history.append(row)
            print(args.mode,arm,ep,round(criterion,6),round(score,4),round(row["seconds"],1),flush=True)
            if criterion<best:
                best,bad,best_ep = criterion,0,ep
                torch.save(model.state_dict(),dest/"best.pt")
                np.savez_compressed(dest/"pred.npz",p=p.numpy(),risk=rl.sigmoid().numpy(),
                                    delta=d.numpy(),im=im.softmax(1).numpy(),val=val)
            else:
                bad += 1
            save(dest/"history.json",history)
            if bad>=3:
                break
        save(dest/"done.json",dict(best_epoch=best_ep,epochs=ep,steps=steps,
            elapsed=time.monotonic()-t0,seed=args.seed,mode=args.mode,arm=arm))
        del tr,va,model,opt,sched,params


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("oracle","off"),default="oracle")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    main(parser.parse_args())
