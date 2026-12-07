"""Fit matched Current/Historical RMs with relative safety-risk supervision."""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import TrajectoryBEVReward
from train import COMPONENTS, compose, objective
from train_scale import feature_batch, read_pool
from oracle_reward import compare

RISK_COMPONENTS = (0,1,3)
SEVERE_DROP = .10
SEED = 42


def risk_targets(components,total):
    safety = components[...,list(RISK_COMPONENTS)]
    degraded = safety < safety[:,:1]-1e-8
    severe = total < total[:,:1]-SEVERE_DROP+1e-8
    return np.concatenate((degraded,severe[...,None]),axis=-1).astype(np.float32)


def policy(components, risks, gain, risk_limit):
    rewards = compose(torch.as_tensor(components)).numpy()
    relative = rewards-rewards[:,:1]
    viable = (relative>gain)&(risks.max(axis=-1)<=risk_limit)
    viable[:,0] = True
    return np.where(viable,rewards,-np.inf).argmax(1)


def relative_loss(logits, risk, components, targets, total, positive_weight):
    base = objective(logits,components,total,.3)
    risk = risk.float()[:,1:]
    targets = targets[:,1:]
    bce = F.binary_cross_entropy_with_logits(risk,targets,pos_weight=positive_weight,reduction="none")
    # Emphasize labeled unsafe candidates that the current scorer is most tempted to pick.
    predicted_gain = compose(logits.float().sigmoid()).detach()
    hard_score = (predicted_gain[:,1:]-predicted_gain[:,:1]).masked_fill(~targets.bool().any(-1),-torch.inf)
    hard = hard_score.topk(3,dim=1).indices
    mask = torch.zeros_like(hard_score,dtype=torch.bool).scatter_(1,hard,True) & hard_score.isfinite()
    weighted = bce*(1+mask[...,None].to(bce.dtype))
    return base+.6*weighted.mean()


class HistoryCache:
    def __init__(self, path, tokens, mode):
        self.path,self.mode = path,mode
        manifest = json.loads((path/"history.json").read_text())
        self.entries = [manifest[t] for t in tokens]
        self.times = torch.tensor([r["seconds"][1:] for r in self.entries],dtype=torch.float32)
        self.offsets = torch.tensor([r["offsets"][1:] for r in self.entries],dtype=torch.float32)
        self.valid = torch.tensor([r["timing"][1:] for r in self.entries],dtype=torch.bool)
        self.gt = None
        self.qd = None
        if mode=="gt":
            self.gt = torch.as_tensor(np.stack([np.load(path/"gt_history"/f"{t}.npy") for t in tokens]))
        else:
            index=json.loads((path/"qd_dense_index.json").read_text())
            self.qd = np.load(path/"qd_dense.npy",mmap_mode="r")
            refs=np.asarray([[index.get(t,-1) for t in r["frames"]] for r in self.entries])
            self.valid &= torch.from_numpy(refs[:,1:]>=0)
            if (refs[:,0]<0).any():
                raise ValueError("Current-frame QD latents are missing")
            self.frame_rows=np.maximum(refs,0)

    def inputs(self,ids,history,device):
        count=4 if history else 1
        if self.mode=="gt":
            raw=self.gt[ids,:count].to(device)
            coverage=raw[:,:,4:5]
            fields=feature_batch("gt",raw.flatten(0,1),len(ids)*count,device).unflatten(0,(len(ids),count))
        else:
            fields=torch.from_numpy(self.qd[self.frame_rows[ids,:count]]).to(device)
            coverage=None
        if not history:
            return dict(bev=fields[:,0],coverage=coverage)
        return dict(bev=fields[:,0],historical=fields[:,1:],coverage=coverage,
                    ego_offsets=self.offsets[ids].to(device),history_seconds=self.times[ids].to(device),
                    frame_valid=self.valid[ids].to(device))


def new_model(checkpoint,device):
    torch.manual_seed(SEED)
    model=TrajectoryBEVReward(risk=True)
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    mismatch=model.load_state_dict(state,strict=False)
    assert not mismatch.unexpected_keys and set(mismatch.missing_keys)=={
        k for k in model.state_dict() if k.startswith("risk_head.")}
    return model.to(device)


@torch.inference_mode()
def forecast(model,poses,cache,ids,history,device,batch=12):
    model.eval()
    ys,rs=[],[]
    for start in range(0,len(ids),batch):
        chosen=ids[start:start+batch]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            y,r=model(poses[chosen].to(device),**cache.inputs(chosen,history,device),return_risk=True)
        ys.append(y.float().sigmoid().cpu().numpy())
        rs.append(r.float().sigmoid().cpu().numpy())
    return np.concatenate(ys),np.concatenate(rs)


def calibrate(p,r,labels,drives):
    baseline=labels[:,0]
    row=np.arange(len(labels))
    rules=[{"gain":1.0,"risk_limit":0.0,"delta":compare(np.zeros_like(baseline),drives),"wrong_cost":0.0}]
    for gain,threshold in itertools.product((.01,.03,.05,.08),(.10,.20,.35,.50,.70,.90)):
        picked=policy(p,r,gain,threshold)
        delta=labels[row,picked]-baseline
        rules.append({"gain":gain,"risk_limit":threshold,"delta":compare(delta,drives),
                      "wrong_cost":float(-np.minimum(delta,0).mean()),"switches":int((picked!=0).sum())})
    return max(rules,key=lambda x:(x["delta"]["ci_95"][0],-x["wrong_cost"],x["delta"]["delta"]))


def train_one(args,history,data,splits):
    tokens,drives,poses,label,total,risk,cache=data
    fit,tune,cal=splits
    device="cuda"
    model=new_model(args.init,device)
    labels=torch.from_numpy(label).float().cuda()
    official=torch.from_numpy(total).float().cuda()
    target=torch.from_numpy(risk).cuda()
    pos=target[fit,1:].mean((0,1)).clamp_min(.001)
    positive_weight=((1-pos)/pos).sqrt().clamp(1,12)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.025)
    rng=np.random.default_rng(SEED)
    name="historical" if history else "current"
    out=args.output/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/"locked.json").exists():
        return
    best=None
    learning=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        order=rng.permutation(fit)
        losses=[]
        started=time.perf_counter()
        for ids in np.array_split(order,int(np.ceil(len(order)/args.batch))):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits,r=model(poses[ids].cuda(),**cache.inputs(ids,history,device),return_risk=True)
                loss=relative_loss(logits,r,labels[ids],target[ids],official[ids],positive_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        p,r=forecast(model,poses,cache,tune,history,device,args.batch)
        hold=total[tune]
        # Fixed selection probe used for checkpoint selection; threshold search happens on separate logs.
        pick=policy(p,r,.02,.35)
        delta=hold[np.arange(len(hold)),pick]-hold[:,0]
        raw=compose(torch.from_numpy(p)).numpy().argmax(1)
        raw_score=float(hold[np.arange(len(hold)),raw].mean())
        lower=compare(delta,drives[tune])["ci_95"][0]
        report={"epoch":epoch,"net_gain":float(delta.mean()),"lower_bound":lower,
                "wrong_cost":float(-np.minimum(delta,0).mean()),"argmax_pdms":raw_score,
                "loss":float(torch.stack(losses).mean()),"seconds":time.perf_counter()-started}
        learning.append(report)
        key=(lower,report["net_gain"],-report["wrong_cost"],raw_score)
        print(name,report,flush=True)
        if best is None or key>best[0]:
            best=(key,epoch)
            torch.save(model.state_dict(),out/"reward.pt")
    model.load_state_dict(torch.load(out/"reward.pt",weights_only=True))
    p,r=forecast(model,poses,cache,cal,history,device,args.batch)
    rule=calibrate(p,r,total[cal],drives[cal])
    report={"history":history,"mode":args.mode,"epoch":best[1],"calibration":rule,
            "learning":learning,"windows":[len(fit),len(tune),len(cal)],
            "calibration_positive_windows":risk[cal].any(1).sum(0).tolist(),
            "calibration_positive_drives":[len(set(drives[cal][risk[cal].any(1)[:,i]>0])) for i in range(4)],
            "calibration_valid_history_windows":int(cache.valid[cal].all(1).sum()),
            "risk_positive_weights":positive_weight.cpu().tolist()}
    (out/"locked.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(name,rule,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--history",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--init",type=Path,required=True)
    parser.add_argument("--mode",choices=("gt","qd"),required=True)
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--batch",type=int,default=12)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    tokens,drives,fields,scores,poses,labels,total=read_pool(args.data)
    assert len(tokens)==10000
    split=json.loads((args.data/"training_split.json").read_text())
    split_drives=[set(split[k]["drives"]) for k in ("fit","tune","calibration")]
    assert not any(a&b for a,b in itertools.combinations(split_drives,2))
    ids=tuple(np.flatnonzero(np.isin(drives,list(group))) for group in split_drives)
    assert sum(map(len,ids))==len(tokens)
    labels=labels.astype(np.float32)
    total=total.astype(np.float32)
    risks=risk_targets(labels,total)
    cache=HistoryCache(args.history,tokens,args.mode)
    data=tokens,drives,poses,labels,total,risks,cache
    for use_history in (False,True):
        train_one(args,use_history,data,ids)


if __name__=="__main__":
    main()
