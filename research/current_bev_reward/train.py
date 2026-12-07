"""Fit and calibrate one current BEV Transformer on the frozen 3,000-window pool."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import TrajectoryBEVReward
from oracle_reward import compare

COMPONENTS = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
              "time_to_collision_within_bound", "comfort")
CONFIGS = ((3e-4, .3), (6e-4, .6))
SEED = 42


def compose(y):
    nc, dac, ep, ttc, comfort = y.unbind(-1)
    return nc*dac*(5*ep+5*ttc+2*comfort)/12


def objective(logit, y, official, rank_weight):
    logit = logit.float()
    spread = (y.amax(1)-y.amin(1))[:, None]
    component = (F.binary_cross_entropy_with_logits(logit, y, reduction="none")*(1+2*spread)).mean()
    score = compose(logit.sigmoid())
    error = score - official
    relative = (error-error[:, :1]).square().mean()
    differences = official[:, :, None]-official[:, None, :]
    prediction = score[:, :, None]-score[:, None, :]
    strength = torch.where(differences.abs()>=.01,differences.abs(),0)
    strength = strength / strength.sum((1,2),keepdim=True).clamp_min(1e-6)
    ranking = (F.softplus(-differences.sign()*prediction/.05)*strength).sum((1,2)).mean()
    return component+2*relative+rank_weight*ranking


def load_data(root,device):
    rows=json.loads((root/"cohort_candidate_gate.json").read_text())["scenes"]
    index=json.loads((root/"cohort_index.json").read_text())
    fields=list(rows[0]["scores"][0])
    def predictions(name):
        with (root/name).open() as source:
            return {r["token"]:np.asarray(r["trajectories"],np.float32)[:,4:40:5]
                    for r in map(json.loads,source)}
    base,extra=predictions("cohort_baseline.jsonl"),predictions("cohort_extra_candidates.jsonl")
    tokens=[r["token"] for r in rows]
    poses=np.stack([np.concatenate((base[t],extra[t])) for t in tokens])
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite candidate pose")
    scores=np.asarray([[[m[k] for k in fields] for m in r["scores"]] for r in rows])
    logs=np.array([index[t]["log"] for t in tokens])
    train=np.array([index[t]["split"]=="train" for t in tokens])
    assert len(set(tokens))==len(tokens)==3144 and train.sum()==3000
    assert not set(logs[train]) & set(logs[~train])
    data=torch.empty((len(tokens),256,64,64),dtype=torch.float16,device=device)
    for i,token in enumerate(tokens):
        with np.load(root/"qd_latents"/f"{token}.npz") as source:
            array=source["bev_embed"]
            if array.shape!=(256,64,64) or not np.isfinite(array).all():
                raise ValueError(f"{token}: invalid frozen BEV")
            data[i].copy_(torch.from_numpy(array))
        if (i+1)%512==0 or i+1==len(tokens):
            print(f"Loaded {i+1}/{len(tokens)} current BEVs",flush=True)
    label=torch.as_tensor(scores[..., [fields.index(k) for k in COMPONENTS]],device=device,dtype=torch.float32)
    total=torch.as_tensor(scores[...,fields.index("score")],device=device,dtype=torch.float32)
    torch.testing.assert_close(compose(label),total,atol=1e-6,rtol=0)
    return tokens,logs,train,torch.from_numpy(poses).to(device),data,label,total,fields,scores


def chooser(q, margin, safety):
    score=compose(torch.from_numpy(q)).numpy()
    best=score.argmax(1)
    row=np.arange(len(score))
    keep=(score[row,best]-score[:,0])>margin
    if safety is not None:
        keep &= (q[row,best][:,[0,1,3]]-q[:,0][:,[0,1,3]]).min(1) >= -safety
    return np.where(keep,best,0)


def metrics(truth,pick,logs):
    row=np.arange(len(truth)); chosen=truth[row,pick]; base=truth[:,0]; upper=truth.max(1)
    delta=chosen-base
    switch=pick!=0
    gap=float((upper-chosen).mean())
    return {"pdms":float(chosen.mean()),"baseline":float(base.mean()),"oracle":float(upper.mean()),
            "oracle_gap":gap,"oracle_gap_recovery":float(delta.mean()/(upper-base).mean()),
            "delta_vs_qd":compare(delta,logs),"switched":int(switch.sum()),
            "switch_wins":int((switch & (delta>1e-8)).sum()),
            "switch_losses":int((switch & (delta< -1e-8)).sum())}


def train_config(config,args,poses,bev,y,total,fit_ids,val_ids,out):
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    model=TrajectoryBEVReward(shared=args.shared).to(poses.device)
    lr,rl=config
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.025)
    best=None
    curve=[]
    torch.cuda.synchronize()
    initial_memory=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train()
        losses=[]
        order=fit_ids[torch.randperm(len(fit_ids),generator=gen).numpy()]
        for indices in np.array_split(order,max(1,int(np.ceil(len(order)/args.batch)))):
            p,z=poses[indices],bev[indices]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(p,z)
                loss=objective(logits,y[indices],total[indices],rl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        cp=forecast(model,poses,bev,val_ids,args.batch)
        truth=total[val_ids].cpu().numpy()
        pick=chooser(cp,0,None)
        selected=truth[np.arange(len(truth)),pick].mean()
        row={"epoch":epoch,"train_loss":float(torch.stack(losses).mean()),
             "validation_pdms":float(selected),"validation_regret":float(truth.max(1).mean()-selected)}
        curve.append(row)
        print(f"lr={lr:g} rank={rl:g} {row}",flush=True)
        if best is None or selected>best["validation_pdms"]:
            best=row
            torch.save(model.state_dict(),out)
    torch.cuda.synchronize()
    resources={"seconds":time.perf_counter()-started,
               "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
               "peak_increment_bytes":torch.cuda.max_memory_allocated()-initial_memory}
    return best,curve,resources


@torch.inference_mode()
def forecast(model,p,z,ids,batch):
    model.eval()
    result=[]
    for subset in np.array_split(ids,max(1,int(np.ceil(len(ids)/batch)))):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result.append(model(p[subset],z[subset]).float().sigmoid().cpu().numpy())
    return np.concatenate(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--shared",action="store_true")
    parser.add_argument("--selection-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    tokens,logs,train,poses,bev,y,total,fields,scores=load_data(args.data,"cuda")
    order=sorted(set(logs[train]),key=lambda l:hashlib.sha256(l.encode()).hexdigest())
    tune=np.flatnonzero(train & np.isin(logs,order[:8]))
    calib=np.flatnonzero(train & np.isin(logs,order[8:16]))
    fit_ids=np.flatnonzero(train & ~np.isin(logs,order[:16]))
    dev=np.flatnonzero(~train)
    assert sum(map(len,(tune,calib,fit_ids)))==3000
    print(f"fit={len(fit_ids)} tune={len(tune)} calibration={len(calib)} dev={len(dev)}",flush=True)
    trials=[]
    for i,config in enumerate(CONFIGS):
        path=args.output/f"trial_{i}.pt"
        best,curve,resources=train_config(config,args,poses,bev,y,total,fit_ids,tune,path)
        trials.append({"config":config,"best":best,"curve":curve,"path":path.name,"resources":resources})
        (args.output/"trials.json").write_text(json.dumps(trials,indent=2))
    choice=max(trials,key=lambda r:r["best"]["validation_pdms"])
    model=TrajectoryBEVReward(shared=args.shared).cuda()
    model.load_state_dict(torch.load(args.output/choice["path"],weights_only=True))
    true=scores[...,fields.index("score")]
    q=forecast(model,poses,bev,calib,args.batch)
    label=true[calib]; ids=np.arange(len(calib)); base=label[:,0]
    # Choose the largest estimated lower bound, including candidate-0 fallback.
    rules=[]
    for threshold in (float("inf"),.08,.04,.02,.01,0.):
        for safety in (.02,.05,None):
            pick=chooser(q,threshold,safety)
            cmp=compare(label[ids,pick]-base,logs[calib])
            rules.append((threshold,safety,cmp,int((pick!=0).sum())))
    threshold,safety,calibration,switches=max(rules,key=lambda r:r[2]["ci_95"][0])
    out={"fit_windows":len(fit_ids),"tune_windows":len(tune),"calibration_windows":len(calib),
         "dev_windows":0 if args.selection_only else len(dev),"fit_logs":sorted(set(logs[fit_ids])),"tune_logs":order[:8],
         "calibration_logs":order[8:16],"selected":choice,
         "shared":args.shared,"parameters":sum(p.numel() for p in model.parameters()),
         "guard":{"margin":threshold if np.isfinite(threshold) else None,"safety":safety,
                  "calibration_delta":calibration,"calibration_switches":switches},"dev":{}}
    if args.selection_only:
        torch.save(model.state_dict(),args.output/"reward.pt")
        (args.output/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
        print("Training and calibration complete",flush=True)
        return
    predictions=forecast(model,poses,bev,dev,args.batch)
    truth=true[dev]
    pick={"raw":chooser(predictions,0,None),"guarded":chooser(predictions,threshold,safety)}
    i,j=np.triu_indices(16,1)
    score=compose(torch.from_numpy(predictions)).numpy()
    target=truth[:,i]-truth[:,j]
    pred=score[:,i]-score[:,j]
    comparable=np.abs(target)>1e-8
    out["pairwise_accuracy"]=float(((np.sign(target[comparable])*np.sign(pred[comparable])+1)/2).mean())
    for method,selected in pick.items():
        out["dev"][method]=metrics(truth,selected,logs[dev])
        selected_metrics=scores[dev,selected]
        out["dev"][method]["official_metrics"]=dict(zip(fields,selected_metrics.mean(0).tolist()))
    (args.output/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    (args.output/"selections.json").write_text(json.dumps({
        tokens[idx]:{name:int(selected[k]) for name,selected in pick.items()} for k,idx in enumerate(dev)},indent=2))
    torch.save(model.state_dict(),args.output/"reward.pt")
    print("Final held-out scoring complete",flush=True)


if __name__=="__main__":
    main()
