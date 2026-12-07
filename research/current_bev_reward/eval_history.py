"""Evaluate locked historical controls under paired-drive metrics."""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_expanded import selection_report
from eval_scale import paired_ranking_delta
from model import TrajectoryBEVReward
from oracle_reward import compare
from train import compose
from train_history import forecast,HistoryCache,policy,risk_targets
from train_scale import SAFETY,read_pool


def average_precision(label,score):
    y=label.ravel()
    x=score.ravel()
    if not y.any():
        return None
    ids=np.argsort(-x,kind="stable")
    last=np.r_[np.flatnonzero(np.diff(x[ids])),len(ids)-1]
    tp=np.cumsum(y[ids])[last]
    return float((np.diff(np.r_[0,tp])*tp/(last+1)).sum()/tp[-1])


@torch.inference_mode()
def profile(model,poses,cache,use_history):
    data=cache.inputs(np.arange(1),use_history,"cuda")
    poses=poses[:1].cuda()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for _ in range(20):
            model(poses,**data,return_risk=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_memory=torch.cuda.memory_allocated()
        latency=[]
        for _ in range(80):
            start=time.perf_counter()
            model(poses,**data,return_risk=True)
            torch.cuda.synchronize()
            latency.append(1000*(time.perf_counter()-start))
    return {"p50_ms":float(np.median(latency)),"p95_ms":float(np.percentile(latency,95)),
            "peak_increment_bytes":torch.cuda.max_memory_allocated()-start_memory,
            "resident_inputs_bytes":sum(x.numel()*x.element_size() for x in data.values() if x is not None),
            "candidate_count":16,"device":torch.cuda.get_device_name()}


def evaluate(args):
    tokens,drives,fields,scores,poses,components,total=read_pool(args.data)
    if args.navtest_reference:
        original=json.loads(args.navtest_reference.read_text())
        assert len(tokens)==original["windows"]==12146
        src=args.navtest_reference.with_name("official_scores.jsonl")
        with src.open() as stream:
            observed={r["token"]:r["scores"][0]["score"] for r in map(json.loads,stream)}
        assert set(observed)==set(tokens)
        np.testing.assert_allclose(total[:,0],[observed[t] for t in tokens],rtol=0,atol=1e-12)
    elif len(tokens)!=1200:
        raise ValueError("Independent development set must have 1200 windows")
    train_split=json.loads(args.train_split.read_text())
    assert not set(drives)&{drive for part in train_split.values() for drive in part["drives"]}
    ids=np.arange(len(tokens))
    zero=np.zeros(len(ids),dtype=int)
    upper=total.argmax(1)
    disagreement=(np.ptp(scores[:,:,[fields.index(k) for k in SAFETY]],axis=1)>1e-8).any(1)
    risks=risk_targets(components,total)[:,1:]
    i,j=np.triu_indices(16,1)
    true_pair=total[:,i]-total[:,j]
    unequal=np.abs(true_pair)>1e-8
    output={"windows":len(ids),"drives":len(set(drives)),"safety_disagreement_windows":int(disagreement.sum()),
            "baseline":selection_report(total,scores,fields,zero,drives),
            "oracle":selection_report(total,scores,fields,upper,drives),"models":{},"comparisons":{}}
    for label,pick in (("baseline",zero),("oracle",upper)):
        output[label]["safety_disagreement_pdms"]=float(total[ids,pick][disagreement].mean())
    selection={}
    credit={}
    for mode in args.mode:
        cache=HistoryCache(args.history,tokens,mode)
        for condition in ("current","historical"):
            folder=args.models/mode/condition
            lock=json.loads((folder/"locked.json").read_text())
            history=condition=="historical"
            assert lock["mode"]==mode and lock["history"]==history
            model=TrajectoryBEVReward(risk=True).cuda().eval()
            model.load_state_dict(torch.load(folder/"reward.pt",weights_only=True,map_location="cpu"))
            resources=profile(model,poses,cache,history) if args.navtest_reference else None
            p,r=forecast(model,poses,cache,ids,history,"cuda")
            pred_score=compose(torch.from_numpy(p)).numpy()
            rank=((np.sign(true_pair)*np.sign(pred_score[:,i]-pred_score[:,j])+1)/2)*unequal
            key=f"{mode}_{condition}"
            credit[key]=rank.sum(1)
            rule=lock["calibration"]
            selection[key]={"argmax":pred_score.argmax(1),
                            "risk_calibrated":policy(p,r,rule["gain"],rule["risk_limit"])}
            output["models"][key]={
                "pairwise_accuracy":float(rank.sum()/unequal.sum()),
                "risk_auprc":{k:average_precision(risks[...,n],r[:,1:,n])
                             for n,k in enumerate((*SAFETY,"severe_pdms"))},
                "valid_history_windows":int(cache.valid.all(1).sum()),
                "resources":resources,"rule":rule}
            for setting,pick in selection[key].items():
                record=selection_report(total,scores,fields,pick,drives)
                record["gross_win_contribution"]=float(np.maximum(total[ids,pick]-total[:,0],0).mean())
                record["safety_disagreement_pdms"]=float(total[ids,pick][disagreement].mean())
                output["models"][key][setting]=record
            del model
        del cache
    for first,second in itertools.combinations(selection,2):
        ca,cb=first.split("_"),second.split("_")
        if ca[0]!=cb[0]:
            continue
        output["comparisons"][f"{second}_minus_{first}"]={
            name:compare(total[ids,choice]-total[ids,selection[first][name]],drives)
            for name,choice in selection[second].items()}
        output["comparisons"][f"{second}_minus_{first}"]["pairwise_accuracy"]=paired_ranking_delta(
            credit[second]-credit[first],unequal.sum(1),drives)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False))
    args.output.with_name(args.output.stem+"_selections.json").write_text(json.dumps({
        token:{k:{m:int(v[n]) for m,v in choices.items()} for k,choices in selection.items()}
        for n,token in enumerate(tokens)},indent=2))
    print("Paired evaluation complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","history","models","train-split","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--mode",choices=("gt","qd"),action="append",required=True)
    parser.add_argument("--navtest-reference",type=Path)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    evaluate(parser.parse_args())


if __name__=="__main__":
    main()
