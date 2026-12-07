"""Evaluate locked selectors, raw and calibrated, on identical official candidates."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate_expanded import load_cohort, selection_report
from model import TrajectoryBEVReward
from oracle_reward import compare
from train import chooser, compose
from train_scale import MODES, SAFETY, feature_batch, load_field, read_pool


def paired_ranking_delta(credit_difference, counts, drives):
    unique, group = np.unique(drives,return_inverse=True)
    numerator = np.bincount(group,weights=credit_difference)
    denominator = np.bincount(group,weights=counts)
    bootstrap = np.random.default_rng(42).integers(len(unique),size=(5000,len(unique)))
    sampled = numerator[bootstrap].sum(axis=1)/denominator[bootstrap].sum(axis=1)
    return {"delta":float(numerator.sum()/denominator.sum()),
            "ci_95":np.quantile(sampled,[.025,.975]).tolist()}


@torch.inference_mode()
def predict(root, tokens, poses, folder, mode):
    model = TrajectoryBEVReward().cuda().eval()
    model.load_state_dict(torch.load(folder/"reward.pt",weights_only=True,map_location="cpu"))
    output = []
    for start in range(0,len(tokens),16):
        batch = tokens[start:start+16]
        field = None
        if mode!="trajectory":
            field = torch.from_numpy(np.stack([load_field(root,t,mode) for t in batch])).cuda()
            if mode=="qd":
                field = field.to(torch.float16)
        features = feature_batch(mode,field,len(batch),poses.device)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            output.append(model(poses[start:start+16],features).float().sigmoid().cpu().numpy())
        if (start//16+1)%64==0:
            print(f"{folder.name}/{mode}: {start+len(batch)}/{len(tokens)}",flush=True)
    return np.concatenate(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trained",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--old",type=Path)
    parser.add_argument("--navtest",action="store_true")
    parser.add_argument("--mode",choices=MODES,action="append")
    parser.add_argument("--reproduced-baseline",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    locked = json.loads((args.trained/"LOCKED.json").read_text())
    modes = args.mode or MODES
    assert set(locked)==set(modes)
    split = json.loads((args.trained/"training_split.json").read_text())
    training_drives = {d for partition in split.values() for d in partition["drives"]}
    if args.navtest:
        tokens,drives,fields,scores,poses,_,truth = read_pool(args.data)
        from omegaconf import OmegaConf
        navsim = args.data.parent/"navsim_rm_3000/navsim-v1.1"
        config = OmegaConf.load(navsim/"navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
        assert len(tokens)==12146 and set(tokens)==set(config.tokens)
        variants = [(name,name,args.trained/name,locked[name]["guard"]) for name in modes]
    else:
        assert args.old is not None
        old_report = json.loads((args.old/"results.json").read_text())
        previous = args.trained.parent/"navsim_rm_3000"
        tokens,poses,_,drives,fields,scores = load_cohort(args.data,previous)
        truth = scores[...,fields.index("score")]
        assert len(tokens)==1200
        variants = [("qd_3000","qd",args.old,old_report["guard"]),
                    ("qd_10000","qd",args.trained/"qd",locked["qd"]["guard"])]
    assert not set(drives)&training_drives
    row = np.arange(len(truth))
    upper = truth.argmax(1)
    base = np.zeros(len(truth),dtype=int)
    output = {"windows":len(tokens),"drives":len(set(drives)),
              "baseline":selection_report(truth,scores,fields,base,drives),
              "oracle":selection_report(truth,scores,fields,upper,drives),"models":{}}
    if args.navtest:
        if args.reproduced_baseline:
            baseline = json.loads(args.reproduced_baseline.read_text())
            assert baseline["windows"]==len(tokens)
            archived = baseline["baseline"]["score"]/100
            with args.reproduced_baseline.with_name("official_scores.jsonl").open() as stream:
                reference = {r["token"]:r["scores"][0]["score"] for r in map(json.loads,stream)}
            assert set(tokens)==set(reference)
            np.testing.assert_allclose(truth[:,0],[reference[t] for t in tokens],atol=1e-12,rtol=0)
            np.testing.assert_allclose(truth[:,0].mean(),archived,atol=1e-12,rtol=0)
        else:
            prior = args.data.parent/"navsim_navtest_current_bev/results.json"
            archived = json.loads(prior.read_text())["methods"]["qd_baseline"]["score"]
        report_pdms = .907
        output["baseline_audit"] = {
            "official_report_pdms":report_pdms,
            "delta_vs_official_report":float(truth[:,0].mean()-report_pdms),
            "previous_local_pdms":archived,
            "delta_vs_previous_local":float(truth[:,0].mean()-archived),
        }
    safety = np.ptp(scores[..., [fields.index(k) for k in SAFETY]],axis=1).max(axis=1)>1e-8
    output["safety_disagreement_windows"] = int(safety.sum())
    i,j = np.triu_indices(16,1)
    target = truth[:,i]-truth[:,j]
    comparable = np.abs(target)>1e-8
    poses = poses.cuda()
    chosen, credit = {}, {}
    for name,mode,folder,guard in variants:
        p = predict(args.data,tokens,poses,folder,mode)
        score = compose(torch.from_numpy(p)).numpy()
        rank = (np.sign(target)*np.sign(score[:,i]-score[:,j])+1)/2
        credit[name] = (rank*comparable).sum(axis=1)
        margin = math.inf if guard["margin"] is None else guard["margin"]
        chosen[name] = {"argmax":chooser(p,0,None),"calibrated":chooser(p,margin,guard["safety"])}
        output["models"][name] = {
            "pairwise_accuracy":float(credit[name].sum()/comparable.sum()),
            "guard":guard,**{m:selection_report(truth,scores,fields,s,drives) for m,s in chosen[name].items()}}
        if safety.any():
            output["models"][name]["safety_disagreement"] = {
                m:selection_report(truth[safety],scores[safety],fields,s[safety],drives[safety])
                for m,s in chosen[name].items()}
    output["comparisons"] = {}
    for reference,name in itertools.combinations(chosen,2):
        comparison = {
            mode:compare(truth[row,chosen[name][mode]]-truth[row,chosen[reference][mode]],drives)
            for mode in ("argmax","calibrated")}
        comparison["pairwise_accuracy"] = paired_ranking_delta(
            credit[name]-credit[reference],comparable.sum(axis=1),drives)
        output["comparisons"][f"{name}_minus_{reference}"] = comparison
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False))
    args.output.with_name(args.output.stem+"_selections.json").write_text(json.dumps({
        token:{name:{mode:int(values[k]) for mode,values in by_mode.items()}
               for name,by_mode in chosen.items()} for k,token in enumerate(tokens)}))
    print("Paired evaluation complete",flush=True)


if __name__ == "__main__":
    main()
