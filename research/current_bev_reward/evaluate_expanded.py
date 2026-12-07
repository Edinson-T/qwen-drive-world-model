"""Evaluate the locked RM checkpoints on identical fresh candidate pools."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import TrajectoryBEVReward
from oracle_reward import compare
from plan_eval import drive
from train import COMPONENTS, chooser, compose, metrics, objective


def read_predictions(path):
    with path.open() as stream:
        return {r["token"]: np.asarray(r["trajectories"], np.float32)
                for r in map(json.loads, stream)}


def load_cohort(root, previous, training_reports=None):
    index = json.loads((root/"cohort_index.json").read_text())
    old_index = json.loads((previous/"cohort_index.json").read_text())
    bank = json.loads((previous.parent/"navsim_anchor_offset/anchor_bank_provenance.json").read_text())
    source = json.loads((root/"cohort_candidate_gate.json").read_text())["scenes"]
    tokens = list(index)
    rows = {r["token"]: r for r in source}
    base = read_predictions(root/"cohort_baseline.jsonl")
    anchors = read_predictions(root/"cohort_extra_candidates.jsonl")
    assert set(tokens) == set(rows) == set(base) == set(anchors)
    assert 1000 <= len(tokens) <= 2000 and len(source) == len(tokens)
    assert not (set(old_index) | set(bank["fit_tokens"])) & set(tokens)
    segments = np.array([index[token]["log"] for token in tokens])
    drives = np.array([drive(log) for log in segments])
    used = {drive(v["log"]) for v in old_index.values()} | {drive(x) for x in bank["fit_logs"]}
    used.update(json.loads((root/"excluded_drives.json").read_text()))
    assert not used & set(drives)
    if training_reports is not None:
        for split in ("fit_logs", "tune_logs", "calibration_logs"):
            assert training_reports[0][split] == training_reports[1][split]
    assert all(r["split"] == "dev" for r in index.values())
    assert all(rows[t]["baseline_index"] == 0 for t in tokens)
    paths = np.stack([np.concatenate((base[t],anchors[t])) for t in tokens])
    assert paths.shape == (len(tokens),16,50,3) and np.isfinite(paths).all()
    fields = list(rows[tokens[0]]["scores"][0])
    scores = np.asarray([[[m[k] for k in fields] for m in rows[t]["scores"]] for t in tokens])
    assert scores.shape == (len(tokens),16,len(fields)) and np.isfinite(scores).all()
    official = scores[...,fields.index("score")]
    label = torch.from_numpy(scores[..., [fields.index(k) for k in COMPONENTS]])
    torch.testing.assert_close(compose(label),torch.from_numpy(official),atol=1e-6,rtol=0.)
    return tokens,torch.from_numpy(paths[:,:,4:40:5].copy()),segments,drives,fields,scores


def batch_input(root, tokens, poses, ids):
    bev = []
    for i in ids:
        with np.load(root/"qd_latents"/f"{tokens[i]}.npz") as source:
            field = source["bev_embed"]
        if field.shape != (256,64,64) or not np.isfinite(field).all() or not field.any():
            raise ValueError(f"{tokens[i]} has an invalid frozen BEV")
        bev.append(field.astype(np.float16,copy=False))
    return poses[ids].cuda(),torch.from_numpy(np.stack(bev)).cuda()


def forward(model, inputs):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return model(*inputs)


def benchmark(model, inputs):
    model.eval()
    result = {}
    for batch in (1,16):
        p,z = (x[:batch].clone() for x in inputs)
        torch.cuda.synchronize()
        with torch.inference_mode():
            for _ in range(30):
                forward(model,(p,z))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated_before = torch.cuda.memory_allocated()
            times = []
            for _ in range(100):
                start = time.perf_counter()
                forward(model,(p,z))
                torch.cuda.synchronize()
                times.append(1000*(time.perf_counter()-start))
            result[f"inference_batch_{batch}"] = {
                "p50_ms":float(np.median(times)), "p95_ms":float(np.quantile(times,.95)),
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                "forward_increment_bytes":torch.cuda.max_memory_allocated()-allocated_before,
            }
        del p,z

    # Compare activation and gradient costs with identical shapes. No optimizer or updates.
    p,z = inputs
    gen = torch.Generator(device="cuda").manual_seed(42)
    targets = torch.rand((*p.shape[:2],5),device="cuda",generator=gen)
    score = compose(targets)
    model.train()
    for _ in range(10):
        model.zero_grad(set_to_none=True)
        objective(forward(model,(p,z)),targets,score,.3).backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial_memory = torch.cuda.memory_allocated()
    times = []
    for _ in range(40):
        start = time.perf_counter()
        objective(forward(model,(p,z)),targets,score,.3).backward()
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
        model.zero_grad(set_to_none=True)
    model.eval()
    result["forward_backward_probe_batch_16"] = {
        "p50_ms":float(np.median(times)),
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "increment_bytes":torch.cuda.max_memory_allocated()-initial_memory,
    }
    return result


def selection_report(truth, all_scores, fields, idx, drives):
    outcome = metrics(truth,idx,drives)
    row = np.arange(len(truth))
    scores = all_scores[row,idx]
    outcome["submetrics"] = dict(zip(fields,scores.mean(0).tolist()))
    delta = truth[row,idx]-truth[:,0]
    outcome["wrong_switch_cost"] = float(-np.minimum(delta,0).mean())
    outcome["switch_ties"] = outcome["switched"]-outcome["switch_wins"]-outcome["switch_losses"]
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","previous","transformer","loop"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    dirs = (args.transformer,args.loop)
    reports = [json.loads((p/"results.json").read_text()) for p in dirs]
    assert reports[0]["guard"]["margin"] == .04 and reports[0]["guard"]["safety"] is None
    assert reports[1]["shared"] is True
    tokens,poses,segments,drives,fields,scores = load_cohort(args.data,args.previous,reports)
    truth = scores[...,fields.index("score")]
    row = np.arange(len(tokens))
    zero = np.zeros(len(tokens),dtype=int)
    upper = truth.argmax(1)
    output = {"windows":len(tokens),"log_segments":len(set(segments)),"drive_clusters":len(set(drives)),
              "device":torch.cuda.get_device_name(),"candidates":16,
              "baseline":selection_report(truth,scores,fields,zero,drives),
              "oracle":selection_report(truth,scores,fields,upper,drives)}
    probe_file = args.data/"resource_probe.json"
    probes = json.loads(probe_file.read_text()) if probe_file.exists() else {}
    if probes:
        assert probes["device"] == output["device"]
    selections = {}
    ids = np.arange(len(tokens))
    left,right = np.triu_indices(16,1)
    target = truth[:,left]-truth[:,right]
    comparable = np.abs(target)>1e-8
    for shared,directory,report in zip((False,True),dirs,reports):
        name = "loop" if shared else "transformer"
        model = TrajectoryBEVReward(shared=shared).cuda().eval()
        model.load_state_dict(torch.load(directory/"reward.pt",weights_only=True,map_location="cpu"))
        predictions = []
        with torch.inference_mode():
            for start in range(0,len(ids),16):
                inputs = batch_input(args.data,tokens,poses,ids[start:start+16])
                predictions.append(forward(model,inputs).float().sigmoid().cpu().numpy())
                if (start//16+1)%16==0:
                    print(f"{name}: scored {min(start+16,len(ids))}/{len(ids)}",flush=True)
        del inputs
        predictions = np.concatenate(predictions)
        model_score = compose(torch.from_numpy(predictions)).numpy()
        predicted = model_score[:,left]-model_score[:,right]
        accuracy = float(((np.sign(target[comparable])*np.sign(predicted[comparable])+1)/2).mean())
        margin = report["guard"]["margin"]
        safety = report["guard"]["safety"]
        selections[name] = {"raw":chooser(predictions,0,None),
                            "guarded":chooser(predictions,math.inf if margin is None else margin,safety)}
        trials = json.loads((directory/"trials.json").read_text())
        parameters = sum(p.numel() for p in model.parameters())
        if name in probes:
            assert probes[name]["parameters"] == parameters
            benchmark_results = probes[name]
        else:
            inputs = batch_input(args.data,tokens,poses,ids[:16])
            benchmark_results = benchmark(model,inputs)
            del inputs
        output[name] = {"pairwise_accuracy":accuracy,"pairwise_count":int(comparable.sum()),
                        "parameters":parameters,
                        "guard":report["guard"],"selected":report["selected"]["best"],
                        "resources":benchmark_results,"recorded_training_trials":[
                            t.get("resources") for t in trials]}
        for mode,idx in selections[name].items():
            output[name][mode] = selection_report(truth,scores,fields,idx,drives)
        output[name]["guarded_minus_raw"] = compare(
            truth[row,selections[name]["guarded"]]-truth[row,selections[name]["raw"]],drives)
        del model
    output["loop_minus_transformer"] = {
        mode:compare(truth[row,selections["loop"][mode]]-truth[row,selections["transformer"][mode]],drives)
        for mode in ("raw","guarded")}
    (args.data/"results.json").write_text(json.dumps(output,indent=2,allow_nan=False))
    (args.data/"selections.json").write_text(json.dumps({
        token:{f"{name}_{mode}":int(pick[i]) for name,modes in selections.items()
               for mode,pick in modes.items()} for i,token in enumerate(tokens)},indent=2))
    print("Paired expanded evaluation complete",flush=True)


if __name__ == "__main__":
    main()
