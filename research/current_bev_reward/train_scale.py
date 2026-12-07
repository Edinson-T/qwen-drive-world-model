"""Fit three fixed Transformer RMs with a shared 10,000-window protocol."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model import TrajectoryBEVReward
from oracle_reward import compare
from plan_eval import drive, stable_order
from train import COMPONENTS, CONFIGS, chooser, compose, forecast, train_config

MODES = ("trajectory","gt","qd")
SAFETY = ("no_at_fault_collisions","drivable_area_compliance","time_to_collision_within_bound")
GT_CHANNELS = torch.arange(256)%5


def read_pool(root):
    with np.load(root/"pool.npz") as data:
        tokens = data["tokens"].tolist()
        drives = np.array([drive(log) for log in data["segments"]])
        fields = data["fields"].tolist()
        scores = data["scores"]
        poses = data["poses"]
    assert len(tokens)==len(set(tokens))
    assert scores.shape==(len(tokens),16,len(fields)) and poses.shape==(len(tokens),16,8,3)
    label = scores[..., [fields.index(k) for k in COMPONENTS]]
    total = scores[..., fields.index("score")]
    torch.testing.assert_close(compose(torch.from_numpy(label)),torch.from_numpy(total),rtol=0,atol=1e-6)
    return tokens,drives,fields,scores,torch.from_numpy(poses),label,total


def load_field(root, token, mode):
    if mode=="gt":
        frame = np.load(root/"gt_bev"/f"{token}.npy")
        assert frame.shape==(5,64,64) and frame.dtype==np.uint8
        return frame
    with np.load(root/"qd_latents"/f"{token}.npz") as source:
        frame = source["bev_embed"]
    if frame.shape!=(256,64,64) or not np.isfinite(frame).all() or not frame.any():
        raise ValueError(f"{token} has an invalid frozen QD BEV")
    return frame


def feature_batch(mode, field, count, device):
    if mode=="trajectory":
        return torch.zeros((1,256,64,64),device=device,dtype=torch.float16).expand(count,-1,-1,-1)
    if mode=="gt":
        return field.index_select(1,GT_CHANNELS.to(device)).to(torch.float16)
    return field


class FeatureCache:
    def __init__(self, mode, root, tokens, device):
        self.mode = mode
        self.device = device
        self.data = None
        if mode!="trajectory":
            channels, dtype = (5,torch.uint8) if mode=="gt" else (256,torch.float16)
            self.data = torch.empty((len(tokens),channels,64,64),device=device,dtype=dtype)
            for i,token in enumerate(tokens):
                self.data[i].copy_(torch.from_numpy(load_field(root,token,mode)))
                if (i+1)%1000==0:
                    print(f"{mode}: loaded {i+1}/{len(tokens)}",flush=True)

    def __getitem__(self, ids):
        field = self.data[ids] if self.data is not None else None
        return feature_batch(self.mode,field,len(ids),self.device)


def calibrate(predictions, labels, drives):
    rules = []
    row = np.arange(len(labels))
    for threshold in (float("inf"),.08,.04,.02,.01,0.):
        for safety in (.02,.05,None):
            picks = chooser(predictions,threshold,safety)
            cmp = compare(labels[row,picks]-labels[:,0],drives)
            rules.append((threshold,safety,cmp,int((picks!=0).sum())))
    threshold,safety,calibration,switches = max(rules,key=lambda r:r[2]["ci_95"][0])
    return {"margin":float(threshold) if np.isfinite(threshold) else None,"safety":safety,
            "calibration_delta":calibration,"calibration_switches":switches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--mode",choices=MODES,action="append")
    args = parser.parse_args()
    root = args.data
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    tokens,drives,fields,scores,poses,label,total = read_pool(root)
    assert len(tokens)==10000
    dev = root.parent/"navsim_rm_expanded_eval"
    dev_logs = json.loads((dev/"cohort.json").read_text())
    assert not {drive(log) for log in dev_logs}&set(drives)
    earlier = json.loads((root.parent/"navsim_cross_attention_reward/results.json").read_text())
    old_fit = {drive(log) for log in earlier["fit_logs"]}
    tune = {drive(log) for log in earlier["tune_logs"]}
    calibration = {drive(log) for log in earlier["calibration_logs"]}
    assert not tune & calibration and (tune|calibration) <= set(drives)
    new_drives = stable_order(set(drives)-old_fit-tune-calibration)
    tune.update(new_drives[:8-len(tune)])
    calibration.update(stable_order(set(new_drives)-tune)[:8-len(calibration)])
    assert len(tune)==len(calibration)==8
    split = {"tune":stable_order(tune),"calibration":stable_order(calibration),
             "fit":stable_order(set(drives)-tune-calibration)}
    ids = {part:np.flatnonzero(np.isin(drives,logs)) for part,logs in split.items()}
    y = torch.as_tensor(label,device="cuda",dtype=torch.float32)
    total_gpu = torch.as_tensor(total,device="cuda",dtype=torch.float32)
    poses = poses.cuda()
    options = SimpleNamespace(shared=False,epochs=10,batch=16)
    disagreements = np.ptp(scores[..., [fields.index(k) for k in SAFETY]],axis=1)>1e-8
    split_report = {part:{"windows":len(idx),"drives":split[part],
                         "safety_disagreement_windows":int(disagreements[idx].any(axis=1).sum()),
                         "safety_components":dict(zip(SAFETY,disagreements[idx].sum(axis=0).tolist()))}
                    for part,idx in ids.items()}
    print(json.dumps({p:{**v,"drives":len(v["drives"])} for p,v in split_report.items()}),flush=True)
    (root/"training_split.json").write_text(json.dumps(split_report,indent=2))
    answer = {}
    for mode in args.mode or MODES:
        folder = root/mode
        saved = folder/"results.json"
        if saved.exists():
            answer[mode] = json.loads(saved.read_text())
            continue
        folder.mkdir(exist_ok=True)
        bev = FeatureCache(mode,root,tokens,poses.device)
        trials = []
        for i,config in enumerate(CONFIGS):
            path = folder/f"trial_{i}.pt"
            best,curve,resources = train_config(config,options,poses,bev,y,total_gpu,ids["fit"],ids["tune"],path)
            trials.append({"config":config,"best":best,"curve":curve,"resources":resources,"path":path.name})
        chosen = max(trials,key=lambda t:t["best"]["validation_pdms"])
        model = TrajectoryBEVReward().cuda()
        model.load_state_dict(torch.load(folder/chosen["path"],weights_only=True))
        val = ids["calibration"]
        pred = forecast(model,poses,bev,val,options.batch)
        guard = calibrate(pred,total[val],drives[val])
        report = {"trials":trials,"selected":chosen,"guard":guard,"split":split_report}
        torch.save(model.state_dict(),folder/"reward.pt")
        saved.write_text(json.dumps(report,indent=2,allow_nan=False))
        answer[mode] = report
        del bev,model
        torch.cuda.empty_cache()
    if set(answer)==set(MODES):
        (root/"LOCKED.json").write_text(json.dumps(answer,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
