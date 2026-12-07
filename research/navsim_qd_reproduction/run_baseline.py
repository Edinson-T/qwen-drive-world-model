"""Run locked Qwen-Drive RL inference as original nuPlan logs become available."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def lines(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                yield line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    source,out = args.source,args.output
    repo = Path(__file__).resolve().parents[2]
    prepare = Path(__file__).with_name("prepare_scenes.py")
    index = json.loads((source/"cohort_index.json").read_text())
    shard = {token:i%2 for i,token in enumerate(index)}
    cohort = json.loads((source/"cohort.json").read_text())
    scene_files = [out/f"rolling_scenes_{i}.jsonl" for i in range(2)]
    predictions = [out/f"baseline_{i}.jsonl" for i in range(2)]
    successes = out/"completed_logs.json"
    audits = out/"batch_audits.json"
    totals = json.loads(audits.read_text()) if audits.exists() else {}
    finished = set(json.loads(successes.read_text())) if successes.exists() else set()
    while len(finished)<len(cohort):
        ready = [l for l in cohort if l not in finished and (out/"nuplan_test"/f"{l}.db").is_file()]
        count = sum(len(cohort[l]["indices"]) for l in ready)
        if count<250 and len(ready)+len(finished)<len(cohort):
            time.sleep(20)
            continue
        if not ready:
            raise ValueError("No matching log databases")
        ready_set = set(ready)
        ready_file = out/"batch_logs.json"
        ready_file.write_text(json.dumps(ready))
        batch = out/"batch_scenes.jsonl"
        with (out/"prepare.log").open("a") as log:
            subprocess.run([sys.executable,str(prepare),"--source",str(source),"--nuplan",str(out/"nuplan_test"),
                            "--output",str(batch),"--demo",str(repo/"data/demo/planning_scenes.jsonl"),
                            "--logs",str(ready_file)],cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
        for i,path in enumerate(scene_files):
            with path.open("w") as stream:
                stream.writelines(line for line in lines(batch)
                                  if shard[json.loads(line)["meta_info"]["token"]]==i)
        print(f"Starting batch of {count} windows across {len(ready)} logs",flush=True)
        procs = []
        for i,path in enumerate(scene_files):
            opts = ["--model","Qwen-Drive-1.0-4B","--planner","Qwen-Drive-1.0-4B/planner-rl",
                    "--scenes",str(path),"--image-root",str(source/"sensors"),"--mode","reasoning_planning",
                    "--num-workers","2","--num-samples","1","--seed","42","--output",str(predictions[i])]
            with (out/f"planner_{i}.log").open("a") as log:
                procs.append(subprocess.Popen([sys.executable,"scripts/run_planning.py",*opts],cwd=repo,
                                              env={**os.environ,"CUDA_VISIBLE_DEVICES":str(i)},
                                              stdout=log,stderr=subprocess.STDOUT))
        status = [proc.wait() for proc in procs]
        if any(status):
            raise RuntimeError(f"Planning failed on a shard: {status}")
        batch_tokens = {json.loads(line)["meta_info"]["token"] for line in lines(batch)}
        if batch_tokens!={t for t,row in index.items() if row["log"] in ready_set}:
            raise ValueError("Rolling batch is missing official tokens")
        predicted = [{json.loads(line)["token"] for line in lines(path)} for path in predictions]
        assert not predicted[0]&predicted[1] and batch_tokens <= predicted[0]|predicted[1]
        finished.update(ready)
        batch_report = json.loads(batch.with_name(batch.stem+"_audit.json").read_text())
        totals["max_lidar_grid_error_us"] = max(totals.get("max_lidar_grid_error_us",0),batch_report.pop("max_lidar_grid_error_us"))
        for key in batch_report:
            totals[key] = totals.get(key,0)+batch_report[key]
        audits.write_text(json.dumps(totals,indent=2))
        successes.write_text(json.dumps(sorted(finished)))
        print(f"Committed {len(finished)}/{len(cohort)} original logs",flush=True)

    for i, path in enumerate(predictions):
        tokens = [json.loads(line)["token"] for line in lines(path)]
        assert set(tokens)=={t for t,v in shard.items() if v==i} and len(tokens)==len(set(tokens))
    subprocess.run([sys.executable,str(Path(__file__).with_name("score_baseline.py")),str(source),str(out)],
                   cwd=repo,check=True)


if __name__=="__main__":
    main()
