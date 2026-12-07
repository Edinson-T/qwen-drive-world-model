"""Generate frozen QD trajectories for ready navtrain logs on two GPUs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_baseline import lines


def check_batch(path, index, logs):
    rows = [json.loads(line) for line in lines(path)]
    expected = {token for token,entry in index.items() if entry["log"] in logs}
    if len(rows)!=len(expected) or {row["token"] for row in rows}!=expected:
        raise ValueError(f"{path} lacks the exact frozen candidate-0 coverage")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--windows",type=int,default=10000)
    args = parser.parse_args()
    source,out = args.source,args.output
    repo = Path(__file__).resolve().parents[2]
    index = json.loads((source/"cohort_index.json").read_text())
    cohort = json.loads((source/"cohort.json").read_text())
    assert len(index)==args.windows
    jobs = out/"jobs"
    jobs.mkdir(exist_ok=True)
    folders = sorted(path.parent for path in jobs.glob("*/logs.json"))
    assigned = set()
    for folder in folders:
        logs = set(json.loads((folder/"logs.json").read_text()))
        assert logs <= set(cohort) and not assigned&logs
        assigned.update(logs)
        if (folder/"done").exists():
            check_batch(folder/"predictions.jsonl",index,logs)
    pending = [path for path in folders if not (path/"done").exists()]
    active = {}
    while len(assigned)<len(cohort) or active or pending:
        for i,(job,proc) in list(active.items()):
            status = proc.poll()
            if status is None:
                continue
            if status:
                raise RuntimeError(f"GPU {i} exited with code {status}; see {job/'planning.log'}")
            logs = set(json.loads((job/"logs.json").read_text()))
            rows = check_batch(job/"predictions.jsonl",index,logs)
            (job/"done").touch()
            del active[i]
            print(f"GPU {i} finished {job.name}: {len(rows)} windows",flush=True)
        for i in range(2):
            if i in active:
                continue
            if not pending:
                ready = []
                count = 0
                remaining = set(cohort)-assigned
                for name in sorted(remaining):
                    if (out/"nuplan"/f"{name}.db").is_file():
                        ready.append(name)
                        count += len(cohort[name]["indices"])
                        if count>=320:
                            break
                if count<240 and set(ready)!=remaining or not ready:
                    continue
                folder = jobs/f"{len(folders):03d}"
                folder.mkdir(exist_ok=True)
                (folder/"logs.json").write_text(json.dumps(ready))
                folders.append(folder)
                assigned.update(ready)
                pending.append(folder)
            job = pending.pop(0)
            scenes = job/"scenes.jsonl"
            if not scenes.exists():
                with (job/"prepare.log").open("a") as log:
                    subprocess.run([sys.executable,str(Path(__file__).with_name("prepare_scenes.py")),
                                    "--source",str(source),"--nuplan",str(out/"nuplan"),"--output",str(scenes),
                                    "--demo",str(repo/"data/demo/planning_scenes.jsonl"),
                                    "--logs",str(job/"logs.json")],cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
            prediction = job/"predictions.jsonl"
            opts = ["--model","Qwen-Drive-1.0-4B","--planner","Qwen-Drive-1.0-4B/planner-rl",
                    "--scenes",str(scenes),"--image-root",str(source/"sensors"),"--mode","reasoning_planning",
                    "--num-workers","2","--num-samples","1","--seed","42","--output",str(prediction)]
            with (job/"planning.log").open("a") as log:
                proc = subprocess.Popen([sys.executable,"scripts/run_planning.py",*opts],cwd=repo,
                                        env={**os.environ,"CUDA_VISIBLE_DEVICES":str(i)},
                                        stdout=log,stderr=subprocess.STDOUT)
            active[i] = (job,proc)
            print(f"GPU {i} started {job.name}",flush=True)
        if active or len(assigned)<len(cohort):
            time.sleep(8)

    tokens = set()
    scenes = out/"cohort_scenes.jsonl"
    baselines = [out/f"baseline_{i}.jsonl" for i in range(2)]
    with scenes.open("w") as merged,baselines[0].open("w") as left,baselines[1].open("w") as right:
        for i,job in enumerate(folders):
            logs = set(json.loads((job/"logs.json").read_text()))
            rows = check_batch(job/"predictions.jsonl",index,logs)
            group = {r["token"] for r in rows}
            assert not tokens&group
            tokens.update(group)
            merged.writelines(lines(job/"scenes.jsonl"))
            [left,right][i%2].writelines(lines(job/"predictions.jsonl"))
    assert tokens==set(index)
    print(f"Frozen inference complete for all {len(tokens)} training windows",flush=True)


if __name__=="__main__":
    main()
