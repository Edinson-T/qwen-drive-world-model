"""Score the fixed NAVSIM baseline using the official v1.1 interp implementation."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from eval_navsim_candidate_gate import score_candidates
from oracle_reward import compare
from run_baseline import lines


def shard_score(work):
    records,cache=work
    return list(score_candidates(records,cache,num_candidates=1))


def main():
    source,out=map(Path,sys.argv[1:])
    index=json.loads((source/"cohort_index.json").read_text())
    base=[json.loads(line) for i in range(2) for line in lines(out/f"baseline_{i}.jsonl")]
    assert len(base)==len(index)==12146 and set(index)=={r["token"] for r in base}
    parts=[(base[i::16],source/"cohort_cache") for i in range(16)]
    with ProcessPoolExecutor(16) as pool:
        scored=[r for group in pool.map(shard_score,parts) for r in group]
    official={"no_at_fault_collisions":98.6,"drivable_area_compliance":98.2,
              "ego_progress":84.8,"time_to_collision_within_bound":95.9,"comfort":100.0,"score":90.7}
    legacy={r["token"]:r["metrics"]["qd_baseline"] for r in
            map(json.loads,lines(source/"official_selected_scores.jsonl"))}
    scores=[r["scores"][0] for r in scored]
    fields=tuple(scores[0])
    difference=np.array([r["scores"][0]["score"]-legacy[r["token"]]["score"] for r in scored])
    logs=np.array([index[r["token"]]["log"].rsplit("_",2)[0] for r in scored])
    metrics={f:float(np.mean([r[f] for r in scores])*100) for f in fields}
    report={"windows":len(scored),"drives":len(set(logs)),"baseline":metrics,"published":official,
            "delta_vs_published":{k:metrics[k]-v for k,v in official.items()},
            "numerical_reproduction_passed":round(metrics["score"],1)==official["score"],
            "paired_delta_vs_legacy":compare(difference*100,logs),
            "author_scene_file_available":False}
    with (out/"official_scores.jsonl").open("w") as destination:
        destination.writelines(json.dumps(r)+"\n" for r in scored)
    temporary=out/"baseline_results.partial"
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False))
    temporary.replace(out/"baseline_results.json")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
