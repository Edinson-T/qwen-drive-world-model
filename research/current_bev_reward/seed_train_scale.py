"""Link existing immutable OpenScene and QD cache entries into the larger pool."""
import json
import pickle
import sys
from pathlib import Path


def link(target, source):
    if source.is_file() and not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(source.resolve())


out, old, oracle, heldout = map(Path,sys.argv[1:])
cohort = json.loads((out/"cohort.json").read_text())
prior = json.loads((old/"cohort_index.json").read_text())
baseline = {}
for path in (old/"cohort_baseline.jsonl",):
    with path.open() as stream:
        baseline.update((row["token"],line) for line in stream if (row:=json.loads(line)))
tokens = []
for log, spec in sorted(cohort.items()):
    frames = pickle.loads((out/"cohort_metadata"/f"{log}.pkl").read_bytes())
    tokens.extend(frames[i]["token"] for i in spec["indices"])
    for frame in spec["frames"]:
        dst = out/"sensors"/frame
        for base in (oracle,heldout):
            link(dst,base/"sensors"/frame)
            if dst.exists():
                break
for token in set(tokens)&set(prior):
    record = prior[token]
    assert record["split"]=="train"
    link(out/"qd_latents"/f"{token}.npz",old/"qd_latents"/f"{token}.npz")
    source = Path(record["cache"])
    link(out/"cohort_cache"/source.relative_to(old.resolve()/"cohort_cache"),source)
assert len(tokens)==len(set(tokens))==10000
for shard in range(2):
    target = out/f"baseline_{shard}.jsonl"
    if not target.exists():
        target.write_text("".join(baseline[t] for t in tokens[shard::2] if t in baseline))
print(f"Reused {sum(t in baseline for t in tokens)} planning rows and frozen caches")
