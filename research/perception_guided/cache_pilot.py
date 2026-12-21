"""Cache ONLY 64 pilot training scenes and the validation set, within a disk budget."""
import argparse
import json
from pathlib import Path
import shutil
import time
import torch
from qwen_drive_guided.rows import FrozenRows
from qwen_drive_guided.cache import ROOT,cpu_tree

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--train-cache',type=Path,default=ROOT/'outputs/perception_guided/online_train')
p.add_argument('--val-cache',type=Path,default=ROOT/'outputs/perception_guided/online_val')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
roots=(a.train_cache,a.val_cache)
if shutil.disk_usage(roots[0]).free < 100*2**30: raise RuntimeError('bounded pilot cache requires 100 GiB free disk reserve')
f=FrozenRows(roots,ROOT/'Qwen-Drive-1.0-4B','cuda:1','cuda:0')
records=[];start=time.perf_counter()
for root,limit in zip(roots,(64,None)):
    entries=json.loads((root/'manifest.json').read_text())['entries']
    for e in entries[:limit]:
        path=root/e['path']
        if path.exists(): continue
        row=f(path)
        if row['bev_latent'].float().std()==0: raise RuntimeError('degenerate raw latent during cache preparation')
        # Remove build-time latency: cached validation must not pretend to time extraction.
        row.pop('_frozen_latency_ms',None)
        state=cpu_tree(row)
        temp=path.with_suffix('.tmp');torch.save(state,temp);temp.rename(path)
        records.append(dict(token=e['token'],split=row['split'],bytes=path.stat().st_size))
        if len(records)%10==0: print(f'cached {len(records)}/542, elapsed {time.perf_counter()-start:.1f}s',flush=True)
        a.output.write_text(json.dumps(dict(completed=len(records),elapsed_s=time.perf_counter()-start,records=records),indent=2))
print('Bounded pilot/validation caching complete',flush=True)
