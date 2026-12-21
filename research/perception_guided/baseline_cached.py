"""Score the original RL planner as the bounded validation cache is produced."""
import json,time
from pathlib import Path
import torch
from qwen_drive_guided.cache import ROOT,sha256
from qwen_drive_guided.train import load_base,write_json
from qwen_drive_guided.evaluation import evaluate,move
root=ROOT/'outputs/perception_guided/online_val'
run=ROOT/'outputs/perception_guided/run4'
out=run/'baseline_early';out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((root/'manifest.json').read_text())
protocol=json.loads((run/'preflight/preflight.json').read_text())['protocol']
if sha256(ROOT/'Qwen-Drive-1.0-4B/planner-rl/model.safetensors')!=protocol['planner_sha256']:raise ValueError('RL base changed')
base,config=load_base(ROOT/'Qwen-Drive-1.0-4B',torch.device('cuda:0'))
paths=[root/e['path'] for e in manifest['entries']]
count=0
def load(path):
    global count
    start=time.monotonic()
    while not path.exists():
        status=json.loads((run/'pipeline_status.json').read_text())
        if status.get('status')=='failed':raise RuntimeError('cache producer failed')
        if time.monotonic()-start>180:raise TimeoutError('cache producer stalled')
        time.sleep(.2)
    row=move(torch.load(path,map_location='cpu',weights_only=True),torch.device('cuda:0'))
    count+=1
    write_json(out/'progress.json',dict(scored_or_loaded=count,total=len(paths),token=row['token']))
    return row
result=evaluate(base,paths,config,torch.device('cuda:0'),protocol['candidates'],protocol['seed'],protocol['solver_steps'],row_loader=load)
result['timing_note']='Concurrent bounded-cache creation; definitive warmed latency benchmark runs separately.'
write_json(out/'baseline.json',result)
print(json.dumps({k:v for k,v in result.items() if k!='per_scene'}),flush=True)
