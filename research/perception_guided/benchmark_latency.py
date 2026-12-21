"""Measure complete original/proposed inference on eight matched validation scenes."""
import argparse,gc,json
from pathlib import Path
import torch
from qwen_drive_guided.cache import ROOT
from qwen_drive_guided.train import load_base,write_json
from qwen_drive_guided.model import GuidedConfig,GuidedPlanningExpert
from qwen_drive_guided.rows import FrozenRows
from qwen_drive_guided.evaluation import evaluate
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
root=ROOT/'outputs/perception_guided/online_val'
state=torch.load(a.checkpoint,map_location='cpu',weights_only=True);protocol=state['protocol']
base,config=load_base(ROOT/'Qwen-Drive-1.0-4B',torch.device('cuda:0'))
results={}
for name,bev in [('baseline',False),('proposed',True)]:
    loader=FrozenRows((root,),ROOT/'Qwen-Drive-1.0-4B','cuda:1','cuda:0',include_bev=bev)
    # Nonexistent virtual paths force online extraction, even when scoring caches exist.
    paths=[]
    for key,value in list(loader.rows.items())[:8]:
        virtual=key+'.latency-only';loader.rows[virtual]=value;paths.append(Path(virtual))
    expert=GuidedPlanningExpert(base,GuidedConfig(**protocol['config'])).to('cuda:0') if bev else base
    if bev: expert.load_trainable(state['trainable'])
    kwargs=dict(expert=expert,paths=paths,config=config,device=torch.device('cuda:0'),
                candidates=protocol['candidates'],seed=protocol['seed'],steps=protocol['solver_steps'],row_loader=loader)
    evaluate(**{**kwargs,'paths':paths[:1]})
    result=evaluate(**kwargs)
    results[name]=result;write_json(a.output/(name+'.json'),result)
    del kwargs,loader;gc.collect();torch.cuda.empty_cache()
write_json(a.output/'latency_comparison.json',dict(protocol=protocol,num_matched_scenes=8,results=results))
