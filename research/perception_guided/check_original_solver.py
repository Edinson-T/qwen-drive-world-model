"""Verify actual original native-BF16 solver vs zero-gated proposed autocast solver."""
import json,torch
from pathlib import Path
from qwen_drive_guided.cache import ROOT
from qwen_drive_guided.train import load_base
from qwen_drive_guided.model import GuidedPlanningExpert,GuidedConfig
from qwen_drive_guided.evaluation import move,sample_kwargs
root=ROOT/'outputs/perception_guided/online_val'
m=json.loads((root/'manifest.json').read_text())
row=move(torch.load(root/m['entries'][0]['path'],map_location='cpu',weights_only=True),torch.device('cuda:0'))
base,config=load_base(ROOT/'Qwen-Drive-1.0-4B',torch.device('cuda:0'))
scale=torch.tensor(config.trajectory_scale,device='cuda:0')
kw=sample_kwargs(row,scale,config,16,42,10)
with torch.no_grad(): native=base.sample(**kw)
guided=GuidedPlanningExpert(base,GuidedConfig(enabled=True)).to('cuda:0').eval()
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    proposed=guided.sample(**kw,bev_tokens=guided.prepare_bev(row['bev_latent']))
report=dict(token=row['token'],candidates=16,solver_steps=10,seed=42,original_mode='native BF16 without autocast',
            proposed_mode='BF16 autocast with zero gates and zero LoRA B',max_abs_error=float((native-proposed).abs().max()))
(ROOT/'research/perception_guided/results/original_solver_parity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if report['max_abs_error']!=0:raise RuntimeError('native original solver differs from zero-gated proposed')
