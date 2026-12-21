"""Compare shared-prefill cache against the ORIGINAL native-BF16 VLM prefill."""
import json,gc
from pathlib import Path
import torch
from qwen_drive import QwenDriveForPlanning
from qwen_drive.benchmarks import read_scene_file
from qwen_drive_guided.cache import ROOT
model=QwenDriveForPlanning.from_pretrained(ROOT/'Qwen-Drive-1.0-4B',dtype=torch.bfloat16,attn_implementation='sdpa')
del model.planning_expert
model.to('cuda:0').eval().requires_grad_(False)
reports=[]
for name in ('online_train','online_val'):
    root=ROOT/'outputs/perception_guided'/name
    m=json.loads((root/'manifest.json').read_text())
    sample=next(read_scene_file(m['scenes'],image_root=m['image_root'],num_history_points=16,limit=1))
    row=torch.load(root/m['entries'][0]['path'],map_location='cpu',weights_only=True)
    inputs=model.processor(sample.scene,with_reasoning=False,device='cuda:0')
    native,anchor=model._prefill(inputs)
    errors=[float((actual.cpu().float()-cached.float()).abs().max())
            for actual_pair,cached_pair in zip(native,row['scene_cache']) for actual,cached in zip(actual_pair,cached_pair)]
    report=dict(split=m['split'],token=sample.token,cache_max_abs_error=max(errors),
                anchor_exact=torch.equal(anchor.cpu(),row['position_anchor']),mode='original native BF16, no autocast')
    reports.append(report);print(json.dumps(report),flush=True)
Path('research/perception_guided/results/original_prefill_parity.json').write_text(json.dumps(reports,indent=2))
if any(r['cache_max_abs_error']!=0 or not r['anchor_exact'] for r in reports):raise RuntimeError('shared prefill differs from original inference')
