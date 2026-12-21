"""Evaluate only Original QD-RL vs Proposed on the exact same validation caches."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .cache import ROOT,sha256
from .model import GuidedConfig,GuidedPlanningExpert
from .train import load_base,write_json
from .evaluation import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val-cache',required=True,type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--model',type=Path,default=ROOT/'Qwen-Drive-1.0-4B')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--feature-device',default='cuda:1')
    a=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable: comparison NOT started')
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()): raise FileExistsError('comparison output must be empty')
    manifest=json.loads((a.val_cache/'manifest.json').read_text())
    if manifest['split']!='val' or manifest['dataset']!='Waymo Open Dataset E2E': raise ValueError('only E2E validation accepted')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    protocol=saved['protocol']
    code_hash=__import__('hashlib').sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    if code_hash!=protocol['implementation_sha256']: raise ValueError('experiment source changed since training')
    if sha256(a.val_cache/'manifest.json')!=protocol['val_manifest_sha256']: raise ValueError('validation cache changed')
    if sha256(a.model/'planner-rl/model.safetensors')!=protocol['planner_sha256']: raise ValueError('RL checkpoint changed')
    if sha256(a.model/'config.json')!=protocol['model_config_sha256']: raise ValueError('model configuration changed')
    device=torch.device(a.device)
    loader=None
    if manifest.get('cache_mode')=='online':
        from .rows import FrozenRows
        loader=FrozenRows((a.val_cache,),a.model,a.feature_device,device,include_bev=False)
    base,config=load_base(a.model,device)
    paths=[a.val_cache/e['path'] for e in manifest['entries']]
    kwargs=dict(paths=paths,config=config,device=device,candidates=protocol['candidates'],seed=protocol['seed'],steps=protocol['solver_steps'],row_loader=loader)
    # Warm up the same first scene, then time each complete validation pass.
    evaluate(base,**{**kwargs,'paths':paths[:1]})
    baseline=evaluate(base,**kwargs)
    write_json(a.output/'baseline.json',baseline)
    if loader is not None:
        import gc
        kwargs.pop('row_loader')
        del loader
        gc.collect(); torch.cuda.empty_cache()
        loader=FrozenRows((a.val_cache,),a.model,a.feature_device,device,include_bev=True)
        kwargs['row_loader']=loader
    proposed=GuidedPlanningExpert(base,GuidedConfig(**protocol['config'])).to(device)
    proposed.load_trainable(saved['trainable'])
    evaluate(proposed,**{**kwargs,'paths':paths[:1]})
    result=evaluate(proposed,**kwargs)
    write_json(a.output/'proposed.json',result)
    diffs=np.asarray([r['RFS']-b['RFS'] for b,r in zip(baseline['per_scene'],result['per_scene'])])
    write_json(a.output/'comparison.json',dict(protocol=protocol,checkpoint_sha256=sha256(a.checkpoint),
               RFS_delta=float(diffs.mean()),num_paired_scenes=len(diffs),
               note='Validation used for checkpoint selection; this is not an untouched test result. See latency_scope: online includes frozen extraction, offline reports planner only.'))

if __name__=='__main__':main()
