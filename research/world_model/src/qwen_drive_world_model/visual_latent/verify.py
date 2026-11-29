"""Reload selected B/C checkpoints and reproduce cached predictions within FP32 GPU tolerance."""
import json
from pathlib import Path
import numpy as np
import torch
from .data import Dataset
from .model import VisualLatentWM
from ..object_metrics import atomic_json

@torch.inference_mode()
def main():
    torch.set_num_threads(4);root=Path('outputs/world_model/visual_latent');result={}
    entries=[e for e in json.loads((root/'manifest.json').read_text())['entries'] if e['split']=='holdout']
    for name in ('B_seed43','C_seed43','B_position_seed43','C_position_seed43'):
        saved=torch.load(root/'runs'/name/'best.pt',map_location='cpu',weights_only=True)
        model=VisualLatentWM(saved['codec']).cuda().eval();model.load_state_dict(saved['model'])
        data=Dataset(root,saved['codec'],entries=entries,spatial_teacher=saved.get('spatial_teacher',False));maximum=0.
        for i in range(len(entries)):
            row=data.get(i);out=model(row['feature'][None]);future=out['future'][0].cpu().numpy()
            with np.load(root/'runs'/name/'predictions'/(row['window']+'.npz')) as z:
                maximum=max(maximum,float(abs(z['future']-future).max()));np.testing.assert_allclose(future,z['future'],atol=1e-4,rtol=1e-4)
            assert out['future_latent'].shape==(1,192,4,128) and torch.isfinite(out['future_latent']).all()
        result[name]=dict(windows=len(entries),max_absolute_box_difference=maximum,passed=True,tolerance="FP32 GPU atol/rtol=1e-4")
        del model,data
    atomic_json(root/'verification.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
