"""Verify pretrained-query initialization on a real cached BEV, without labels."""
from pathlib import Path
import json
import numpy as np
import torch
from .model import VisualObjectWM


def main():
    torch.set_num_threads(4);root=Path('outputs/world_model/bev_object_adapter')
    entry=json.loads((root/'source/manifest.json').read_text())['entries'][0]
    arrays=[]
    for i in (0,5,10,15):
        with np.load(root/'features'/(entry['history'][i]['key']+'.npz')) as z:arrays.append(z['feature'])
    model=VisualObjectWM('outputs/world_model/transformer_latent_multi_horizon/best.pt',proposal_init=True).cuda().eval()
    with torch.inference_mode():out=model(torch.as_tensor(np.stack(arrays)[None],device='cuda'))
    assert out['future'].shape==(1,900,4,5)
    assert all(torch.isfinite(v).all() for v in out.values())
    print('Native BEV query initialization passed: 900 unfiltered queries, four future latent times')

if __name__=='__main__':main()
