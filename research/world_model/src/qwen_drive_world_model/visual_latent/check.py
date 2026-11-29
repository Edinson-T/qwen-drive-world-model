"""Real-cache GPU gradient and feature-only contract check, no saved training."""
import json,time
from pathlib import Path
import torch
from .model import VisualLatentWM
from .data import Dataset
from .train import losses
from ..object_metrics import atomic_json

def main():
    torch.set_num_threads(4);torch.manual_seed(43);root=Path('outputs/world_model/visual_latent')
    codec=dict(mode='C',mean=torch.zeros(256),weight=torch.linalg.qr(torch.randn(256,128)).Q.T,scale=torch.ones(128))
    entry=json.loads((root/'manifest.json').read_text())['entries'][0]
    data=Dataset(root,codec,'cuda:0',entries=[entry]);row=data.get(0);model=VisualLatentWM(codec).cuda()
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    out=model(row['feature'][None]);loss,terms=losses(model,out,row);loss.backward();torch.cuda.synchronize()
    gradients={name:float(p.grad.norm()) for name,p in model.named_parameters() if p.grad is not None and name in ('encoder.local_attention.in_proj_weight','wm.output.weight','presence.weight','box_head.2.weight')}
    assert len(gradients)==4 and all(v>0 for v in gradients.values())
    assert torch.isfinite(loss) and out['future_latent'].shape==(1,192,4,128)
    report=dict(loss=float(loss.detach()),terms=terms,gradients=gradients,shape=list(out['future_latent'].shape),forward_backward_ms=(time.perf_counter()-start)*1000,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,input='Only four historical BEV maps; teacher/GT exclusively loss inputs')
    atomic_json(root/'gpu_check.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
