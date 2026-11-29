"""Same single-window, warm GPU latency and allocated-memory benchmark."""
from pathlib import Path
import gc,time,json
import numpy as np
import torch
from .model import VisualLatentWM
from .data import Dataset
from ..bev_object_adapter.data import load_data
from ..bev_object_adapter.inference import BEVObjectWorldModel
from ..object_metrics import atomic_json

@torch.inference_mode()
def main():
    torch.set_num_threads(4);root=Path('outputs/world_model/visual_latent');results={}
    for name in ('A','B_seed43','C_seed43','B_position_seed43','C_position_seed43'):
        if name=='A':
            cpu=load_data(Path('outputs/world_model/bev_object_adapter'),load_features=True,splits={'holdout'})
            feature=cpu[0]['feature'][None].cuda();del cpu
            api=BEVObjectWorldModel('outputs/world_model/bev_object_adapter/runs/active_seed44/best.pt');model=api.model
        else:
            saved=torch.load(root/'runs'/name/'best.pt',map_location='cpu',weights_only=True)
            model=VisualLatentWM(saved['codec']).cuda().eval()
            model.load_state_dict(saved['model'])
            entries=[e for e in json.loads((root/'manifest.json').read_text())['entries'] if e['split']=='holdout'][:1]
            data=Dataset(root,saved['codec'],entries=entries,spatial_teacher=saved.get('spatial_teacher',False))
            row=data.get(0);feature=row['feature'][None];del data,row,saved
        for _ in range(10):model(feature)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
        for _ in range(30):
            start=time.perf_counter();output=model(feature);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
        results[name]=dict(latency_ms_median=float(np.median(times)),latency_ms_p95=float(np.quantile(times,.95)),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,input_shape=list(feature.shape))
        del output,model,feature
        if name=='A':del api
        gc.collect();torch.cuda.empty_cache()
    atomic_json(root/'benchmark.json',dict(results=results,scope='One identical held-out window; 10 warmups +30 timed forwards, batch1, no concurrent training; includes input/model/forward allocated memory, excludes image encoder and file loading. A100-grid vs B/C200-grid as trained.'))
    print(json.dumps(results),flush=True)
if __name__=='__main__':main()
