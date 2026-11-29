"""Independent selected-checkpoint evaluation and exact same-query CV control."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import load_data
from .inference import BEVObjectWorldModel
from .train import evaluate
from ..object_metrics import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/bev_object_adapter'))
    p.add_argument('--device',default='cuda:0');args=p.parse_args();torch.set_num_threads(4)
    rows=load_data(args.root,args.device,splits={'development','holdout'})
    report={}
    for name in ('active_seed43','active_seed44'):
        path=args.root/'runs'/name
        training=json.loads((path/'metrics.json').read_text())
        api=BEVObjectWorldModel(path/'best.pt',args.device)
        results={}
        for split in ('development','holdout'):
            chosen=[r for r in rows if r['split']==split]
            metrics,predictions=evaluate(api.model,chosen,(api.threshold,),predictions=True)
            results[split]=metrics[str(api.threshold)]
            if split=='holdout':
                for pred in predictions:
                    np.savez_compressed(path/'predictions'/(pred['scene']+'.npz'),**pred)
        sample=api.predict(rows[0]['feature'],aligned=True)
        assert sample['boxes'].shape==(900,4,5) and sample['latent'].shape==(900,4,16)
        assert all(np.isfinite(v).all() for v in sample.values())
        results['inference_api']='Passed feature-only forward with 900 unfiltered queries and four future latent states'
        results['training_selection']=training
        atomic_json(path/'verified_metrics.json',results);report[name]=results
        del api
    selected=max(report,key=lambda n:report[n]['training_selection']['development_best'])
    atomic_json(args.root/'selected_checkpoint.json',dict(checkpoint=str(args.root/'runs'/selected/'best.pt'),
        run=selected,step=report[selected]['training_selection']['selected_step'],
        threshold=report[selected]['training_selection']['threshold'],selection='Training development metric only',
        data_contract='Camera-visible past; unknown current labels ignored; teacher/decoder share predicted query reference',
        status='Experimental. No demonstrated advantage over prior decoded-box route; not deployed to default QD.'))
    atomic_json(args.root/'verified_comparison.json',dict(selected=selected,runs=report))
    for name,r in report.items():print(name,r['holdout']['mean_iou'],r['holdout']['same_query_cv_mean_iou'],flush=True)

if __name__=='__main__':main()
