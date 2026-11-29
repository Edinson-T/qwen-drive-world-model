"""Train-only covariance fit: visual linear AE B and no-AE teacher projection C."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ..object_metrics import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/world_model/visual_latent'));args=p.parse_args();torch.set_num_threads(4)
    rows=json.loads((args.root/'manifest.json').read_text())['frames'];total=torch.zeros(256,dtype=torch.float64);outer=torch.zeros(256,256,dtype=torch.float64);n=0
    for row in rows:
        if row['split']!='train':continue
        with np.load(args.root/'features'/(row['key']+'_targets.npz')) as z:roi=z['roi'];roi=roi[np.linalg.norm(roi.astype('float32'),axis=1)>1e-6];v=torch.from_numpy(np.concatenate((roi,z['spatial_sample']))).double()
        total+=v.sum(0);outer+=v.T@v;n+=len(v)
    mean=total/n;cov=outer/n-mean[:,None]*mean[None];eigen,axes=torch.linalg.eigh(cov)
    wb=axes[:,-128:].flip(1).T
    generator=torch.Generator().manual_seed(20261129);wc=torch.linalg.qr(torch.randn(256,128,generator=generator,dtype=torch.float64)).Q.T
    states={}
    for mode,weight in [('B',wb),('C',wc)]:
        scale=(torch.diag(weight@cov@weight.T).clamp_min(1e-4)).sqrt()
        states[mode]=dict(mode=mode,mean=mean.float(),weight=weight.float(),scale=scale.float())
    torch.save(states,args.root/'feature_codecs.pt')
    atomic_json(args.root/'feature_codec_fit.json',dict(train_vectors=n,dimension=128,B='Rank-128 PCA linear feature autoencoder, optimal squared reconstruction among linear rank-128 AEs; frozen after train-only covariance fit',
        C='Fixed orthonormal random projection, no trained encoder/decoder; train-only channel scale calibration',
        variance_retained_B=float(eigen[-128:].sum()/eigen.sum()),train_feature_reconstruction_mse_B=float(eigen[:-128].clamp_min(0).sum()/256),
        fairness='Same 128D, same predictive update budget and architecture; codec fitting is a single streaming covariance pass, not a WM-training sweep. B tests a linear AE, not all nonlinear AEs.'))
if __name__=='__main__':main()
