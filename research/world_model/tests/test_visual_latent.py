import unittest
import torch
from qwen_drive_world_model.visual_latent.model import VisualLatentWM,FeatureCodec
from qwen_drive_world_model.visual_latent.export import roi_features

class VisualLatentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        self.codec=dict(mode='C',mean=torch.zeros(256),weight=torch.linalg.qr(torch.randn(256,128)).Q.T,scale=torch.ones(128))
    def test_geometry_readout_does_not_feed_predictor(self):
        model=VisualLatentWM(self.codec).eval();features=torch.randn(1,4,256,16,16)
        with torch.no_grad():
            before=model(features)
            for p in model.box_head.parameters():p.add_(torch.randn_like(p)*2)
            after=model(features)
        torch.testing.assert_close(before['future_latent'],after['future_latent'],rtol=0,atol=0)
        self.assertGreater(float((before['future']-after['future']).abs().sum()),0)
        self.assertEqual(before['history_latent'].shape,(1,192,4,128))
    def test_per_frame_evidence_and_visual_gradients(self):
        model=VisualLatentWM(self.codec).eval();feature=torch.randn(1,4,256,16,16)
        first=model(feature);changed=feature.clone();changed[:,0]+=2
        second=model(changed)
        # Reverse recurrent extraction keeps current token independent of older frames.
        torch.testing.assert_close(first['history_latent'][:,:,3],second['history_latent'][:,:,3],rtol=0,atol=0)
        self.assertGreater(float((first['history_latent'][:,:,0]-second['history_latent'][:,:,0]).abs().sum()),0)
        (first['future_latent']-torch.randn_like(first['future_latent'])).square().mean().backward()
        self.assertGreater(float(model.encoder.local_attention.in_proj_weight.grad.abs().sum()),0)
        self.assertGreater(float(model.wm.output.weight.grad.abs().sum()),0)
        self.assertEqual(list(model.encoder.codec.parameters()),[])
    def test_feature_ae_reconstructs_features_not_boxes(self):
        state=dict(self.codec,mode='B');codec=FeatureCodec(state);x=torch.randn(17,256)
        z=codec.encode(x);rec=codec.reconstruct(z)
        self.assertEqual(rec.shape,x.shape)
        torch.testing.assert_close(codec.encode(rec),z,atol=2e-6,rtol=2e-6)
    def test_teacher_roi_constant_field(self):
        feature=torch.ones(1,256,20,20)*3
        boxes=torch.tensor([[0.,0.,0.,4.,2.,1.,.7]])
        torch.testing.assert_close(roi_features(feature,boxes),torch.ones(1,256)*3)
if __name__=='__main__':unittest.main()
