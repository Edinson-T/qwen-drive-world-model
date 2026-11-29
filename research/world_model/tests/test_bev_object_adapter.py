import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from qwen_drive_world_model.bev_object_adapter.data import align_features
from qwen_drive_world_model.bev_object_adapter.model import VisualObjectWM
from qwen_drive_world_model.bev_object_adapter.train import loss_terms
from qwen_drive_world_model.object_latent_motion import ObjectBoxAutoencoder
from qwen_drive_world_model.transformer_latent_motion import TransformerConfig,TransformerLatentPredictor


class BEVAdapterTests(unittest.TestCase):
    def test_metric_alignment_identity_and_translation(self):
        feature=torch.zeros(1,1,11,11);feature[0,0,5,7]=1
        transform=torch.eye(4)[None]
        torch.testing.assert_close(align_features(feature,transform,5.5),feature,atol=1e-6,rtol=1e-6)
        transform[0,0,3]=1
        aligned=align_features(feature,transform,5.5)
        self.assertEqual(int(aligned.flatten().argmax()),5*11+6)

    def test_unknown_labeled_queries_are_not_background(self):
        from types import SimpleNamespace
        model=SimpleNamespace(queries=4,proposal_init=False,anchors=torch.tensor([[0.,0.],[10.,0.],[20.,0.],[30.,0.]]))
        current=torch.cat((model.anchors,torch.tensor([[4.,2.,0.]]).repeat(4,1)),1)
        logits=torch.randn(1,4,4,requires_grad=True)
        row=dict(current=torch.empty(0,5),query_visible=torch.ones(4,dtype=torch.bool),ignored_current=current,category=torch.empty(0,dtype=torch.long))
        loss,_=loss_terms(model,dict(current=current[None],category_logits=logits),[row],joint=False)
        loss.backward()
        self.assertEqual(float(loss.detach()),0.)
        self.assertEqual(float(logits.grad.abs().sum()),0.)

    def test_feature_only_queries_and_latent_alignment_gradients(self):
        torch.set_num_threads(2);torch.manual_seed(43)
        config=TransformerConfig(width=32,layers=1,dropout=0.)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path=Path(folder)/'source.pt'
            torch.save(dict(config=config.to_dict(),model=TransformerLatentPredictor(config).state_dict(),
                autoencoder=ObjectBoxAutoencoder().state_dict()),path)
            model=VisualObjectWM(path,queries=16,width=32).eval();model.wm.requires_grad_(False)
            feature=torch.randn(1,4,256,20,20)
            out=model(feature)
            self.assertEqual(out['future_latent'].shape,(1,16,4,16))
            self.assertEqual(out['future'].shape,(1,16,4,5))
            self.assertTrue(torch.isfinite(out['future']).all())
            gt=torch.tensor([[10.,0.,4.,2.,0.]])
            row=dict(current=gt,category=torch.tensor([0]),query_visible=torch.ones(16,dtype=torch.bool),
                ignored_current=torch.empty(0,5),history=gt[:,None].repeat(1,4,1),
                history_mask=torch.ones(1,4,dtype=torch.bool),future=gt[:,None].repeat(1,4,1),
                future_mask=torch.ones(1,4,dtype=torch.bool))
            captured=[]
            hook=model.ae.encoder.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
            loss,_=loss_terms(model,out,[row],joint=True)
            hook.remove()
            # Constant GT history relative to a different predicted query origin
            # must have a nonzero displacement; GT-relative-GT would be zero.
            self.assertGreater(float(captured[0][...,:2].abs().sum()),.1)
            loss.backward()
            self.assertGreater(float(model.visual_projection.weight.grad.abs().sum()),0.)
            self.assertGreater(float(model.latent_history.weight.grad.abs().sum()),0.)
            self.assertTrue(all(p.grad is None for p in model.ae.parameters()))
            self.assertTrue(all(p.grad is None for p in model.wm.parameters()))

if __name__=='__main__':unittest.main()
