import unittest
import numpy as np
import torch
from torch import nn
from qwen_drive_perception_finetune.data import visibility,C,box_from_fields
from qwen_drive_perception_finetune.integration import CameraRoutedBranch
from qwen_drive_perception_finetune.train import Branches,target_encoding,supervised


class Tests(unittest.TestCase):
    def test_waymo_dimensions_match_qd_heading_axis(self):
        box={1:10.,2:0.,3:1.,4:2.,5:5.,6:1.5,7:0.}
        converted=box_from_fields(box)
        from qwen_drive_perception.geometry import box_corners
        corners=box_corners(np.array([converted]))[0]
        np.testing.assert_allclose(np.ptp(corners[:,:2],axis=0),[5.,2.])
        np.testing.assert_allclose(corners[:,:2].mean(axis=0),[10.,0.])

    def test_optical_and_visibility(self):
        # Identity Waymo camera: vehicle forward projects to the optical center.
        K=np.array([[100,0,50],[0,100,40],[0,0,1.]])
        P=K@np.column_stack((C,np.zeros(3)))
        points=np.array([[10,0,0],[-10,0,0],[10,30,0],[10,0,20]])
        np.testing.assert_array_equal(visibility(points,[P],[(80,100)]),[1,0,0,0])
        mask=np.ones((80,100),bool); mask[40,50]=False
        self.assertFalse(visibility(points[:1],[P],[(80,100)],[mask])[0])

    def test_routing_eight_is_exact_and_has_no_adapted_gradient(self):
        base=nn.Linear(4,3); adapted=nn.Linear(4,3)
        route=CameraRoutedBranch(base,adapted); x=torch.randn(12,4)
        torch.testing.assert_close(route(x),base(x),rtol=0,atol=0)
        route(x).sum().backward()
        self.assertIsNone(adapted.weight.grad)
        route.num_cameras=5
        torch.testing.assert_close(route(x),adapted(x),rtol=1e-5,atol=1e-6)

    def test_zero_update_is_identity_and_trainable(self):
        original=dict(cls=nn.Linear(4,7),reg=nn.Linear(4,10),pc_range=[-51.2,-51.2,-5,51.2,51.2,5.4])
        model=Branches(original)
        q=torch.randn(12,4)
        s=dict(query=q,cls=torch.randn(12,7),box=torch.randn(12,10),reg=torch.randn(12,10),
               initial_cls=model.cls(q).detach(),initial_reg=model.reg(q).detach())
        cls,box=model(s)
        torch.testing.assert_close(cls,s['cls'],atol=2e-7,rtol=1e-6)
        torch.testing.assert_close(box,s['box'],atol=2e-6,rtol=1e-6)
        (cls.square().mean()+box.square().mean()).backward()
        self.assertGreater(float(model.reg.weight.grad.abs().sum()),0.)

    def test_target_axes_and_dimensions(self):
        gt=torch.tensor([[2.,3.,4.,5.,6.,7.,0.]])
        encoded=target_encoding(gt)[0]
        torch.testing.assert_close(encoded,torch.tensor([2.,3.,np.log(5),np.log(6),4.,np.log(7),0.,1.],dtype=torch.float32))

    def test_supervision_mask_ignores_unseen_queries(self):
        cls=torch.zeros(3,7,requires_grad=True)
        box=torch.zeros(3,10,requires_grad=True)
        gt=torch.tensor([[0.,0.,0.,1.,1.,1.,0.]])
        sample=dict(boxes=gt,positive=torch.tensor([True]),labels=torch.tensor([0]),query_visible=torch.tensor([True,True,False]))
        loss,_=supervised(cls,box,sample); loss.backward()
        self.assertEqual(float(cls.grad[2].abs().sum()),0.)
        self.assertEqual(float(box.grad[2].abs().sum()),0.)
        self.assertGreater(float(cls.grad[:2].abs().sum()),0.)

if __name__=='__main__': unittest.main()
