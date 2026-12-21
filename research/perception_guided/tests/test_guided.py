import copy
import unittest
import torch
from qwen_drive.configuration_qwen_drive import PlanningExpertConfig
from qwen_drive.planning_expert import PlanningExpert
from qwen_drive_guided.model import GuidedPlanningExpert, GuidedConfig
from qwen_drive_guided.objective import sample_flow, flow_loss
from qwen_drive_guided.features import current_image_indices


class GuidedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        config = PlanningExpertConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8, layers_per_kv=1,
                time_embed_dim=8, partial_rotary_factor=1., mrope_section=(2,1,1))
        self.original = PlanningExpert(config, 5, 3, 3).eval()
        self.cfg = GuidedConfig(enabled=True, blocks=(0,1,2,3), bev_h=2, bev_w=3,
                                bev_channels=4, attention_heads=2)
        self.model = GuidedPlanningExpert(copy.deepcopy(self.original), self.cfg)
        self.history = torch.randn(1,2,3)
        self.vel = torch.randn(1,3,2)
        self.acc = torch.randn(1,3,2)
        self.nav = torch.tensor([0])
        self.ego = torch.randn(1,8)
        self.cache = [(torch.randn(1,7,1,8),torch.randn(1,7,1,8)) for _ in range(4)]
        self.anchor = torch.full((3,1),7)
        self.latent = torch.randn(1,6,4)
        self.target = torch.randn(1,5,3)

    def kwargs(self):
        return dict(scene_cache=self.cache, position_anchor=self.anchor, history=self.history,
                    history_velocity=self.vel, history_acceleration=self.acc, nav_command=self.nav,
                    ego_status=self.ego, noise=torch.randn(1,5,3), num_steps=10, min_one_minus_t=.1)

    def test_zero_gate_and_disabled_solver_exact(self):
        self.model.eval()
        kw = self.kwargs()
        expected = self.original.sample(**kw)
        actual = self.model.sample(**kw, bev_tokens=self.model.prepare_bev(self.latent))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        disabled = GuidedPlanningExpert(copy.deepcopy(self.original), GuidedConfig())
        torch.testing.assert_close(disabled.sample(**kw), expected, rtol=0, atol=0)
        self.assertFalse(any(p.requires_grad for p in disabled.parameters()))

    def test_gradients_freeze_and_checkpoint(self):
        m = self.model.train()
        frozen = {n:p.detach().clone() for n,p in m.named_parameters() if not p.requires_grad}
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        seen = set()
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            x,t,n = sample_flow(self.target)
            q = m.encode_history(self.history,self.nav,self.vel,self.acc)
            endpoint = m.predict_endpoint(x,t,q,self.cache,self.anchor,self.nav,self.ego,m.prepare_bev(self.latent))
            loss,_ = flow_loss(endpoint,self.target,x,t,n)
            loss.backward()
            for name,p in m.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    if p.grad.abs().sum() > 0: seen.add(name)
                else: self.assertIsNone(p.grad, name)
            opt.step()
        # Step 0: zero gates block BEV weight grads, zero B blocks LoRA A grads.
        # Subsequent real optimizer steps must unblock every trainable parameter.
        self.assertEqual(seen, {n for n,p in m.named_parameters() if p.requires_grad})
        for name,p in m.named_parameters():
            if name in frozen: torch.testing.assert_close(p,frozen[name],rtol=0,atol=0)

    def test_flow_equation_and_time(self):
        x,t,n = sample_flow(self.target, torch.Generator().manual_seed(123))
        loss,_ = flow_loss(self.target,self.target,x,t,n)
        self.assertLess(loss.item(), 1e-10)
        bad,_ = flow_loss(self.target+1,self.target,x,t,n)
        torch.testing.assert_close(bad, ((1-t)**-2).mean())
        self.assertTrue((t <= .9).all())

    def test_positions_and_current_frame_indices(self):
        self.assertEqual(current_image_indices(3,4), [3,7,11])
        xy = self.model.adapter.xy[0]
        self.assertLess(xy[0,0],xy[1,0])
        self.assertEqual(xy[0,1],xy[1,1])
        self.assertLess(xy[0,1],xy[3,1])
        with self.assertRaises(ValueError): self.model.prepare_bev(torch.randn(1,5,4))

    def test_fixed_draw_overfit_and_checkpoint_roundtrip(self):
        m = self.model.train()
        x,t,n = sample_flow(self.target, torch.Generator().manual_seed(43))
        q = m.encode_history(self.history,self.nav,self.vel,self.acc)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=.003)
        losses = []
        for _ in range(70):
            opt.zero_grad(set_to_none=True)
            pred = m.predict_endpoint(x,t,q,self.cache,self.anchor,self.nav,self.ego,m.prepare_bev(self.latent))
            loss,_ = flow_loss(pred,self.target,x,t,n)
            loss.backward(); opt.step(); losses.append(loss.item())
        self.assertLess(losses[-1], losses[0]*.6)
        clone = GuidedPlanningExpert(copy.deepcopy(self.original),self.cfg)
        clone.load_trainable(m.trainable_state_dict())
        m.eval(); clone.eval()
        kw = self.kwargs()
        torch.testing.assert_close(m.sample(**kw,bev_tokens=m.prepare_bev(self.latent)),
                                   clone.sample(**kw,bev_tokens=clone.prepare_bev(self.latent)),rtol=0,atol=0)



class ExtractionTest(unittest.TestCase):
    def test_one_prefill_view_major_current_indices_and_raw_latent(self):
        from types import SimpleNamespace
        from torch import nn
        from qwen_drive_perception.modeling_perception import QwenDrivePerception
        from qwen_drive_guided.features import extract_frozen
        class Merger(nn.Module):
            def __init__(self):
                super().__init__(); self.norm=nn.Identity()
            def forward(self,x): return x
        class VLM(nn.Module):
            def __init__(self):
                super().__init__(); self.model=nn.Module();self.calls=0
                self.model.visual=nn.Module();self.model.visual.merger=Merger()
                self.model.language_model=nn.Module();self.model.language_model.norm=nn.Identity()
            def forward(self,**kwargs):
                self.calls+=1
                assert kwargs['use_cache'] and kwargs['output_hidden_states']
                self.model.visual.merger(torch.arange(48.).reshape(48,1))
                return SimpleNamespace(hidden_states=[torch.arange(12.).reshape(1,12,1)],past_key_values='cache')
        class Holder(nn.Module):
            def __init__(self):
                super().__init__();self.vlm=VLM()
                self.config=SimpleNamespace(vlm_config=SimpleNamespace(image_token_id=99),image_patch_size=16)
            def _modality_ids(self,ids): return ids==99
            def _scene_cache(self,kv): return kv
            def _rope_positions(self,ids,grids): return torch.zeros(3,1,ids.shape[1],dtype=torch.long)
        class BEV(nn.Module):
            def __init__(self):
                super().__init__();self.dummy=nn.Parameter(torch.ones(()),requires_grad=False)
                self.view_trans=SimpleNamespace(frustum_range=[0,0,1.,896,512,60.],frustum_size=[16.,16.,.5])
            def forward(self,img_vit_feats,img_llm_feats,img_metas,latent_only):
                assert latent_only
                torch.testing.assert_close(img_llm_feats[:,0,0,0],torch.tensor([3.,7.,11.]))
                torch.testing.assert_close(img_vit_feats[:,0,0,0],torch.tensor([12.,28.,44.]))
                return dict(bev_embed=torch.ones(1,6,4))
        class Perception(nn.Module):
            def __init__(self):
                super().__init__();self.bev_modeling=BEV();self.config=SimpleNamespace(bev_h=2,bev_w=3,embed_dim=4)
            _premerge_grids=staticmethod(QwenDrivePerception._premerge_grids)
        h=Holder();p=Perception()
        inp=dict(input_ids=torch.full((1,12),99),pixel_values=torch.zeros(48,1),image_grid_thw=torch.tensor([[1,2,2]]*12))
        meta=dict(cam_order=['F','FL','FR'],img_shape=[(32,32)]*3)
        result=extract_frozen(h,p,inp,meta)
        self.assertEqual(h.vlm.calls,1)
        self.assertEqual(tuple(result['bev_latent'].shape),(1,6,4))
        self.assertEqual(result['scene_cache'],'cache')
        self.assertEqual(tuple(p.bev_modeling.view_trans._frustum.shape),(2,2,118,3))

class FrustumTest(unittest.TestCase):
    def test_actual_planning_resolution_geometry(self):
        from types import SimpleNamespace
        from qwen_drive_guided.features import configure_camera_frustum
        v=SimpleNamespace(frustum_range=[0,0,1.,896,512,60.],frustum_size=[16.,16.,.5])
        configure_camera_frustum(v,736,1280,torch.device('cpu'))
        self.assertEqual(tuple(v._frustum.shape),(80,46,118,3))
        self.assertEqual(v._frustum[-1,-1,0].tolist(),[1264.,720.,1.])
        self.assertEqual(v.frustum_range[2],1.)
        self.assertEqual(v.frustum_range[5],60.)

class CrossDeviceTransferTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2, 'requires two CUDA devices')
    def test_cross_device_features_are_exact(self):
        from qwen_drive_guided.evaluation import move
        x=torch.randn(4096,device='cuda:1',dtype=torch.bfloat16)
        result=move({'bev':x,'kv':[(x,x+1)]},torch.device('cuda:0'))
        self.assertTrue(torch.equal(x.cpu(),result['bev'].cpu()))
        self.assertTrue(torch.equal((x+1).cpu(),result['kv'][0][1].cpu()))

if __name__ == '__main__': unittest.main()
