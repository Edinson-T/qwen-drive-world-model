import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import torch
from qwen_drive_world_model.visual_latent.model import VisualLatentWM
from qwen_drive_world_model.visual_latent.stages import encode_current,readout,stage_gate

class StageTests(unittest.TestCase):
    def test_stage_gate_rejects_missing_and_failed_upstream(self):
        import qwen_drive_world_model.visual_latent.stages as stages
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder,patch.object(stages,'OUT',Path(folder)):
            with self.assertRaises(RuntimeError):stage_gate(1)
            (Path(folder)/'stage1').mkdir();(Path(folder)/'stage1/gate.json').write_text('{"passed": false}')
            with self.assertRaises(RuntimeError):stage_gate(1)
    def test_duplicate_queries_do_not_imply_identity_switch(self):
        import numpy as np
        from qwen_drive_world_model.visual_latent.metrics import matching
        gt=np.array([[0.,0.,4.,2.,0.]])
        # Optimal matching swaps query index, but slot0 still covers the same object.
        current=np.array([[0.,0.,4.,2.,0.],[.1,0.,4.,2.,0.]])
        past=np.array([[.2,0.,4.,2.,0.],[0.,0.,4.,2.,0.]])
        a,_=matching(current,np.array([0,0]),gt,np.array([0]))
        b,_=matching(past,np.array([0,0]),gt,np.array([0]))
        self.assertNotEqual(int(a[0]),int(b[0]))
        self.assertLess(float(np.linalg.norm(past[a[0],:2]-gt[0,:2])),2.)

    def test_current_branch_equals_existing_encoder_and_never_calls_wm(self):
        torch.set_num_threads(2);torch.manual_seed(3)
        codec=dict(mode='B',mean=torch.zeros(256),weight=torch.linalg.qr(torch.randn(256,128)).Q.T,scale=torch.ones(128))
        model=VisualLatentWM(codec).eval();feature=torch.randn(1,4,256,200,200)
        with torch.no_grad():
            expected=model.encoder(feature)[:,:,3]
            with patch.object(model.wm,'forward',side_effect=AssertionError('WM is forbidden in stage1')):
                actual=encode_current(model,feature[:,3]);readout(model,actual)
        torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
        with self.assertRaises(ValueError):encode_current(model,feature[:,3,:,:100,:100])
if __name__=='__main__':unittest.main()
