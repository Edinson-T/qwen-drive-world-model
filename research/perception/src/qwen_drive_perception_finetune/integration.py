"""Opt-in camera-count routing; eight-camera inference keeps original branches."""
import copy
import torch
from torch import nn


class CameraRoutedBranch(nn.Module):
    def __init__(self, base, adapted):
        super().__init__()
        self.base=base
        self.adapted=adapted.float()
        self.reference=copy.deepcopy(base).float().requires_grad_(False)
        self.num_cameras=8

    def forward(self, x):
        if self.num_cameras==5:
            return self.base(x).float() + (self.adapted(x.float())-self.reference(x.float()))
        if self.num_cameras==8:
            return self.base(x)
        raise ValueError('Fine-tuning adapter supports exactly five or eight real cameras')


def attach_five_camera_branches(perception, checkpoint):
    """Call after loading original QD, before inference; returns routing hook.

    Do not save the wrapped model over the released checkpoint. The standalone
    adapter checkpoint is portable and preserves the original eight-camera path.
    """
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    head=perception.bev_modeling.head
    if isinstance(head.cls_branches[-1],CameraRoutedBranch):
        raise ValueError('Adapter already attached')
    wrappers=[]
    for key,branches in [('cls',head.cls_branches),('reg',head.reg_branches)]:
        base=branches[-1]
        adapted=copy.deepcopy(base)
        state={name[len(key)+1:]:value for name,value in ckpt['state_dict'].items() if name.startswith(key+'.')}
        adapted.load_state_dict(state,strict=True)
        branches[-1]=CameraRoutedBranch(base,adapted)
        wrappers.append(branches[-1])
    def route(module,inputs):
        cameras=inputs[0][0].shape[1]  # first multilevel feature: [B,N,C,H,W]
        if cameras not in (5,8): raise ValueError(f'Unsupported camera count: {cameras}')
        for wrapper in wrappers: wrapper.num_cameras=cameras
    return head.register_forward_pre_hook(route)
