"""Reuse pretrained QD query extraction without top-k filtering or tracking."""
import copy
import torch
from torch import nn
from qwen_drive_perception import QwenDrivePerception
from qwen_drive_perception.layers import inverse_sigmoid


class PretrainedQueries(nn.Module):
    def __init__(self,perception='Qwen-Drive-1.0-4B/perception',adapter='outputs/perception_finetune/data_scale_64/steps4000/best.pt'):
        super().__init__()
        holder=QwenDrivePerception.from_pretrained(perception,dtype=torch.bfloat16)
        head=holder.bev_modeling.head
        self.decoder=copy.deepcopy(head.transformer.decoder)
        self.query_embedding=copy.deepcopy(head.query_embedding)
        self.reference_points=copy.deepcopy(head.transformer.reference_points)
        self.reg=copy.deepcopy(head.reg_branches);self.cls=copy.deepcopy(head.cls_branches[-1])
        state=torch.load(adapter,map_location='cpu',weights_only=False)['state_dict']
        self.cls.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith('cls.')})
        self.reg[-1].load_state_dict({k[4:]:v for k,v in state.items() if k.startswith('reg.')})
        self.requires_grad_(False);self.eval()

    @torch.no_grad()
    def forward(self,feature):
        self.eval();b,c,h,w=feature.shape
        feature=feature.to(dtype=self.query_embedding.weight.dtype)
        position,query=self.query_embedding.weight.split(256,-1)
        position=position[None].expand(b,-1,-1);query=query[None].expand(b,-1,-1)
        reference=self.reference_points(position).sigmoid()
        states,references=self.decoder(query=query.transpose(0,1),key=None,
            value=feature.flatten(2).permute(2,0,1),query_pos=position.transpose(0,1),
            reference_points=reference,reg_branches=self.reg,cls_branches=None,
            spatial_shapes=torch.tensor([[h,w]],device=feature.device),
            level_start_index=torch.zeros(1,dtype=torch.long,device=feature.device))
        queries=states[-1].transpose(0,1)
        previous=references[-2] if len(references)>1 else reference
        prediction=self.reg[-1](queries);previous=inverse_sigmoid(previous)
        xy=(prediction[...,:2]+previous[...,:2]).sigmoid()*102.4-51.2
        z=(prediction[...,4]+previous[...,2]).sigmoid()*10.4-5.
        size=prediction[...,2:4].exp().clamp(.2,30.)
        yaw=torch.atan2(prediction[...,6],prediction[...,7])
        current=torch.cat((xy,size,yaw[...,None]),-1)
        raw=self.cls(queries)
        # All 900 queries survive. These logits initialize object confidence;
        # no detector top-k, score threshold, NMS or hand tracking is invoked.
        cls=torch.cat((raw[...,[0,4,2]],torch.zeros_like(raw[...,:1])),-1)
        return queries.float(),current.float(),cls.float(),torch.cat((xy,z[...,None]),-1).float()
