"""Visual object-query adapter with a Motion-pretrained future-latent Transformer."""
import torch
from torch import nn
import torch.nn.functional as F
from ..object_latent_motion import ObjectBoxAutoencoder,decode_prediction
from ..instance_motion_model import history_features,decoded_boxes
from ..transformer_latent_motion import TransformerConfig,TransformerLatentPredictor,HORIZONS
from .data import anchors


class VisualObjectWM(nn.Module):
    def __init__(self,checkpoint,queries=64,width=128,proposal_init=False):
        super().__init__();saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.ae=ObjectBoxAutoencoder(saved['config']['latent_dim']).requires_grad_(False)
        self.ae.load_state_dict(saved['autoencoder']);self.wm=TransformerLatentPredictor(TransformerConfig(**saved['config']))
        self.wm.load_state_dict(saved['model']);self.wm.presence_head.requires_grad_(False)
        self.proposal_init=proposal_init
        if proposal_init:
            from .proposals import PretrainedQueries
            self.extractor=PretrainedQueries();queries=900
            self.native_projection=nn.Linear(256,width)
        self.queries=queries;self.width=width
        self.register_buffer('anchors',torch.zeros(queries,2) if proposal_init else torch.tensor(anchors(queries)))
        self.visual_projection=nn.Conv2d(256,width,1)
        self.position=nn.Sequential(nn.Linear(3,width),nn.GELU(),nn.Linear(width,width))
        self.query=nn.Parameter(torch.randn(queries,width)*.02)
        self.query_position=nn.Linear(2,width)
        self.memory_norm=nn.LayerNorm(width)
        self.layers=nn.ModuleList([nn.TransformerDecoderLayer(width,4,width*4,.1,batch_first=True,norm_first=True) for _ in range(2)])
        self.local_projection=nn.Linear(9*256,width)
        self.center=nn.Linear(width,2);self.dimensions=nn.Linear(width,2);self.angle=nn.Linear(width,2)
        self.category=nn.Linear(width,4);self.latent_history=nn.Linear(width,64);self.history_valid=nn.Linear(width,4)
        for module in (self.center,self.dimensions,self.angle,self.latent_history):
            nn.init.zeros_(module.weight);nn.init.zeros_(module.bias)
        nn.init.constant_(self.category.bias,0.)
        if proposal_init:nn.init.zeros_(self.category.weight)
        else:self.category.bias.data[3]=2.
        nn.init.constant_(self.history_valid.bias,2.)
        neutral=self.ae.encoder(torch.tensor([[0.,0.,0.,1.,0.,0.]])).detach()[0]
        self.register_buffer('neutral',neutral)
        self.register_buffer('local_offsets',torch.tensor([(x,y) for x in (-2.,0.,2.) for y in (-2.,0.,2.)]))

    def forward(self,feature):
        # Only four historical BEV feature maps enter this method.
        b,t,c,h,w=feature.shape
        coarse=F.adaptive_avg_pool2d(feature.float().reshape(b*t,c,h,w),(20,20))
        visual=self.visual_projection(coarse).flatten(2).transpose(1,2).reshape(b,t*400,self.width)
        coord=(torch.arange(20,device=feature.device)+.5)/20*2-1
        yy,xx=torch.meshgrid(coord,coord,indexing='ij')
        positions=torch.stack((xx,yy,torch.zeros_like(xx)),-1)[None].repeat(4,1,1,1)
        positions[...,2]=positions.new_tensor([-1.5,-1.,-.5,0.])[:,None,None]/5
        memory=self.memory_norm(visual+self.position(positions.reshape(1600,3))[None])
        if self.proposal_init:
            native,current_reference,cls_reference,xyz=self.extractor(feature[:,-1])
            base_xy=current_reference[...,:2]
            q=self.native_projection(native)+self.query_position(base_xy/60)
        else:
            base_xy=self.anchors[None].expand(b,-1,-1)
            q=self.query[None].expand(b,-1,-1)+self.query_position(base_xy/60)
        for layer in self.layers:
            xy=base_xy+(4. if self.proposal_init else 12.)*self.center(q).tanh()
            sample=(xy[:,:,None]+self.local_offsets[None,None])/51.2
            fine=F.grid_sample(feature[:,-1].float(),sample.reshape(b,self.queries*9,1,2),align_corners=False)
            fine=fine.squeeze(-1).transpose(1,2).reshape(b,self.queries,9*256)
            q=layer(q+self.local_projection(fine),memory)
        xy=base_xy+(4. if self.proposal_init else 12.)*self.center(q).tanh()
        sizes=(current_reference[...,2:4] if self.proposal_init else q.new_tensor([4.,2.]))*((.5 if self.proposal_init else 2)*self.dimensions(q).tanh()).exp()
        angle=self.angle(q);yaw=torch.atan2(angle[...,0],1+angle[...,1])
        if self.proposal_init:yaw=yaw+current_reference[...,4]
        current=torch.cat((xy,sizes,yaw[...,None]),-1).reshape(-1,5)
        history_latent=self.neutral+self.latent_history(q).reshape(-1,4,16)
        history=self.ae.decoder(history_latent)
        reference=current[:,None].expand(-1,4,-1)
        boxes=decode_prediction(history.reshape(-1,6),reference.reshape(-1,5),None).reshape(-1,4,5)
        # Keep the explicit current reference coherent with Motion's convention.
        boxes=torch.cat((boxes[:,:3],current[:,None]),1)
        cls=self.category(q)
        if self.proposal_init:cls=cls+cls_reference
        category=cls[...,:3].argmax(-1).reshape(-1)
        valid_logits=self.history_valid(q).reshape(-1,4);mask=(valid_logits>0).clone();mask[:,-1]=True
        motion,bases,_,_=history_features(boxes,mask,category)
        prior=torch.cat((bases[:,0]/current[:,2:4].clamp_min(1.),torch.zeros_like(current[:,:1]),
                         torch.ones_like(current[:,:1]),torch.zeros_like(current[:,:2])),-1)
        prior=prior[:,None].expand(-1,4,-1).clone()
        prior=torch.cat((prior[...,:2]*prior.new_tensor(HORIZONS)[None,:,None],prior[...,2:]),-1)
        encoded_prior=self.ae.encoder(prior)
        future_latent,presence=self.wm(history_latent,mask,motion[:,28:],encoded_prior)
        future_state=self.ae.decoder(future_latent)
        future=decode_prediction(future_state.reshape(-1,6),reference.reshape(-1,5),None).reshape(b,self.queries,4,5)
        result=dict(current=current.reshape(b,self.queries,5),category_logits=cls,
            history_latent=history_latent.reshape(b,self.queries,4,16),history_boxes=boxes.reshape(b,self.queries,4,5),
            history_valid=valid_logits.reshape(b,self.queries,4),future_latent=future_latent.reshape(b,self.queries,4,16),
            future=future,future_presence=presence.reshape(b,self.queries,4))
        result['history_cv']=torch.stack([decoded_boxes(current,bases[:,0]*t,torch.zeros_like(current[:,0]),torch.zeros_like(current[:,2:4])) for t in HORIZONS],1).reshape(b,self.queries,4,5)
        if self.proposal_init:result['reference_xyz']=xyz
        return result
