"""Per-frame object attention and pure visual-latent causal forecasting.

No box head, geometry AE, manual velocity or kinematic prior feeds the WM.
"""
import torch
from torch import nn
import torch.nn.functional as F

class FeatureCodec(nn.Module):
    """Fixed teacher: rank-128 linear feature AE (B) or random projection (C)."""
    def __init__(self,state):
        super().__init__()
        for key in ('mean','weight','scale'):self.register_buffer(key,state[key].float())
        self.mode=state['mode']
    def encode(self,x):return F.linear(x.float()-self.mean,self.weight)/self.scale
    def reconstruct(self,z):
        if self.mode!='B':raise RuntimeError('C has no feature autoencoder/decoder')
        return (z*self.scale)@self.weight+self.mean

class TemporalObjectEncoder(nn.Module):
    def __init__(self,codec,width=128,queries=192):
        super().__init__();self.codec=FeatureCodec(codec);self.width=width;self.queries=queries
        x,y=torch.meshgrid(torch.linspace(-48,48,16),torch.linspace(-28,28,12),indexing='ij')
        self.register_buffer('anchors',torch.stack((x.flatten(),y.flatten()),-1))
        if queries!=192:raise ValueError('Protocol fixes 192 object slots')
        self.query=nn.Parameter(torch.randn(queries,width)*.02)
        self.position=nn.Sequential(nn.Linear(2,width),nn.GELU(),nn.Linear(width,width))
        self.time=nn.Linear(1,width)
        self.global_attention=nn.TransformerDecoderLayer(width,4,width*4,.1,batch_first=True,norm_first=True)
        self.local_attention=nn.MultiheadAttention(width,4,dropout=.1,batch_first=True)
        self.offset=nn.Linear(width,2);nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        self.mix=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))
        self.norm=nn.LayerNorm(width)
        self.register_buffer('offsets',torch.tensor([(x,y) for x in (-2.,0.,2.) for y in (-2.,0.,2.)]))
    def forward(self,feature):
        b,t,c,h,w=feature.shape
        coarse=F.adaptive_avg_pool2d(feature.float().flatten(0,1),(40,40)).flatten(2).transpose(1,2)
        memory=self.codec.encode(coarse).reshape(b,t,1600,self.width)
        coord=(torch.arange(40,device=feature.device)+.5)/40*2-1
        yy,xx=torch.meshgrid(coord,coord,indexing='ij');pos=self.position(torch.stack((xx,yy),-1).reshape(1600,2))
        q=self.query[None].expand(b,-1,-1)+self.position(self.anchors/51.2)[None]
        history=[None]*4
        for i in (3,2,1,0):
            stamp=self.time(q.new_full((1,1,1),[-1.5,-1,-.5,0][i]/5))
            q=self.global_attention(q+stamp,memory[:,i]+pos[None])
            location=self.anchors[None]+51.2*self.offset(q).tanh()
            grid=(location[:,:,None]+self.offsets[None,None])/51.2
            fine=F.grid_sample(feature[:,i].float(),grid,align_corners=False).permute(0,2,3,1)
            local=self.codec.encode(fine).reshape(b*self.queries,9,self.width)
            observed=self.local_attention(q.reshape(b*self.queries,1,self.width),local,local,need_weights=False)[0].reshape(b,self.queries,self.width)
            q=q+observed;q=q+self.mix(q)
            history[i]=self.norm(q)
        return torch.stack(history,2)

class PureLatentPredictor(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.history=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*4,.1,batch_first=True,norm_first=True),2,norm=nn.LayerNorm(width),enable_nested_tensor=False)
        self.scene=nn.TransformerEncoderLayer(width,4,width*4,.1,batch_first=True,norm_first=True)
        self.future=nn.TransformerDecoder(nn.TransformerDecoderLayer(width,4,width*4,.1,batch_first=True,norm_first=True),2,norm=nn.LayerNorm(width))
        self.time=nn.Linear(1,width);self.future_query=nn.Parameter(torch.randn(4,width)*.02)
        self.output=nn.Linear(width,width);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.register_buffer('history_times',torch.tensor([-1.5,-1,-.5,0]).reshape(1,4,1)/5)
        self.register_buffer('future_times',torch.tensor([1,2,3,5]).reshape(1,4,1)/5)
        self.register_buffer('causal',torch.triu(torch.ones(4,4,dtype=torch.bool),diagonal=1))
    def forward(self,z):
        b,q,t,d=z.shape
        scene=self.scene(z[:,:,-1]);context=scene.reshape(b*q,1,d)
        hist=z.reshape(b*q,4,d);memory=self.history(hist+self.time(self.history_times)+context)
        query=hist[:,-1:]+self.future_query[None]+self.time(self.future_times)+context
        future=self.future(query,memory,tgt_mask=self.causal)
        return (hist[:,-1:]+self.output(future)).reshape(b,q,4,d)

class VisualLatentWM(nn.Module):
    def __init__(self,codec):
        super().__init__();self.encoder=TemporalObjectEncoder(codec);self.wm=PureLatentPredictor()
        self.box_head=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,6))
        self.category=nn.Linear(128,4);self.presence=nn.Linear(128,1)
        nn.init.zeros_(self.box_head[-1].weight);nn.init.zeros_(self.box_head[-1].bias)
        self.category.bias.data[3]=2.;nn.init.constant_(self.presence.bias,0.)
    def decode(self,z):
        raw=self.box_head(z)
        xy=self.encoder.anchors[None,:,None]+60*raw[...,:2].tanh()
        size=raw.new_tensor([4.,2.])*raw[...,2:4].clamp(-3,2).exp()
        yaw=.5*torch.atan2(raw[...,4],1+raw[...,5])
        return torch.cat((xy,size,yaw[...,None]),-1)
    def forward(self,history_features):
        if history_features.ndim!=5 or history_features.shape[1:3]!=(4,256):
            raise ValueError('Expected exactly four historical 256-channel BEV maps; no future input')
        z=self.encoder(history_features);future=self.wm(z)
        tokens=torch.cat((z,future),2)
        # All explicit outputs are auxiliary readouts, never predictor inputs.
        boxes=self.decode(tokens)
        return dict(history_latent=z,future_latent=future,history=boxes[:,:,:4],current=boxes[:,:,3],future=boxes[:,:,4:],
            category_logits=self.category(z[:,:,3]),presence=self.presence(tokens).squeeze(-1))
