"""Feature-only deployment: score filtering happens AFTER future prediction."""
import torch
import torch.nn.functional as F
from .model import VisualObjectWM
from .data import align_features


class BEVObjectWorldModel:
    def __init__(self,checkpoint,device='cuda:0'):
        self.device=torch.device(device);saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=VisualObjectWM(saved['source_checkpoint'],queries=saved['queries'],width=saved['width'],
                                 proposal_init=saved.get('proposal_init',False)).to(self.device).eval()
        if self.device.type=='cpu' and self.model.proposal_init:self.model.extractor.float()
        self.model.load_state_dict(saved['model']);self.threshold=saved['threshold']

    @torch.inference_mode()
    def predict(self,features,*,current_to_past=None,aligned=False):
        features=torch.as_tensor(features,device=self.device)
        if features.ndim!=4 or features.shape[:2]!=(4,256):
            raise ValueError('Expected four historical CHW BEV feature maps with all 256 channels')
        if features.shape[-2:]!=(100,100):features=F.adaptive_avg_pool2d(features.float(),(100,100))
        if not aligned:
            if current_to_past is None:raise ValueError('Supply historical pose transforms or explicitly aligned=True')
            features=align_features(features,torch.as_tensor(current_to_past,device=self.device))
        out=self.model(features[None]);prob=out['category_logits'][0].softmax(-1)
        score,category=prob[:,:3].max(-1)
        score=score[:,None]*out['future_presence'][0].sigmoid()
        return dict(boxes=out['future'][0].cpu().numpy(),latent=out['future_latent'][0].cpu().numpy(),
            category=category.cpu().numpy(),score=score.cpu().numpy(),keep=(score>=self.threshold).cpu().numpy(),
            current_reference=out['current'][0].cpu().numpy(),history_cv=out['history_cv'][0].cpu().numpy())
