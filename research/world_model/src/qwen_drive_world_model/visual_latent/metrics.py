"""Common full-population and current-matched box-footprint evaluation."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..object_metrics import rasterize

def matching(pred,category,target,labels,max_distance=2.):
    if not len(pred) or not len(target):return np.zeros(0,int),np.zeros(0,int)
    distance=np.linalg.norm(pred[:,None,:2]-target[None,:,:2],axis=-1)
    cost=distance+1000*(category[:,None]!=labels[None])
    a,b=linear_sum_assignment(cost)
    keep=(distance[a,b]<max_distance)&(category[a]==labels[b])
    return a[keep],b[keep]

def footprint(pred,pc,gt,gc,pose):
    p=rasterize(pred,pc,pose,np.ones(len(pred),bool)).any(0).astype(bool)
    g=rasterize(gt,gc,pose,np.ones(len(gt),bool)).any(0).astype(bool)
    return np.array([(p&g).sum(),(p&~g).sum(),(~p&g).sum()],np.int64)

def in_roi(boxes,pose):
    if not len(boxes):return np.zeros(0,bool)
    c,s=np.cos(pose[2]),np.sin(pose[2]);xy=boxes[:,:2]-pose[:2]
    x=c*xy[:,0]+s*xy[:,1];y=-s*xy[:,0]+c*xy[:,1]
    return (abs(x)<=30)&(abs(y)<=15)

class Metrics:
    def __init__(self):
        self.counts=np.zeros((5,3),np.int64);self.matched=np.zeros((4,3),np.int64)
        self.objects=np.zeros((5,3),np.int64);self.history_error=[];self.matched_actors=0
    def update(self,row,out,threshold):
        current,category=out['current'],out['category'];keep=out['current_score']>=threshold
        gt=row['current'].cpu().numpy();gc=row['category'].cpu().numpy()
        self.counts[0]+=footprint(current[keep],category[keep],gt,gc,np.zeros(3))
        p_roi=keep&in_roi(current,np.zeros(3));g_roi=in_roi(gt,np.zeros(3))
        pi,gi=matching(current[p_roi],category[p_roi],gt[g_roi],gc[g_roi])
        self.objects[0]+=[len(pi),p_roi.sum()-len(pi),g_roi.sum()-len(pi)]
        pi=np.flatnonzero(p_roi)[pi];gi=np.flatnonzero(g_roi)[gi];self.matched_actors+=len(pi)
        if 'history' in out and len(pi):
            mask=row['history_mask'][gi].cpu().numpy();truth=row['history'][gi].cpu().numpy()
            error=np.linalg.norm(out['history'][pi,:,:2]-truth[:,:,:2],axis=-1)
            self.history_error.extend(error[mask].tolist())
        for h in range(4):
            future=out['future'][:,h];fk=out['score'][:,h]>=threshold
            gt_future=row['full_future'][h];fc=row['full_category'][h];pose=row['future_poses'][h]
            self.counts[h+1]+=footprint(future[fk],category[fk],gt_future,fc,pose)
            p_roi=fk&in_roi(future,pose);g_roi=in_roi(gt_future,pose)
            a,b=matching(future[p_roi],category[p_roi],gt_future[g_roi],fc[g_roi])
            self.objects[h+1]+=[len(a),p_roi.sum()-len(a),g_roi.sum()-len(a)]
            valid=row['future_mask'][gi,h].cpu().numpy()
            if valid.any():
                truth=row['future'][gi,h].cpu().numpy()
                mk=fk[pi]&valid
                self.matched[h]+=footprint(future[pi[mk]],category[pi[mk]],truth[valid],gc[gi[valid]],pose)
    def result(self):
        scores=[]
        for i,t in enumerate((0,1,2,3,5)):
            tp,fp,fn=self.objects[i];c=self.counts[i]
            scores.append(dict(time=t,iou=float(c[0]/max(c.sum(),1)),counts=c.tolist(),
                precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),object_counts=self.objects[i].tolist()))
        return dict(current=scores[0],future={str(s['time']):s for s in scores[1:]},mean_future_iou=float(np.mean([s['iou'] for s in scores[1:]])),
            matched_future_iou={str(t):float(c[0]/max(c.sum(),1)) for t,c in zip((1,2,3,5),self.matched)},matched_current_actors=self.matched_actors,
            history_center_error_m=float(np.mean(self.history_error)) if self.history_error else None,
            definition='Footprint union IoU at .6m on 60x30m ROI. Class-aware center matching <2m; object P/R on centers in the same ROI. Matched subset fixed from current predictions, not future-oracle matching.')
