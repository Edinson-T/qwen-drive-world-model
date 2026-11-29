"""Box-footprint IoU and shared experiment output utilities."""
import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from .waymo.motion_gt import _box_footprint


def rasterize(boxes,category,pose,keep):
    c,s=np.cos(pose[2]),np.sin(pose[2])
    xy=boxes[:,:2]-pose[:2]
    centers=np.stack((c*xy[:,0]+s*xy[:,1],-s*xy[:,0]+c*xy[:,1]),1)
    images=[Image.new('L',(400,200)) for _ in range(4)];draws=[ImageDraw.Draw(v) for v in images]
    for i in np.flatnonzero(keep):
        x,y=centers[i];length,width=boxes[i,2:4]
        if abs(x)>30+max(length,width) or abs(y)>15+max(length,width):continue
        box=np.array([x,y,0.,length,width,1.,boxes[i,4]-pose[2]])
        points=(_box_footprint(box) + (30., 15.)) * (100., 50.) / (60., 30.) * 4
        if np.isfinite(points).all():draws[int(category[i])].polygon([tuple(v) for v in points],fill=1)
    return np.stack([np.asarray(v).reshape(50,4,100,4).max((1,3)) for v in images])


class Counts:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.class_counts = np.zeros((4, 3), dtype=np.int64)
        self.confusion = np.zeros((8, 8), dtype=np.int64)
        self.positives = self.targets = self.pixels = 0

    def update(self, probability, target, maps=None, labels=None, valid=None):
        prediction = probability >= .5
        truth = target.bool()
        union_prediction, union_truth = prediction.any(1), truth.any(1)
        mask = torch.ones_like(union_truth) if valid is None else valid
        self.tp += int((union_prediction & union_truth & mask).sum())
        self.fp += int((union_prediction & ~union_truth & mask).sum())
        self.fn += int((~union_prediction & union_truth & mask).sum())
        self.positives += int((union_prediction & mask).sum())
        self.targets += int((union_truth & mask).sum())
        self.pixels += int(mask.sum())
        for c in range(4):
            p, t = prediction[:, c], truth[:, c]
            self.class_counts[c] += [int((p&t&mask).sum()), int((p&~t&mask).sum()), int((~p&t&mask).sum())]
        if maps is not None:
            values = labels.long()*8+maps.argmax(1)
            self.confusion += torch.bincount(values[mask].flatten(), minlength=64).reshape(8, 8).cpu().numpy()

    def result(self):
        d = np.diag(self.confusion)
        union = self.confusion.sum(0)+self.confusion.sum(1)-d
        present = union > 0
        return dict(occupancy_iou=self.tp/max(self.tp+self.fp+self.fn, 1),
                    precision=self.tp/max(self.tp+self.fp, 1), recall=self.tp/max(self.tp+self.fn, 1),
                    predicted_fraction=self.positives/max(self.pixels, 1), target_fraction=self.targets/max(self.pixels, 1),
                    class_iou=[float(tp/max(tp+fp+fn, 1)) for tp,fp,fn in self.class_counts],
                    map_miou=float((d[present]/union[present]).mean()) if present.any() else None)


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def paired_iou_bootstrap(candidate, baseline, draws=4000):
    scenes=sorted(candidate[0]['per_scene_counts'])
    arrays=[]
    for group in (candidate,baseline):
        arrays.append(np.asarray([[r['per_scene_counts'][s] for s in scenes] for r in group],dtype=np.float64))
    indices=np.random.default_rng(8675309).integers(0,len(scenes),(draws,len(scenes)))
    scores=[]
    for counts in arrays:
        sampled=counts[:,indices,:].sum(2)
        score=sampled[...,0]/sampled.sum(-1).clip(1)
        scores.append(score.mean(0))
    delta=scores[0]-scores[1]
    pooled=lambda counts:float((counts.sum(1)[:,0]/counts.sum((1,2)).clip(1)).mean())
    return dict(mean_seed_iou_delta=pooled(arrays[0])-pooled(arrays[1]),
                scenario_bootstrap_ci95=np.quantile(delta,[.025,.975]).tolist(),
                scenario_bootstrap_ci99=np.quantile(delta,[.005,.995]).tolist(),
                note='Scenario sampling paired across seeds; 2 training seeds, not a population CI over training randomness.')


def summarize(items):
    values = np.asarray(list(items.values()), dtype=np.int64)
    tp, fp, fn, entering_hit, entering_total = values.sum(0)
    return dict(iou=float(tp/max(tp+fp+fn,1)), entering_recall=float(entering_hit/max(entering_total,1)),
                entering_cells=int(entering_total), per_scene={k:v.tolist() for k,v in items.items()})


def evaluate(data, predictions):
    stats = {}
    for row, pred in zip(data.rows, predictions, strict=True):
        target = data.data['target_occ'][row].any(1)
        entrants = data.entrant_mask[row] & target
        values = np.array([(pred&target).sum(), (pred&~target).sum(), (~pred&target).sum(),
                           (pred&entrants).sum(), entrants.sum()])
        stats.setdefault(str(data.data['scene'][row]), np.zeros(5, np.int64))[:] += values
    return summarize(stats)


def paired_ci(main, reference):
    keys = sorted(main['per_scene'])
    a, b = (np.asarray([result['per_scene'][key][:3] for key in keys]) for result in (main,reference))
    draws = np.random.default_rng(43).integers(0, len(keys), size=(5000,len(keys)))
    x,y = a[draws].sum(1),b[draws].sum(1)
    return np.quantile(x[:,0]/np.maximum(x.sum(1),1)-y[:,0]/np.maximum(y.sum(1),1),[.025,.975]).tolist()
