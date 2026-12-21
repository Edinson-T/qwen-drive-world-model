"""Bounded-memory online alternative to multi-terabyte full frozen-feature caches."""
import gzip
import json
import sys
import time
from pathlib import Path
import torch
from qwen_drive import QwenDriveForPlanning
from qwen_drive.benchmarks import read_scene_file
from qwen_drive_perception import QwenDrivePerception
from .cache import ROOT, parse_calibrations, metadata, sha256
from .features import extract_frozen
from .evaluation import move


class FrozenRows:
    def __init__(self, roots, model_dir, feature_device, target_device, include_bev=True):
        manifest = json.loads((roots[0]/'manifest.json').read_text())
        for key,part in [('vlm_sha256','model.safetensors'),('perception_sha256','perception/model.safetensors')]:
            if sha256(model_dir/part) != manifest[key]: raise ValueError(f'frozen checkpoint changed: {key}')
        self.include_bev = include_bev
        self.feature_device = torch.device(feature_device)
        self.target_device = torch.device(target_device)
        self.model = QwenDriveForPlanning.from_pretrained(model_dir,dtype=torch.bfloat16,attn_implementation='sdpa')
        # Feature extraction does not need a second Planning Expert on the feature GPU.
        del self.model.planning_expert
        self.model.to(self.feature_device).eval().requires_grad_(False)
        self.perception = None
        if include_bev:
            self.perception = QwenDrivePerception.from_pretrained(model_dir/'perception',dtype=torch.bfloat16)
            self.perception.to(self.feature_device).eval().requires_grad_(False)
        self.rows = {}
        sys.path.insert(0,str(ROOT/'tools/waymo_e2e'))
        import e2e_proto
        self.proto = e2e_proto
        for root in roots:
            m = json.loads((root/'manifest.json').read_text())
            if m.get('cache_mode') != 'online': continue
            if sha256(m['scenes']) != m['scenes_sha256'] or sha256(m['raw_index']) != m['raw_index_sha256']:
                raise ValueError('online data/index changed after manifest creation')
            with gzip.open(m['raw_index'],'rt') as f: index = json.load(f)
            wanted={e['token']:e for e in m['entries']}
            for sample in read_scene_file(m['scenes'],image_root=m['image_root'],num_history_points=16):
                if sample.token in wanted:
                    self.rows[str(root/wanted[sample.token]['path'])] = (sample,m,index)

    @torch.no_grad()
    def __call__(self,path):
        if Path(path).exists(): return move(torch.load(path,map_location='cpu',weights_only=True),self.target_device)
        sample,m,index = self.rows[str(path)]
        torch.cuda.synchronize(self.feature_device)
        start = time.perf_counter()
        if sample.future_trajectory is None or sample.future_trajectory.shape != (50,3):
            raise ValueError('online row requires full E2E future target')
        if sample.future_valid is not None and not sample.future_valid.all():
            raise ValueError('invalid future target mask')
        context,frame = sample.token.rsplit('-',1)
        shard,offset,length = index['index'][context][frame]
        raw = self.proto.read_record(Path(m['raw_root'])/index['shards'][int(shard)],int(offset),int(length))
        inputs = self.model.processor(sample.scene,with_reasoning=False,device=self.feature_device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if self.include_bev:
                calib = parse_calibrations(raw,self.proto._iter_fields)
                features = extract_frozen(self.model,self.perception,inputs,metadata(sample,inputs,calib),
                                          num_frames=sample.scene.num_camera_frames)
            else:
                cache,anchor = self.model._prefill(inputs)
                features = dict(scene_cache=cache,position_anchor=anchor)
        row = dict(**features,inputs={k:inputs[k] for k in ('history','history_velocity','history_acceleration','nav_command','ego_status')},
                   future=torch.tensor(sample.future_trajectory,dtype=torch.float32),
                   preference_trajectories=[torch.tensor(v) for v in sample.preference_trajectories],
                   preference_scores=sample.preference_scores,initial_speed=sample.initial_speed,
                   token=sample.token,scene_token=context,split=m['split'])
        row = move(row,self.target_device)
        torch.cuda.synchronize(self.feature_device); torch.cuda.synchronize(self.target_device)
        row['_frozen_latency_ms'] = (time.perf_counter()-start)*1000
        return row
