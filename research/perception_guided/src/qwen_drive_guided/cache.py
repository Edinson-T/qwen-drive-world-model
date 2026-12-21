"""Build isolated caches from existing WOD-E2E scenes and raw camera calibration."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
import torch
from qwen_drive import QwenDriveForPlanning
from qwen_drive.benchmarks import read_scene_file
from qwen_drive.scene import CAMERA_VIEWS
from qwen_drive_perception import QwenDrivePerception
from .features import extract_frozen, current_image_indices

ROOT = Path(__file__).resolve().parents[4]


def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def parse_calibrations(payload, fields):
    def doubles(value, wire):
        return struct.unpack('<'+'d'*(len(value)//8), value) if wire == 2 else (struct.unpack('<d',value)[0],)
    result = {}
    for n,w,frame in fields(payload):
        if (n,w) != (1,2): continue
        for n,w,context in fields(frame):
            if (n,w) != (1,2): continue
            for n,w,calib in fields(context):
                if (n,w) != (2,2): continue
                camera, intrinsic, extrinsic = None, [], []
                for n,w,v in fields(calib):
                    if (n,w) == (1,0): camera = int(v)
                    elif n == 2 and w in (1,2): intrinsic.extend(doubles(v,w))
                    elif (n,w) == (3,2):
                        for n,w,v in fields(v):
                            if n == 1 and w in (1,2): extrinsic.extend(doubles(v,w))
                if camera is not None and len(intrinsic)==9 and len(extrinsic)==16:
                    result[camera] = (np.asarray(intrinsic),np.asarray(extrinsic).reshape(4,4))
    return result


def metadata(sample, inputs, calibrations):
    # Camera ids match CAMERA_VIEWS order: FRONT, FRONT_LEFT, FRONT_RIGHT.
    optical = np.array([[0,-1,0],[0,0,-1],[1,0,0]], dtype=np.float64)
    indices = current_image_indices(3, sample.scene.num_camera_frames)
    projections, shapes = [], []
    for camera_id, view, index in zip((1,2,3),CAMERA_VIEWS,indices):
        intr, camera_to_ego = calibrations[camera_id]
        k = np.array([[intr[0],0,intr[2]],[0,intr[1],intr[3]],[0,0,1]])
        width,height = sample.scene.views[view][-1].load().size
        h,w = (inputs['image_grid_thw'][index,1:]*16).tolist()
        k[0] *= w/width; k[1] *= h/height
        to_optical = np.eye(4); to_optical[:3,:3] = optical
        projection = np.eye(4); projection[:3,:] = k @ (to_optical @ np.linalg.inv(camera_to_ego))[:3,:]
        projections.append(projection); shapes.append((h,w))
    return dict(cam_order=['FRONT','FRONT_LEFT','FRONT_RIGHT'], dataset_type='waymo_e2e',
                lidar2img=np.asarray(projections,dtype=np.float32), lidar2ego=np.eye(4,dtype=np.float32),
                img_shape=shapes, box_coord_system='ego')


def cpu_tree(x):
    if torch.is_tensor(x): return x.detach().cpu()
    if isinstance(x, dict): return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return type(x)(cpu_tree(v) for v in x)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',required=True,type=Path)
    p.add_argument('--image-root',required=True,type=Path)
    p.add_argument('--raw-root',required=True,type=Path)
    p.add_argument('--index',required=True,type=Path)
    p.add_argument('--split',required=True,choices=['training','val'])
    p.add_argument('--model',type=Path,default=ROOT/'Qwen-Drive-1.0-4B')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--limit',type=int)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--manifest-only',action='store_true',help='stream frozen features online; do not store full KV caches')
    a = p.parse_args()
    if not a.manifest_only and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable: no cache generation launched')
    sys.path.insert(0,str(ROOT/'tools/waymo_e2e'))
    import e2e_proto
    with gzip.open(a.index,'rt') as f: index = json.load(f)
    if any(not Path(s).name.startswith(a.split+'_') for s in index['shards']):
        raise ValueError('raw index contains shards outside requested official split')
    a.output.mkdir(parents=True,exist_ok=True)
    manifest_path = a.output/'manifest.json'
    if manifest_path.exists(): raise FileExistsError('use a new output directory; existing experiment is preserved')
    provenance = dict(dataset='Waymo Open Dataset E2E', split=a.split, scenes_sha256=sha256(a.scenes),
                      model_config=json.loads((a.model/'config.json').read_text()),
                      planner_sha256=sha256(a.model/'planner-rl/model.safetensors'),
                      vlm_sha256=sha256(a.model/'model.safetensors'),
                      perception_sha256=sha256(a.model/'perception/model.safetensors'),
                      raw_index_sha256=sha256(a.index), input_policy='current and historical images only',
                      latent='raw encoder [1,40000,256], no pooling or compression', mode='direct_planning')
    provenance.update(cache_mode='online' if a.manifest_only else 'offline',
                      scenes=str(a.scenes.resolve()),image_root=str(a.image_root.resolve()),
                      raw_root=str(a.raw_root.resolve()),raw_index=str(a.index.resolve()))
    if a.manifest_only:
        entries=[]
        for sample in read_scene_file(a.scenes,image_root=a.image_root,num_history_points=16,limit=a.limit):
            entries.append(dict(token=sample.token,scene_token=sample.scene_token or sample.token.rsplit('-',1)[0],
                                path=hashlib.sha256(sample.token.encode()).hexdigest()+'.pt'))
        if not entries: raise ValueError('no scene entries')
        manifest_path.write_text(json.dumps(dict(**provenance,entries=entries),indent=2))
        print(f'online manifest: {len(entries)} samples, no KV/BEV files written',flush=True)
        return
    model = QwenDriveForPlanning.from_pretrained(a.model,planner=a.model/'planner-rl',dtype=torch.bfloat16,
                                               attn_implementation='sdpa').to(a.device).eval().requires_grad_(False)
    perception = QwenDrivePerception.from_pretrained(a.model/'perception',dtype=torch.bfloat16).to(a.device).eval().requires_grad_(False)
    entries = []
    for sample in read_scene_file(a.scenes,image_root=a.image_root,num_history_points=model.config.num_history_points,limit=a.limit):
        if sample.future_valid is not None and not np.asarray(sample.future_valid).all():
            raise ValueError(f'{sample.token}: invalid future labels require explicit masking support')
        if sample.future_trajectory is None or np.asarray(sample.future_trajectory).shape != (50,3):
            raise ValueError(f'{sample.token}: expected complete 50-waypoint E2E labels')
        context, frame = sample.token.rsplit('-',1)
        shard,offset,length = index['index'][context][frame]
        raw = e2e_proto.read_record(a.raw_root/index['shards'][int(shard)],int(offset),int(length))
        calib = parse_calibrations(raw,e2e_proto._iter_fields)
        inputs = model.processor(sample.scene,with_reasoning=False,device=a.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            features = extract_frozen(model,perception,inputs,metadata(sample,inputs,calib),
                                      num_frames=sample.scene.num_camera_frames)
        conditioning = {k:inputs[k] for k in ('history','history_velocity','history_acceleration','nav_command','ego_status')}
        record = dict(**features,inputs=conditioning,future=torch.tensor(sample.future_trajectory,dtype=torch.float32),
                      preference_trajectories=[torch.tensor(v) for v in sample.preference_trajectories],
                      preference_scores=sample.preference_scores,initial_speed=sample.initial_speed,
                      token=sample.token,scene_token=sample.scene_token or context,split=a.split)
        filename = hashlib.sha256(sample.token.encode()).hexdigest()+'.pt'
        path = a.output/filename
        if path.exists(): raise FileExistsError(path)
        torch.save(cpu_tree(record),path)
        entries.append(dict(token=sample.token,scene_token=sample.scene_token or context,path=filename))
        # Atomic progress manifest: records are safe to inspect after interruption.
        temp = a.output/'manifest.partial.json'
        temp.write_text(json.dumps(dict(**provenance,entries=entries),indent=2))
        print(f'{len(entries)} {sample.token} {path.stat().st_size/2**20:.1f} MiB',flush=True)
    if not entries: raise ValueError('no cache entries produced')
    (a.output/'manifest.partial.json').rename(manifest_path)

if __name__ == '__main__': main()
