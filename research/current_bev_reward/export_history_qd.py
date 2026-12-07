"""Extract causal, frozen, eight-camera QD spatial BEV latents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer

from prepare_qd_history import CAMERAS
from qwen_drive import QwenDriveForPlanning
from qwen_drive_perception import QwenDrivePerception
from qwen_drive_perception.dataset import PerceptionFrame, PerceptionProcessor


class NativeFrame(PerceptionFrame):
    def __init__(self,frame,roots):
        self.frame=frame
        self.roots=roots
        self.token=frame["token"]
        self.dataset_type="nuplan"
        self.cam_order=list(CAMERAS)
        self.content=[]
        names=("FRONT","FRONT RIGHT","RIGHT","BACK RIGHT","BACK","BACK LEFT","LEFT","FRONT LEFT")
        for camera,name in zip(self.cam_order,names):
            self.content.extend(({"text":f"<{name} VIEW>"},{"image":camera}))
        self.content.append({"text":"Analyze the current driving scene."})
        for field in ("cam_intrinsic","sensor2lidar_rotation","sensor2lidar_translation"):
            setattr(self,field,np.stack([frame["cams"][camera][field] for camera in self.cam_order]))
        self.lidar2ego=np.asarray(frame["lidar2ego"])

    def image(self,camera):
        path=self.frame["cams"][camera]["data_path"]
        source=next(folder/path for folder in self.roots if (folder/path).is_file())
        with Image.open(source) as image:
            return image.convert("RGB")

    def img_metas(self,**kwargs):
        result=super().img_metas(**kwargs)
        result["box_coord_system"]="native_ego"
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--while-downloading",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    source,out=args.source,args.output
    manifest=out/"qd_export_manifest.json"
    queue=json.loads((out/("frame_index.json" if args.while_downloading else manifest.name)).read_text())
    latents=out/"qd_latents"
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES","default")
    gpu_lock=(out.parent/f".export_gpu_{gpu}.lock").open("a")
    fcntl.flock(gpu_lock,fcntl.LOCK_EX)
    if args.while_downloading and manifest.exists():
        return
    if all((latents/f"{t}.npz").is_file() for t in queue):
        return
    model_root=Path(__file__).resolve().parents[2]/"Qwen-Drive-1.0-4B"
    planning=QwenDriveForPlanning.from_pretrained(model_root,dtype=torch.bfloat16,attn_implementation="sdpa")
    vlm=planning.vlm
    del planning.planning_expert
    perception=QwenDrivePerception.from_pretrained(model_root/"perception",dtype=torch.bfloat16).cuda().eval()
    processor=PerceptionProcessor(AutoTokenizer.from_pretrained(model_root))
    perception.attach(vlm.cuda().eval(),processor)
    roots=(source/"sensors",out/"history_sensors")
    done=0
    groups={}
    for token,entry in queue.items():
        groups.setdefault(entry["log"],[]).append((token,entry["index"]))
    frames={}
    def batches():
        while True:
            for i,(log,entries) in enumerate(groups.items()):
                for k in range(0,len(entries),32):
                    if args.while_downloading and manifest.exists():
                        return
                    yield i,k,log,entries[k:k+32]
            if not args.while_downloading:
                return
            time.sleep(8)

    def read(raw):
        with torch.inference_mode():
            return processor(NativeFrame(raw,roots),device="cpu")
    def write(path,array):
        tmp=path.with_suffix(f".{os.getpid()}.partial.npz")
        np.savez_compressed(tmp,bev_embed=array)
        tmp.replace(path)
    with torch.inference_mode(),ThreadPoolExecutor(1) as read_pool, ThreadPoolExecutor(1) as writes:
        for i,k,log,batch in batches():
            if all((latents/f"{t}.npz").exists() for t,_ in batch):
                continue
            with (latents/f".block_{i}_{k}").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if all((latents/f"{t}.npz").exists() for t,_ in batch):
                    continue
                if log not in frames:
                    if not args.while_downloading:
                        frames.clear()
                    frames[log]=pickle.loads((source/"cohort_metadata"/f"{log}.pkl").read_bytes())
                batch=[(token,frames[log][j]) for token,j in batch if not (latents/f"{token}.npz").exists()]
                if args.while_downloading:
                    batch=[(token,raw) for token,raw in batch if set(CAMERAS)<=set(raw["cams"]) and all(
                        any((root/raw["cams"][cam]["data_path"]).is_file() for root in roots)
                        for cam in CAMERAS)]
                if not batch:
                    continue
                pending=read_pool.submit(read,batch[0][1])
                written=None
                for j,(token,raw) in enumerate(batch):
                    assert raw["token"]==token
                    inputs,metadata=pending.result()
                    if j+1<len(batch):
                        pending=read_pool.submit(read,batch[j+1][1])
                    result=perception.infer({k:v.cuda() for k,v in inputs.items()},metadata,
                                            latent_only=True,latent_size=(64,64),latent_channels=None)
                    value=result["bev_embed"]
                    if value.shape!=(256,64,64) or not np.isfinite(value).all() or not value.any():
                        raise ValueError(f"Invalid native spatial latent for {token}")
                    if written:
                        written.result()
                    written=writes.submit(write,latents/f"{token}.npz",value)
                    done+=1
                    if done%32==0:
                        print(f"Exported {done} frames in this worker",flush=True)
                if written:
                    written.result()
    print(f"Worker completed {done} new frozen exports",flush=True)


if __name__=="__main__":
    main()
