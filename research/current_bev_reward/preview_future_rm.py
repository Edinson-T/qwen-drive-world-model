"""Two E1 ORACLE-RM examples using logged QD predictions in the t=0 frame."""
import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from matplotlib.transforms import Affine2D
from preview_qd_pair import (
    CAMERAS, NativeFrame, MODEL, SRC, OUT as FULL, AutoTokenizer,
    QwenDriveForPlanning, QwenDrivePerception, PerceptionProcessor,
    environment, footprint, plt, BLUE, ORANGE, INK, SLATE,
)
from p0_policy import OUT
from train_bev_wm import rel_transform
from train_scale import read_pool


@lru_cache(maxsize=3)
def log_frames(name):
    with (SRC/"cohort_metadata"/name).open("rb") as f:
        return pickle.load(f)


def cases():
    tokens, drives, _, _, poses, _, y = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    idx = json.loads((SRC/"cohort_index.json").read_text())
    available = json.loads(Path("outputs/qd_bev_128/train/qd_dense_index.json").read_text())
    roots = [p for p in Path("outputs").glob("navsim*/sensors") if "test" not in str(p).lower()]
    with np.load(OUT/"picks.npz",allow_pickle=False) as data:
        va, pk = data["val_idx"], data["oracle"]
        assert np.array_equal(data["tokens"],np.asarray(tokens)[va].astype(str))
    # Prefer actual replacements, then familiar frames. Never select by PDMS.
    order = sorted(range(len(pk)),key=lambda i:(pk[i]==0,va[i] not in (2854,6370),va[i]))
    selected, used = [], set()
    for i in order:
        row, pick = int(va[i]), int(pk[i])
        if drives[row] in used:
            continue
        token = str(tokens[row])
        spec = idx[token]
        name = Path(spec["log"]).name
        log = log_frames(name if name.endswith(".pkl") else name+".pkl")
        n = int(spec["index"])
        seq = log[n:n+9:2]
        assert str(seq[0]["token"]) == token
        if len(seq)!=5 or any(f["token"] not in available for f in seq):
            continue
        if any(abs((f["timestamp"]-seq[0]["timestamp"])/1e6-t)>.2 for t,f in enumerate(seq)):
            continue
        if any(not any((root/f["cams"][cam]["data_path"]).is_file() for root in roots)
               for f in seq for cam in CAMERAS):
            continue
        used.add(drives[row])
        selected.append((row,pick,np.asarray(poses[row])[[0,pick]],y[row,[0,pick]],
                         [NativeFrame(f,roots) for f in seq]))
        if len(selected)==2:
            break
    if not selected:
        raise RuntimeError("No complete E1 validation sequence with all camera files")
    return selected


class FrozenQD:
    model = None

    def __call__(self,frame):
        path = FULL/f"qd_full_{frame.token}.npz"
        if not path.exists():
            if self.model is None:
                planner = QwenDriveForPlanning.from_pretrained(
                    MODEL,dtype=torch.bfloat16,attn_implementation="sdpa")
                vlm = planner.vlm
                del planner.planning_expert
                self.processor = PerceptionProcessor(AutoTokenizer.from_pretrained(MODEL))
                self.model = QwenDrivePerception.from_pretrained(
                    MODEL/"perception",dtype=torch.bfloat16).cuda().eval()
                self.model.attach(vlm.cuda().eval(),self.processor)
            inputs,meta = self.processor(frame,device="cpu")
            pred = self.model.infer({k:v.cuda() for k,v in inputs.items()},meta,latent_only=False)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**{k:pred[k] for k in ("occ","map","boxes","scores","labels")})
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as data:
            return dict(data)


def render(row,pick,paths,scores,frames,qd):
    fig = plt.figure(figsize=(16,8.2),facecolor="white")
    fig.text(.038,.928,"Oracle-RM",fontsize=21,weight="bold",color=INK)
    fig.text(.038,.884,f"Logged QD perception   /   Frame {row}",fontsize=11,color=SLATE)
    fig.text(.038,.80,f"QD-RL     {scores[0]*100:.2f}",fontsize=16,color=BLUE,weight="bold")
    label = "Keep QD-RL" if pick==0 else f"RM #{pick}"
    fig.text(.038,.731,f"{label}     {scores[1]*100:.2f}",fontsize=16,color=ORANGE,weight="bold")
    fig.text(.038,.665,f"ΔPDMS   {100*(scores[1]-scores[0]):+.2f}",fontsize=14,color=INK)
    cam = fig.add_axes([.267,.63,.324,.354])
    cam.imshow(frames[0].image("CAM_F0"))
    cam.axis("off")
    speed = fig.add_axes([.65,.685,.31,.235])
    xy = np.concatenate((np.zeros((2,1,2)),paths[:,:,:2]),axis=1)
    for k,color in enumerate((BLUE,ORANGE)):
        speed.plot(np.arange(1,9)/2,np.linalg.norm(np.diff(xy[k],axis=0),axis=-1)*2,
                   "o-" if k else "o--",color=color,lw=2,ms=4)
    speed.set(xlabel="Time (s)",ylabel="Speed (m/s)",ylim=(0,None))
    speed.spines[["top","right"]].set_visible(False)
    speed.grid(color="#E3E9EE",lw=.75)
    lo = min(-3.,float(xy[:,:,0].min())-2)
    hi = max(14.,float(xy[:,:,0].max())+6)
    half = max((hi-lo)*.36,float(abs(xy[:,:,1]).max())+3)
    for t,frame in enumerate(frames):
        ax = fig.add_axes([.027+t*.193,.066,.176,.498])
        environment(ax,qd(frame),False)
        # rel_transform(reference, source) maps reference ego into source ego.
        # Display u=-y, v=x, so translation is (-ty, tx).
        c,s,tx,ty = rel_transform(frame.frame,frames[0].frame)
        tf = Affine2D.from_values(c,s,-s,c,-ty,tx)
        for artist in [*ax.images,*ax.patches,*ax.lines]:
            artist.set_transform(tf+ax.transData)
        for k,color in enumerate((BLUE,ORANGE)):
            if pick==0 and k==1:
                continue
            p = xy[k]
            ax.plot(-p[:,1],p[:,0],"-" if k else "--",color=color,lw=1.8,zorder=6)
            if t:
                pose = paths[k,2*t-1]
                footprint(ax,pose,color,4.049,1.127,2.297,.14,7,k==0)
                ax.scatter(-pose[1],pose[0],color=color,ec="white",lw=.7,s=25,zorder=8)
        if not t:
            footprint(ax,[0,0,0],INK,4.049,1.127,2.297,.85,7)
        ax.set(xlim=(-half,half),ylim=(lo,hi),xlabel="",ylabel="m" if t==0 else "")
        ax.tick_params(left=t==0,labelleft=t==0,bottom=False,labelbottom=False)
        ax.set_title(f"+{t} s" if t else "Now",color=INK,fontsize=13,weight="bold")
    out = OUT/f"future_{row}.png"
    fig.savefig(out,dpi=180)
    plt.close(fig)
    print(out.resolve(),flush=True)


@torch.inference_mode()
def main():
    FULL.mkdir(exist_ok=True)
    qd = FrozenQD()
    for case in cases():
        render(*case,qd)


if __name__=="__main__":
    main()
