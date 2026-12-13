"""Two current-frame QD perception previews on E1 val. No GT scene layers."""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Polygon
import numpy as np
import torch

from export_qd_128 import (NativeFrame, AutoTokenizer, PerceptionProcessor,
                           QwenDriveForPlanning, QwenDrivePerception, CAMERAS)
from train_current_qd_oof import policy
from train_scale import read_pool

ROOT = Path("outputs/e1_oracle_vs_off")
OUT = ROOT / "qd_two_examples"
SRC = Path("outputs/navsim_rm_10000")
MODEL = Path("Qwen-Drive-1.0-4B")
BLUE, ORANGE, INK, SLATE = "#165DC5", "#D95806", "#12293F", "#536C81"
MAP = ListedColormap(["#E9EFF1", "#B6C7D3", "#FFFFFF", "#455E70", "#F8D578", "#D8CABC"])
OBJ = ["#BE3647", "#B17904", "#00827E", "#75665F", "#8133B4", "#DA8315", "#AC7510"]


def examples():
    tokens, drives, _, _, poses, comp, total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    with np.load(ROOT / "diagnostic_off.npz") as data:
        va = data["val_idx"]
        rows = [int(np.flatnonzero(va == idx).item()) for idx in (2854, 6370)]
        assert np.allclose(total[va[rows]], data["total"][rows])
        assert np.array_equal(drives[va[rows]].astype(str), data["drives"][rows])
        pick = policy(data["components"][rows], data["risks"][rows],
                      data["delta"][rows], .25, .02, .10)
    index = json.loads((SRC / "cohort_index.json").read_text())
    roots = [p for p in Path("outputs").glob("navsim*/sensors") if "test" not in str(p).lower()]
    for idx, j in zip(va[rows], pick):
        tok = str(tokens[idx])
        spec = index[tok]
        log = Path(str(spec["log"])).name
        meta = SRC / "cohort_metadata" / (log if log.endswith(".pkl") else log+".pkl")
        with meta.open("rb") as f:
            frame = pickle.load(f)[int(spec["index"])]
        assert str(frame["token"]) == tok
        for cam in CAMERAS:
            rel = frame["cams"][cam]["data_path"]
            if not any((root / rel).is_file() for root in roots):
                raise FileNotFoundError(rel)
        p = np.asarray(poses[idx])[[0, j]]
        yield idx, NativeFrame(frame, roots), int(j), p, comp[idx, [0,j]], total[idx, [0,j]]


def footprint(ax, pose, color, front, rear, width, alpha, level, dashed=False):
    x, y, angle = pose
    c, s = np.cos(angle), np.sin(angle)
    pts = np.array([[front,width/2],[front,-width/2],[-rear,-width/2],[-rear,width/2]])
    xy = pts @ np.array([[c,s],[-s,c]]) + [x,y]
    uv = np.column_stack((-xy[:,1],xy[:,0]))
    ax.add_patch(Polygon(uv, facecolor=to_rgba(color,alpha), edgecolor=color,
                         lw=1.15, ls="--" if dashed else "-", zorder=level))
    if not dashed:
        mid, nose = uv.mean(0), uv[:2].mean(0)
        ax.plot(*np.stack([mid,nose]).T, color="white" if alpha>.7 else color,
                lw=1.45, zorder=level+.1)


def environment(ax, pred, far):
    occ = pred["occ"]
    assert occ.shape == (200,200,16) and pred["map"].shape == (200,400)
    # OCC axes [X,Y,Z]. Keep occupied foreground classes above the road layer.
    road = (occ == 7).any(-1)
    surf = np.zeros((200,200,4))
    surf[road] = to_rgba("#A6D4C9")
    obj = np.zeros_like(surf)
    for k in (3,6,1,5,0,2,4):
        obj[(occ == k).any(-1)] = to_rgba(OBJ[k], .54)
    opts = dict(origin="lower", interpolation="nearest")
    ax.set_facecolor("#F6F8FA")
    ax.imshow(surf[:,::-1], extent=(-50,50,-50,50), **opts)
    # Map axes [Y,X]. Detailed map takes precedence inside the official crop.
    ax.imshow(pred["map"].T[:,::-1], extent=(-15,15,-30,30), cmap=MAP,
              vmin=-.5, vmax=5.5, zorder=1, **opts)
    ax.imshow(obj[:,::-1], extent=(-50,50,-50,50), zorder=2, **opts)
    for b, score, label in zip(pred["boxes"],pred["scores"],pred["labels"]):
        if score < .30 or not np.isfinite(b).all():
            continue
        footprint(ax,b[[0,1,6]],OBJ[int(label)],b[3]/2,b[3]/2,b[4],.045,3)
    if far:
        ax.hlines(30,-15,15,color=SLATE,lw=1,ls=":",zorder=4)
        ax.hlines(50,-19,19,color=SLATE,lw=1,ls=":",zorder=4)
        for y, label in [(30,"MAP LIMIT"),(50,"OCC LIMIT")]:
            ax.text(-14.6,y+.55,label,fontsize=7,color=INK,zorder=4,
                    bbox=dict(fc="white",ec="none",alpha=.85,pad=1))
    ax.set_xlim((-18.5,18.5) if far else (-5,5))
    ax.set_ylim((-5,55) if far else (-2,14))
    ax.set_aspect("equal")
    ax.set_xlabel("Lateral (m)   ·   right positive")
    ax.set_ylabel("Forward (m)")
    ax.tick_params(colors=SLATE,labelsize=8,length=2)
    for edge in ax.spines.values():
        edge.set_color("#D5DFE6")


def draw(example, pred):
    idx, frame, j, paths, comp, score = example
    fig = plt.figure(figsize=(16,9),facecolor="white")
    fig.text(.045,.941,"QD-RL   /   Trajectory selection",fontsize=21,weight="bold",color=INK)
    fig.text(.045,.902,f"NAVSIM    ·    navtrain val    /    Frame {idx}    /    Current QD perception    /    4 s horizon",
             fontsize=11,color=SLATE)
    fig.text(.966,.935,f"ΔPDMS   {100*(score[1]-score[0]):+.2f}",ha="right",
             fontsize=19,weight="bold",color=INK)
    cam = fig.add_axes([.045,.526,.344,.344])
    cam.imshow(frame.image("CAM_F0"))
    cam.axis("off")
    cam.set_title("Front camera   /   t = 0 s",loc="left",color=INK,fontsize=12,weight="bold")
    speed = fig.add_axes([.073,.312,.31,.152])
    labels = ["QD-RL", "OFF-RM"]
    for k, (p,color) in enumerate(zip(paths,(BLUE,ORANGE))):
        xy = np.vstack([[0.,0.],p[:,:2]])
        speed.plot(np.arange(1,9)*.5,np.linalg.norm(np.diff(xy,axis=0),axis=-1)*2,
                   "o-" if k else "o--",color=color,lw=2,ms=4,label=labels[k])
        ax = fig.add_axes([.424+.287*k,.172,.252,.642])
        environment(ax,pred,idx==6370)
        ax.set_title(f"{labels[k]}   ·   Candidate {j if k else 0}\nPDMS  {100*score[k]:.2f}",
                     fontsize=13,pad=10,color=color,weight="bold")
        if k:
            ax.plot(-paths[0,:,1],paths[0,:,0],ls="--",color=BLUE,lw=1.8,zorder=5)
        for t in (1,3,5,7):
            footprint(ax,p[t],color,4.049,1.127,2.297,.14 if t==7 else .025,6,t!=7)
        footprint(ax,[0,0,0],INK,4.049,1.127,2.297,.82,7)
        ax.plot(-xy[:,1],xy[:,0],color=color,lw=2.2,zorder=8)
        ax.scatter(-p[:,1],p[:,0],s=24,c=color,edgecolor="white",lw=.8,zorder=9)
    speed.set(xlabel="Time (s)",ylabel="Speed (m/s)",xticks=np.arange(1,9)*.5)
    speed.set_ylim(bottom=0)
    speed.grid(color="#E3E9EE",lw=.7)
    speed.spines[["top","right"]].set_visible(False)
    speed.legend(frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(0,1),fontsize=9)
    tab = fig.add_axes([.045,.144,.344,.091])
    tab.axis("off")
    table = tab.table(cellText=[[labels[k]]+[f"{v:.2f}" for v in comp[k]] for k in range(2)],
                      colLabels=["Scoring","NC","DAC","EP","TTC","Comfort"],cellLoc="center",
                      bbox=[0,0,1,1],colWidths=[.21,.13,.14,.13,.14,.21])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not r else "#EFF4FA" if r==1 else "#FFF3E8")
        cell.set_text_props(color="white" if not r else INK)
        if r==2 and c and comp[1,c-1]<comp[0,c-1]:
            cell.set_text_props(weight="bold",color="#AC1D31")
    items = [("Map road","#B6C7D3"),("OCC road","#A6D4C9"),("Road edge","#455E70"),
             ("Crosswalk","#F8D578"),("Walkway","#D8CABC"),("Vehicle",OBJ[0]),
             ("Pedestrian",OBJ[4]),("Bicycle",OBJ[2]),("Ego",INK)]
    for k,(label,col) in enumerate(items):
        x=.045+.104*k
        fig.text(x,.079,"■",color=col,fontsize=13)
        fig.text(x+.014,.08,label,fontsize=9,color=INK)
    fig.text(.045,.035,"White lines = QD road lines    ·    Object fill = QD voxel occupancy    ·    Object outlines = QD detections (≥ 0.30)    ·    Ego outlines every 1 s    ·    Points every 0.5 s",
             color=SLATE,fontsize=10)
    out = OUT / f"frame_{idx}.png"
    fig.savefig(out,dpi=180)
    plt.close(fig)
    print(out.resolve(),flush=True)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    tasks = list(examples())
    perception = None
    for item in tasks:
        idx, frame = item[:2]
        path = OUT / f"qd_full_{frame.token}.npz"
        if not path.exists():
            if perception is None:
                planner = QwenDriveForPlanning.from_pretrained(
                    MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
                vlm = planner.vlm
                del planner.planning_expert
                perception = QwenDrivePerception.from_pretrained(
                    MODEL/"perception",dtype=torch.bfloat16).cuda().eval()
                processor = PerceptionProcessor(AutoTokenizer.from_pretrained(MODEL))
                perception.attach(vlm.cuda().eval(),processor)
            print(f"Full frozen QD perception: frame {idx}",flush=True)
            inputs,meta = processor(frame,device="cpu")
            pred = perception.infer({k:v.cuda() for k,v in inputs.items()},meta,latent_only=False)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**{k:pred[k] for k in ("occ","map","boxes","scores","labels")})
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as data:
            draw(item,dict(data))


if __name__ == "__main__":
    main()
