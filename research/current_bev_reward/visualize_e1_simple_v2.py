# QD metric map v1
from pathlib import Path
import json
import pickle
from PIL import Image
from functools import lru_cache

src = Path("research/current_bev_reward/visualize_e1_trajectories.py").read_text()
assert "def xy(path):" in src
exec(src.split("def xy(path):")[0])

OUT = ROOT / "qd_bev_comparison_metric_v1"
OUT.mkdir(exist_ok=True)

cache = Path("outputs/qd_bev_128/train")
sem = np.load(cache/"qd_pseudo_sem_metric_v1.npy", mmap_mode="r")
index = json.loads((cache/"qd_dense_index.json").read_text())

meta = Path("outputs/navsim_rm_10000/cohort_metadata")
ip = meta.parent/"cohort_index.json"
cohort = json.loads(ip.read_text()) if ip.exists() else {}

roots = [
    p for p in Path("outputs").glob("navsim*/sensors")
    if "test" not in str(p).lower()
]

@lru_cache(maxsize=3)
def load_log(path):
    with open(path,"rb") as f:
        return pickle.load(f)

def camera(i):
    token = str(tokens[i])
    spec = cohort.get(token,{})
    log = str(spec.get("log",drives[i]))
    path = meta/(log if log.endswith(".pkl") else log+".pkl")
    if not path.exists():
        return None
    frame = next(
        (f for f in load_log(path) if str(f["token"])==token),None
    )
    if frame is None:
        return None
    rel = frame["cams"]["CAM_F0"]["data_path"]
    for root in roots:
        p = root/rel
        if p.is_file():
            with Image.open(p) as im:
                return np.asarray(im.convert("RGB"))
    print("Missing camera:",rel)
    return None

def draw_traj(ax,path,color,style="-",lw=3):
    p = np.vstack([np.zeros((1,2)),path[:,:2]])
    ax.plot(-p[:,1],p[:,0],style,color=color,lw=lw,zorder=5)
    if style=="-":
        ax.scatter(-p[1:,1],p[1:,0],s=35,color=color,
                   edgecolors="white",linewidths=.8,zorder=6)


from matplotlib.patches import Polygon

def ego_box(ax, pose, color, current=False, final=False):
    x,y,yaw = map(float,pose[:3])

    corners = np.array([
        [4.049, 1.1485],
        [4.049,-1.1485],
        [-1.127,-1.1485],
        [-1.127, 1.1485],
    ])

    c,s = np.cos(yaw),np.sin(yaw)
    rot = np.array([[c,-s],[s,c]])
    corners = corners @ rot.T + [x,y]
    p = np.column_stack([-corners[:,1],corners[:,0]])

    ax.add_patch(Polygon(
        p,closed=True,
        facecolor=color,
        edgecolor=color,
        alpha=.65 if current else (.22 if final else .07),
        zorder=3
    ))

    ax.add_patch(Polygon(
        p,closed=True,fill=False,
        edgecolor=color,
        linewidth=1.8 if current or final else 1.15,
        linestyle="-" if current or final else "--",
        alpha=1 if current or final else .65,
        zorder=4
    ))

    nose = p[:2].mean(0)
    center = p.mean(0)
    ax.plot(
        [center[0],nose[0]],[center[1],nose[1]],
        color=color,lw=1.5,zorder=4
    )

from qd_map_alignment import load_head, logits
from matplotlib.colors import ListedColormap
dense = np.load(cache/"qd_dense.npy", mmap_mode="r")
map_head = load_head()
palette = ListedColormap(["#e8eef2","#9aaebf","#ffffff","#40566b","#f9d881","#d2c8bc"])

@lru_cache(maxsize=32)
def native_map(row):
    classes = logits(map_head, dense[row:row+1]).argmax(1)[0].byte().cpu().numpy()
    # Raster [left, forward] -> display [forward, right].
    return classes.T[:, ::-1]

def draw(i,j,name,title):
    token = str(tokens[i])
    row = int(index[token])
    dyn = sem[row, 0].astype(float)/255
    classes = native_map(row)
    rgba = np.zeros((128,128,4), dtype=float)
    rgba[dyn >= .30] = [.91,.23,.17,.80]
    rgb = rgba.transpose(1,0,2)[:,::-1]

    grid_lat = -32.768+(np.arange(128)+.5)*.512
    grid_fwd = -14.336+(np.arange(128)+.5)*.512

    paths = poses[i,[0,j],:,:2]
    ymax = min(58,max(14,float(paths[:,:,0].max())+7))
    ymin = -4
    lat = min(32,max(
        7,
        float(np.abs(paths[:,:,1]).max())+4,
        (ymax-ymin)*.34
    ))

    fig,axes = plt.subplots(
        1,3,figsize=(17,6.8),
        gridspec_kw={"width_ratios":[1.45,1,1]}
    )
    delta = (y[i,j]-y[i,0])*100
    fig.suptitle(
        f"{title}     |     ΔPDMS {delta:+.2f}",
        fontsize=18,fontweight="bold",y=.98
    )

    img = camera(i)
    if img is not None:
        axes[0].imshow(img)
    else:
        axes[0].text(.5,.5,"Camera unavailable",
                     ha="center",transform=axes[0].transAxes)
    axes[0].axis("off")
    axes[0].set_title("Front Camera",fontsize=15,fontweight="bold")

    for k,(idx,label,color) in enumerate([
        (0,"QD-RL",BLUE),(j,name,ORANGE)
    ]):
        ax = axes[k+1]
        ax.set_facecolor("white")
        # Map head covers x in [-30,30], y in [-15,15]. Input BEV begins at x=-14.336.
        ax.imshow(classes, origin="lower", extent=(-15,15,-30,30), cmap=palette,
                  vmin=-.5, vmax=5.5, interpolation="nearest", zorder=0)
        ax.imshow(rgb, origin="lower", extent=(-32.768,32.768,-14.336,51.2),
                  interpolation="nearest", zorder=1)
        if ymax > 30:
            ax.hlines(30,-15,15,ls=":",color="#475569",lw=1,zorder=2)
            ax.text(-min(lat,15)+.4,30.3,"Map limit",fontsize=8,color="#475569")
        if dyn.min()<.30<dyn.max():
            ax.contour(
                grid_lat,grid_fwd,dyn.T[:,::-1],
                levels=[.30],colors=["#B91C1C"],
                linewidths=1.3,zorder=2
            )

        if k==1:
            draw_traj(ax,poses[i,0],BLUE,"--",1.8)

        for s in [1,3,5,7]:
            ego_box(
                ax,poses[i,idx,s],
                color,final=(s==7)
            )

        ego_box(ax,[0,0,0],"#172033",current=True)
        draw_traj(ax,poses[i,idx],color,lw=2.3)

        ax.set_xlim(-lat,lat)
        ax.set_ylim(ymin,ymax)

        ax.set_aspect("equal")
        ax.set_title(
            f"{label}\nPDMS {100*y[i,idx]:.2f}",
            fontsize=14,fontweight="bold",color=color
        )
        ax.set_xlabel("Lateral position (m)")
        ax.set_ylabel("Forward position (m)")
        ax.grid(alpha=.12)

    fig.text(.5,.035,
        "Blue: QD-RL   |   Orange: RM selection   |   "
        "Black: current ego   |   Dashed boxes: future ego   |   Red: box-derived occupancy   |   White margins: no map",
        ha="center",fontsize=11)
    fig.subplots_adjust(top=.84,bottom=.15,wspace=.18)
    return fig

with PdfPages(OUT/"comparison.pdf") as pdf:
    for folder,title,examples,chosen,name in groups:
        for i in examples:
            j = int(chosen[i])
            fig = draw(i,j,name,title)
            fig.savefig(OUT/f"{folder}_{va[i]}.png",
                        dpi=160,bbox_inches="tight")
            pdf.savefig(fig,bbox_inches="tight")
            plt.close(fig)
            print(f"{folder} frame={va[i]} "
                  f"{100*y[i,0]:.2f} -> {100*y[i,j]:.2f}")

print("Saved:",OUT.resolve())
