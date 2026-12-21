from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from train_scale import read_pool
from train_current_qd_oof import policy

ROOT = Path("outputs/e1_oracle_vs_off")
OUT = ROOT / "trajectory_comparison"
OUT.mkdir(parents=True, exist_ok=True)

RULE = (0.25, 0.02, 0.10)
BLUE = "#2563EB"
ORANGE = "#EA580C"
GREEN = "#059669"
RED = "#DC2626"
GRAY = "#CBD5E1"
INK = "#172033"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

off = np.load(ROOT / "diagnostic_off.npz", allow_pickle=False)
orc = np.load(ROOT / "diagnostic_oracle.npz", allow_pickle=False)

tok, drv, fields, scores, poses, comp, total = read_pool(
    Path("outputs/navsim_frenet_v2_smooth_train")
)

va = off["val_idx"]
assert np.array_equal(va, orc["val_idx"])
assert np.allclose(total[va], off["total"])
assert np.allclose(total[va], orc["total"])
assert np.array_equal(np.asarray(drv)[va].astype(str), off["drives"])

poses = np.asarray(poses)[va]
comp = np.asarray(comp)[va]
y = np.asarray(total)[va]
drives = np.asarray(drv)[va].astype(str)
tokens = np.asarray(tok)[va].astype(str)

assert poses.shape[1:3] == (16, 8), poses.shape

def picks(data):
    return policy(
        data["components"],
        data["risks"],
        data["delta"],
        *RULE
    )

po = picks(off)
pr = picks(orc)
ids = np.arange(len(va))

go = y[ids, po] - y[:, 0]
gr = y[ids, pr] - y[:, 0]

print(f"Frames: {len(va)}")
print(f"QD-RL:     {100*y[:,0].mean():.3f}")
print(f"OFF-RM:    {100*y[ids,po].mean():.3f}")
print(f"ORACLE-RM: {100*y[ids,pr].mean():.3f}")

# assert abs(100*y[ids,po].mean()-94.998) < 0.01
# assert abs(100*y[ids,pr].mean()-94.681) < 0.01

def diverse_examples(mask, value, n=4):
    candidates = np.flatnonzero(mask)
    ranked = candidates[np.argsort(-value[candidates])]
    selected = []
    used = set()

    for i in ranked:
        if drives[i] not in used:
            selected.append(i)
            used.add(drives[i])
        if len(selected) == n:
            break

    if len(selected) < n:
        for i in ranked:
            if i not in selected:
                selected.append(i)
            if len(selected) == n:
                break

    return selected

groups = [
    (
        "01_off_wins", "OFF-RM | Successful selection",
        diverse_examples(go > 1e-6, go), po, "OFF-RM"
    ),
    (
        "02_off_failures", "OFF-RM | Failed selection",
        diverse_examples(go < -1e-6, -go), po, "OFF-RM"
    ),
    (
        "03_oracle_wins", "ORACLE-RM | Successful selection",
        diverse_examples(gr > 1e-6, gr), pr, "ORACLE-RM"
    ),
    (
        "04_oracle_misses", "ORACLE-RM | Missed opportunity",
        diverse_examples(
            (go > 1e-6) & (gr <= 1e-6), go-gr
        ), pr, "ORACLE-RM"
    ),
]

def xy(path):
    path = np.asarray(path)
    return np.vstack([np.zeros((1, 2)), path[:, :2]])

def speed(path):
    p = xy(path)
    return np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.5

def draw_path(ax, path, color, lw=2.8, ls="-", alpha=1,
              zorder=5, dots=True):
    p = xy(path)
    ax.plot(
        -p[:,1], p[:,0],
        color=color, lw=lw, ls=ls, alpha=alpha,
        solid_capstyle="round", zorder=zorder
    )
    if dots:
        ax.scatter(
            -p[1:,1], p[1:,0],
            s=27, c=color, edgecolors="white",
            linewidths=0.7, zorder=zorder+1
        )

def metric_string(c):
    return (
        f"NC {c[0]:.2f}   DAC {c[1]:.2f}   "
        f"EP {c[2]:.2f}   TTC {c[3]:.2f}   "
        f"Comfort {c[4]:.2f}"
    )

def make_plot(i, chosen, title, model_name, miss=False):
    base = poses[i,0]
    selected = poses[i,chosen]
    delta = 100*(y[i,chosen]-y[i,0])

    fig = plt.figure(figsize=(11.5, 10.5))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[3.5, 1],
        left=.085, right=.965, bottom=.095, top=.825,
        hspace=.34, wspace=.23
    )

    fig.suptitle(
        title, fontsize=18, fontweight="bold",
        color=INK, y=.975
    )

    color = GREEN if delta > 1e-5 else RED if delta < -1e-5 else INK
    fig.text(
        .5, .933,
        f"PDMS change  {delta:+.2f} points",
        ha="center", color=color, fontsize=14,
        fontweight="bold"
    )

    fig.text(
        .5, .902,
        f"navtrain VAL   |   Frame {va[i]}   |   "
        f"Drive {drives[i]}",
        ha="center", color="#64748B", fontsize=9
    )

    all_xy = poses[i,:,:,:2]
    xmax = max(6.0, float(np.max(np.abs(all_xy[:,:,1])))+2)
    ymax = max(12.0, float(np.max(all_xy[:,:,0]))+3)
    ymin = min(-3.0, float(np.min(all_xy[:,:,0]))-1)
    xmax = max(xmax, (ymax-ymin)*0.32)

    for k, (name, idx, col) in enumerate([
        ("QD-RL baseline", 0, BLUE),
        (model_name, chosen, ORANGE),
    ]):
        ax = fig.add_subplot(gs[0,k])
        ax.set_facecolor("#F8FAFC")
        ax.set_axisbelow(True)

        for candidate in poses[i]:
            draw_path(
                ax, candidate, GRAY,
                lw=1.0, alpha=.85, zorder=1, dots=False
            )

        if k == 1:
            draw_path(
                ax, base, BLUE,
                lw=2.1, ls="--", alpha=.85,
                zorder=3, dots=False
            )

        if miss and k == 1:
            draw_path(
                ax, poses[i,po[i]], GREEN,
                lw=2.1, ls=":", zorder=4, dots=False
            )

        draw_path(ax, poses[i,idx], col)

        ax.scatter(
            0, 0, marker="^", s=125, color=INK,
            edgecolors="white", linewidths=1.1, zorder=9
        )

        ax.set_xlim(-xmax, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="#E2E8F0", lw=.75)
        ax.set_xlabel("Lateral position, right positive (m)")
        ax.set_ylabel("Forward position (m)")

        ax.set_title(
            f"{name}   |   Candidate {idx}\n"
            f"PDMS  {100*y[i,idx]:.2f}",
            fontsize=13, fontweight="bold", color=col, pad=10
        )

        ax.text(
            .5, -.135, metric_string(comp[i,idx]),
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=8.5, color=INK
        )

    ax = fig.add_subplot(gs[1,:])
    t = np.arange(1,9)*.5

    for p in poses[i]:
        ax.plot(t, speed(p), color=GRAY, lw=.9, alpha=.7)

    ax.plot(
        t, speed(base), "o--",
        color=BLUE, lw=2.2, ms=5, label="QD-RL"
    )
    ax.plot(
        t, speed(selected), "o-",
        color=ORANGE, lw=2.2, ms=5, label=model_name
    )

    if miss:
        ax.plot(
            t, speed(poses[i,po[i]]), "o:",
            color=GREEN, lw=2.0, ms=4,
            label=f"OFF-RM ({100*y[i,po[i]]:.2f} PDMS)"
        )

    ax.set_xticks(t)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Segment speed (m/s)")
    ax.set_title("Longitudinal behavior", fontweight="bold")
    ax.grid(True, color="#E2E8F0", lw=.75)
    ax.legend(loc="best", ncol=3, frameon=False)

    fig.text(
        .5, .025,
        "Gray lines: 16 candidate trajectories   |   "
        "Markers: 0.5 s intervals   |   "
        "Scores: ground-truth candidate evaluation",
        ha="center", color="#64748B", fontsize=9
    )
    return fig

with PdfPages(OUT / "trajectory_comparison.pdf") as pdf:
    for folder, title, examples, picks_arr, model_name in groups:
        dest = OUT / folder
        dest.mkdir(exist_ok=True)
        print(f"\n{folder}: {len(examples)} examples")

        for n, i in enumerate(examples, 1):
            j = int(picks_arr[i])
            fig = make_plot(
                i, j, title, model_name,
                miss=folder.startswith("04")
            )

            name = dest / f"{n:02d}_frame_{va[i]}.png"
            fig.savefig(name, dpi=180, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            print(
                f"  frame={va[i]} candidate={j} "
                f"QD={100*y[i,0]:.2f} "
                f"OFF={100*y[i,po[i]]:.2f} "
                f"ORACLE={100*y[i,pr[i]]:.2f}"
            )

print(f"\nSaved to {OUT.resolve()}")
