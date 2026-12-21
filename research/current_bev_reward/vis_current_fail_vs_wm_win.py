"""Find real navtest cases: (1) Current RM crashes -> WM+RM avoids (same scene), (2) QD-RL crashes -> WM+RM rescues. Render clean 4-panel figures."""
import json, pickle
from pathlib import Path
from PIL import Image
import numpy as np, torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.colors import ListedColormap

import strat6k_future_rm as m
from extract_qd_pseudo_sem import decode_batch, make_grid, rasterize_boxes
from qd_map_alignment import grid as map_grid, load_head, logits
from qwen_drive_perception import QwenDrivePerception
from train_bev_wm import BEV_BOUNDS, make_base_grid, rel_transform, warp_seq
from train_current_qd_oof import policy
from train_scale import read_pool
from train_two_stage_wm_rm import LatentAxialWM128HistAxial

BLUE, ORANGE, GREEN, GRAY, INK = "#2563EB", "#EA580C", "#059669", "#94A3B8", "#172033"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK})
PALETTE = ListedColormap(["#e8eef2", "#9aaebf", "#b8c7d4", "#40566b", "#f9d881", "#d2c8bc"])
GRID_LAT = -32.768 + (np.arange(128) + 0.5) * 0.512
GRID_FWD = -14.336 + (np.arange(128) + 0.5) * 0.512
EXT = [-32.768, 32.768, -14.336, 51.2]


def ego_box(ax, pose, color, current=False, final=False):
    x, y, yaw = map(float, pose[:3])
    corners = np.array([[4.049, 1.1485], [4.049, -1.1485], [-1.127, -1.1485], [-1.127, 1.1485]])
    c, s = np.cos(yaw), np.sin(yaw)
    corners = corners @ np.array([[c, -s], [s, c]]).T + [x, y]
    p = np.column_stack([-corners[:, 1], corners[:, 0]])
    ax.add_patch(Polygon(p, closed=True, facecolor=color, edgecolor=color,
                         alpha=0.65 if current else (0.22 if final else 0.07), zorder=3))
    ax.add_patch(Polygon(p, closed=True, fill=False, edgecolor=color,
                         linewidth=1.8 if current or final else 1.15,
                         linestyle="-" if current or final else "--",
                         alpha=1.0 if current or final else 0.65, zorder=4))
    nose, center = p[:2].mean(0), p.mean(0)
    ax.plot([center[0], nose[0]], [center[1], nose[1]], color=color, lw=1.5, zorder=4)


def draw_traj(ax, path, color, lw=2.6, ms=30):
    p = np.vstack([np.zeros((1, 2)), path[:, :2]])
    ax.plot(-p[:, 1], p[:, 0], "-", color=color, lw=lw, zorder=5)
    ax.scatter(-p[1:, 1], p[1:, 0], s=ms, color=color, edgecolors="white", linewidths=0.7, zorder=6)


def render_4panel(cam, cls_d, dyn_d, poses_i, comp_i, total_i, pick_j, right_label, right_color, suptitle_tag, out_png):
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 6.6), gridspec_kw={"width_ratios": [1.35, 0.95, 1.0, 1.0]})

    axes[0].imshow(cam)
    axes[0].set_title("Front Camera", fontsize=12, fontweight="bold", pad=8)
    axes[0].axis("off")

    ax_c = axes[1]
    ax_c.set_facecolor("#F8FAFC")
    for k in range(16):
        if k in (0, pick_j):
            continue
        p = np.vstack([np.zeros((1, 2)), poses_i[k, :, :2]])
        ax_c.plot(-p[:, 1], p[:, 0], color=GRAY, lw=1.5, alpha=0.85, zorder=2)
    draw_traj(ax_c, poses_i[0], BLUE, lw=2.6, ms=26)
    draw_traj(ax_c, poses_i[pick_j], right_color, lw=2.8, ms=28)
    ax_c.scatter([0], [0], marker="^", s=70, color="#1E293B", zorder=7)
    all_xy = poses_i[:, :, :2]
    x_max = max(5.5, float(all_xy[..., 0].max()) + 1.5)
    y_lim = max(1.8, float(np.abs(all_xy[..., 1]).max()) + 0.8)
    ax_c.set_xlim(-y_lim, y_lim); ax_c.set_ylim(-0.5, x_max)
    ax_c.grid(alpha=0.35, linestyle="--", linewidth=0.7)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)
    ax_c.set_xlabel("Lateral position (m)"); ax_c.set_ylabel("Forward position (m)")
    ax_c.set_title("16 Candidates", fontsize=12, fontweight="bold", pad=8)

    paths = poses_i[[0, pick_j], :, :2]
    ymax = min(46.0, max(14.0, float(paths[:, :, 0].max()) + 8.0))
    ymin = -4.0
    lat = min(18.0, max(7.0, float(np.abs(paths[:, :, 1]).max()) + 4.5, (ymax - ymin) * 0.36))

    for ax, cand, color, label in [(axes[2], 0, BLUE, "QD-RL"), (axes[3], pick_j, right_color, right_label)]:
        ax.imshow(cls_d, origin="lower", cmap=PALETTE, vmin=0, vmax=5, extent=EXT, interpolation="nearest", zorder=0)
        ax.contourf(GRID_LAT, GRID_FWD, dyn_d, levels=[0.30, 1.1], colors=["#e83b2b"], alpha=0.72, zorder=1)
        ax.contour(GRID_LAT, GRID_FWD, dyn_d, levels=[0.30], colors=["#991b1b"], linewidths=1.0, zorder=2)

        ego_box(ax, [0, 0, 0], "#1E293B", current=True)
        for st in (1, 3, 5):
            ego_box(ax, poses_i[cand, st], color)
        ego_box(ax, poses_i[cand, -1], color, final=True)
        draw_traj(ax, poses_i[cand], color, lw=2.5, ms=26)

        ax.set_xlim(-lat, lat); ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_xlabel("Lateral position (m)"); ax.set_ylabel("Forward position (m)")
        ax.set_title(f"{label}\nPDMS {total_i[cand]*100:.2f}", fontsize=12, fontweight="bold", color=color, pad=8)
        c = comp_i[cand]
        ax.text(0.5, -0.14, f"NC {c[0]:.2f}  DAC {c[1]:.2f}  EP {c[2]:.2f}  TTC {c[3]:.2f}  Comf {c[4]:.2f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=9.0, color=INK)

    delta = (total_i[pick_j] - total_i[0]) * 100.0
    fig.suptitle(f"{right_label} | {suptitle_tag}    |    ΔPDMS {delta:+.2f}", fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.025, f"Blue: QD-RL  |  {right_label}: highlighted  |  Gray: other candidates  |  Black: current ego  |  Dashed: future ego  |  Red: QD occupancy",
             ha="center", va="bottom", fontsize=9.5, color="#334155")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.84, bottom=0.22, wspace=0.26)
    fig.savefig(out_png, dpi=160); plt.close(fig)
    print("Saved ->", out_png, flush=True)


def main():
    out_dir = Path("outputs/two_stage_wm_rm_v1/ppt_cases")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok, drv, _, _, poses, comp, total = read_pool(Path("outputs/navsim_frenet_v2_smooth_navtest"))
    poses, comp, total = np.asarray(poses, np.float32), np.asarray(comp, np.float32), np.asarray(total, np.float32)

    test_cache = Path("outputs/qd_bev_128/test")
    idx_map = json.loads((test_cache / "qd_dense_index.json").read_text())
    dense_mm = np.load(test_cache / "qd_dense.npy", mmap_mode="r")
    tok_to_i = {str(t): i for i, t in enumerate(tok)}
    sdir = Path("outputs/navsim_navtest_current_bev/sensors")

    # Collect full-history navtest frames + CAM_F0 paths
    hist_info = {}
    for p in sorted(Path("outputs/navsim_navtest_current_bev/cohort_metadata").glob("*.pkl")):
        frames = pickle.load(p.open("rb"))
        for j, a in enumerate(frames):
            i = tok_to_i.get(str(a["token"]))
            if i is None or j < 3:
                continue
            rows, tfs, ok = [], [], True
            for off in (-3, -2, -1, 0):
                b = frames[j + off]
                bt = str(b["token"])
                if bt in idx_map and abs((b["timestamp"] - a["timestamp"]) / 1e6 - off * 0.5) < 0.08:
                    rows.append(idx_map[bt]); tfs.append(rel_transform(a, b))
                else:
                    ok = False; break
            if ok:
                cam_p = sdir / a["cams"]["CAM_F0"]["data_path"]
                if cam_p.is_file():
                    hist_info[i] = (rows, np.stack(tfs).astype(np.float32), cam_p)

    # Load Current RM (162d rear-axle) & Two-Stage WM+RM
    cur_rm = m.UpgradedCurrentRMFull().cuda().eval()
    cur_rm.load_state_dict(torch.load("outputs/ablation_rear_axle_offsets/new_rear_axle.pt", map_location="cpu", weights_only=True))

    base_rm = m.UpgradedCurrentRMFull().cuda().eval()
    base_rm.load_state_dict(torch.load("outputs/strat6k_future_rm_rear_axle/best.pt", map_location="cpu", weights_only=True))
    enc = base_rm.encoder.eval()
    wm_rm_head = base_rm.rm_head.eval()
    wm = LatentAxialWM128HistAxial(dim=128, depth=3, heads=4, grad_ckpt=False).cuda().eval()
    ckpt = torch.load("outputs/two_stage_wm_rm_v1/two_stage_best.pt", map_location="cpu", weights_only=True)
    wm.load_state_dict(ckpt["wm"]); wm_rm_head.load_state_dict(ckpt["rm_head"])
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")

    # Scan candidate scenes: (A) QD safe, Current RM crashes (NC=0), WM+RM stays safe; (B) QD crashes, Current RM fails, WM+RM rescues
    ids_a = [i for i in hist_info if total[i, 0] > 0.95 and (comp[i, 1:, 0] < 0.5).any()]
    ids_b = [i for i in hist_info if (comp[i, 0, 0] < 0.5 or comp[i, 0, 1] < 0.5) and total[i].max() > 0.95]

    case_a, case_b = None, None

    @torch.no_grad()
    def infer_one(i):
        rows, tfs, _ = hist_info[i]
        hb = torch.from_numpy(np.stack([np.array(dense_mm[r], dtype=np.float32) for r in rows])[None]).cuda()
        htf = torch.from_numpy(tfs[None]).cuda()
        ps = torch.from_numpy(poses[i : i + 1]).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            plc, rlc, dc = cur_rm(hb[:, -1], ps)
            h_w, _ = warp_seq(hb, htf, xx, yy, fill_ref=hb[:, -1])
            h_hist = enc(h_w.reshape(4, 256, 128, 128), apply_aug=False).view(1, 4, 128, 128, 128)
            h_seq = torch.cat((h_hist[:, -1:], wm(h_hist, steps=4)), dim=1)
            plw, rlw, dw = wm_rm_head(ps, h_seq)
        pk_cur = int(policy(torch.sigmoid(plc.float()).cpu().numpy(), torch.sigmoid(rlc.float()).cpu().numpy(), dc.float().cpu().numpy(), 0.25, 0.01, 0.10)[0])
        pk_wm = int(m.pick(torch.sigmoid(plw.float()).cpu().numpy(), torch.sigmoid(rlw.float()).cpu().numpy())[0])
        return pk_cur, pk_wm

    for i in ids_a:
        pk_c, pk_w = infer_one(i)
        if comp[i, pk_c, 0] < 0.5 and total[i, pk_c] < 0.05 and total[i, pk_w] > 0.95:
            case_a = (i, pk_c, pk_w)
            print(f"[Found Case A: Current RM Crash -> WM+RM Safe] navtest idx={i}, QD={total[i,0]*100:.1f}, CurRM=Cand {pk_c} ({total[i,pk_c]*100:.1f}), WM+RM=Cand {pk_w} ({total[i,pk_w]*100:.1f})", flush=True)
            break

    for i in ids_b:
        pk_c, pk_w = infer_one(i)
        if total[i, pk_c] < 0.10 and total[i, pk_w] > 0.95 and comp[i, pk_w, 0] > 0.9 and comp[i, pk_w, 1] > 0.9:
            case_b = (i, pk_c, pk_w)
            print(f"[Found Case B: QD-RL & CurRM Fail -> WM+RM Rescues] navtest idx={i}, QD={total[i,0]*100:.1f}, CurRM=Cand {pk_c} ({total[i,pk_c]*100:.1f}), WM+RM=Cand {pk_w} ({total[i,pk_w]*100:.1f})", flush=True)
            break

    # Decode crisp official map + 3D boxes for the selected navtest frames
    perc = QwenDrivePerception.from_pretrained(Path("Qwen-Drive-1.0-4B/perception"), dtype=torch.bfloat16).cuda().eval()
    head, tr = perc.bev_modeling.head, perc.bev_modeling.head.transformer
    map_head = load_head()
    gx, gy = make_grid(flip_y=False)

    def decode_bev_for_idx(i):
        r0 = hist_info[i][0][-1]
        z0 = np.array(dense_mm[r0 : r0 + 1], dtype=np.float16)
        raw_log = logits(map_head, z0).float()
        g = map_grid(raw_log.device)[None]
        valid_m = (g.abs() < 1.0).all(-1)
        al = F.grid_sample(raw_log, g, mode="bilinear", padding_mode="border", align_corners=False)
        cls_d = al.argmax(1).byte(); cls_d[~valid_m] = 0
        cls_d = cls_d[0].cpu().numpy().T[:, ::-1]
        det_res, _ = decode_batch(head, tr, torch.from_numpy(z0).cuda())
        dyn = rasterize_boxes(det_res[0]["boxes"], det_res[0]["scores"], det_res[0]["labels"], gx, gy)
        dyn_d = dyn.T[:, ::-1]
        cam = np.asarray(Image.open(hist_info[i][2]).convert("RGB"))
        return cam, cls_d, dyn_d

    if case_a:
        i, pk_c, pk_w = case_a
        cam, cls_d, dyn_d = decode_bev_for_idx(i)
        render_4panel(cam, cls_d, dyn_d, poses[i], comp[i], total[i], pk_c,
                      "Current RM", ORANGE, "Failed selection (Collision)", out_dir / f"01_current_rm_crash_idx{i}.png")
        render_4panel(cam, cls_d, dyn_d, poses[i], comp[i], total[i], pk_w,
                      "WM + RM", GREEN, "Safe selection (Avoids Collision)", out_dir / f"02_wm_rm_fixed_same_idx{i}.png")

    if case_b:
        i, pk_c, pk_w = case_b
        cam, cls_d, dyn_d = decode_bev_for_idx(i)
        render_4panel(cam, cls_d, dyn_d, poses[i], comp[i], total[i], pk_c,
                      "Current RM", ORANGE, "Fails to rescue baseline crash", out_dir / f"03_current_rm_fail_rescue_idx{i}.png")
        render_4panel(cam, cls_d, dyn_d, poses[i], comp[i], total[i], pk_w,
                      "WM + RM", GREEN, "Rescues baseline failure", out_dir / f"04_wm_rm_rescue_idx{i}.png")


if __name__ == "__main__":
    main()
