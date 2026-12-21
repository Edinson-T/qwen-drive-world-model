"""Manual installer and geometry helpers for QD road distillation. No training."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CACHE = Path("outputs/qd_bev_128/train")
MODEL = Path("Qwen-Drive-1.0-4B/perception")
NAME = "qd_pseudo_sem_metric_v1.npy"


def grid(device):
    # Native BEV cell centers, x forward / y left. Cropped columns 72:200, rows 36:164.
    i = torch.arange(128, device=device, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid((i - 64) * .512, (i - 28) * .512, indexing="ij")
    return torch.stack((x / 30., y / 15.), -1)


def project(prob):
    assert prob.shape[1:] == (1, 200, 400)
    g = grid(prob.device)
    valid = (g.abs() < 1).all(-1)
    road = F.grid_sample(prob.float(), g[None].expand(len(prob), -1, -1, -1),
                         mode="bilinear", padding_mode="border", align_corners=False)
    return road[:, 0] * valid, valid


def load_head():
    from qwen_drive_perception import QwenDrivePerception
    model = QwenDrivePerception.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    return model.bev_modeling.head


@torch.no_grad()
def logits(head, array):
    z = torch.as_tensor(np.array(array), device="cuda", dtype=torch.bfloat16)
    padded = F.pad(z, (72, 0, 36, 36))
    out = head._append_map_preds({}, len(z), padded)["seg_preds"].float()
    assert out.shape == (len(z), 6, 200, 400)
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite map logits")
    return out


def check_geometry():
    config = json.loads((MODEL / "config.json").read_text())
    assert config["map_xbound"] == [-30, 30, .15]
    assert config["map_ybound"] == [-15, 15, .15]
    y, x = torch.meshgrid((torch.arange(200) + .5) * .15 - 15,
                          (torch.arange(400) + .5) * .15 - 30, indexing="ij")
    xy, valid = project(torch.stack((x, y))[:, None])
    expected = torch.zeros_like(valid)
    expected[35:93, :87] = True
    assert torch.equal(valid, expected)
    assert xy[:, ~valid].count_nonzero() == 0
    for r, c in [(35, 0), (63, 27), (64, 28), (92, 85), (92, 86)]:
        target = torch.tensor([-14.336 + (c+.5)*.512, -32.768 + (r+.5)*.512])
        # 29.952 m lies in the last map cell, beyond its center at 29.925 m.
        target[0].clamp_(max=29.925)
        torch.testing.assert_close(xy[:, r, c], target, atol=1e-5, rtol=0)
    print("Geometry OK: 5046/16384 road cells per source frame")


@torch.no_grad()
def rebuild():
    check_geometry()
    dense = np.load(CACHE / "qd_dense.npy", mmap_mode="r")
    old = np.load(CACHE / "qd_pseudo_sem.npy", mmap_mode="r")
    n = len(dense)
    assert dense.shape == (n, 256, 128, 128)
    assert old.shape == (n, 2, 128, 128) and old.dtype == np.uint8
    dest = CACHE / NAME
    tmp = dest.with_suffix(".partial.npy")
    if dest.exists():
        a = np.load(dest, mmap_mode="r")
        assert a.shape == (n, 3, 128, 128) and a.dtype == np.uint8
        print("Using completed cache", dest)
        return
    head = load_head()
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                    shape=(n, 3, 128, 128))
    for s in range(0, n, 16):
        sl = slice(s, min(s+16, n))
        p = logits(head, dense[sl]).softmax(1)[:, 1:2]
        road, valid = project(p)
        out[sl, 0] = old[sl, 0]
        out[sl, 1] = (road * 255).round().byte().cpu().numpy()
        out[sl, 2] = valid.byte().cpu().numpy() * 255
        if s == 0 or sl.stop % 2000 == 0 or sl.stop == n:
            print(f"Road labels {sl.stop}/{n}", flush=True)
    out.flush()
    mask = valid.cpu().numpy()
    for s in range(0, n, 128):
        a = out[s:s+128]
        assert np.array_equal(a[:, 0], old[s:s+128, 0])
        assert np.all(a[:, 2] == mask.astype(np.uint8)*255)
        assert not a[:, 1][:, ~mask].any()
    del out
    os.replace(tmp, dest)
    print("Verified unchanged dynamic targets and masked road targets:", dest)


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Unexpected source version near {old[:80]!r}")
    return s.replace(old, new)


def replace_between(s, start, end, new):
    i = s.index(start)
    j = s.index(end, i)
    return s[:i] + new + s[j:]


def training(s, version):
    s = s.replace("qd_pseudo_sem.npy", NAME)
    s = s.replace("[2, 128, 128] uint8 (Ch0=dynamic agents, Ch1=road)",
                  "[3, 128, 128] uint8 (dynamic agents, road, road validity)")
    s = once(s, f'outputs/wote_jepa_128_v{version}"',
             f'outputs/wote_jepa_128_v{version}_metric_v1"')
    s = once(s, "    y0_rd = sem0[:, 1:2]",
             """    y0_rd = sem0[:, 1:2]
    assert sem0.size(1) == 3 and sem_f_w.size(2) == 3
    mr0 = (sem0[:, 2:3] > .9999).float()""")
    s = replace_between(s, "    l0_rd = ", "    logf = ", """    rd0 = F.binary_cross_entropy_with_logits(log0[:, 1:2], y0_rd, reduction="none")
    l0_rd = (rd0 * mr0).sum() / mr0.sum().clamp_min(1.) + soft_dice_loss(log0[:, 1:2], y0_rd, mr0)

""")
    s = replace_between(s, "    lf_rd_bce =", "    std = ", """    # Channel 2 went through the same ego transform as the target.
    # Discard bilinear samples that blend in invalid source pixels.
    mrf = mf * (sem_f_w[:, :, 2:3] > .9999).float()
    rdf = F.binary_cross_entropy_with_logits(logf[:, :, 1:2], yf_rd, reduction="none")
    lf_rd_bce = (rdf * mrf).sum() / mrf.sum().clamp_min(1.)
    lf_rd_dice = soft_dice_loss(logf[:, :, 1:2], yf_rd, mrf)

""")
    # Show the same validity support for teacher and prediction, keeping dynamic labels.
    gt, pr = ("gt_seq", "pr_seq") if version == 3 else ("gt_s", "pr_s")
    s = once(s, "def render_sem(rd, dyn):", "def render_sem(rd, dyn, valid):")
    s = once(s, "        rgb[dyn > 0.45]", """        rgb[np.rot90(valid, k=1) < .9999] = [.38, .36, .42]
        rgb[dyn > 0.45]""")
    for key in (gt, pr):
        s = once(s, f"render_sem({key}[t, 1], {key}[t, 0])",
                 f"render_sem({key}[t, 1], {key}[t, 0], {gt}[t, 2])")
    return s.replace("QD GT", "QD teacher")


def visual(s):
    s = once(s, "qd_bev_comparison_v2", "qd_bev_comparison_metric_v1")
    s = once(s, "qd_pseudo_sem.npy", NAME)
    s = once(s, "def draw(i,j,name,title):", """from qd_map_alignment import load_head, logits
from matplotlib.colors import ListedColormap
dense = np.load(cache/"qd_dense.npy", mmap_mode="r")
map_head = load_head()
palette = ListedColormap(["#e8eef2","#9aaebf","#ffffff","#40566b","#f9d881","#d2c8bc"])

@lru_cache(maxsize=32)
def native_map(row):
    classes = logits(map_head, dense[row:row+1]).argmax(1)[0].byte().cpu().numpy()
    # Raster [left, forward] -> display [forward, right].
    return classes.T[:, ::-1]

def draw(i,j,name,title):""")
    s = replace_between(s, "    dyn,road =", "    grid_lat =", """    row = int(index[token])
    dyn = sem[row, 0].astype(float)/255
    classes = native_map(row)
    rgba = np.zeros((128,128,4), dtype=float)
    rgba[dyn >= .30] = [.91,.23,.17,.80]
    rgb = rgba.transpose(1,0,2)[:,::-1]

""")
    s = replace_between(s, "        ax.imshow(rgb", "        if dyn.max()", """        ax.set_facecolor("white")
        # Map head covers x in [-30,30], y in [-15,15]. Input BEV begins at x=-14.336.
        ax.imshow(classes, origin="lower", extent=(-15,15,-30,30), cmap=palette,
                  vmin=-.5, vmax=5.5, interpolation="nearest", zorder=0)
        ax.imshow(rgb, origin="lower", extent=(-32.768,32.768,-14.336,51.2),
                  interpolation="nearest", zorder=1)
        if ymax > 30:
            ax.hlines(30,-15,15,ls=":",color="#475569",lw=1,zorder=2)
            ax.text(-min(lat,15)+.4,30.3,"Map limit",fontsize=8,color="#475569")
""")
    s = s.replace("Red: QD occupancy", "Red: box-derived occupancy   |   White margins: no map")
    s = s.replace("if dyn.max()>.30:", "if dyn.min()<.30<dyn.max():")
    return s


def prepare():
    files = ["extract_qd_pseudo_sem.py", "train_wote_jepa_128_v3.py",
             "train_wote_jepa_128_v4.py", "visualize_e1_simple_v2.py", "visualize_e1_simple.py"]
    before = {name: (HERE/name).read_text() for name in files}
    marker = "# QD metric map v1\n"
    if all(s.startswith(marker) for s in before.values()):
        return {}
    s = before[files[0]]
    s = replace_between(s, "    # seg_preds:", "    return det_res, road_prob", """    from qd_map_alignment import project
    seg = head._append_map_preds({}, B, z200)["seg_preds"].float()
    road, valid = project(seg.softmax(dim=1)[:, 1:2])
    road_prob = road.cpu().numpy()
""")
    # Keep detection helpers and allow a fresh build even without the legacy cache.
    s = once(s, "    t0 = time.time()", """    from qd_map_alignment import check_geometry, grid, rebuild
    if Path("outputs/qd_bev_128/train/qd_pseudo_sem.npy").exists():
        return rebuild()
    check_geometry()
    support = ((grid("cpu").abs() < 1).all(-1).numpy().astype(np.uint8) * 255)
    t0 = time.time()""")
    s = once(s, 'out_path = Path("outputs/qd_bev_128/train/qd_pseudo_sem.npy")',
             f'final_path = Path("outputs/qd_bev_128/train/{NAME}")\n    out_path = final_path.with_suffix(".partial.npy")')
    s = once(s, "shape=(N, 2, H, W)", "shape=(N, 3, H, W)")
    s = once(s, "(e - s, 2, H, W)", "(e - s, 3, H, W)")
    s = once(s, "        out[s:e] = buf", "        buf[:, 2] = support\n        out[s:e] = buf")
    s = once(s, "    out.flush()", "    out.flush()\n    del out\n    out_path.replace(final_path)\n    out_path = final_path")
    after = {files[0]: s, files[1]: training(before[files[1]], 3),
             files[2]: training(before[files[2]], 4), files[3]: visual(before[files[3]]),
             files[4]: '''from pathlib import Path
import runpy
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("visualize_e1_simple_v2.py")), run_name="__main__")
'''}
    changes = {}
    for name, body in after.items():
        compile(marker + body, name, "exec")
        changes[HERE/name] = (before[name], marker + body)
    return changes


def verify_losses(changes):
    # CPU-only synthetic test. Extract the actual patched functions without importing trainers.
    import ast
    funcs = {}
    for v in (3, 4):
        path = HERE/f"train_wote_jepa_128_v{v}.py"
        src = changes[path][1] if path in changes else path.read_text()
        for node in ast.parse(src).body:
            if isinstance(node, ast.FunctionDef) and (node.name.endswith("_sem_distill_loss")
                    or node.name in ("focal_bce_with_logits", "soft_dice_loss")):
                funcs[node.name] = node
    env = {"torch": torch, "F": F}
    exec(compile(ast.Module(list(funcs.values()), type_ignores=[]), "<loss check>", "exec"), env)
    from types import SimpleNamespace
    model = SimpleNamespace(sem_probe=torch.nn.Identity())
    for name in ("frozen_qd_sem_distill_loss", "calibrated_sem_distill_loss"):
        h = torch.zeros(1, 2, 4, 4, requires_grad=True)
        f = torch.zeros(1, 2, 2, 4, 4, requires_grad=True)
        a = torch.zeros(1, 3, 4, 4)
        b = torch.zeros(1, 2, 3, 4, 4)
        a[:, 2, 0] = 1
        b[:, :, 2, 1] = 1
        b[:, :, 2, 2] = .5
        loss, _ = env[name](model,h,f,a,b,torch.ones(1,2,1,4,4),torch.tensor([[1.,0.]]))
        loss.backward()
        assert torch.equal(h.grad[:,1] != 0, a[:,2] == 1)
        assert torch.equal(f.grad[:,0,1] != 0, b[:,0,2] == 1)
        assert not f.grad[:,1].any() and h.grad[:,0].all() and f.grad[:,0,0].all()
    print("v3/v4 synthetic road and dynamic gradient checks passed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    check_geometry()
    changes = prepare()
    verify_losses(changes)
    if args.apply and changes:
        import tempfile
        backup = Path(tempfile.mkdtemp(prefix="qd_map_before_", dir="outputs"))
        for path, (old, new) in changes.items():
            (backup/path.name).write_text(old)
        print("Original scripts saved to", backup)
        for path, (old, new) in changes.items():
            tmp = path.with_suffix(".metric.tmp")
            tmp.write_text(new)
            tmp.chmod(path.stat().st_mode)
            os.replace(tmp, path)
        print("Installed metric map correction")
