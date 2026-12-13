# QD metric map v1
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from qwen_drive_perception import QwenDrivePerception

# 与 qd_bev_128 完全一致的物理网格:
# z200[:, :, 36:164, 72:200] = z128, pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 5.4], cell = 0.512m
CELL = 102.4 / 200.0  # 0.512
X_MIN = -51.2 + 72 * CELL  # -14.336
Y_MIN = -51.2 + 36 * CELL  # -32.768
H, W = 128, 128

def make_grid(flip_y: bool = False):
    # row (dim H) -> y, col (dim W) -> x
    xs = X_MIN + (np.arange(W, dtype=np.float32) + 0.5) * CELL
    ys = Y_MIN + (np.arange(H, dtype=np.float32) + 0.5) * CELL
    if flip_y:
        ys = -ys
    yy, xx = np.meshgrid(ys, xs, indexing="ij")  # [128, 128]
    return xx, yy

def rasterize_boxes(boxes, scores, labels, xx, yy, score_thr=0.30):
    mask = np.zeros((H, W), dtype=np.float32)
    keep = (scores >= score_thr) & np.isin(labels, [0, 2, 4])  # vehicle, bicycle, pedestrian
    if not np.any(keep):
        return mask
    bx = boxes[keep]
    sc = scores[keep]
    for b, s in zip(bx, sc):
        cx, cy, l, w, yaw = float(b[0]), float(b[1]), max(float(b[3]), 1.2), max(float(b[4]), 1.0), float(b[6])
        dx = xx - cx
        dy = yy - cy
        c, sn = np.cos(-yaw), np.sin(-yaw)
        lx = dx * c - dy * sn
        ly = dx * sn + dy * c
        inside = (np.abs(lx) <= l * 0.55) & (np.abs(ly) <= w * 0.55)
        if np.any(inside):
            mask[inside] = np.maximum(mask[inside], float(s))
    return mask

@torch.no_grad()
def decode_batch(head, tr, z128_b):
    B = z128_b.shape[0]
    bev_h, bev_w = head.bev_h, head.bev_w
    z200 = torch.zeros(B, 256, bev_h, bev_w, device=z128_b.device, dtype=torch.bfloat16)
    z200[:, :, 36:164, 72:200] = z128_b.to(torch.bfloat16)
    bev_embed = z200.permute(0, 2, 3, 1).reshape(B, bev_h * bev_w, 256)

    obj_q = head.query_embedding.weight.to(torch.bfloat16)
    q_pos, q = torch.split(obj_q, tr.embed_dims, dim=1)
    q_pos = q_pos.unsqueeze(0).expand(B, -1, -1)
    q = q.unsqueeze(0).expand(B, -1, -1)
    ref_pts = tr.reference_points(q_pos).sigmoid()

    inter_states, inter_refs = tr.decoder(
        query=q.permute(1, 0, 2), key=None, value=bev_embed.permute(1, 0, 2),
        query_pos=q_pos.permute(1, 0, 2), reference_points=ref_pts,
        reg_branches=head.reg_branches, cls_branches=head.cls_branches,
        spatial_shapes=q.new_tensor([[bev_h, bev_w]], dtype=torch.long),
        level_start_index=q.new_zeros((1,), dtype=torch.long),
    )
    hs = inter_states.permute(0, 2, 1, 3)
    cls_l, box_l = [], []
    for lvl in range(hs.shape[0]):
        ref = torch.logit((ref_pts if lvl == 0 else inter_refs[lvl - 1]).clamp(1e-5, 1 - 1e-5))
        cls_l.append(head.cls_branches[lvl](hs[lvl]))
        tmp = head.reg_branches[lvl](hs[lvl])
        tmp[..., 0:2] = (tmp[..., 0:2] + ref[..., 0:2]).sigmoid()
        tmp[..., 4:5] = (tmp[..., 4:5] + ref[..., 2:3]).sigmoid()
        tmp[..., 0:1] = tmp[..., 0:1] * (head.pc_range[3] - head.pc_range[0]) + head.pc_range[0]
        tmp[..., 1:2] = tmp[..., 1:2] * (head.pc_range[4] - head.pc_range[1]) + head.pc_range[1]
        tmp[..., 4:5] = tmp[..., 4:5] * (head.pc_range[5] - head.pc_range[2]) + head.pc_range[2]
        box_l.append(tmp)
    outs = {"all_cls_scores": torch.stack(cls_l), "all_bbox_preds": torch.stack(box_l)}
    det_res = head.get_bboxes(outs, [{} for _ in range(B)])

    from qd_map_alignment import project
    seg = head._append_map_preds({}, B, z200)["seg_preds"].float()
    road, valid = project(seg.softmax(dim=1)[:, 1:2])
    road_prob = road.cpu().numpy()
    return det_res, road_prob

def main():
    from qd_map_alignment import check_geometry, grid, rebuild
    if Path("outputs/qd_bev_128/train/qd_pseudo_sem.npy").exists():
        return rebuild()
    check_geometry()
    support = ((grid("cpu").abs() < 1).all(-1).numpy().astype(np.uint8) * 255)
    t0 = time.time()
    perc = QwenDrivePerception.from_pretrained(Path("Qwen-Drive-1.0-4B/perception"), dtype=torch.bfloat16).cuda().eval()
    head = perc.bev_modeling.head
    tr = head.transformer

    dense_path = Path("outputs/qd_bev_128/train/qd_dense.npy")
    dense = np.load(dense_path, mmap_mode="r")
    N = dense.shape[0]

    # 1. 自动用前 32 帧校验 y 轴符号（车框内 z128 L2 范数应显著高于背景）
    x_chk = torch.from_numpy(np.array(dense[:32])).cuda()
    det_chk, _ = decode_batch(head, tr, x_chk)
    znorm = np.linalg.norm(np.array(dense[:32], dtype=np.float32), axis=1)  # [32, 128, 128]
    ratios = {}
    for fy in [False, True]:
        xx, yy = make_grid(flip_y=fy)
        in_vals, out_vals = [], []
        for i in range(32):
            m = rasterize_boxes(det_chk[i]["boxes"], det_chk[i]["scores"], det_chk[i]["labels"], xx, yy) > 0.3
            if m.sum() > 10:
                in_vals.append(znorm[i][m].mean())
                out_vals.append(znorm[i][~m].mean())
        ratios[fy] = float(np.mean(in_vals) / max(np.mean(out_vals), 1e-6))
    best_fy = max(ratios, key=ratios.get)
    print(f"[Alignment Check] norm ratio inside/outside boxes: flip_y=False -> {ratios[False]:.3f}, flip_y=True -> {ratios[True]:.3f} | Using flip_y={best_fy}", flush=True)
    xx, yy = make_grid(flip_y=best_fy)

    # 2. 全量 10,000 帧提取 -> [N, 2, 128, 128] uint8 (327 MB)
    final_path = Path("outputs/qd_bev_128/train/qd_pseudo_sem_metric_v1.npy")
    out_path = final_path.with_suffix(".partial.npy")
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(N, 3, H, W))
    bs = 16
    dyn_pix_sum = 0.0
    for s in range(0, N, bs):
        e = min(s + bs, N)
        xb = torch.from_numpy(np.array(dense[s:e])).cuda()
        det_res, road_prob = decode_batch(head, tr, xb)
        buf = np.zeros((e - s, 3, H, W), dtype=np.uint8)
        for i in range(e - s):
            dm = rasterize_boxes(det_res[i]["boxes"], det_res[i]["scores"], det_res[i]["labels"], xx, yy)
            buf[i, 0] = np.clip(dm * 255.0, 0, 255).astype(np.uint8)
            buf[i, 1] = np.clip(road_prob[i] * 255.0, 0, 255).astype(np.uint8)
            dyn_pix_sum += (dm > 0.3).mean()
        buf[:, 2] = support
        out[s:e] = buf
        if (s // bs) % 100 == 0 or e == N:
            print(f"  [{e:5d}/{N}] elapsed={time.time()-t0:.1f}s | avg dyn coverage={dyn_pix_sum/e*100:.2f}%", flush=True)
    out.flush()
    del out
    out_path.replace(final_path)
    out_path = final_path
    print(f"Saved -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
