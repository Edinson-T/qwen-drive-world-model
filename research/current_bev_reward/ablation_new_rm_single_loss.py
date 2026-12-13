"""5-min test: Upgraded RM Backbone (SharedBEVEncoder128 + Kinematics + TTC probes) + Single Listwise KL Loss on 162-drive stratified_6k."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eval_wm_rm_e2e import selection_report
from train_scale import read_pool
from wote_jepa_128 import SharedBEVEncoder128, TrajectoryRewardHead128


class CurrentBEVDataset(Dataset):
    def __init__(self, cache_dir: Path, rows, poses, total=None):
        self.path = str(cache_dir / "qd_dense.npy")
        self.mmap = None
        self.rows, self.poses, self.total = rows, poses, total

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mmap is None:
            self.mmap = np.load(self.path, mmap_mode="r")
        bev = np.array(self.mmap[self.rows[i]], dtype=np.float16)
        return (bev, self.poses[i]) if self.total is None else (bev, self.poses[i], self.total[i])


class UpgradedCurrentRM(nn.Module):
    """Exact same upgraded RM backbone from Scheme A (91.388 WM-OFF), running on single-frame t=0 BEV."""
    def __init__(self):
        super().__init__()
        self.encoder = SharedBEVEncoder128(in_channels=256, dim=128, bev_dropout=0.15, bev_noise=0.05)
        self.rm_head = TrajectoryRewardHead128(dim=128, layers=2, heads=4, dropout=0.15)

    def forward(self, bev0, poses):
        h0 = self.encoder(bev0, apply_aug=self.training)
        # Single-frame t=0 (shape [B, 1, 128, 128, 128])
        _, _, score = self.rm_head(poses, h0.unsqueeze(1))
        return score  # [B, 16] single scalar score per candidate!


def single_listwise_kl(pred_score, true_score, tau=0.05):
    log_p = F.log_softmax(pred_score.float() / tau, dim=-1)
    q = F.softmax(true_score.float() / tau, dim=-1)
    return F.kl_div(log_p, q, reduction="batchmean")


@torch.no_grad()
def predict_scores(model, loader, device="cuda"):
    model.eval()
    out = []
    for batch in loader:
        bev = batch[0].to(device, non_blocking=True).float()
        poses = batch[1].to(device, non_blocking=True).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s = model(bev, poses)
        out.append(s.float().cpu().numpy())
    return np.concatenate(out, 0)


def main():
    tr_dir, tr_cache = Path("outputs/navsim_stratified_6k"), Path("outputs/qd_bev_128/stratified_6k")
    te_dir, te_cache = Path("outputs/navsim_frenet_v2_smooth_navtest"), Path("outputs/qd_bev_128/test")

    tr_tokens, tr_drives, tr_fields, tr_scores, tr_poses, _, tr_total = read_pool(tr_dir)
    te_tokens, te_drives, te_fields, te_scores, te_poses, _, te_total = read_pool(te_dir)
    tr_total, te_total = tr_total.astype(np.float32), te_total.astype(np.float32)

    tr_idx = json.loads((tr_cache / "qd_dense_index.json").read_text())
    te_idx = json.loads((te_cache / "qd_dense_index.json").read_text())
    tr_rows = np.array([tr_idx[t] for t in tr_tokens], dtype=np.int64)
    te_rows = np.array([te_idx[t] for t in te_tokens], dtype=np.int64)

    uniq_d = sorted(set(tr_drives))
    val_drives = set(uniq_d[::5])
    va_ids = np.flatnonzero(np.isin(tr_drives, list(val_drives)))
    fit_ids = np.flatnonzero(~np.isin(tr_drives, list(val_drives)))
    print(f"[Upgraded Current RM + Single KL Loss] fit={len(fit_ids)} ({len(uniq_d)-len(val_drives)} drives), val={len(va_ids)} ({len(val_drives)} drives)", flush=True)

    fit_ld = DataLoader(CurrentBEVDataset(tr_cache, tr_rows[fit_ids], tr_poses[fit_ids], tr_total[fit_ids]), batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(CurrentBEVDataset(tr_cache, tr_rows[va_ids], tr_poses[va_ids]), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    te_ld = DataLoader(CurrentBEVDataset(te_cache, te_rows, te_poses), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    torch.manual_seed(42)
    model = UpgradedCurrentRM().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)

    tau = 0.05
    best_va, best_state, bad = 1e9, None, 0
    for ep in range(1, 21):
        t0 = time.time()
        model.train()
        tr_sum, n_b = 0.0, 0
        for bev, poses, yt in fit_ld:
            bev, poses, yt = bev.cuda(non_blocking=True).float(), poses.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = single_listwise_kl(model(bev, poses), yt, tau=tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(loss.item()); n_b += 1
        sched.step()

        vs = predict_scores(model, va_ld)
        va_loss = float(single_listwise_kl(torch.as_tensor(vs), torch.as_tensor(tr_total[va_ids]), tau=tau).item())
        arg_pdms = float(tr_total[va_ids][np.arange(len(vs)), vs.argmax(1)].mean()) * 100
        dt = tr_total[va_ids][:, :, None] - tr_total[va_ids][:, None, :]
        dp = vs[:, :, None] - vs[:, None, :]
        pm = np.abs(dt) >= 0.01
        pacc = float(((dt[pm] * dp[pm]) > 0).mean()) * 100
        print(f"ep={ep:02d} | tr_kl={tr_sum/n_b:.4f} va_kl={va_loss:.4f} | val pair_acc={pacc:.1f}% arg={arg_pdms:.2f}(base {tr_total[va_ids,0].mean()*100:.2f}) ({time.time()-t0:.1f}s)", flush=True)
        if va_loss < best_va:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                print(f"Early stop at ep={ep} (best va_kl={best_va:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    vs = predict_scores(model, va_ld)
    vtot = tr_total[va_ids]
    ids_v = np.arange(len(vtot))
    best_mg, best_gain = 0.0, -1e9
    for mg in np.linspace(0.0, 0.30, 61):
        rel = vs - vs[:, :1]
        bk = rel.argmax(1)
        pk = np.where(rel[ids_v, bk] > mg, bk, 0)
        gain = float((vtot[ids_v, pk] - vtot[:, 0]).mean())
        if gain > best_gain:
            best_gain, best_mg = gain, float(mg)

    ts = predict_scores(model, te_ld)
    t_rel = ts - ts[:, :1]
    pk_arg = ts.argmax(1)
    bk_t = t_rel.argmax(1)
    pk_cal = np.where(t_rel[np.arange(len(ts)), bk_t] > best_mg, bk_t, 0)

    print(f"\n================ [Upgraded Current RM + Single KL Loss | FULL 12,146 NAVTEST (90.569 BASE)] ================")
    print(f"OOF 1-param Rule: margin={best_mg:.3f} (val Δ={best_gain*100:+.3f})")
    for mode, pk in (("argmax", pk_arg), ("calibrated", pk_cal)):
        r = selection_report(te_scores, te_drives, te_fields, pk)
        sm, ci = r["submetrics"], r["delta_vs_qd"]["ci_95"]
        print(f"  {mode:10s} | PDMS={r['pdms']*100:.3f} (Δ={r['delta_vs_qd']['delta']*100:+.3f} [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]) | "
              f"NC={sm['no_at_fault_collisions']*100:.3f} DAC={sm['drivable_area_compliance']*100:.3f} "
              f"EP={sm['ego_progress']*100:.3f} TTC={sm['time_to_collision_within_bound']*100:.3f} Comf={sm['comfort']*100:.3f} | "
              f"win={r['gross_win']*100:+.3f} loss={-r['wrong_cost']*100:+.3f} sw={r['switched']} ({r['switch_wins']}W/{r['switch_losses']}L)")


if __name__ == "__main__":
    main()
