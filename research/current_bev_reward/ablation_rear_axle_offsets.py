"""Controlled single-variable ablation: symmetric +-2.2m vs exact rear-axle (+4.049/-1.127m) RM offsets (162-drive, VAL-ONLY)."""
import json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import strat6k_future_rm as m
from eval_wm_rm_e2e import official_loss
from train import compose
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool

OUT = Path("outputs/ablation_rear_axle_offsets")
OUT.mkdir(parents=True, exist_ok=True)

OLD_OFFSETS = [
    (0.0, 0.0), (2.2, 0.0), (-2.2, 0.0),
    (0.0, 1.0), (0.0, -1.0),
    (2.2, 1.0), (2.2, -1.0), (-2.2, 1.0), (-2.2, -1.0),
    (3.0, 0.0), (6.0, 0.0), (9.5, 0.0),
]

NEW_REAR_AXLE_OFFSETS = [
    (1.461, 0.0), (4.049, 0.0), (-1.127, 0.0),
    (1.461, 1.1485), (1.461, -1.1485),
    (4.049, 1.1485), (4.049, -1.1485), (-1.127, 1.1485), (-1.127, -1.1485),
    (5.5, 0.0), (8.0, 0.0), (11.5, 0.0),
]


class Strat6kCurrentDS(Dataset):
    def __init__(self, npy_path, rows, poses, comp=None, total=None, risks=None):
        self.path, self.rows, self.poses = str(npy_path), rows, poses
        self.comp, self.total, self.risks = comp, total, risks
        self.mm = None
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        z = np.array(self.mm[self.rows[i]], dtype=np.float16)
        if self.comp is None:
            return z, self.poses[i]
        return z, self.poses[i], self.comp[i], self.total[i], self.risks[i]


@torch.no_grad()
def eval_val(model, ld):
    model.eval()
    PL, P, RL, R, D = [], [], [], [], []
    for z, ps in ld:
        z, ps = z.cuda(non_blocking=True).float(), ps.cuda(non_blocking=True).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pl, rl, d = model(z, ps)
        PL.append(pl.float().cpu()); P.append(torch.sigmoid(pl.float()).cpu().numpy())
        RL.append(rl.float().cpu()); R.append(torch.sigmoid(rl.float()).cpu().numpy())
        D.append(d.float().cpu().numpy())
    return torch.cat(PL), np.concatenate(P), torch.cat(RL), np.concatenate(R), np.concatenate(D)


def train_one(tag, offsets, fit_ld, va_ld, va_comp, va_tot, va_rsk, pos_w, epochs=20, patience=3):
    torch.manual_seed(42)
    np.random.seed(42)
    model = m.UpgradedCurrentRMFull().cuda()
    with torch.no_grad():
        model.rm_head.offsets.copy_(torch.tensor(offsets, dtype=torch.float32, device="cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_va, best_state, bad = 1e9, None, 0
    va_c_t, va_y_t, va_r_t = torch.from_numpy(va_comp), torch.from_numpy(va_tot), torch.from_numpy(va_rsk)
    ii = np.arange(len(va_tot))
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_s, n = 0.0, 0
        for z, ps, yc, yt, yr in fit_ld:
            z, ps = z.cuda(non_blocking=True).float(), ps.cuda(non_blocking=True).float()
            yc, yt, yr = yc.cuda(non_blocking=True).float(), yt.cuda(non_blocking=True).float(), yr.cuda(non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pl, rl, d = model(z, ps)
                loss = official_loss(pl, rl, d, yc, yt, yr, pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_s += float(loss.item()); n += 1
        sched.step()

        vpl, vp, vrl, vr, vd = eval_val(model, va_ld)
        va_l = float(official_loss(vpl, vrl, torch.from_numpy(vd), va_c_t, va_y_t, va_r_t, pos_w.cpu()).item())
        cs = compose(torch.as_tensor(vp)).numpy()
        arg = va_tot[ii, (0.5 * (cs - cs[:, :1]) + 0.5 * vd).argmax(1)].mean() * 100
        aps = [average_precision(va_rsk[:, :, j], vr[:, :, j]) or 0.0 for j in range(4)]
        print(f"[{tag:13s}] ep={ep:02d} tr={tr_s/n:.3f} va={va_l:.3f} | arg={arg:.2f} | AP nc={aps[0]:.3f} dac={aps[1]:.3f} ttc={aps[2]:.3f} sev={aps[3]:.3f} ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_va:
            best_va, bad = va_l, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[{tag}] Early stop at ep={ep} (best va={best_va:.3f})", flush=True)
                break
    model.load_state_dict(best_state)
    torch.save(best_state, OUT / f"{tag}.pt")
    _, vp, _, vr, vd = eval_val(model, va_ld)
    return best_va, vp, vr, vd


def main():
    tok, drv, _, _, poses, comp, total = read_pool(Path("outputs/navsim_stratified_6k"))
    poses, comp, total = np.asarray(poses, np.float32), np.asarray(comp, np.float32), np.asarray(total, np.float32)
    risks = risk_targets(comp, total)
    s = np.load(m.OLD / "split.npz")
    fit, val = s["fit"], s["val"]
    idx_map = json.loads(Path("outputs/qd_bev_128/stratified_6k/qd_dense_index.json").read_text())
    rows = np.array([idx_map[str(t)] for t in tok], dtype=np.int64)
    npy = Path("outputs/qd_bev_128/stratified_6k/qd_dense.npy")

    fit_ld = DataLoader(Strat6kCurrentDS(npy, rows[fit], poses[fit], comp[fit], total[fit], risks[fit]),
                        batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(Strat6kCurrentDS(npy, rows[val], poses[val]),
                       batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    yr_fit = torch.as_tensor(risks[fit, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()

    va_comp, va_tot, va_rsk, va_drv = comp[val], total[val], risks[val], np.asarray(drv)[val]
    print(f"[Rear-Axle Offset Ablation | 162d VAL-ONLY] fit={len(fit)} ({len(set(drv[fit]))}d), val={len(val)} ({len(set(va_drv))}d, base={va_tot[:,0].mean()*100:.3f})", flush=True)

    res = {}
    for tag, offs in [("old_sym", OLD_OFFSETS), ("new_rear_axle", NEW_REAR_AXLE_OFFSETS)]:
        best_va, vp, vr, vd = train_one(tag, offs, fit_ld, va_ld, va_comp, va_tot, va_rsk, pos_w, epochs=20, patience=3)
        res[tag] = {"best_va": best_va, "p": vp, "r": vr, "d": vd}

    # Paired VAL report using strat6k_future_rm.report (strict NC<1.0 & DAC<1.0, 10k drive-cluster bootstrap!)
    summary = {}
    for rule_name, fn in [
        ("F_Hard(p,r)", lambda x: m.pick(x["p"], x["r"])),
        ("Policy(0.25,0.01,0.10)", lambda x: policy(x["p"], x["r"], x["d"], 0.25, 0.01, 0.10)),
        ("Argmax(p+d)", lambda x: (0.5 * (compose(torch.as_tensor(x["p"])).numpy() - compose(torch.as_tensor(x["p"])).numpy()[:, :1]) + 0.5 * x["d"]).argmax(1)),
    ]:
        pk_old = fn(res["old_sym"])
        pk_new = fn(res["new_rear_axle"])
        rep = m.report(va_tot, va_comp, va_drv, pk_old, pk_new)
        summary[rule_name] = rep
        print(f"\n========== [VAL Paired Report: {rule_name}] ==========")
        print(f"  old_sym       : PDMS={rep['current']['pdms']:.3f} (Δ={rep['current']['vs_qd']['delta']:+.3f}) | NC={rep['current']['nc_pp']:+.2f}pp DAC={rep['current']['dac_pp']:+.2f}pp | resc={rep['current']['rescued']}/{rep['rescuable']} new_unsafe={rep['current']['new_unsafe']} drop>10={rep['current']['drop_gt_10']}")
        print(f"  new_rear_axle : PDMS={rep['future']['pdms']:.3f} (Δ={rep['future']['vs_qd']['delta']:+.3f}) | NC={rep['future']['nc_pp']:+.2f}pp DAC={rep['future']['dac_pp']:+.2f}pp | resc={rep['future']['rescued']}/{rep['rescuable']} new_unsafe={rep['future']['new_unsafe']} drop>10={rep['future']['drop_gt_10']}")
        print(f"  NEW - OLD     : Δ={rep['future_minus_current']['delta']:+.3f} 95%CI={[round(x,3) for x in rep['future_minus_current']['ci95']]}")

    for tag in ["old_sym", "new_rear_axle"]:
        vr = res[tag]["r"]
        aps = [round(float(average_precision(va_rsk[:, :, j], vr[:, :, j]) or 0.0), 4) for j in range(4)]
        summary[f"{tag}_va_loss_and_ap"] = {"best_va": round(res[tag]["best_va"], 4), "nc_dac_ttc_sev_ap": aps}
        print(f"  [{tag:13s}] best_va={res[tag]['best_va']:.4f} | AUPRC (nc/dac/ttc/sev)={aps}")

    (OUT / "val_report.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved ->", OUT / "val_report.json")

if __name__ == "__main__":
    main()
