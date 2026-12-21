"""162-drive Oracle Future RM (t=0..4s) with exact rear-axle geometry (+4.049/-1.127m), patience=3, paired vs old-offset Future RM."""
import json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

import strat6k_future_rm as m
from ablation_rear_axle_offsets import OLD_OFFSETS
from eval_wm_rm_e2e import official_loss
from train import compose
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool
from verify_oracle_future_qd import build_seq_index, make_base_grid

OUT = Path("outputs/strat6k_future_rm_rear_axle")
OUT.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def predict_prd(model, loader, grid):
    model.eval()
    PL, P, RL, R, D = [], [], [], [], []
    for batch in loader:
        pl, rl, d = m.forward(model, batch, grid, current=False)
        PL.append(pl.float().cpu()); P.append(torch.sigmoid(pl.float()).cpu().numpy())
        RL.append(rl.float().cpu()); R.append(torch.sigmoid(rl.float()).cpu().numpy())
        D.append(d.float().cpu().numpy())
    return torch.cat(PL), np.concatenate(P), torch.cat(RL), np.concatenate(R), np.concatenate(D)


def main():
    tok, drv, _, _, poses, c, y = read_pool(Path("outputs/navsim_stratified_6k"))
    poses, c, y = np.asarray(poses, np.float32), np.asarray(c, np.float32), np.asarray(y, np.float32)
    risks = risk_targets(c, y)
    seq = np.load(m.FUT / "sequences.npz")
    s = np.load(m.OLD / "split.npz")
    fit, val = s["fit"], s["val"]
    roots = [m.BASE / "stratified_6k", m.FUT]
    ds = m.Frames(roots, seq["source"], seq["rows"], seq["rel_tf"], torch.from_numpy(poses))

    fit_ld = DataLoader(torch.utils.data.Subset(ds, fit.tolist()), batch_size=m.MICRO, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(torch.utils.data.Subset(ds, val.tolist()), batch_size=m.MICRO, shuffle=False, num_workers=4, pin_memory=True)

    yr_fit = torch.as_tensor(risks[fit, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()
    grid = make_base_grid()

    torch.manual_seed(42)
    model = m.UpgradedCurrentRMFull().cuda()
    print(f"[162d Future RM + Rear-Axle Offsets] offsets[0..2]={model.rm_head.offsets[:3].tolist()} | micro={m.MICRO}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    epochs, patience, accum = 20, 3, max(1, 32 // m.MICRO)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    va_c, va_y, va_r, va_drv = c[val], y[val], risks[val], np.asarray(drv)[val]
    va_c_t, va_y_t, va_r_t = torch.from_numpy(va_c), torch.from_numpy(va_y), torch.from_numpy(va_r)
    ii_v = np.arange(len(val))
    best_va, best_state, bad = 1e9, None, 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_s, n = 0.0, 0
        for step, batch in enumerate(fit_ld, 1):
            ids = batch[-1].long().numpy()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pl, rl, d = m.forward(model, batch, grid, current=False)
                loss = official_loss(
                    pl, rl, d,
                    torch.from_numpy(c[ids]).cuda(non_blocking=True),
                    torch.from_numpy(y[ids]).cuda(non_blocking=True),
                    torch.from_numpy(risks[ids]).cuda(non_blocking=True),
                    pos_w,
                )
            (loss / accum).backward()
            if step % accum == 0 or step == len(fit_ld):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tr_s += float(loss.item()); n += 1
        sched.step()

        vpl, vp, vrl, vr, vd = predict_prd(model, va_ld, grid)
        va_l = float(official_loss(vpl, vrl, torch.from_numpy(vd), va_c_t, va_y_t, va_r_t, pos_w.cpu()).item())
        cs = compose(torch.as_tensor(vp)).numpy()
        arg = va_y[ii_v, (0.5 * (cs - cs[:, :1]) + 0.5 * vd).argmax(1)].mean() * 100
        aps = [average_precision(va_r[:, :, j], vr[:, :, j]) or 0.0 for j in range(4)]
        print(f"ep={ep:02d} tr={tr_s/n:.3f} va={va_l:.3f} | arg={arg:.2f}(base {va_y[:,0].mean()*100:.2f}) | AP nc={aps[0]:.3f} dac={aps[1]:.3f} ttc={aps[2]:.3f} sev={aps[3]:.3f} ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_va:
            best_va, bad = va_l, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, OUT / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stop at ep={ep} (best va={best_va:.3f})", flush=True)
                break

    # Paired evaluation on navtest-2944: old-offset Future RM vs new rear-axle Future RM
    tok_te, drv_te, _, _, poses_te, c_te, y_te = read_pool(Path("outputs/navsim_frenet_v2_smooth_navtest"))
    poses_te, c_te, y_te = np.asarray(poses_te, np.float32), np.asarray(c_te, np.float32), np.asarray(y_te, np.float32)
    root_te = m.BASE / "test"
    ids_te, rows_te, tf_te = build_seq_index(tok_te, Path("outputs/navsim_navtest_current_bev/cohort_metadata"), root_te)
    ds_te = m.Frames([root_te], np.zeros_like(rows_te), rows_te, tf_te, torch.from_numpy(poses_te[ids_te]))
    ld_te = DataLoader(ds_te, batch_size=m.MICRO, shuffle=False, num_workers=4, pin_memory=True)

    # New rear-axle Future RM
    model.load_state_dict(best_state)
    _, p_new, _, r_new, d_new = predict_prd(model, ld_te, grid)

    # Old symmetric-offset Future RM (strat6k_future_rm_s42/best.pt)
    model_old = m.UpgradedCurrentRMFull().cuda()
    model_old.load_state_dict(torch.load(m.OUT / "best.pt", map_location="cpu", weights_only=True))
    with torch.no_grad():
        model_old.rm_head.offsets.copy_(torch.tensor(OLD_OFFSETS, dtype=torch.float32, device="cuda"))
    _, p_old, _, r_old, d_old = predict_prd(model_old, ld_te, grid)

    y_sub, c_sub, drv_sub = y_te[ids_te], c_te[ids_te], np.asarray(drv_te)[ids_te]
    rsk_sub = risk_targets(c_sub, y_sub)
    for tag, r_ in [("old_future_162d", r_old), ("new_future_162d", r_new)]:
        aps = [round(float(average_precision(rsk_sub[:, :, j], r_[:, :, j])), 4) for j in range(4)]
        print(f"[{tag}] navtest-2944 AUPRC (nc/dac/ttc/sev) = {aps}")

    out_rep = {}
    for rname, pk_old, pk_new in [
        ("F_Hard(p,r)", m.pick(p_old, r_old), m.pick(p_new, r_new)),
        ("Policy(0.25,0.01,0.10)", policy(p_old, r_old, d_old, 0.25, 0.01, 0.10), policy(p_new, r_new, d_new, 0.25, 0.01, 0.10)),
        ("Argmax(p+d)",
         (0.5*(compose(torch.as_tensor(p_old)).numpy()-compose(torch.as_tensor(p_old)).numpy()[:,:1])+0.5*d_old).argmax(1),
         (0.5*(compose(torch.as_tensor(p_new)).numpy()-compose(torch.as_tensor(p_new)).numpy()[:,:1])+0.5*d_new).argmax(1)),
    ]:
        rep = m.report(y_sub, c_sub, drv_sub, pk_old, pk_new)
        out_rep[rname] = rep
        print(f"\n========== [NAVTEST-2944 Paired: {rname} | base={rep['qd']:.3f}] ==========")
        print(f"  old_future_162d : PDMS={rep['current']['pdms']:.3f} (Δ={rep['current']['vs_qd']['delta']:+.3f}) | NC={rep['current']['nc_pp']:+.2f}pp DAC={rep['current']['dac_pp']:+.2f}pp | resc={rep['current']['rescued']}/{rep['rescuable']} new_unsafe={rep['current']['new_unsafe']} drop>10={rep['current']['drop_gt_10']}")
        print(f"  new_future_162d : PDMS={rep['future']['pdms']:.3f} (Δ={rep['future']['vs_qd']['delta']:+.3f}) | NC={rep['future']['nc_pp']:+.2f}pp DAC={rep['future']['dac_pp']:+.2f}pp | resc={rep['future']['rescued']}/{rep['rescuable']} new_unsafe={rep['future']['new_unsafe']} drop>10={rep['future']['drop_gt_10']}")
        print(f"  NEW - OLD       : Δ={rep['future_minus_current']['delta']:+.3f}, 95%CI={[round(x,3) for x in rep['future_minus_current']['ci95']]}")
    (OUT / "navtest_paired_report.json").write_text(json.dumps(out_rep, indent=2))
    print("\nSaved ->", OUT / "navtest_paired_report.json")

if __name__ == "__main__":
    main()
