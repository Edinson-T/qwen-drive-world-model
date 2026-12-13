"""E1: Upper bound of the future pathway in the current RM architecture (VAL-only, paired, no WM)."""
import argparse, itertools, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from eval_wm_rm_e2e import official_loss
from train import compose
from train_bev_wm import BEV_BOUNDS, make_base_grid, warp_seq
from train_current_qd_oof import average_precision, policy
from train_history import risk_targets
from train_scale import read_pool
from train_wote_jepa_128 import JointDataset, build_joint_train_index
from wote_jepa_128 import JointWoTEJEPA128


def build_seq(model, h_raw, h_tf, f_raw, f_tf, f_m, mode, xx, yy, aug):
    B = h_raw.shape[0]
    h0 = model.encoder(h_raw[:, -1], apply_aug=aug)
    if mode == "off":
        return h0.unsqueeze(1).repeat(1, 5, 1, 1, 1)
    f_w, f_val = warp_seq(f_raw[:, :4].contiguous(), f_tf[:, :4].contiguous(), xx, yy, fill_ref=None)
    h_f = model.encoder(f_w.reshape(B * 4, 256, 128, 128), apply_aug=aug).view(B, 4, -1, 128, 128)
    v = (f_val * f_m[:, :4, None, None, None]).to(h_f.dtype)
    h_orc = h_f * v + h0.unsqueeze(1) * (1 - v)
    return torch.cat((h0.unsqueeze(1), h_orc), 1)


@torch.no_grad()
def predict(model, ld, mode, xx, yy):
    model.eval(); P, PL, R, RL, D = [], [], [], [], []
    for b in ld:
        h_raw, h_tf, poses, f_raw, f_tf, f_m = [x.cuda(non_blocking=True).float() for x in b[:6]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            seq = build_seq(model, h_raw, h_tf, f_raw, f_tf, f_m, mode, xx, yy, False)
            pl, rl, d = model.rm_head(poses, seq)
        PL.append(pl.float().cpu()); RL.append(rl.float().cpu())
        P.append(torch.sigmoid(pl.float()).cpu().numpy()); R.append(torch.sigmoid(rl.float()).cpu().numpy()); D.append(d.float().cpu().numpy())
    return torch.cat(PL), np.concatenate(P), torch.cat(RL), np.concatenate(R), np.concatenate(D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("outputs/e1_oracle_vs_off"))
    ap.add_argument("--epochs", type=int, default=14); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)

    cache, meta = Path("outputs/qd_bev_128/train"), Path("outputs/navsim_rm_10000/cohort_metadata")
    tok, drv, fields, scores, poses_all, comp, total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    comp, total = comp.astype(np.float32), total.astype(np.float32); risks = risk_targets(comp, total)
    hr, ht, fr, ft, fm, _ = build_joint_train_index(tok, meta, cache)
    use_m = fm[:, 0] > 0.5; val_d = set(sorted(set(drv))[::5])
    va = np.flatnonzero(use_m & np.isin(drv, list(val_d)))
    fit = np.flatnonzero(use_m & ~np.isin(drv, list(val_d)))[::args.stride]
    mk = lambda ids: JointDataset(cache, hr[ids], ht[ids], poses_all[ids], fr[ids], ft[ids], fm[ids], comp[ids], total[ids], risks[ids])
    fit_ld = DataLoader(mk(fit), batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    va_ld = DataLoader(mk(va), batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
    yr_fit = torch.as_tensor(risks[fit, 1:])
    pos_w = ((1.0 - yr_fit).sum((0, 1)) / yr_fit.sum((0, 1)).clamp_min(1.0)).clamp(1.0, 12.0).cuda()
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")
    vtot, vcomp, vdr = total[va], comp[va], drv[va]; ids = np.arange(len(va))
    print(f"[E1] fit={len(fit)} val={len(va)} base={vtot[:,0].mean()*100:.3f}", flush=True)

    res = {}
    for mode in ["off", "oracle"]:
        torch.manual_seed(42)
        model = JointWoTEJEPA128(dim=128, wm_depth=3, wm_heads=4, rm_layers=2, rm_heads=4, grad_ckpt=False).cuda()
        if mode == "off":
            ckpt = args.output / "rm_off.pt"
            assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            print(f"[OFF] Reusing {ckpt}", flush=True)
            _, vp, _, vr, vd = predict(model, va_ld, mode, xx, yy)
            res[mode] = (vp, vr, vd)
            continue

        params = list(model.encoder.parameters()) + list(model.rm_head.parameters())
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        best, best_state, bad = 1e9, None, 0
        for ep in range(1, args.epochs + 1):
            t0 = time.time(); model.train(); s, n = 0.0, 0
            for h_raw, h_tf, poses, f_raw, f_tf, f_m, yc, yt, yr in fit_ld:
                h_raw, h_tf, poses, f_raw, f_tf, f_m, yc, yt, yr = [x.cuda(non_blocking=True).float() for x in (h_raw, h_tf, poses, f_raw, f_tf, f_m, yc, yt, yr)]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    seq = build_seq(model, h_raw, h_tf, f_raw, f_tf, f_m, mode, xx, yy, True)
                    pl, rl, d = model.rm_head(poses, seq)
                    loss = official_loss(pl, rl, d, yc, yt, yr, pos_w)
                loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.5); opt.step()
                s += float(loss.item()); n += 1
            sched.step()
            vpl, vp, vrl, vr, vd = predict(model, va_ld, mode, xx, yy)
            va_l = float(official_loss(vpl, vrl, torch.as_tensor(vd), torch.as_tensor(comp[va]), torch.as_tensor(total[va]), torch.as_tensor(risks[va]), pos_w.cpu()).item())
            cs = compose(torch.as_tensor(vp)).numpy(); bl = 0.5 * (cs - cs[:, :1]) + 0.5 * vd
            arg = vtot[ids, bl.argmax(1)].mean() * 100
            aps = [average_precision(risks[va, :, j], vr[:, :, j]) or 0.0 for j in range(3)]
            print(f"[{mode:6s}] ep={ep:02d} tr={s/n:.3f} va={va_l:.3f} arg={arg:.2f} AP nc={aps[0]:.3f} dac={aps[1]:.3f} ttc={aps[2]:.3f} ({time.time()-t0:.0f}s)", flush=True)
            if va_l < best:
                best, bad = va_l, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience: print(f"[{mode}] early stop ep={ep} best va={best:.3f}", flush=True); break
        model.load_state_dict(best_state); torch.save(best_state, args.output / f"rm_{mode}.pt")
        _, vp, _, vr, vd = predict(model, va_ld, mode, xx, yy)
        res[mode] = (vp, vr, vd)

    from p0_policy import calibrate
    reports = {}
    sc = {}
    print(f"\n========== [E1 | VAL n={len(va)}, base={vtot[:,0].mean()*100:.3f}] ==========")
    for m, (vp, vr, vd) in res.items():
        cs = compose(torch.as_tensor(vp)).numpy(); bl = 0.5 * (cs - cs[:, :1]) + 0.5 * vd
        pk, _, reports[m] = calibrate((vp,vr,vd), vtot, vcomp, vdr, m)
        sa, sc_ = vtot[ids, bl.argmax(1)], vtot[ids, pk]
        sc[m] = (sa, sc_)
        aps = [average_precision(risks[va, :, j], vr[:, :, j]) for j in range(3)]
        print(f"  {m:6s}-RM | arg={sa.mean()*100:.3f} held-drive={sc_.mean()*100:.3f} | AP nc={aps[0]:.3f} dac={aps[1]:.3f} ttc={aps[2]:.3f}")
    (args.output / "p0_calibration.json").write_text(json.dumps(reports, indent=2))
    ud = np.unique(vdr); rng = np.random.default_rng(0)
    for j, nm in enumerate(["arg", "cal"]):
        df = sc["oracle"][j] - sc["off"][j]; per = {d: df[vdr == d] for d in ud}
        bs = [np.concatenate([per[x] for x in rng.choice(ud, len(ud))]).mean() * 100 for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  ORACLE-RM − OFF-RM {nm}: {df.mean()*100:+.3f} [{lo:+.3f}, {hi:+.3f}] (drive-cluster 95% CI)")


if __name__ == "__main__":
    main()
