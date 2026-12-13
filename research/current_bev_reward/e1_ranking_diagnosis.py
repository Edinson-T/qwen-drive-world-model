import inspect
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import eval_wm_rm_e2e as ev
from e1_oracle_vs_off_rm import predict
from train import compose
from train_bev_wm import BEV_BOUNDS, make_base_grid
from train_current_qd_oof import policy, RISK_DAMAGE
from train_history import risk_targets, RISK_COMPONENTS, SEVERE_DROP
from train_scale import read_pool
from train_wote_jepa_128 import JointDataset, build_joint_train_index
from wote_jepa_128 import JointWoTEJEPA128


EPS = 1e-6
RULE = (0.25, 0.02, 0.10)
OUT = Path("outputs/e1_oracle_vs_off")


def rank_accuracy(pred, truth, topk=None):
    if topk is not None:
        idx = np.argsort(-truth, axis=1, kind="stable")[:, :topk]
        pred = np.take_along_axis(pred, idx, axis=1)
        truth = np.take_along_axis(truth, idx, axis=1)

    i, j = np.triu_indices(pred.shape[1], 1)
    dt = truth[:, i] - truth[:, j]
    dp = pred[:, i] - pred[:, j]

    valid = np.abs(dt) > EPS
    correct = np.where(
        np.abs(dp) <= EPS,
        0.5,
        (np.sign(dp) == np.sign(dt)).astype(float),
    )

    count = valid.sum(1)
    acc = np.divide(
        (correct * valid).sum(1),
        count,
        out=np.full(len(count), np.nan),
        where=count > 0,
    )
    return acc, int(valid.sum())


def paired_ci(a, b, drives):
    a, b = np.asarray(a), np.asarray(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return np.nan, np.nan, np.nan, 0, 0

    diff = b[ok] - a[ok]
    ud, inv = np.unique(drives[ok], return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    counts = np.bincount(inv)
    rng = np.random.default_rng(42)
    idx = rng.integers(len(ud), size=(2000, len(ud)))
    bs = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])

    return diff.mean(), lo, hi, int(ok.sum()), len(ud)


def main():
    print("\n========== Objective source ==========")
    print(inspect.getsource(ev.objective))
    print("RISK_DAMAGE:", RISK_DAMAGE)
    print("RISK_COMPONENTS:", RISK_COMPONENTS)
    print("SEVERE_DROP:", SEVERE_DROP)

    cache = Path("outputs/qd_bev_128/train")
    meta = Path("outputs/navsim_rm_10000/cohort_metadata")
    pool = Path("outputs/navsim_frenet_v2_smooth_train")

    tok, drv, fields, scores, poses, comp, total = read_pool(pool)
    comp = comp.astype(np.float32)
    total = total.astype(np.float32)
    risks = risk_targets(comp, total)

    hr, ht, fr, ft, fm, _ = build_joint_train_index(tok, meta, cache)
    val_d = set(sorted(set(drv))[::5])
    use = fm[:, 0] > 0.5
    va = np.flatnonzero(use & np.isin(drv, list(val_d)))
    fit = np.flatnonzero(use & ~np.isin(drv, list(val_d)))[::2]

    y = total[va]
    r = risks[va]
    drives = np.asarray(drv)[va]
    ids = np.arange(len(va))
    gain = y - y[:, :1]

    assert len(va) == 1874, f"Unexpected val size: {len(va)}"
    assert y.shape[1] == 16, y.shape

    rr = risks[fit, 1:]
    pw = np.clip(
        (1 - rr).sum((0, 1)) /
        np.maximum(rr.sum((0, 1)), 1), 1, 12
    )

    print("\n========== Dataset ==========")
    print(f"val={len(va)} drives={len(np.unique(drives))}")
    print(f"base={100*y[:,0].mean():.3f}")
    print(f"pool oracle={100*y.max(1).mean():.3f}")
    print(f"improvable frames={(gain.max(1)>EPS).sum()}")
    print("risk pos_weight:", pw.round(3))
    print("future valid:", fm[va, :4].mean(0).round(3))

    ds = JointDataset(
        cache, hr[va], ht[va], poses[va],
        fr[va], ft[va], fm[va],
        comp[va], total[va], risks[va],
    )
    ld = DataLoader(
        ds, batch_size=8, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    xx, yy = make_base_grid(128, 128, BEV_BOUNDS, "cuda")
    results = {}

    for mode in ("off", "oracle"):
        print(f"\n========== {mode.upper()} ==========", flush=True)
        ckpt = OUT / f"rm_{mode}.pt"
        assert ckpt.is_file(), ckpt

        model = JointWoTEJEPA128(
            dim=128, wm_depth=3, wm_heads=4,
            rm_layers=2, rm_heads=4, grad_ckpt=False,
        ).cuda()
        model.load_state_dict(
            torch.load(ckpt, map_location="cpu", weights_only=True)
        )

        _, p, _, risk, delta = predict(model, ld, mode, xx, yy)
        del model
        torch.cuda.empty_cache()

        assert np.isfinite(p).all()
        assert np.isfinite(risk).all()
        assert np.isfinite(delta).all()

        np.savez_compressed(
            OUT / f"diagnostic_{mode}.npz",
            components=p, risks=risk, delta=delta,
            val_idx=va, drives=drives.astype(str),
            total=y, risk_targets=r,
        )

        cs = compose(torch.as_tensor(p)).numpy()
        cg = cs - cs[:, :1]
        blend = 0.5 * cg + 0.5 * delta
        cal = policy(p, risk, delta, *RULE)

        metrics = {}

        print("\nWithin-frame ranking (ties in GT excluded)")
        for name, pred in [
            ("Component", cg),
            ("Delta", delta),
            ("Blend", blend),
        ]:
            for k in (None, 4):
                acc, pairs = rank_accuracy(pred, y, k)
                key = f"{name}/{'all' if k is None else 'top4'}"
                metrics[key] = acc
                valid = np.isfinite(acc)
                mean = acc[valid].mean() if valid.any() else np.nan
                print(
                    f"{key:20s} acc={100*mean:7.3f}% "
                    f"frames={valid.sum()} pairs={pairs}"
                )

        print("\nWithin-frame risk ranking (non-base candidates)")
        for j, name in enumerate(("NC", "DAC", "TTC", "Severe")):
            acc, pairs = rank_accuracy(risk[:, 1:, j], r[:, 1:, j])
            metrics[f"Risk/{name}"] = acc
            valid = np.isfinite(acc)
            mean = acc[valid].mean() if valid.any() else np.nan
            print(
                f"{name:10s} acc={100*mean:7.3f}% "
                f"frames={valid.sum()} pairs={pairs}"
            )

        print("\nSelection")
        for name, pick in [
            ("Component", cs.argmax(1)),
            ("Delta", delta.argmax(1)),
            ("Blend", blend.argmax(1)),
            ("Cal", cal),
        ]:
            sel = y[ids, pick]
            diff = sel - y[:, 0]
            regret = y.max(1) - sel
            metrics[f"PDMS/{name}"] = sel
            metrics[f"Regret/{name}"] = regret

            print(
                f"{name:12s} PDMS={100*sel.mean():.3f} "
                f"regret={100*regret.mean():.3f} "
                f"switch={(pick!=0).sum()} "
                f"win={(diff>EPS).sum()} "
                f"loss={(diff<-EPS).sum()} "
                f"gross_win={100*np.maximum(diff,0).mean():.3f} "
                f"wrong_cost={-100*np.minimum(diff,0).mean():.3f}"
            )

        print("\nRisk-cap diagnostics")
        blocked = risk[:, 1:].max(-1) > RULE[2]
        good = gain[:, 1:] > EPS
        bad = gain[:, 1:] < -EPS

        def fraction(mask, population):
            return 100 * (mask & population).sum() / max(population.sum(), 1)

        print(f"blocked all={100*blocked.mean():.2f}%")
        print(
            f"blocked beneficial={fraction(blocked,good):.2f}% "
            f"({(blocked & good).sum()}/{good.sum()})"
        )
        print(
            f"blocked harmful={fraction(blocked,bad):.2f}% "
            f"({(blocked & bad).sum()}/{bad.sum()})"
        )

        # Isolate the risk-cap effect while retaining penalty and margin.
        w, margin, cap = RULE
        utility = blend - w * (risk * RISK_DAMAGE).sum(-1)
        utility[:, 0] = 0.0
        viable = utility > margin
        viable[:, 0] = True
        no_cap = np.where(viable, utility, -np.inf).argmax(1)
        cap_effect = y[ids, cal] - y[ids, no_cap]
        metrics["Cap/effect"] = cap_effect

        print(
            f"cap changed picks={(cal!=no_cap).sum()} "
            f"helped={(cap_effect>EPS).sum()} "
            f"hurt={(cap_effect<-EPS).sum()} "
            f"net PDMS={100*cap_effect.mean():+.3f}"
        )

        print("\nRisk score vs observed event rate")
        for j, name in enumerate(("NC","DAC","TTC","Severe")):
            pr = risk[:, 1:, j]
            gt = r[:, 1:, j]
            print(
                f"{name:10s} mean_pred={pr.mean():.4f} "
                f"event_rate={gt.mean():.4f} "
                f"over_cap={100*(pr>cap).mean():.2f}%"
            )

        results[mode] = metrics

    print("\n========== ORACLE - OFF ==========")
    print("Paired drive-cluster bootstrap 95% CI")
    for key in results["off"]:
        a = results["off"][key]
        b = results["oracle"][key]
        d, lo, hi, n, nd = paired_ci(a, b, drives)
        print(
            f"{key:20s} {100*d:+7.3f} "
            f"[{100*lo:+7.3f}, {100*hi:+7.3f}] "
            f"n={n} drives={nd}"
        )


if __name__ == "__main__":
    main()
