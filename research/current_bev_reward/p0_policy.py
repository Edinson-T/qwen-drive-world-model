"""Drive-held-out calibration on navtrain val. No checkpoint fitting."""
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from train import compose
from train_current_qd_oof import policy

GRID = tuple(product((.25, .5, 1.), (.01, .02, .03, .04), (.05, .08, .10)))
LIMIT = .002
ROOT = Path("outputs/e1_oracle_vs_off")
OUT = ROOT / "p0"


def picks(pred, rule):
    if rule is None:
        return np.zeros(len(pred[0]), dtype=np.int64)
    return policy(*pred, *rule)


def stats(total, comp, pk):
    i = np.arange(len(pk))
    diff = total[i, pk].astype(float) - total[:, 0]
    dc = (comp[i, pk, :2].astype(float) - comp[:, 0, :2]).mean(0)
    return dict(pdms=float(total[i, pk].mean(dtype=float)*100), delta=float(diff.mean()*100),
                gain=float(diff.clip(min=0).mean()*100), cost=float(-diff.clip(max=0).mean()*100),
                switches=int((pk != 0).sum()), severe=int((diff < -.1).sum()),
                nc_pp=float(dc[0]*100), dac_pp=float(dc[1]*100),
                constraints_pass=bool((dc >= -LIMIT-1e-10).all()))


def choose(d, safety):
    valid = (safety.mean(1) >= -LIMIT-1e-10).all(1)
    obj = (d + np.minimum(d, 0)).mean(1)
    feasible = np.flatnonzero(valid)
    choice = None
    status = "no_feasible_rule"
    if len(feasible):
        k = feasible[obj[feasible].argmax()]
        status = "keep_nonpositive"
        if obj[k] > 0:
            choice, status = int(k), "selected"
    return dict(rule=None if choice is None else GRID[choice], status=status,
                feasible=len(feasible), objective=0. if choice is None else float(obj[choice]))


def calibrate(pred, total, comp, drives, tag, paired=None):
    """For WM comparisons, select on WM ON and apply the same held-out rule to OFF."""
    drives = np.asarray(drives).astype(str)
    ud = np.unique(drives)
    if len(ud) < 2:
        raise ValueError("Drive isolation requires at least two drives")
    for arr in (*pred, total, comp, *(paired or ())):
        if len(arr) != len(drives) or not np.isfinite(arr).all():
            raise ValueError("Misaligned or nonfinite calibration inputs")
    i = np.arange(len(drives))
    candidates = np.stack([picks(pred, rule) for rule in GRID])
    d = total[i, candidates].astype(float) - total[:, 0]
    safety = comp[i, candidates, :2].astype(float) - comp[:, 0, :2]
    held = np.zeros(len(i), dtype=np.int64)
    other = np.zeros_like(held)
    folds = []
    for drive in ud:
        test = drives == drive
        rec = choose(d[:, ~test], safety[:, ~test])
        for data, dst in ((pred,held),(paired,other)):
            if data is not None:
                dst[test] = picks(tuple(a[test] for a in data), rec["rule"])
        rec.update(drive=str(drive), n=int(test.sum()),
                   held=stats(total[test], comp[test], held[test]))
        folds.append(rec)
    full = choose(d, safety)
    report = dict(held=stats(total, comp, held), folds=folds, all_val_fit=full)
    if paired is not None:
        report["paired_held"] = stats(total, comp, other)
    print(f"[{tag}] held-drive PDMS={report['held']['pdms']:.4f} "
          f"no feasible={sum(f['status']=='no_feasible_rule' for f in folds)}/{len(ud)} "
          f"keep nonpositive={sum(f['status']=='keep_nonpositive' for f in folds)} "
          f"all-val fit only={full}")
    return held, other, report


def diagnostic(pred, total, comp):
    # Freeze historical settings for attribution. Never use held scores to choose a rule.
    p, r, delta = pred
    s = compose(torch.as_tensor(p)).numpy()
    blend = .5*(s-s[:, :1]) + .5*delta
    variants = [
        ("blend_argmax", blend.argmax(1)),
        ("anchor_zero", picks(pred,(0.,0.,1.))),
        ("margin", picks(pred,(0.,.02,1.))),
        ("plus_penalty", picks(pred,(.25,.02,1.))),
        ("legacy_with_cap", picks(pred,(.25,.02,.1))),
    ]
    return {name: stats(total, comp, pk) for name,pk in variants}


def self_check():
    d = np.ones((len(GRID),10))
    safety = np.zeros((*d.shape,2))
    safety[:,0,1] = -1
    assert choose(d,safety)["status"] == "no_feasible_rule"
    safety[2] = 0
    assert choose(d,safety)["rule"] == GRID[2]
    assert choose(-d,safety)["rule"] is None
    assert not picks((d,),None).any()


def main():
    from train_scale import read_pool
    self_check()
    tok, drives, _, _, _, comp, total = read_pool(Path("outputs/navsim_frenet_v2_smooth_train"))
    OUT.mkdir(exist_ok=True)
    results, arrays = {}, {}
    for mode in ("off","oracle"):
        with np.load(ROOT/f"diagnostic_{mode}.npz",allow_pickle=False) as data:
            va = data["val_idx"]
            if mode == "off":
                assert len(va)==len(np.unique(va))==1874 and len(np.unique(drives[va]))==12
                assert set(drives[va]) <= set(sorted(set(drives))[::5])
                arrays.update(val_idx=va,tokens=np.asarray(tok)[va].astype(str))
            assert np.array_equal(va, arrays["val_idx"])
            assert np.array_equal(drives[va].astype(str),data["drives"])
            assert np.allclose(total[va],data["total"],atol=1e-6,rtol=0)
            pred = tuple(data[key] for key in ("components","risks","delta"))
        y, c = total[va], comp[va]
        pk, _, rep = calibrate(pred,y,c,drives[va],mode)
        arrays[mode] = pk
        rep["fixed_diagnostics"] = diagnostic(pred,y,c)
        results[mode] = rep
        print("stage                  PDMS    gain    cost  switch   NC pp  DAC pp   pass")
        for name, row in [*rep["fixed_diagnostics"].items(),("P0 held drives",rep["held"])]:
            print(f"{name:20s} {row['pdms']:7.3f} {row['gain']:7.3f} {row['cost']:7.3f} "
                  f"{row['switches']:7d} {row['nc_pp']:+7.3f} {row['dac_pp']:+7.3f}   {row['constraints_pass']}")
    np.savez_compressed(OUT/"picks.npz",**arrays)
    (OUT/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print("Saved",OUT)


if __name__ == "__main__":
    main()
