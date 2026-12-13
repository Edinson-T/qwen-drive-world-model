"""Print per-candidate metrics for an existing Frenet pool without rescoring."""
import argparse

import numpy as np


LEGACY = (
    (0.00, 0.0), (0.60, 0.0), (0.80, 0.0), (1.12, 0.0), (1.25, 0.0),
    (1.00, -1.8), (1.00, -1.0), (1.00, -0.5), (1.00, 0.5), (1.00, 1.0), (1.00, 1.8),
    (0.80, -1.0), (0.80, 1.0), (1.12, -0.8), (1.12, 0.8),
)


def report(path, perturbations):
    with np.load(path, allow_pickle=False) as pool:
        fields = pool["fields"].tolist()
        scores = pool["scores"]
    names = ("score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
             "time_to_collision_within_bound", "comfort")
    values = scores[..., [fields.index(name) for name in names]]
    pdms = values[..., 0]
    best = pdms.max(axis=1, keepdims=True)
    tolerance = 1e-10
    improved = best > pdms[:, :1] + tolerance
    top = (best - pdms <= tolerance) & improved
    ties = top.sum(axis=1, keepdims=True)
    unique = top & (ties == 1)
    votes = (top / np.maximum(ties, 1)).sum(axis=0)
    share = 100 * votes / max(int(improved.sum()), 1)
    means = 100 * values.mean(axis=0)
    violations = 100 * (values[..., [2, 1, 5]] < 1).mean(axis=0)
    print(f"{len(scores)} windows, {int(improved.sum())} improved Oracle windows")
    print("idx alpha lat PDMS NC DAC EP TTC Comfort DAC<1% NC<1% Comfort<1% unique_top any_top share%")
    params = ((1.0, 0.0), *perturbations)
    for i, (alpha, lat) in enumerate(params):
        stats = " ".join(f"{value:.3f}" for value in (*means[i], *violations[i]))
        print(f"{i:2d} {alpha:.2f} {lat:+.1f} {stats} {unique[:, i].sum():4d} {top[:, i].sum():4d} {share[i]:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool")
    parser.add_argument("--version", choices=("legacy", "smooth"), required=True)
    args = parser.parse_args()
    if args.version == "smooth":
        from frenet_pool import PERTURBATIONS
    else:
        PERTURBATIONS = LEGACY
    report(args.pool, PERTURBATIONS)
