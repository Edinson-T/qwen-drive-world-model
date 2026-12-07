"""Score the fixed QD candidate pool with the official NAVSIM v1.1 interp protocol."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from eval_navsim import load_predictions, PDM_FIELDS
from qwen_drive.trajectory import resample_10hz_to_2hz


def score_candidates(records, metric_cache, num_candidates=6):
    from navsim.common.dataclasses import Trajectory, TrajectorySampling
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling)
    loader = MetricCacheLoader(metric_cache)
    for record in records:
        token = record["token"]
        trajectories = np.asarray(record["trajectories"], dtype=np.float32)
        if trajectories.shape != (num_candidates, 50, 3) or not np.isfinite(trajectories).all():
            raise ValueError(f"{token}: expected {num_candidates} finite 50-pose QD trajectories")
        cache = loader.get_from_token(token)
        scores = []
        for candidate in trajectories:
            trajectory = Trajectory(poses=resample_10hz_to_2hz(candidate))
            result = asdict(pdm_score(cache, trajectory, sampling, simulator, scorer))
            scores.append({key: float(result[key]) for key in PDM_FIELDS})
        yield {
            "token": token,
            "scene_token": record["scene_token"],
            "baseline_index": 0,
            "upper_bound_index": max(range(len(scores)), key=lambda index: scores[index]["score"]),
            "scores": scores,
        }


def summarize(rows, log_by_token):
    baseline = [row["scores"][row["baseline_index"]] for row in rows]
    upper = [row["scores"][row["upper_bound_index"]] for row in rows]
    deltas_by_log = {}
    for row, first, best in zip(rows, baseline, upper):
        log = log_by_token[row["token"]]
        deltas_by_log.setdefault(log, []).append(best["score"] - first["score"])
    clusters = list(deltas_by_log.values())
    counts = np.asarray([len(cluster) for cluster in clusters])
    sums = np.asarray([sum(cluster) for cluster in clusters])
    interval = None
    if len(clusters) >= 2:
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(5000):
            indices = rng.integers(len(clusters), size=len(clusters))
            samples.append(sums[indices].sum() / counts[indices].sum())
        interval = np.quantile(samples, [0.025, 0.975]).tolist()
    return {
        "protocol": f"NAVSIM v1.1 interp, fixed QD best-of-{len(rows[0]['scores'])} candidate upper bound",
        "num_scenes": len(rows),
        "num_logs": len(clusters),
        "baseline": {key: float(np.mean([row[key] for row in baseline])) for key in PDM_FIELDS},
        "upper_bound": {key: float(np.mean([row[key] for row in upper])) for key in PDM_FIELDS},
        "delta_pdms": float(sums.sum() / counts.sum()),
        "delta_pdms_log_bootstrap_95ci": interval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Additional QD samples per scene")
    parser.add_argument("--baseline", type=Path, required=True, help="Independent QD single-sample run")
    parser.add_argument("--metric-cache", type=Path, required=True)
    parser.add_argument("--log-by-token", type=Path, required=True, help="JSON mapping scene tokens to log names")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-candidates", type=int, default=6)
    args = parser.parse_args()
    if args.num_candidates < 2:
        parser.error("--num-candidates must be at least two")
    records = load_predictions(args.predictions)
    tokens = {record["token"] for record in records}
    if not tokens or len(tokens) != len(records):
        parser.error("predictions must contain unique scene tokens")
    baseline = load_predictions(args.baseline)
    baseline_by_token = {record["token"]: record for record in baseline}
    if len(baseline_by_token) != len(baseline) or tokens != baseline_by_token.keys():
        parser.error("the baseline and additional candidates must cover the same unique tokens")
    for record in records:
        first = baseline_by_token[record["token"]]
        if (
            len(first["trajectories"]) != 1
            or len(record["trajectories"]) != args.num_candidates - 1
            or first["scene_token"] != record["scene_token"]
            or first["reasoning"] != record["reasoning"]
        ):
            parser.error(f"{record['token']}: expected one baseline and {args.num_candidates - 1} samples with matching scene and reasoning")
        record["trajectories"] = first["trajectories"] + record["trajectories"]
    log_by_token = json.loads(args.log_by_token.read_text())
    if not tokens.issubset(log_by_token):
        parser.error("log mapping must cover every prediction token")
    rows = list(score_candidates(records, args.metric_cache, args.num_candidates))
    summary = summarize(rows, log_by_token)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "scenes": rows}, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
