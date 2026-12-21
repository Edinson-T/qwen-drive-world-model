"""Zero-disk full 12,146 navtest NAVSIM v2 EPDMS evaluation for QD-RL, Current BEV+RM, and Future WM+RM."""
import json, lzma, os, pickle, shutil, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.common.dataclasses import Scene, SensorConfig, Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

_SIM = _SCORER = _POLICY = _SIM_SAMP = _TRAJ_SAMP = _PROC = _TMPDIR = None


def _init_worker():
    global _SIM, _SCORER, _POLICY, _SIM_SAMP, _TRAJ_SAMP, _PROC, _TMPDIR
    _SIM_SAMP = TrajectorySampling(time_horizon=4, interval_length=0.1)
    _TRAJ_SAMP = TrajectorySampling(time_horizon=4, interval_length=0.5)
    _SIM = PDMSimulator(_SIM_SAMP)
    _SCORER = PDMScorer(_SIM_SAMP, PDMScorerConfig())
    _POLICY = LogReplayTrafficAgents(_SIM_SAMP)
    _TMPDIR = Path(tempfile.mkdtemp(prefix="navsim_v2_mc_"))
    _PROC = MetricCacheProcessor(cache_path=_TMPDIR, force_feature_computation=True, proposal_sampling=_SIM_SAMP)


def _score_one_frame(frames, j, cand_poses):
    n_hist = min(4, j + 1)
    n_fut = min(10, len(frames) - 1 - j)
    scene_dicts = frames[j - n_hist + 1 : j + 1 + n_fut]
    scene = Scene.from_scene_dict_list(
        scene_dicts,
        None,
        num_history_frames=n_hist,
        num_future_frames=n_fut,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    scenario = NavSimScenario(
        scene,
        map_root=os.environ["NUPLAN_MAPS_ROOT"],
        map_version="nuplan-maps-v1.0",
    )
    entry = _PROC.compute_and_save_metric_cache(scenario)
    mc_path = Path(entry.file_name)
    with lzma.open(mc_path, "rb") as f:
        mc = pickle.load(f)
    mc_path.unlink(missing_ok=True)

    res = {}
    for cid, pose in cand_poses.items():
        df, _ = pdm_score(
            mc,
            Trajectory(pose.astype(np.float64), _TRAJ_SAMP),
            _SIM_SAMP,
            _SIM,
            _SCORER,
            _POLICY,
        )
        res[cid] = {k: float(v) for k, v in df.iloc[0].items() if isinstance(v, (int, float, np.number))}
    return res


def _score_log(job):
    pkl_path, frame_items = job
    with open(pkl_path, "rb") as f:
        frames = pickle.load(f)
    out = {}
    for idx, j, cand_poses in frame_items:
        out[idx] = _score_one_frame(frames, j, cand_poses)
    return out


def main():
    t0 = time.time()
    with np.load("outputs/navsim_frenet_v2_smooth_navtest/pool.npz") as d:
        tokens = [str(t) for t in d["tokens"]]
        poses = d["poses"].astype(np.float32)
    picks = np.load("outputs/two_stage_wm_rm_v1/navtest_full_hist4_picks.npz")
    N = len(tokens)
    pk_base = np.zeros(N, dtype=np.int64)
    pk_off = picks["pk_off"].astype(np.int64)
    pk_on = picks["pk_on"].astype(np.int64)
    tok_to_i = {t: i for i, t in enumerate(tokens)}

    # Group navtest frames by log pkl
    meta_dir = Path("outputs/navsim_navtest_current_bev/cohort_metadata")
    log_jobs = []
    matched = 0
    for pkl in sorted(meta_dir.glob("*.pkl")):
        with open(pkl, "rb") as f:
            frames = pickle.load(f)
        items = []
        for j, fr in enumerate(frames):
            i = tok_to_i.get(str(fr["token"]))
            if i is not None:
                cids = sorted({int(pk_base[i]), int(pk_off[i]), int(pk_on[i])})
                items.append((i, j, {c: poses[i, c] for c in cids}))
        if items:
            log_jobs.append((str(pkl), items))
            matched += len(items)
    print(f"Grouped {matched}/{N} navtest frames across {len(log_jobs)} logs in {time.time()-t0:.1f}s", flush=True)
    assert matched == N, f"Expected {N}, got {matched}"

    # 1-frame fast smoke check before spawning pool
    _init_worker()
    pkl0, items0 = log_jobs[0]
    with open(pkl0, "rb") as f:
        fr0 = pickle.load(f)
    res0 = _score_one_frame(fr0, items0[0][1], {0: poses[items0[0][0], 0]})
    cols = list(res0[0].keys())
    print(f"[1-Frame v2 EPDMS Smoke OK] cols={cols}", flush=True)
    print(f"  sample values: { {k: round(v, 4) for k, v in res0[0].items()} }", flush=True)
    shutil.rmtree(_TMPDIR, ignore_errors=True)

    workers = min(16, max(1, (os.cpu_count() or 8) - 2))
    print(f"Running full NAVSIM v2 EPDMS across {len(log_jobs)} logs with {workers} workers...", flush=True)

    all_scores = {}
    done_logs = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for part in ex.map(_score_log, log_jobs):
            all_scores.update(part)
            done_logs += 1
            if done_logs % 10 == 0 or done_logs == len(log_jobs):
                dt = time.time() - t0
                done_f = len(all_scores)
                eta = dt / max(done_f, 1) * (N - done_f) / 60.0
                print(f"  Logs {done_logs}/{len(log_jobs)} | Frames {done_f}/{N} ({dt/60:.1f}m elapsed, ETA {eta:.1f}m)", flush=True)

    methods = [
        ("Qwen-Drive-RL (Baseline)", pk_base),
        ("Current BEV + RM", pk_off),
        ("Future WM + RM (Ours)", pk_on),
    ]
    summary = {}
    print("\n================ [NAVSIM v2 EPDMS | Full navtest n=12,146 | F_Hard] ================")
    print("| Method | " + " | ".join(cols) + " |")
    print("|---|" + "|".join(["---:"] * len(cols)) + "|")
    base_means = None
    for name, pk in methods:
        means = {c: float(np.mean([all_scores[i][int(pk[i])][c] for i in range(N)])) * 100.0 for c in cols}
        summary[name] = means
        if base_means is None:
            base_means = means
            row = [f"{means[c]:.2f}" for c in cols]
        else:
            row = [f"{means[c]:.2f} ({means[c]-base_means[c]:+.2f})" for c in cols]
        print(f"| {name} | " + " | ".join(row) + " |")

    out_path = Path("outputs/navsim_v2/navtest_epdms_12146.json")
    out_path.write_text(json.dumps({"n": N, "cols": cols, "summary": summary}, indent=2))
    print(f"\nDONE in {(time.time()-t0)/60:.1f}m -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
