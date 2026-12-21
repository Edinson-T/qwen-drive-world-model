"""Compute NAVSIM v2 EPDMS + all 9 submetric labels for stratified_6k (6000 x 16 candidates), zero-disk."""
import atexit, json, lzma, os, pickle, shutil, tempfile, time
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

COLS = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "traffic_light_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "lane_keeping",
    "history_comfort",
    "multiplicative_metrics_prod",
    "pdm_score",
]

_SIM = _SCORER = _POLICY = _SIM_SAMP = _TRAJ_SAMP = _PROC = _TMPDIR = None


def _init_worker():
    global _SIM, _SCORER, _POLICY, _SIM_SAMP, _TRAJ_SAMP, _PROC, _TMPDIR
    _SIM_SAMP = TrajectorySampling(time_horizon=4, interval_length=0.1)
    _TRAJ_SAMP = TrajectorySampling(time_horizon=4, interval_length=0.5)
    _SIM = PDMSimulator(_SIM_SAMP)
    _SCORER = PDMScorer(_SIM_SAMP, PDMScorerConfig())
    _POLICY = LogReplayTrafficAgents(_SIM_SAMP)
    _TMPDIR = Path(tempfile.mkdtemp(prefix="navsim_v2_s6k_"))
    atexit.register(lambda d=_TMPDIR: shutil.rmtree(d, ignore_errors=True))
    _PROC = MetricCacheProcessor(cache_path=_TMPDIR, force_feature_computation=True, proposal_sampling=_SIM_SAMP)


def _score_frame(frames, j, poses16):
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

    arr = np.zeros((16, len(COLS)), dtype=np.float32)
    for c in range(16):
        df, _ = pdm_score(
            mc,
            Trajectory(poses16[c].astype(np.float64), _TRAJ_SAMP),
            _SIM_SAMP,
            _SIM,
            _SCORER,
            _POLICY,
        )
        row = df.iloc[0]
        for ci, col in enumerate(COLS):
            arr[c, ci] = float(row[col])
    return arr


def _score_log(job):
    pkl_path, items = job
    with open(pkl_path, "rb") as f:
        frames = pickle.load(f)
    out = {}
    for idx, j, poses16 in items:
        out[idx] = _score_frame(frames, j, poses16)
    return out


def main():
    t0 = time.time()
    out_npz = Path("outputs/navsim_stratified_6k/v2_epdms_labels.npz")
    with np.load("outputs/navsim_stratified_6k/pool.npz") as d:
        tokens = [str(t) for t in d["tokens"]]
        poses = d["poses"].astype(np.float32)
    N = len(tokens)
    tok_to_i = {t: i for i, t in enumerate(tokens)}

    meta_dir = Path("outputs/navsim_stratified_6k/cohort_metadata")
    log_jobs = []
    matched = 0
    for pkl in sorted(meta_dir.glob("*.pkl")):
        with open(pkl, "rb") as f:
            frames = pickle.load(f)
        items = []
        for j, fr in enumerate(frames):
            i = tok_to_i.get(str(fr["token"]))
            if i is not None:
                items.append((i, j, poses[i]))
        if items:
            log_jobs.append((str(pkl), items))
            matched += len(items)
    print(f"Grouped {matched}/{N} strat6k frames across {len(log_jobs)} logs in {time.time()-t0:.1f}s", flush=True)
    assert matched == N, f"Expected {N}, got {matched}"

    # 1-frame fast smoke check
    _init_worker()
    pkl0, items0 = log_jobs[0]
    with open(pkl0, "rb") as f:
        fr0 = pickle.load(f)
    s0 = _score_frame(fr0, items0[0][1], items0[0][2])
    print(f"[1-Frame strat6k v2 Smoke OK] Cand0 EPDMS={s0[0, -1]*100:.2f}, Best16 EPDMS={s0[:, -1].max()*100:.2f}", flush=True)
    shutil.rmtree(_TMPDIR, ignore_errors=True)

    workers = min(16, max(1, (os.cpu_count() or 8) - 2))
    print(f"Scoring {N} x 16 = {N*16} candidates across {len(log_jobs)} logs with {workers} workers...", flush=True)

    v2_scores = np.zeros((N, 16, len(COLS)), dtype=np.float32)
    done_logs, done_f = 0, 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for part in ex.map(_score_log, log_jobs):
            for idx, arr in part.items():
                v2_scores[idx] = arr
                done_f += 1
            done_logs += 1
            if done_logs % 50 == 0 or done_logs == len(log_jobs):
                dt = time.time() - t0
                eta = dt / max(done_f, 1) * (N - done_f) / 60.0
                print(f"  Logs {done_logs}/{len(log_jobs)} | Frames {done_f}/{N} ({dt/60:.1f}m elapsed, ETA {eta:.1f}m)", flush=True)

    np.savez_compressed(out_npz, tokens=np.array(tokens), cols=np.array(COLS), v2_scores=v2_scores)
    epdms = v2_scores[:, :, -1]
    print(f"\nDONE in {(time.time()-t0)/60:.1f}m -> {out_npz}", flush=True)
    print(f"  strat6k Base Cand0 EPDMS = {epdms[:, 0].mean()*100:.2f} | 16-Cand Oracle EPDMS = {epdms.max(1).mean()*100:.2f} (headroom +{((epdms.max(1)-epdms[:,0]).mean()*100):.2f})", flush=True)
    for ci, col in enumerate(COLS):
        print(f"    {col:32s}: base={v2_scores[:, 0, ci].mean()*100:.2f}")


if __name__ == "__main__":
    main()
