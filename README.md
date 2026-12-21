# qwen-drive-world-model

Research codebase for a latent BEV World Model (WM) and Reward Model (RM) built on top of frozen Qwen-Drive-1.0-4B (`planner-rl`).

Instead of decoding 3D boxes or occupancy grids, both the WM and RM operate directly on Qwen-Drive's native `128×128` BEV feature maps:
1. **Stage 1 (Oracle RM)**: Train the BEV adapter (`256 → 128`) and trajectory reward model using real future BEV features (`+1s..+4s`).
2. **Stage 2 (BEV WM)**: Self-supervised rollout from 4 history frames (`-1.5s..0s`) to `+1s..+4s` in latent space.
3. **Stage 3 (Adaptation)**: Fine-tune the RM on predicted future latents and rerank 16 candidate trajectories per frame.

## NAVSIM v1.1 Results (`navtest`, `n = 12,146`)

| Method | NC | DAC | EP | TTC | Comf | PDMS |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-Drive-RL (baseline) | 98.64 | 98.13 | 84.70 | 95.79 | 100.00 | 90.57 |
| Current BEV + RM (no WM) | 98.18 | 98.53 | 86.35 | 94.95 | 100.00 | 91.06 |
| Future WM + RM (44-drive WM) | 98.51 | 98.78 | 86.76 | 95.75 | 99.98 | **91.74** |

## Main Code
- `research/current_bev_reward/` — WM/RM training, end-to-end `navtest` evaluation, and NAVSIM v2 labeling/eval scripts.
- `research/world_model/` — earlier latent diagnostics and ablations.
- `src/` — upstream Qwen-Drive code (see `README_UPSTREAM.md` for original docs).
