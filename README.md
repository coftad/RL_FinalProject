# RL_FinalProject

DQN navigation in a 6-aisle × 8-level warehouse with hidden blocked edges.
Question: can DQN learn goal-directed navigation, and does memory of seen edges help compared with the current view only?

![Test results](results/figures/test_overview.png)

## Files

| Path | What |
|---|---|
| `final_project.ipynb` | Everything: environment, checks, scenarios, baselines, training curves, test results, Isaac export |
| `warehouse_env.py` | Gymnasium env, planners, evaluation (written by a notebook cell) |
| `train_dqn.py` | Training script for one run (written by a notebook cell) |
| `scenarios/` | Fixed validation (100) and test (500) scenarios |
| `results/` | Test tables, figures, `final_models.json` (checkpoint hashes) |
| `isaac_export/` | Map, scenarios and test trajectories for Isaac Sim replay |
| `runs_final_3m/` | Final models (3M steps): logs + best checkpoints |
| `runs/`, `runs_v2/`, `runs_sb3default/`, `runs_probe_*/` | Earlier runs (v3 1M, v2, v1, probes): logs only |

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name rl-final-project
```

## Train (one run, CPU)

```bash
.venv/bin/python train_dqn.py --memory 1 --seed 0 --steps 3000000 --out-dir runs_final_3m
```

Final models: 3 seeds × 2 conditions, 3M steps each (about 36 min per run on one CPU thread when the machine is otherwise idle).
Run logs for every run are in `runs*/`. Only the final checkpoints (`runs_final_3m/*/best_model.zip`) are kept, via git LFS; their hashes are in `results/final_models.json`.
After cloning, run `git lfs pull` to download them.

## Test results (500 scenarios, DQN = mean ± std over 3 seeds)

| Method | Success | Extra actions vs oracle | Invalid moves / episode |
|---|---|---|---|
| Replan (current view) | 0.72 | 0.04 | 0 |
| Replan (memory) | 1.00 | 1.65 | 0 |
| DQN (current view) | 0.62 ± 0.03 | 2.27 ± 0.35 | 0 |
| DQN (memory) | 0.56 ± 0.02 | 2.01 ± 0.79 | 13.4 ± 3.9 |

Extra actions are measured on successful episodes only. The oracle (true obstacles) is always optimal, so it is only the reference for extra actions.

## Earlier draft

`warehouse_nav.py`, `experiment_runner.py`, `test_warehouse_nav.py` and `environment-experiment-plan.md` are the first draft (tabular Q-learning plus an Isaac adapter plan). They are not used by the notebook.

This project was created with the assistance of Claude Code.
