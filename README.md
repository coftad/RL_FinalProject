# RL_FinalProject

Simulator-independent code for the warehouse navigation project:

- `warehouse_nav.py` provides a waypoint map, a shortest-path replanning baseline,
  and a tabular Q-learning agent.
- `experiment_runner.py` defines the simulator adapter interface and provides
  Q-learning train/evaluation loops.
- `test_warehouse_nav.py` checks routing, learning updates, and the episode runner.
- `environment-experiment-plan.md` describes the proposed Isaac Sim setup and
  experiment.

Run the focused tests with:

```powershell
python -m unittest -v
```

The Q-learning agent is designed to be called by an Isaac Sim adapter; this
repository code does not itself run Isaac Sim or produce experiment results.

Next Steps
- Together: confirm map, observations, actions, blockage behavior, and reward semantics.
- Tanner: build the Isaac scene/adapter, then verify one reset-to-terminal episode works.
- Drake: finalize a small set of training and held-out blockage scenarios, and check that both methods get the same evaluation cases.
- Tanner: connect Q-learning and the shortest-path baseline, run the experiments, and share the raw results/videos.
- Drake (with input from Tanner): analyze results, make plots, and prepare your presentation sections; both of us should review the conclusions.

This project was created with this assitance of Claude Code.