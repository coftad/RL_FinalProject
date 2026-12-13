# Warehouse Navigation: Environment and Experiment Draft

This is a proposed starting specification for the Isaac Sim build. It is intentionally small for the first working version; confirm the interface and map with the simulation owner before investing in detailed assets.

## 1. First environment

- **Layout:** four parallel aisles, each with four waypoint levels (`1` through `4`). Aisles are labeled `A` through `D`.
- **Connectivity:** robot can move between adjacent levels in the same aisle. Aisles connect laterally only at levels `1` and `4` (the two cross-aisles). Shelving blocks all other lateral movement.
- **Start and goal:** start at `B1`, destination `B4`. This gives a short direct route and a longer route through a neighboring aisle when the direct aisle is blocked.
- **Robot/actions:** one robot; each action moves to an adjacent connected waypoint, or waits for one decision step. Keep motion between waypoints abstract initially; add continuous navigation and detailed warehouse assets only if needed.
- **Dynamic event:** after the robot begins an episode, close one aisle segment for a specified duration. For the first smoke test, close `B2-B3` after the robot reaches `B2`; later vary which segment closes and when. A closure is observable once it happens.
- **Episode end:** success on reaching the goal; failure on a physical collision or when a fixed step limit is reached. Use the same map, start/goal, and event schedule for both methods in a given trial.

The graph is the experiment's navigation map; Isaac Sim supplies the robot, geometry, and episode execution. If waypoints are represented as coordinates in Isaac Sim, keep a mapping from each waypoint label (such as `B2`) to its simulator position.

## 2. Learning setup

- **State/observation:** current waypoint, destination, and the known dynamic blockage (none, or the blocked segment and remaining closure time). Include enough information to distinguish an aisle that is open from one that is temporarily closed.
- **Actions:** move along a connected edge or wait. Use a small, discrete action set so tabular Q-learning remains practical.
- **Q-learning loop:** select an action with an epsilon-greedy policy, execute it, observe the next state and reward, and update the Q-table. Log episode outcomes and training settings.
- **Important interface detail:** clarify whether attempting a closed edge is rejected, causes a collision, or both. Apply that behavior consistently in the simulator, reward, and collision metric.

## 3. Initial reward proposal

| Event | Proposed reward |
|---|---:|
| Reach destination | +50 |
| Each action / time step | -1 |
| Attempt to traverse a temporarily closed segment, if safely rejected | -10 |
| Physical collision | -100 and end episode |
| Step limit reached without success | 0 additional reward; mark as failure |

These are initial values, not final results. The step cost encourages shorter routes and makes waiting costly; the goal reward makes completion worthwhile. Start with these values for a pilot, then adjust only if the agent cannot learn or behaves undesirably. Keep a record of every reward change and rerun the same pilot scenarios after a change.

Do not count a safely rejected move as a physical collision. Log it separately as a blocked-edge attempt. If Isaac Sim models the attempt as physical contact, count it as a collision instead and avoid applying both penalties for the same event.

## 4. Comparison and evaluation

Compare:

1. **Tabular Q-learning**, trained on a set of blockage schedules.
2. **Shortest-path replanning**, which computes a shortest route on the open graph and replans when a blockage is observed. It does not get advance knowledge of future closures.

For each evaluation trial, use the same start, goal, map, and blockage schedule for both methods. Evaluate Q-learning on schedules not used for training. If time permits, compare a model trained with randomized blockage locations/timing against one trained with a fixed schedule.

Record one row per episode/trial:

`method, train_condition, scenario_id, seed, success, steps, physical_collisions, blocked_edge_attempts, blockage_segment, blockage_start_step, blockage_duration`

Report:

- destination success rate;
- mean completion steps for successful runs (also report failures separately);
- physical collisions per episode; and
- blocked-edge attempts per episode.

Use the same evaluation scenarios for both methods and keep the raw per-episode results. A small pilot should verify the full pipeline before a large episode run. Choose the final number of evaluation trials based on available compute and report it clearly.

## 5. Build order and handoff

1. Agree on the waypoint graph, state/action/reward interface, and what counts as a collision.
2. Build and test the smallest Isaac scene with one robot, the waypoints, and a single controllable blockage.
3. Verify that one episode can be reset and that the simulator returns state, reward, termination, and logged metrics.
4. Run the replanning baseline and Q-learning on the same simple case.
5. Add randomized blockage scenarios and held-out evaluation only after the simple case works.

Before full runs, the simulation owner should send the final waypoint labels, state/action interface, blockage behavior, reward implementation, and a sample results row. The experiment plan and presentation should be updated to match what was actually implemented.

## 6. Presentation contribution

A clear presentation story is:

1. Why changing aisle blockages make warehouse navigation interesting.
2. The waypoint map, robot, and dynamic blockage.
3. How Q-learning and shortest-path replanning differ.
4. The evaluation metrics and held-out scenarios.
5. Results, representative success/failure videos, limitations, and next steps.

Be explicit about the scope: the initial study tests discrete waypoint navigation, not general-purpose robot navigation.
