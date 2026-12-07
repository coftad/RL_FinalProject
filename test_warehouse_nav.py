import unittest

from experiment_runner import (
    EpisodeEnvironment,
    StepResult,
    evaluate_agent,
    run_episode,
    train_agent,
)
from warehouse_nav import (
    NoPathError,
    QLearningAgent,
    WarehouseMap,
    make_warehouse_map,
    shortest_path_next_action,
)

class LinearTestEnvironment(EpisodeEnvironment[str]):
    def __init__(self) -> None:
        self.state = 0
        self.seeds: list[int | None] = []

    def reset(self, *, seed: int | None = None) -> tuple[int, list[str]]:
        self.state = 0
        self.seeds.append(seed)
        return self.state, ["move"]

    def step(self, action: str) -> StepResult[str]:
        if action != "move":
            raise ValueError(f"Unexpected action: {action}")
        self.state += 1
        terminal = self.state == 2
        return StepResult(
            state=self.state,
            reward=10.0 if terminal else -1.0,
            terminated=terminal,
            available_actions=[] if terminal else ["move"],
            info={
                "success": terminal,
                "physical_collisions": 0,
                "blocked_edge_attempts": 1 if self.state == 1 else 0,
            },
        )


class WarehouseMapTests(unittest.TestCase):
    def test_shortest_path_replans_around_blocked_aisle_segment(self) -> None:
        warehouse_map = make_warehouse_map()

        next_waypoint = shortest_path_next_action(
            warehouse_map, "B2", "B4", blocked_edges=[("B2", "B3")]
        )

        self.assertEqual(next_waypoint, "B1")

    def test_shortest_path_reports_no_route(self) -> None:
        warehouse_map = WarehouseMap(["start", "goal"], [])

        with self.assertRaises(NoPathError):
            shortest_path_next_action(warehouse_map, "start", "goal")

    def test_at_goal_has_no_next_action(self) -> None:
        warehouse_map = make_warehouse_map()

        self.assertIsNone(shortest_path_next_action(warehouse_map, "B4", "B4"))


class QLearningAgentTests(unittest.TestCase):
    def test_update_uses_best_available_next_action(self) -> None:
        agent = QLearningAgent(learning_rate=0.5, discount_factor=0.9, seed=1)
        agent.update("next", "fast", 8, "end", [], terminal=True)

        updated = agent.update(
            "current", "move", 2, "next", ["fast", "slow"]
        )

        self.assertAlmostEqual(updated, 2.8)

    def test_terminal_update_does_not_bootstrap(self) -> None:
        agent = QLearningAgent(learning_rate=0.5, discount_factor=0.9, seed=1)

        updated = agent.update("current", "move", 10, "goal", [], terminal=True)

        self.assertEqual(updated, 5.0)

    def test_greedy_action_selects_highest_value_available(self) -> None:
        agent = QLearningAgent(seed=1)
        agent._q_values[("state", "right")] = 2.0
        agent._q_values[("state", "left")] = 1.0

        self.assertEqual(agent.choose_action("state", ["left", "right"]), "right")

class ExperimentRunnerTests(unittest.TestCase):
    def test_training_runs_episodes_and_uses_reproducible_seeds(self) -> None:
        environment = LinearTestEnvironment()
        agent = QLearningAgent(seed=4)

        results = train_agent(
            environment,
            agent,
            episodes=2,
            max_steps=3,
            epsilon_start=0.0,
            epsilon_end=0.0,
            seed=20,
        )

        self.assertEqual(environment.seeds, [20, 21])
        self.assertEqual([result.success for result in results], [True, True])
        self.assertEqual([result.steps for result in results], [2, 2])
        self.assertEqual([result.blocked_edge_attempts for result in results], [1, 1])
        self.assertNotEqual(agent.value(0, "move"), 0.0)

    def test_step_limit_is_recorded_as_failure(self) -> None:
        environment = LinearTestEnvironment()
        agent = QLearningAgent(seed=4)

        result = run_episode(environment, agent, max_steps=1, training=True)

        self.assertFalse(result.success)
        self.assertEqual(result.steps, 1)

    def test_evaluation_does_not_update_agent(self) -> None:
        environment = LinearTestEnvironment()
        agent = QLearningAgent(seed=4)

        results = evaluate_agent(
            environment, agent, scenario_seeds=[7, 8], max_steps=3
        )

        self.assertEqual(environment.seeds, [7, 8])
        self.assertEqual([result.success for result in results], [True, True])
        self.assertEqual(agent.value(0, "move"), 0.0)


if __name__ == "__main__":
    unittest.main()
