"""Training and evaluation loop for any adapter that follows the environment API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, Hashable, Protocol, TypeVar

from warehouse_nav import QLearningAgent

ActionT = TypeVar("ActionT", bound=Hashable)


@dataclass(frozen=True)
class StepResult(Generic[ActionT]):
    """Outcome of one environment action."""

    state: Hashable
    reward: float
    terminated: bool
    available_actions: Sequence[ActionT]
    info: Mapping[str, bool | int | float]


class EpisodeEnvironment(Protocol[ActionT]):
    """Minimal interface an Isaac Sim adapter must provide."""

    def reset(
        self, *, seed: int | None = None
    ) -> tuple[Hashable, Sequence[ActionT]]:
        """Reset one scenario and return its initial state and legal actions."""
        ...

    def step(self, action: ActionT) -> StepResult[ActionT]:
        """Execute one action and return the resulting transition."""
        ...


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    total_reward: float
    steps: int
    physical_collisions: int
    blocked_edge_attempts: int


def _read_count(info: Mapping[str, bool | int | float], key: str) -> int:
    value = info.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Environment info field {key!r} must be a non-negative integer.")
    return value


def run_episode(
    environment: EpisodeEnvironment[ActionT],
    agent: QLearningAgent[ActionT],
    *,
    max_steps: int,
    epsilon: float = 0.0,
    training: bool = False,
    seed: int | None = None,
) -> EpisodeResult:
    """Run one episode; a step-limit cutoff is recorded as an unsuccessful terminal."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    state, available_actions = environment.reset(seed=seed)
    if not available_actions:
        raise ValueError("Environment reset must provide at least one available action.")

    total_reward = 0.0
    physical_collisions = 0
    blocked_edge_attempts = 0

    for step_number in range(1, max_steps + 1):
        action = agent.choose_action(state, available_actions, epsilon=epsilon)
        transition = environment.step(action)
        timed_out = step_number == max_steps and not transition.terminated
        terminal = transition.terminated or timed_out

        if training:
            agent.update(
                state,
                action,
                transition.reward,
                transition.state,
                transition.available_actions,
                terminal=terminal,
            )

        total_reward += transition.reward
        physical_collisions += _read_count(transition.info, "physical_collisions")
        blocked_edge_attempts += _read_count(transition.info, "blocked_edge_attempts")

        if terminal:
            success = transition.info.get("success", False)
            if not isinstance(success, bool):
                raise ValueError("Environment info field 'success' must be a boolean.")
            if timed_out and success:
                raise ValueError("An episode cannot be successful and time out on the same step.")
            return EpisodeResult(
                success=success,
                total_reward=total_reward,
                steps=step_number,
                physical_collisions=physical_collisions,
                blocked_edge_attempts=blocked_edge_attempts,
            )

        if not transition.available_actions:
            raise ValueError("A non-terminal transition must provide available actions.")
        state = transition.state
        available_actions = transition.available_actions

    raise RuntimeError("Episode loop exited without reaching a terminal condition.")


def train_agent(
    environment: EpisodeEnvironment[ActionT],
    agent: QLearningAgent[ActionT],
    *,
    episodes: int,
    max_steps: int,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    seed: int | None = None,
) -> list[EpisodeResult]:
    """Train over episodes with linear epsilon decay and reproducible reset seeds."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1.")
    if not 0.0 <= epsilon_start <= 1.0 or not 0.0 <= epsilon_end <= 1.0:
        raise ValueError("Epsilon values must be in [0, 1].")

    results = []
    for episode_index in range(episodes):
        progress = episode_index / max(episodes - 1, 1)
        epsilon = epsilon_start + (epsilon_end - epsilon_start) * progress
        episode_seed = None if seed is None else seed + episode_index
        results.append(
            run_episode(
                environment,
                agent,
                max_steps=max_steps,
                epsilon=epsilon,
                training=True,
                seed=episode_seed,
            )
        )
    return results


def evaluate_agent(
    environment: EpisodeEnvironment[ActionT],
    agent: QLearningAgent[ActionT],
    *,
    scenario_seeds: Sequence[int],
    max_steps: int,
) -> list[EpisodeResult]:
    """Evaluate greedily without updating Q-values on the supplied scenario seeds."""
    if not scenario_seeds:
        raise ValueError("At least one scenario seed is required.")

    return [
        run_episode(
            environment,
            agent,
            max_steps=max_steps,
            epsilon=0.0,
            training=False,
            seed=scenario_seed,
        )
        for scenario_seed in scenario_seeds
    ]
