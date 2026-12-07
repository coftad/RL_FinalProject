"""Simulator-independent navigation helpers for the warehouse project.

An Isaac Sim adapter can represent a state as a hashable value such as
``(robot_waypoint, goal_waypoint, blocked_edge, remaining_block_steps)`` and
pass its currently available movement actions to ``QLearningAgent``.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Hashable, Iterable, Sequence
from typing import Generic, TypeVar

Node = str
Edge = tuple[Node, Node]
ActionT = TypeVar("ActionT", bound=Hashable)


def _edge_key(first: Node, second: Node) -> Edge:
    return tuple(sorted((first, second)))


class NoPathError(ValueError):
    """Raised when the goal cannot be reached with the currently open edges."""


class WarehouseMap:
    """Undirected waypoint graph with optional temporarily blocked edges."""

    def __init__(self, nodes: Iterable[Node], edges: Iterable[Edge]) -> None:
        self._adjacency = {node: set() for node in nodes}
        if not self._adjacency:
            raise ValueError("A warehouse map must contain at least one node.")

        for first, second in edges:
            if first not in self._adjacency or second not in self._adjacency:
                raise ValueError(f"Edge {first!r}-{second!r} references an unknown node.")
            if first == second:
                raise ValueError("Self-loop edges are not supported.")
            self._adjacency[first].add(second)
            self._adjacency[second].add(first)

    def contains(self, node: Node) -> bool:
        return node in self._adjacency

    def neighbors(
        self, node: Node, blocked_edges: Iterable[Edge] = ()
    ) -> tuple[Node, ...]:
        if node not in self._adjacency:
            raise ValueError(f"Unknown waypoint: {node!r}")

        blocked = {_edge_key(first, second) for first, second in blocked_edges}
        return tuple(
            sorted(
                neighbor
                for neighbor in self._adjacency[node]
                if _edge_key(node, neighbor) not in blocked
            )
        )


def make_warehouse_map() -> WarehouseMap:
    """Create the draft four-aisle map, with cross-aisles at both ends."""
    aisles = "ABCD"
    levels = range(1, 5)
    nodes = [f"{aisle}{level}" for aisle in aisles for level in levels]
    edges: list[Edge] = []

    for aisle in aisles:
        edges.extend(
            (f"{aisle}{level}", f"{aisle}{level + 1}")
            for level in range(1, 4)
        )
    for level in (1, 4):
        edges.extend(
            (f"{aisles[index]}{level}", f"{aisles[index + 1]}{level}")
            for index in range(len(aisles) - 1)
        )

    return WarehouseMap(nodes, edges)


def shortest_path_next_action(
    warehouse_map: WarehouseMap,
    start: Node,
    goal: Node,
    blocked_edges: Iterable[Edge] = (),
) -> Node | None:
    """Return the next waypoint on a shortest open route, or None if at goal."""
    if not warehouse_map.contains(start):
        raise ValueError(f"Unknown start waypoint: {start!r}")
    if not warehouse_map.contains(goal):
        raise ValueError(f"Unknown goal waypoint: {goal!r}")
    if start == goal:
        return None

    blocked_edges = tuple(blocked_edges)
    parents: dict[Node, Node | None] = {start: None}
    frontier = deque([start])
    while frontier:
        current = frontier.popleft()
        for neighbor in warehouse_map.neighbors(current, blocked_edges):
            if neighbor in parents:
                continue
            parents[neighbor] = current
            if neighbor == goal:
                frontier.clear()
                break
            frontier.append(neighbor)

    if goal not in parents:
        raise NoPathError(f"No open route from {start!r} to {goal!r}.")

    next_waypoint = goal
    while parents[next_waypoint] != start:
        parent = parents[next_waypoint]
        if parent is None:
            raise RuntimeError("Path reconstruction reached an unexpected root.")
        next_waypoint = parent
    return next_waypoint


class QLearningAgent(Generic[ActionT]):
    """Tabular Q-learning policy, independent of any simulator package."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        seed: int | None = None,
    ) -> None:
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1].")
        if not 0.0 <= discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1].")

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self._random = random.Random(seed)
        self._q_values: dict[tuple[Hashable, ActionT], float] = {}

    def choose_action(
        self,
        state: Hashable,
        available_actions: Sequence[ActionT],
        epsilon: float = 0.0,
    ) -> ActionT:
        """Choose an available action with epsilon-greedy exploration."""
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1].")
        if not available_actions:
            raise ValueError("At least one available action is required.")
        if self._random.random() < epsilon:
            return self._random.choice(available_actions)

        values = [self._q_values.get((state, action), 0.0) for action in available_actions]
        best_value = max(values)
        best_actions = [
            action
            for action, value in zip(available_actions, values)
            if value == best_value
        ]
        return self._random.choice(best_actions)

    def update(
        self,
        state: Hashable,
        action: ActionT,
        reward: float,
        next_state: Hashable,
        next_actions: Sequence[ActionT],
        terminal: bool = False,
    ) -> float:
        """Apply one Q-learning update and return the new Q-value."""
        if not terminal and not next_actions:
            raise ValueError("A non-terminal next state must have available actions.")

        key = (state, action)
        current_value = self._q_values.get(key, 0.0)
        future_value = (
            0.0
            if terminal
            else max(
                self._q_values.get((next_state, next_action), 0.0)
                for next_action in next_actions
            )
        )
        target = reward + self.discount_factor * future_value
        updated_value = current_value + self.learning_rate * (target - current_value)
        self._q_values[key] = updated_value
        return updated_value

    def value(self, state: Hashable, action: ActionT) -> float:
        """Return the learned value, or zero for an unseen state/action pair."""
        return self._q_values.get((state, action), 0.0)
