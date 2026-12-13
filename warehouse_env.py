"""Warehouse navigation env: 6 aisles x 8 levels, hidden blocked edges, forward sensor."""
from collections import Counter, deque
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---- Map ----
N_AISLES, N_LEVELS = 6, 8
N_NODES = N_AISLES * N_LEVELS
CROSS_LEVELS = (0, 3, 7)            # levels 1, 4, 8
DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0))  # N(+y), E(+x), S, W
DIR_NAMES = "NESW"
FORWARD, LEFT, RIGHT = 0, 1, 2
ACTION_NAMES = ("forward", "left", "right")

# ---- Episode rules ----
MAX_STEPS = 250
MIN_ORACLE_ACTIONS = 6
MAX_BLOCKED = 8
R_STEP, R_GOAL, R_INVALID = -1.0, 100.0, -5.0
UNKNOWN, OPEN, BLOCKED = 0, 1, 2
INF = 10**9


def node_id(x, y):
    return x * N_LEVELS + y


def node_xy(n):
    return divmod(int(n), N_LEVELS)


def node_name(n):
    x, y = node_xy(n)
    return f"{'ABCDEF'[x]}{y + 1}"


def _build_edges():
    edges = [(node_id(x, y), node_id(x, y + 1)) for x in range(N_AISLES) for y in range(N_LEVELS - 1)]
    edges += [(node_id(x, y), node_id(x + 1, y)) for y in CROSS_LEVELS for x in range(N_AISLES - 1)]
    return edges


EDGES = _build_edges()
N_EDGES = len(EDGES)

# NBR_EDGE[node, dir] = edge id (or -1); NBR_NODE[node, dir] = neighbor node (or -1)
NBR_EDGE = np.full((N_NODES, 4), -1, dtype=np.int64)
NBR_NODE = np.full((N_NODES, 4), -1, dtype=np.int64)
for _i, (_a, _b) in enumerate(EDGES):
    (_ax, _ay), (_bx, _by) = node_xy(_a), node_xy(_b)
    _d = DIRS.index((_bx - _ax, _by - _ay))
    NBR_EDGE[_a, _d], NBR_NODE[_a, _d] = _i, _b
    NBR_EDGE[_b, (_d + 2) % 4], NBR_NODE[_b, (_d + 2) % 4] = _i, _a

# ---- Observation layout (676) ----
# [0:192] edge exists | [192:384] seen open | [384:576] seen blocked  (node*4 + dir)
# [576:624] robot node | [624:672] goal node | [672:676] heading
SLOTS = np.flatnonzero(NBR_EDGE.ravel() >= 0)
SLOT_EDGE = NBR_EDGE.ravel()[SLOTS]
OBS_LAYOUT, OBS_OPEN, OBS_BLOCKED = 0, N_NODES * 4, N_NODES * 8
OBS_POS, OBS_GOAL, OBS_HEAD = N_NODES * 12, N_NODES * 13, N_NODES * 14
OBS_DIM = OBS_HEAD + 4
# Optional goal-relative inputs (+4): goal offset in robot frame (forward, right) and map frame (dx, dy)
N_GOAL_FEATS = 4
GOAL_SCALE = max(N_AISLES, N_LEVELS) - 1
LAYOUT = (NBR_EDGE.ravel() >= 0).astype(np.float32)


# ---- Planning on (node, heading) states, 1 cost per action ----
def turn(h, a):
    return (h + 3) % 4 if a == LEFT else (h + 1) % 4


def next_state(n, h, a, impassable):
    """Result of action a if edges in `impassable` (bool per edge) can't be crossed."""
    if a == FORWARD:
        e = NBR_EDGE[n, h]
        if e < 0 or impassable[e]:
            return n, h
        return int(NBR_NODE[n, h]), h
    return n, turn(h, a)


def plan_distances(goal, impassable):
    """Actions-to-goal from every (node, heading), via backward BFS."""
    dist = np.full((N_NODES, 4), INF, dtype=np.int64)
    dist[goal, :] = 0
    q = deque((goal, h) for h in range(4))
    while q:
        n, h = q.popleft()
        d = dist[n, h] + 1
        for hp in ((h + 1) % 4, (h + 3) % 4):      # turned into heading h
            if dist[n, hp] > d:
                dist[n, hp] = d
                q.append((n, hp))
        back = (h + 2) % 4                           # drove forward into n
        e, m = NBR_EDGE[n, back], NBR_NODE[n, back]
        if e >= 0 and not impassable[e] and dist[m, h] > d:
            dist[m, h] = d
            q.append((int(m), h))
    return dist


def greedy_action(dist, n, h, impassable):
    """Best action under `dist` (ties: forward, left, right)."""
    vals = [dist[next_state(n, h, a, impassable)] for a in (FORWARD, LEFT, RIGHT)]
    return int(np.argmin(vals))


# Empty-map actions-to-goal from every (node, heading): STATIC_DIST[goal, node, heading]
STATIC_DIST = np.stack([plan_distances(g, np.zeros(N_EDGES, dtype=bool)) for g in range(N_NODES)])
GAMMA = 0.99


def potential(node, heading, goal):
    """Shaping potential: minus empty-map actions to goal (0 at the goal). Uses only the static layout."""
    return -float(STATIC_DIST[goal, node, heading])


# ---- Scenarios ----
@dataclass(frozen=True)
class Scenario:
    start: int
    goal: int
    heading: int
    blocked: tuple
    oracle_actions: int = -1

    def key(self):
        return (self.start, self.goal, self.heading, self.blocked)

    def blocked_mask(self):
        m = np.zeros(N_EDGES, dtype=bool)
        m[list(self.blocked)] = True
        return m

    def to_dict(self):
        return dict(start=self.start, goal=self.goal, heading=self.heading,
                    blocked=list(self.blocked), oracle_actions=self.oracle_actions)


def make_scenario(start, goal, heading, blocked=()):
    blocked = tuple(sorted(int(e) for e in blocked))
    m = np.zeros(N_EDGES, dtype=bool)
    m[list(blocked)] = True
    d = plan_distances(goal, m)[start, heading]
    return Scenario(int(start), int(goal), int(heading), blocked, int(d) if d < INF else -1)


def sample_scenario(rng, exclude=frozenset(), stats=None, max_tries=1000):
    """Sample until valid; reasons for each rejection are counted in `stats`."""
    stats = stats if stats is not None else Counter()
    for _ in range(max_tries):
        k = int(rng.integers(0, MAX_BLOCKED + 1))
        blocked = rng.choice(N_EDGES, size=k, replace=False)
        start, goal = rng.choice(N_NODES, size=2, replace=False)
        sc = make_scenario(start, goal, int(rng.integers(4)), blocked)
        if sc.oracle_actions < 0:
            stats["unreachable"] += 1
        elif sc.oracle_actions < MIN_ORACLE_ACTIONS:
            stats["too_short"] += 1
        elif sc.key() in exclude:
            stats["in_eval_set"] += 1
        else:
            stats["accepted"] += 1
            return sc
    raise RuntimeError(f"No valid scenario after {max_tries} tries: {dict(stats)}")


# ---- Environment ----
class WarehouseNavEnv(gym.Env):
    """memory=True keeps seen edges until reset; memory=False keeps only the current view."""

    metadata = {"render_modes": []}

    def __init__(self, memory=True, scenarios=None, exclude=frozenset(), max_steps=MAX_STEPS,
                 goal_features=False, shaping=False):
        self.memory = memory
        self.shaping = shaping
        self.goal_features = goal_features
        self.scenarios = scenarios
        self.exclude = exclude
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(3)
        dim = OBS_DIM + (N_GOAL_FEATS if goal_features else 0)
        low = -1.0 if goal_features else 0.0
        self.observation_space = spaces.Box(low, 1.0, (dim,), np.float32)
        self.rejections = Counter()
        self._next = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "scenario" in options:
            sc = options["scenario"]
        elif self.scenarios is not None:
            sc = self.scenarios[self._next % len(self.scenarios)]
            self._next += 1
        else:
            sc = sample_scenario(self.np_random, self.exclude, self.rejections)
        self.scenario = sc
        self.true_blocked = sc.blocked_mask()
        self.pos, self.heading, self.goal = sc.start, sc.heading, sc.goal
        self.status = np.zeros(N_EDGES, dtype=np.int8)
        self.steps = self.invalid_moves = 0
        self.trajectory = [(self.pos, self.heading)]
        self.actions = []
        self._sense()
        return self._obs(), self._info(False)

    def step(self, action):
        action = int(action)
        phi_before = potential(self.pos, self.heading, self.goal)
        reward, rejected = R_STEP, False
        if action == FORWARD:
            e = NBR_EDGE[self.pos, self.heading]
            if e < 0 or self.true_blocked[e]:
                rejected = True
                reward += R_INVALID
                self.invalid_moves += 1
            else:
                self.pos = int(NBR_NODE[self.pos, self.heading])
        else:
            self.heading = turn(self.heading, action)
        self.steps += 1
        self.actions.append(action)
        self.trajectory.append((self.pos, self.heading))
        self._sense()
        terminated = self.pos == self.goal
        if terminated:
            reward += R_GOAL
        truncated = self.steps >= self.max_steps and not terminated
        info = self._info(rejected)
        info["raw_reward"] = reward
        if self.shaping:   # potential-based: F = γ·Φ(s') − Φ(s), Φ(goal) = 0
            reward += GAMMA * potential(self.pos, self.heading, self.goal) - phi_before
        return self._obs(), reward, terminated, truncated, info

    def _sense(self):
        """Look straight ahead edge by edge; stop at the first blocked edge or a wall/shelf."""
        if not self.memory:
            self.status[:] = UNKNOWN
        self.view, n = [], self.pos
        while (e := NBR_EDGE[n, self.heading]) >= 0:
            self.view.append(int(e))
            if self.true_blocked[e]:
                self.status[e] = BLOCKED
                break
            self.status[e] = OPEN
            n = NBR_NODE[n, self.heading]

    def _obs(self):
        obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        obs[:OBS_OPEN] = LAYOUT
        st = self.status[SLOT_EDGE]
        obs[OBS_OPEN + SLOTS] = st == OPEN
        obs[OBS_BLOCKED + SLOTS] = st == BLOCKED
        obs[OBS_POS + self.pos] = 1
        obs[OBS_GOAL + self.goal] = 1
        obs[OBS_HEAD + self.heading] = 1
        if self.goal_features:
            obs[OBS_DIM:] = goal_offsets(self.pos, self.goal, self.heading)
        return obs

    def _info(self, rejected):
        return dict(success=self.pos == self.goal, rejected=rejected, steps=self.steps,
                    invalid_moves=self.invalid_moves, oracle_actions=self.scenario.oracle_actions)


def goal_offsets(pos, goal, heading):
    """(forward, right) to goal in robot frame, then (dx, dy) in map frame; all scaled to [-1, 1]."""
    (x, y), (gx, gy) = node_xy(pos), node_xy(goal)
    dx, dy = gx - x, gy - y
    hx, hy = DIRS[heading]
    return np.array([dx * hx + dy * hy, dx * hy - dy * hx, dx, dy], dtype=np.float32) / GOAL_SCALE


def known_blocked_from_obs(obs):
    """Blocked edges as read from an observation (what an agent is allowed to know)."""
    m = np.zeros(N_EDGES, dtype=bool)
    m[SLOT_EDGE[obs[OBS_BLOCKED + SLOTS] > 0.5]] = True
    return m


# ---- Fixed scenario sets ----
def make_scenario_set(count, seed, exclude=frozenset()):
    """`count` unique valid scenarios, none in `exclude`. Returns (scenarios, rejection counts)."""
    rng, stats = np.random.default_rng(seed), Counter()
    taken, out = set(exclude), []
    while len(out) < count:
        sc = sample_scenario(rng, frozenset(taken), stats)
        taken.add(sc.key())
        out.append(sc)
    return out, stats


# ---- Baseline policies: act(env, obs) -> action ----
class Replanner:
    """Dijkstra/BFS on (node, heading), unknown edges assumed open.
    Uses only blocked edges visible in the observation (memory or current view, set by the env)."""

    def __init__(self):
        self._key = None

    def __call__(self, env, obs):
        known = known_blocked_from_obs(obs)
        key = (env.goal, known.tobytes())
        if key != self._key:
            self._key, self._dist = key, plan_distances(env.goal, known)
        return greedy_action(self._dist, env.pos, env.heading, known)


class Oracle:
    """Knows the true obstacles (lower bound only)."""

    def __call__(self, env, obs):
        if getattr(self, "_sc", None) is not env.scenario:
            self._sc, self._dist = env.scenario, plan_distances(env.goal, env.true_blocked)
        return greedy_action(self._dist, env.pos, env.heading, env.true_blocked)


# ---- Evaluation ----
def evaluate(scenarios, memory, policy=None, q_fn=None, keep_paths=False, goal_features=False):
    """Run every scenario once. Give either `policy(env, obs)` or batched `q_fn(obs_batch) -> actions`."""
    envs = [WarehouseNavEnv(memory=memory, goal_features=goal_features) for _ in scenarios]
    obs = np.stack([e.reset(options={"scenario": s})[0] for e, s in zip(envs, scenarios)])
    rets = np.zeros(len(envs))
    live = np.ones(len(envs), dtype=bool)
    while live.any():
        idx = np.flatnonzero(live)
        if q_fn is not None:
            acts = q_fn(obs[idx])
        else:
            acts = [policy(envs[i], obs[i]) for i in idx]
        for i, a in zip(idx, acts):
            o, r, term, trunc, _ = envs[i].step(a)
            obs[i], rets[i] = o, rets[i] + r
            if term or trunc:
                live[i] = False
    rows = []
    for k, (e, s) in enumerate(zip(envs, scenarios)):
        ok = e.pos == e.goal
        row = dict(scenario=k, success=ok, actions=e.steps, oracle_actions=s.oracle_actions,
                   extra_actions=e.steps - s.oracle_actions if ok else np.nan,
                   invalid_moves=e.invalid_moves, ret=rets[k], n_blocked=len(s.blocked))
        if keep_paths:
            row["action_seq"], row["trajectory"] = list(e.actions), list(e.trajectory)
        rows.append(row)
    return rows
