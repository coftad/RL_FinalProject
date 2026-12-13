"""Train one DQN run with validation checkpoints.
Usage: python train_dqn.py --memory 1 --seed 0 [--steps 1000000 --eval-freq 50000 --device cpu]"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

import warehouse_env as W

ROOT = Path(__file__).resolve().parent

# Same settings for both conditions (anything not listed = SB3 default)
DQN_KWARGS = dict(
    policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ReLU),
    learning_rate=1e-4,
    gamma=0.99,
    buffer_size=100_000,
    batch_size=64,
    learning_starts=10_000,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=5_000,   # hard update (tau = 1.0)
    tau=1.0,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    exploration_fraction=0.4,
)


def load_scenarios(name):
    data = json.loads((ROOT / "scenarios" / f"{name}.json").read_text())
    return [W.Scenario(d["start"], d["goal"], d["heading"], tuple(d["blocked"]), d["oracle_actions"])
            for d in data["scenarios"]]


class ScenarioLog(gym.Wrapper):
    """Records every training scenario and adds `is_success` for SB3's logger."""

    def __init__(self, env):
        super().__init__(env)
        self.log, self.episodes, self._raw = [], [], 0.0

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        s = self.env.unwrapped.scenario
        self.log.append((s.start, s.goal, s.heading, " ".join(map(str, s.blocked)), s.oracle_actions))
        return obs, info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self._raw += info["raw_reward"]
        if term or trunc:
            info["is_success"] = info["success"]
            self.episodes.append((info["success"], info["steps"], info["invalid_moves"], self._raw))
            self._raw = 0.0
        return obs, r, term, trunc, info


def q_policy(model):
    def act(obs):
        with torch.no_grad():
            q = model.q_net(torch.as_tensor(obs, device=model.device))
        return q.argmax(1).cpu().numpy()
    return act


class ValCallback(BaseCallback):
    """Greedy evaluation on the validation set; keeps the best checkpoint.
    Uses an unshaped env, so selection is by success rate, then the original (unshaped) return."""

    def __init__(self, val_set, memory, freq, out, goal_features=False):
        super().__init__()
        self.val_set, self.memory, self.freq, self.out = val_set, memory, freq, out
        self.goal_features = goal_features
        self.rows, self.best = [], None

    def _evaluate(self):
        d = pd.DataFrame(W.evaluate(self.val_set, self.memory, q_fn=q_policy(self.model),
                                    goal_features=self.goal_features))
        row = dict(step=self.num_timesteps, success=d.success.mean(), actions=d.actions.mean(),
                   extra=d.extra_actions.mean(), invalid=d.invalid_moves.mean(), ret=d.ret.mean(),
                   eps=self.model.exploration_rate, wall=time.time() - self.t0)
        self.rows.append(row)
        score = (row["success"], row["ret"])
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.out / "best_model")
            row["best"] = True
        for k, v in row.items():
            self.logger.record(f"val/{k}", v)
        pd.DataFrame(self.rows).to_csv(self.out / "val_log.csv", index=False)
        print(f"[{self.out.name}] step {row['step']:>8} val success {row['success']:.2f} "
              f"actions {row['actions']:.1f} invalid {row['invalid']:.2f} ({row['wall']:.0f}s)", flush=True)

    def _on_training_start(self):
        self.t0 = time.time()
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps % self.freq == 0:
            self._evaluate()
        return True


def train(memory, seed, steps=1_000_000, eval_freq=50_000, device="cpu", out_dir="runs", tag=None,
          goal_features=False, shaping=False):
    torch.set_num_threads(1)
    name = tag or f"{'memory' if memory else 'current'}_s{seed}"
    out = ROOT / out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    val_set = load_scenarios("val")
    eval_keys = frozenset(s.key() for s in val_set + load_scenarios("test"))

    base = W.WarehouseNavEnv(memory=bool(memory), exclude=eval_keys, goal_features=goal_features,
                             shaping=shaping)
    env = ScenarioLog(Monitor(base))
    model = DQN("MlpPolicy", env, seed=seed, device=device, verbose=0, **DQN_KWARGS)
    model.set_logger(configure(str(out), ["csv", "tensorboard"]))
    cb = ValCallback(val_set, bool(memory), eval_freq, out, goal_features)

    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb, log_interval=20)
    wall = time.time() - t0
    model.save(out / "final_model")

    pd.DataFrame(env.log, columns=["start", "goal", "heading", "blocked", "oracle_actions"]).to_csv(
        out / "train_scenarios.csv.gz", index=False)
    pd.DataFrame(env.episodes, columns=["success", "actions", "invalid_moves", "raw_return"]).to_csv(
        out / "train_episodes.csv.gz", index=False)
    meta = dict(memory=bool(memory), seed=seed, goal_features=goal_features, shaping=shaping,
                obs_dim=int(base.observation_space.shape[0]), steps=steps, eval_freq=eval_freq, device=device,
                wall_seconds=wall, steps_per_sec=steps / wall, episodes=len(env.env.get_episode_rewards()),
                rejections=dict(base.rejections), best=dict(zip(["success", "ret"], cb.best)),
                hyperparams={k: str(getattr(model, k)) for k in
                             ["learning_rate", "buffer_size", "learning_starts", "batch_size", "tau",
                              "gamma", "train_freq", "target_update_interval", "exploration_fraction",
                              "exploration_initial_eps", "exploration_final_eps", "gradient_steps",
                              "max_grad_norm"]},
                net_arch=str(model.q_net))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--memory", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--eval-freq", type=int, default=50_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--goal-features", type=int, default=0)
    p.add_argument("--shaping", type=int, default=0)
    a = p.parse_args()
    m = train(a.memory, a.seed, a.steps, a.eval_freq, a.device, a.out_dir, goal_features=bool(a.goal_features),
              shaping=bool(a.shaping))
    print(json.dumps({k: m[k] for k in ["wall_seconds", "steps_per_sec", "episodes", "best"]}))
