"""Train DQN and PPO agents in the signal control environment with Stable-Baselines3.

- DQN learns the value of each action in a state and picks the best one. It reuses past
  transitions from a replay buffer.
- PPO learns the probabilities of the actions directly, with a critic that values states.
  It limits how much the policy changes per update, which keeps training stable.

Both use a small fully connected network (``MlpPolicy``) on the observation vector. The
default hyperparameters below are a starting point for tuning, not tuned values:

- DQN follows the example of sumo-rl for a single intersection: a learning rate of
  0.001, learning from the first step, and a small exploration rate from the start.
- PPO uses the defaults of Stable-Baselines3, with updates every 720 decisions: one hour
  of traffic with a decision every 5 seconds.

A trained agent is a directory with ``model.zip`` (the network, loaded with
``load_agent``), ``training.json`` (what it was trained on and how) and ``monitor.csv``
(the reward and length of every training episode).

Sources:

- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- DQN: Mnih et al., "Human-level control through deep reinforcement learning", Nature,
  2015.
- PPO: Schulman et al., "Proximal Policy Optimization Algorithms", 2017,
  https://arxiv.org/abs/1707.06347
- sumo-rl examples: https://github.com/LucasAlegre/sumo-rl/tree/main/experiments
"""

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecMonitor

from trafficgen.rl.env import MultiSignalControlEnv, SignalControlEnv
from trafficgen.rl.evaluation import Policy
from trafficgen.rl.multi_agent import SharedPolicyVecEnv

ALGORITHMS: dict[str, type[BaseAlgorithm]] = {"dqn": DQN, "ppo": PPO}

DEFAULT_HYPERPARAMETERS: dict[str, dict[str, Any]] = {
    "dqn": {
        "learning_rate": 1e-3,
        "learning_starts": 0,
        "train_freq": 1,
        "target_update_interval": 500,
        "exploration_initial_eps": 0.05,
        "exploration_final_eps": 0.01,
    },
    "ppo": {"n_steps": 720, "batch_size": 60},
}


def train_agent(
    algorithm: str,
    env: SignalControlEnv | MultiSignalControlEnv,
    total_timesteps: int,
    output_dir: str | Path,
    seed: int = 0,
    hyperparameters: dict[str, Any] | None = None,
) -> Path:
    """Train an agent and save it with its settings and training log.

    Args:
        algorithm: ``dqn`` or ``ppo``.
        env: The environment to train in. With several traffic lights, one policy learns
            from all of them, see ``trafficgen.rl.multi_agent``. It is closed at the end.
        total_timesteps: Number of decisions to train on, over all traffic lights: four
            lights that decide once count as four.
        output_dir: Directory of the agent. It is created if needed.
        seed: Seed of the network, the exploration and the training episodes.
        hyperparameters: Changes to ``DEFAULT_HYPERPARAMETERS`` of the algorithm, as
            keyword arguments of the Stable-Baselines3 class.

    Returns:
        Path of the saved ``model.zip``.

    Raises:
        ValueError: If the algorithm is unknown or ``total_timesteps`` is not positive.
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}. Available: {', '.join(ALGORITHMS)}")
    if total_timesteps <= 0:
        raise ValueError(f"total_timesteps must be positive: {total_timesteps}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    parameters = {**DEFAULT_HYPERPARAMETERS[algorithm], **(hyperparameters or {})}

    monitored: Any
    if isinstance(env, MultiSignalControlEnv):
        # One policy for every light; monitor.csv gets one row per light and episode.
        monitored = VecMonitor(SharedPolicyVecEnv(env), str(output / "monitor.csv"))
        monitored.seed(seed)
    else:
        monitored = Monitor(env, str(output / "monitor.csv"))
        monitored.reset(seed=seed)
    try:
        model = ALGORITHMS[algorithm]("MlpPolicy", monitored, seed=seed, verbose=0, **parameters)
        started = time.perf_counter()
        model.learn(total_timesteps=total_timesteps)
        seconds = time.perf_counter() - started
    finally:
        monitored.close()

    model.save(output / "model.zip")
    info = {
        "algorithm": algorithm,
        "total_timesteps": total_timesteps,
        "seed": seed,
        "hyperparameters": parameters,
        "traffic_lights": list(env.ts_ids),
        "net_file": str(env.net_file),
        "route_files": [str(path) for path in env.route_files],
        "env_settings": asdict(env.settings),
        "training_seconds": round(seconds, 1),
    }
    (output / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    return output / "model.zip"


def load_agent(path: str | Path) -> tuple[BaseAlgorithm, Policy]:
    """Load a trained agent.

    Args:
        path: ``model.zip`` of an agent, or its directory.

    Returns:
        The model, and a policy that picks the most likely action, for evaluation.

    Raises:
        FileNotFoundError: If there is no model at the path.
        ValueError: If ``training.json`` names an unknown algorithm.
    """
    model_file = Path(path)
    if model_file.is_dir():
        model_file = model_file / "model.zip"
    if not model_file.is_file():
        raise FileNotFoundError(f"no trained agent at {model_file}")
    info_file = model_file.parent / "training.json"
    algorithm = json.loads(info_file.read_text())["algorithm"] if info_file.is_file() else None
    if algorithm is not None and algorithm not in ALGORITHMS:
        raise ValueError(f"{info_file} names an unknown algorithm: {algorithm!r}")
    classes = [ALGORITHMS[algorithm]] if algorithm else list(ALGORITHMS.values())

    errors = []
    for cls in classes:
        try:
            model = cls.load(model_file, device="cpu")
        except Exception as error:  # The file decides which class can read it.
            errors.append(f"{cls.__name__}: {error}")
            continue

        def policy(observation: Any, model: BaseAlgorithm = model) -> Any:
            action, _ = model.predict(observation, deterministic=True)
            return int(action)

        return model, policy
    raise ValueError(f"cannot load {model_file}: {'; '.join(errors)}")
