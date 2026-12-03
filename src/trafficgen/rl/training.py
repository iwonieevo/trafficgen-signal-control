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

Training logs what it trains on and one line per training episode to the ``logging``
logger of this module, at level INFO; the scripts show these messages.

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
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecMonitor

from trafficgen.rl.env import MultiSignalControlEnv, SignalControlEnv, last_departure
from trafficgen.rl.evaluation import Policy
from trafficgen.rl.multi_agent import SharedPolicyVecEnv
from trafficgen.scenarios import short_path, traffic_name
from trafficgen.timeutils import format_duration

logger = logging.getLogger(__name__)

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


class TrainingProgress(BaseCallback):
    """Log one line per training episode: decisions so far, traffic and time left.

    The traffic of an episode is the mean over its decisions of what sumo-rl reports for
    the whole network: the waiting time of the vehicles in it, and how many of them stand.
    Both are lower when the agent gets better. The reward is not shown: the default
    reward, the change in waiting time, sums up to about 0 over a whole episode.
    """

    HEADER = (
        f"{'episode':>7}  {'decisions':>15}  {'waiting':>9}  {'stopped':>8}  "
        f"{'elapsed':>11}  {'left':>11}"
    )

    def __init__(self, total_timesteps: int) -> None:
        super().__init__()
        self.total_timesteps = total_timesteps
        self.episodes = 0
        self._waiting: list[float] = []
        self._stopped: list[float] = []
        self._episode_start = 0
        self._started = time.perf_counter()

    def _on_training_start(self) -> None:
        self._started = time.perf_counter()
        logger.info(self.HEADER)

    def _on_step(self) -> bool:
        # All lights share one simulation, so the first info describes the whole network.
        info = self.locals["infos"][0]
        if "system_mean_waiting_time" in info:
            self._waiting.append(float(info["system_mean_waiting_time"]))
            self._stopped.append(float(info["system_total_stopped"]))
        if np.any(self.locals["dones"]):
            self.episodes += 1
            elapsed = time.perf_counter() - self._started
            done = min(self.num_timesteps, self.total_timesteps)
            left = elapsed / done * (self.total_timesteps - done)
            waiting = f"{np.mean(self._waiting):.1f} s" if self._waiting else "n/a"
            stopped = f"{np.mean(self._stopped):.1f}" if self._stopped else "n/a"
            logger.info(
                f"{self.episodes:>7}  {done:>9} {done / self.total_timesteps:>4.0%}  "
                f"{waiting:>9}  {stopped:>8}  {format_duration(elapsed):>11}  "
                f"{format_duration(left):>11}"
            )
            self._waiting, self._stopped = [], []
            self._episode_start = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._episode_start:
            logger.info(
                f"{'':>7}  {self.num_timesteps:>9} 100%  stopped "
                f"{self.num_timesteps - self._episode_start} decisions into episode "
                f"{self.episodes + 1}"
            )


def _log_plan(
    algorithm: str,
    env: SignalControlEnv | MultiSignalControlEnv,
    total_timesteps: int,
    output: Path,
    seed: int,
    parameters: dict[str, Any],
) -> None:
    """Log what an agent is trained on, before the training starts."""
    lights = list(env.ts_ids)
    settings = env.settings
    seconds = [settings.num_seconds or last_departure(route) for route in env.route_files]
    per_episode = [math.ceil(length / settings.delta_time) * len(lights) for length in seconds]
    episodes = total_timesteps / (sum(per_episode) / len(per_episode))
    if min(seconds) == max(seconds):
        lengths = f"{seconds[0]} s, a decision every {settings.delta_time} s per light"
        decisions = f"{per_episode[0]} decisions per episode"
    else:
        lengths = f"{min(seconds)} to {max(seconds)} s, a decision every {settings.delta_time} s"
        decisions = f"{min(per_episode)} to {max(per_episode)} decisions per episode"
    names = [traffic_name(route) for route in env.route_files]
    if len(names) == 1:
        traffic = f"{names[0]}, in every episode"
    else:
        more = f" and {len(names) - 4} more" if len(names) > 4 else ""
        traffic = f"{len(names)} route files, one per episode: {', '.join(names[:4])}{more}"

    total = f"{total_timesteps} decisions"
    if algorithm == "ppo":
        # PPO learns from whole rollouts of n_steps decisions per light.
        rollout = parameters.get("n_steps", 2048) * len(lights)
        rounded = math.ceil(total_timesteps / rollout) * rollout
        if rounded != total_timesteps:
            total += f" (PPO runs whole rollouts of {rollout}, so {rounded})"
    logger.info(f"training {algorithm} agent {output.name}: {total}, seed {seed}")
    logger.info(f"  network     {short_path(env.net_file)}, traffic lights {', '.join(lights)}")
    logger.info(f"  traffic     {traffic}")
    logger.info(f"  episodes    {lengths}: {decisions}, about {episodes:.1f} episodes")
    logger.info(f"  reward      {settings.reward}")
    logger.info(f"  output      {short_path(output)}")
    logger.info(
        "per episode: mean waiting time of the vehicles in the network and mean number of "
        "stopped vehicles, both lower is better"
    )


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
    _log_plan(algorithm, env, total_timesteps, output, seed, parameters)
    try:
        model = ALGORITHMS[algorithm]("MlpPolicy", monitored, seed=seed, verbose=0, **parameters)
        started = time.perf_counter()
        model.learn(total_timesteps=total_timesteps, callback=TrainingProgress(total_timesteps))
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
    logger.info(f"trained in {format_duration(seconds)}, saved to {short_path(output)}")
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
