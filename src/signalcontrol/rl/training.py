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

A trained agent is a controller directory (see ``signalcontrol.controllers``) with
``model.zip`` (the network, loaded with ``load_agent``), ``controller.json`` (the network,
the algorithm and settings it runs with, and how it was trained), ``monitor.csv`` (the
reward and length of every training episode) and ``progress.csv`` (the traffic of every
training episode, as logged, for a learning curve).

Sources:

- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- DQN: Mnih et al., "Human-level control through deep reinforcement learning", Nature,
  2015.
- PPO: Schulman et al., "Proximal Policy Optimization Algorithms", 2017,
  https://arxiv.org/abs/1707.06347
- sumo-rl examples: https://github.com/LucasAlegre/sumo-rl/tree/main/experiments
"""

import csv
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecMonitor

from signalcontrol.controllers import AGENT_SETTINGS, MODEL_FILE, write_controller
from signalcontrol.messages import format_duration, short_path
from signalcontrol.rl.env import MultiSignalControlEnv, SignalControlEnv
from signalcontrol.rl.evaluation import Policy
from signalcontrol.rl.multi_agent import SharedPolicyVecEnv
from signalcontrol.sumo import last_departure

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


PROGRESS_FILE = "progress.csv"
PROGRESS_COLUMNS = ("episode", "traffic", "decisions", "waiting_time_s", "stopped", "elapsed_s")


class TrainingProgress(BaseCallback):
    """Log one line per training episode: decisions so far, traffic and time left.

    The traffic of an episode is the mean over its decisions of what sumo-rl reports for
    the whole network: the waiting time of the vehicles in it, and how many of them stand.
    Both are lower when the agent gets better. The reward is not shown: the default
    reward, the change in waiting time, sums up to about 0 over a whole episode.

    With a progress file, every episode is also written there as a row of
    ``PROGRESS_COLUMNS`` as soon as it ends, so a running training can be followed.
    ``traffic`` is the name of the simulation config the episode drew, the directory of its
    route file: traffic of different volume gives different waiting times.
    """

    HEADER = (
        f"{'episode':>7}  {'decisions':>15}  {'waiting':>9}  {'stopped':>8}  "
        f"{'elapsed':>11}  {'left':>11}"
    )

    def __init__(self, total_timesteps: int, progress_file: Path | None = None) -> None:
        super().__init__()
        self.total_timesteps = total_timesteps
        self.progress_file = progress_file
        self.episodes = 0
        self._waiting: list[float] = []
        self._stopped: list[float] = []
        self._episode_start = 0
        self._traffic = ""
        self._started = time.perf_counter()

    def _on_training_start(self) -> None:
        self._started = time.perf_counter()
        logger.info(self.HEADER)
        self._traffic = self._current_traffic()
        if self.progress_file is not None:
            with self.progress_file.open("w", newline="") as file:
                csv.writer(file).writerow(PROGRESS_COLUMNS)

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
            mean_waiting = float(np.mean(self._waiting)) if self._waiting else math.nan
            mean_stopped = float(np.mean(self._stopped)) if self._stopped else math.nan
            waiting = "n/a" if math.isnan(mean_waiting) else f"{mean_waiting:.1f} s"
            stopped = "n/a" if math.isnan(mean_stopped) else f"{mean_stopped:.1f}"
            logger.info(
                f"{self.episodes:>7}  {done:>9} {done / self.total_timesteps:>4.0%}  "
                f"{waiting:>9}  {stopped:>8}  {format_duration(elapsed):>11}  "
                f"{format_duration(left):>11}"
            )
            if self.progress_file is not None:
                row = (
                    self.episodes, self._traffic, done, mean_waiting, mean_stopped,
                    round(elapsed, 1),
                )  # fmt: skip
                with self.progress_file.open("a", newline="") as file:
                    csv.writer(file).writerow(row)
            # The environment has already started the next episode.
            self._traffic = self._current_traffic()
            self._waiting, self._stopped = [], []
            self._episode_start = self.num_timesteps
        return True

    def _current_traffic(self) -> str:
        """Name of the simulation config of the current episode."""
        return Path(self.training_env.get_attr("route_file")[0]).parent.name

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
    names = [route.parent.name for route in env.route_files]
    if len(names) == 1:
        traffic = f"{names[0]}, in every episode"
    else:
        more = f" and {len(names) - 4} more" if len(names) > 4 else ""
        traffic = f"{len(names)} simulation configs, one per episode: {', '.join(names[:4])}{more}"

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
    simulation_configs: Sequence[Path] | None = None,
) -> Path:
    """Train an agent and save it as a controller, with its training logs.

    ``monitor.csv`` (reward and length per episode, from Stable-Baselines3) and
    ``progress.csv`` (traffic per episode, see ``TrainingProgress``) are written while it
    trains; ``model.zip`` and ``controller.json`` when it is done.

    Args:
        algorithm: ``dqn`` or ``ppo``.
        env: The environment to train in. With several traffic lights, one policy learns
            from all of them, see ``signalcontrol.rl.multi_agent``. It is closed at the end.
        total_timesteps: Number of decisions to train on, over all traffic lights: four
            lights that decide once count as four.
        output_dir: Directory of the controller. It is created if needed; see
            ``signalcontrol.sumo.prepare_output_dir`` to check it first.
        seed: Seed of the network, the exploration and the training episodes.
        hyperparameters: Changes to ``DEFAULT_HYPERPARAMETERS`` of the algorithm, as
            keyword arguments of the Stable-Baselines3 class.
        simulation_configs: The simulation configs of the route files, for the record.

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
        model.learn(
            total_timesteps=total_timesteps,
            callback=TrainingProgress(total_timesteps, output / PROGRESS_FILE),
        )
        seconds = time.perf_counter() - started
    finally:
        monitored.close()

    model.save(output / MODEL_FILE)
    settings = asdict(env.settings)
    traffic = (
        {"simulation_configs": [Path(path).resolve().as_posix() for path in simulation_configs]}
        if simulation_configs is not None
        else {"route_files": [path.resolve().as_posix() for path in env.route_files]}
    )
    write_controller(
        output,
        "agent",
        env.net_file,
        made_by={
            "script": "train_agent.py",
            **traffic,
            "total_timesteps": total_timesteps,
            "seed": seed,
            "num_seconds": env.settings.num_seconds,
            "hyperparameters": parameters,
            "training_seconds": round(seconds, 1),
        },
        agent={
            "algorithm": algorithm,
            "env_settings": {key: settings[key] for key in AGENT_SETTINGS},
        },
    )
    logger.info(f"trained in {format_duration(seconds)}, saved to {short_path(output)}")
    return output / MODEL_FILE


def load_agent(model_file: str | Path, algorithm: str) -> tuple[BaseAlgorithm, Policy]:
    """Load a trained agent.

    Args:
        model_file: ``model.zip`` of an agent.
        algorithm: ``dqn`` or ``ppo``, as in its ``controller.json``.

    Returns:
        The model, and a policy that picks the most likely action, for evaluation.

    Raises:
        FileNotFoundError: If there is no model at the path.
        ValueError: If the algorithm is unknown, or the model cannot be loaded with it.
    """
    model_file = Path(model_file)
    if not model_file.is_file():
        raise FileNotFoundError(f"no trained agent at {model_file}")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}. Available: {', '.join(ALGORITHMS)}")
    classes = [ALGORITHMS[algorithm]]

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
