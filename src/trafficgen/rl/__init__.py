"""Reinforcement learning for traffic signal control: environment, training, evaluation.

- ``trafficgen.rl.env``: the Gymnasium environment on a SUMO network with one traffic
  light, fed by the routes of a scenario or of runs of the traffic generator.
- ``trafficgen.rl.training``: DQN and PPO agents from Stable-Baselines3. It is not imported
  here, because PyTorch takes a few seconds to load.
- ``trafficgen.rl.evaluation``: fixed-time, random and trained controllers on the same
  episodes, measured from the trips of every vehicle.

Described in docs/rl.md. Needs the ``rl`` and ``sumo`` dependency groups.
"""

from trafficgen.rl.env import (
    REWARDS,
    EnvSettings,
    ScenarioFiles,
    SignalControlEnv,
    last_departure,
    make_env,
    scenario_files,
)
from trafficgen.rl.evaluation import MEASURES, evaluate, read_tripinfo, run_episode, summarize

__all__ = [
    "MEASURES",
    "REWARDS",
    "EnvSettings",
    "ScenarioFiles",
    "SignalControlEnv",
    "evaluate",
    "last_departure",
    "make_env",
    "read_tripinfo",
    "run_episode",
    "scenario_files",
    "summarize",
]
