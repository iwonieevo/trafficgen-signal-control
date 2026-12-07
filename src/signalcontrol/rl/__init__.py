"""Reinforcement learning for traffic signal control: environment, training, measures.

- ``signalcontrol.rl.env``: the environments on a SUMO network, with one agent per traffic
  light, fed by the route files of simulation configs.
- ``signalcontrol.rl.multi_agent``: one shared policy for all lights of a network, such as
  ``grid-2x2``.
- ``signalcontrol.rl.training``: DQN and PPO agents from Stable-Baselines3. It is not
  imported here, because PyTorch takes a few seconds to load.
- ``signalcontrol.rl.evaluation``: one episode of any controller, measured from the trips
  of every vehicle.

Described in docs/rl.md. Needs the ``rl`` and ``sumo`` dependency groups.
"""

from signalcontrol.rl.env import (
    REWARDS,
    EnvSettings,
    MultiSignalControlEnv,
    SignalControlEnv,
    make_env,
)
from signalcontrol.rl.evaluation import MEASURES, read_tripinfo, run_episode

__all__ = [
    "MEASURES",
    "REWARDS",
    "EnvSettings",
    "MultiSignalControlEnv",
    "SignalControlEnv",
    "make_env",
    "read_tripinfo",
    "run_episode",
]
