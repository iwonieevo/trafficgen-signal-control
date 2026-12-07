"""One shared policy for every traffic light of a network, trained with Stable-Baselines3.

Stable-Baselines3 trains one agent on a vectorized environment: several environments
stepped together, each with its own observation, action and reward. ``SharedPolicyVecEnv``
presents every traffic light of one ``MultiSignalControlEnv`` as one of these
environments. One network then learns from the experience of all lights, and controls each
of them from its own observation. This is called parameter sharing.

It suits a grid of similar junctions, such as ``grid-2x2``: every light has the same
phases and lanes, so the same policy fits all of them, and it learns from four times as
many decisions per simulated second. Each light still maximizes its own reward, so the
lights cooperate only through the traffic they send each other.

Sources:

- Gupta, Egorov and Kochenderfer, "Cooperative Multi-agent Control Using Deep
  Reinforcement Learning", AAMAS 2017: parameter sharing.
- Stable-Baselines3 vectorized environments:
  https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
"""

from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices, VecEnvStepReturn

from signalcontrol.rl.env import MultiSignalControlEnv


class SharedPolicyVecEnv(VecEnv):
    """Every traffic light of a multi agent environment as one environment of a ``VecEnv``.

    Environment ``i`` is the traffic light ``env.ts_ids[i]``. All lights share one
    simulation, so their episodes start and end together. At the end of an episode the
    simulation is reset at once, and the last observation of each light is returned in
    ``infos[i]["terminal_observation"]``, as Stable-Baselines3 expects. Every ``infos[i]``
    also holds the system info of sumo-rl, such as ``system_mean_waiting_time``.
    """

    def __init__(self, env: MultiSignalControlEnv) -> None:
        """Wrap a multi agent environment.

        Args:
            env: The environment. It is closed with this one.
        """
        self.env = env
        self.ts_ids = list(env.ts_ids)
        super().__init__(len(self.ts_ids), env.observation_space, env.action_space)
        self._actions: np.ndarray | None = None

    def reset(self) -> np.ndarray:
        """Start an episode. A seed set with ``seed`` is used once, by the first light."""
        observations, _ = self.env.reset(seed=self._seeds[0])
        self._reset_seeds()
        return self._stack(observations)

    def step_async(self, actions: np.ndarray) -> None:
        """Store the actions of every light for ``step_wait``."""
        self._actions = actions

    def step_wait(self) -> VecEnvStepReturn:
        """Apply the stored actions and return the result of every light."""
        if self._actions is None:
            raise RuntimeError("step_async must be called before step_wait")
        actions = {ts: int(action) for ts, action in zip(self.ts_ids, self._actions, strict=True)}
        observations, rewards, done, info = self.env.step(actions)
        stacked = self._stack(observations)
        reward_array = np.array([rewards[ts] for ts in self.ts_ids], dtype=np.float32)
        system = {key: value for key, value in info.items() if key.startswith("system_")}
        infos: list[dict[str, Any]] = [dict(system) for _ in self.ts_ids]
        if done:
            for index, info in enumerate(infos):
                info["terminal_observation"] = stacked[index]
                # The episode ends at a time limit, so its last state is not terminal.
                info["TimeLimit.truncated"] = True
            stacked = self.reset()
        dones = np.full(self.num_envs, done, dtype=bool)
        return stacked, reward_array, dones, infos

    def close(self) -> None:
        """Stop SUMO."""
        self.env.close()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        """Read an attribute of the multi agent environment, the same for every light."""
        return [getattr(self.env, attr_name) for _ in self._indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        """Set an attribute of the multi agent environment."""
        setattr(self.env, attr_name, value)

    def env_method(
        self, method_name: str, *method_args: Any, indices: VecEnvIndices = None, **kwargs: Any
    ) -> list[Any]:
        """Call a method of the multi agent environment once, and return it for every light."""
        result = getattr(self.env, method_name)(*method_args, **kwargs)
        return [result for _ in self._indices(indices)]

    def env_is_wrapped(
        self, wrapper_class: type[gym.Wrapper], indices: VecEnvIndices = None
    ) -> list[bool]:
        """The lights are not Gymnasium environments, so none is wrapped."""
        return [False for _ in self._indices(indices)]

    def _stack(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([observations[ts] for ts in self.ts_ids]).astype(np.float32)

    def _indices(self, indices: VecEnvIndices) -> Sequence[int]:
        if indices is None:
            return range(self.num_envs)
        if isinstance(indices, int):
            return [indices]
        return list(indices)
