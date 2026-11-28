"""Reinforcement learning environment for traffic signal control in SUMO.

The environment wraps ``SumoEnvironment`` from sumo-rl in single agent mode: one agent
controls the only traffic light of a network. Every ``delta_time`` seconds it chooses the
next green phase, and sumo-rl inserts the yellow phase and enforces the minimum and
maximum green time.

- Observation: a one-hot vector of the current green phase, a flag telling whether the
  minimum green time has passed, and the density and queue of each incoming lane.
- Action: index of the next green phase, taken from the ``tlLogic`` of the network.
- Reward: by default the decrease of the total waiting time since the previous decision.

Traffic comes from one or more route files: the fixed demand of a scenario, or the routes
of runs of the traffic generator. With several files, every episode draws one of them, so
an agent can be trained on different days, hours or volumes.

With ``fixed_time=True`` the agent's actions are ignored and the traffic light runs the
program of the network. This is the fixed-time baseline in the same environment, so it is
measured exactly like an agent.

Sources:

- sumo-rl: https://github.com/LucasAlegre/sumo-rl
- Gymnasium API: https://gymnasium.farama.org/api/env/
"""

import os
import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from trafficgen.simulation.feed import SUMO_MAX_SEED

REWARDS = ("diff-waiting-time", "average-speed", "queue", "pressure")


@dataclass(frozen=True)
class ScenarioFiles:
    """Input files of a SUMO scenario or of a run of the traffic generator.

    Attributes:
        net_file: Road network, with exactly one traffic light.
        route_file: Vehicles, routes and flows.
    """

    net_file: Path
    route_file: Path


@dataclass(frozen=True)
class EnvSettings:
    """Settings of the signal control environment.

    Attributes:
        num_seconds: Length of an episode in simulated seconds. ``None`` uses the time of
            the last departure in the route file of the episode.
        delta_time: Seconds between two decisions of the agent.
        yellow_time: Length of the yellow phase in seconds.
        min_green: Shortest green phase in seconds.
        max_green: Longest green phase in seconds.
        reward: Name of a sumo-rl reward, one of ``REWARDS``.
        fixed_time: Run the program of the network and ignore the actions.
        gui: Whether to show the simulation in SUMO-GUI.
    """

    num_seconds: int | None = None
    delta_time: int = 5
    yellow_time: int = 3
    min_green: int = 5
    max_green: int = 60
    reward: str = "diff-waiting-time"
    fixed_time: bool = False
    gui: bool = False

    def __post_init__(self) -> None:
        """Check that the settings are consistent.

        Raises:
            ValueError: If a value is out of range.
        """
        if self.num_seconds is not None and self.num_seconds <= 0:
            raise ValueError(f"num_seconds must be positive: {self.num_seconds}")
        if self.yellow_time < 0:
            raise ValueError(f"yellow_time must not be negative: {self.yellow_time}")
        if self.delta_time <= self.yellow_time:
            raise ValueError("delta_time must be longer than yellow_time")
        if not 0 < self.min_green <= self.max_green:
            raise ValueError("min_green must be positive and not longer than max_green")
        if self.reward not in REWARDS:
            raise ValueError(f"unknown reward {self.reward!r}. Available: {', '.join(REWARDS)}")


def scenario_files(config: Path) -> ScenarioFiles:
    """Read the network and route files from a ``.sumocfg`` file.

    Args:
        config: SUMO configuration of a scenario, or ``run.sumocfg`` of a generated run.

    Returns:
        Absolute paths of the input files.

    Raises:
        ValueError: If the configuration does not name exactly one network and one route
            file, or if a file does not exist.
    """
    root = ElementTree.parse(config).getroot()
    files = {}
    for option in ("net-file", "route-files"):
        element = root.find(f"input/{option}")
        names = [] if element is None else element.get("value", "").split(",")
        names = [name.strip() for name in names if name.strip()]
        if len(names) != 1:
            raise ValueError(f"{config.name} must name exactly one {option}, found {len(names)}")
        path = (config.parent / names[0]).resolve()
        if not path.is_file():
            raise ValueError(f"{config.name} names a missing file: {names[0]}")
        files[option] = path
    return ScenarioFiles(net_file=files["net-file"], route_file=files["route-files"])


def last_departure(route_file: Path) -> int:
    """Find when the last vehicle of a route file departs.

    Args:
        route_file: SUMO routes with ``vehicle``, ``trip`` or ``flow`` elements.

    Returns:
        The latest ``depart`` of a vehicle or trip, or ``end`` of a flow, in whole
        seconds rounded up.

    Raises:
        ValueError: If the file has no vehicles with numeric times.
    """
    times = []
    for _, element in ElementTree.iterparse(route_file):
        if element.tag not in ("vehicle", "trip", "flow"):
            continue
        attribute = "end" if element.tag == "flow" else "depart"
        try:
            times.append(float(element.get(attribute, "")))
        except ValueError:
            continue
        finally:
            element.clear()
    if not times:
        raise ValueError(f"{route_file.name} has no vehicles with a numeric departure time")
    return int(-(-max(times) // 1))


def set_sumo_home() -> None:
    """Point ``SUMO_HOME`` to the ``eclipse-sumo`` package, which sumo-rl requires.

    A ``SUMO_HOME`` that is already set is kept, so a separate SUMO installation works too.

    Raises:
        RuntimeError: If ``SUMO_HOME`` is not set and the package is not installed.
    """
    if "SUMO_HOME" in os.environ:
        return
    try:
        import sumo  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise RuntimeError("SUMO not found. Install it with: uv sync, or set SUMO_HOME") from error
    os.environ["SUMO_HOME"] = sumo.SUMO_HOME  # pyright: ignore[reportAttributeAccessIssue]


class SignalControlEnv(gym.Wrapper):
    """Single agent signal control on one network, with a route file drawn per episode.

    Pass a seed to ``reset`` for a reproducible episode: it chooses the route file and
    seeds SUMO. ``reset(options={"route_file": path})`` runs a given route file instead.
    ``options={"tripinfo": path}`` makes SUMO write the trips of the episode to that file,
    including the vehicles that are still on the way when the episode ends.

    Attributes:
        net_file: Road network of every episode.
        route_files: Route files that episodes draw from.
        settings: Settings of the environment.
        route_file: Route file of the current episode.
    """

    def __init__(
        self,
        net_file: Path,
        route_files: Path | Sequence[Path],
        settings: EnvSettings | None = None,
        **sumo_rl_options: Any,
    ) -> None:
        """Create the environment and check the network with a first SUMO start.

        Args:
            net_file: Road network with exactly one traffic light.
            route_files: One route file, or several to draw from per episode.
            settings: Environment settings. Defaults to ``EnvSettings()``.
            **sumo_rl_options: Other arguments of ``sumo_rl.SumoEnvironment``.

        Raises:
            ValueError: If no route file is given, or the network has no traffic light or
                more than one.
        """
        self.net_file = Path(net_file)
        files = [route_files] if isinstance(route_files, Path | str) else list(route_files)
        self.route_files = [Path(path) for path in files]
        if not self.route_files:
            raise ValueError("at least one route file is needed")
        self.settings = settings or EnvSettings()
        self.route_file = self.route_files[0]

        set_sumo_home()
        from sumo_rl import SumoEnvironment

        env = SumoEnvironment(
            net_file=str(self.net_file),
            route_file=str(self.route_file),
            single_agent=True,
            use_gui=self.settings.gui,
            num_seconds=self._episode_seconds(self.route_file),
            delta_time=self.settings.delta_time,
            yellow_time=self.settings.yellow_time,
            min_green=self.settings.min_green,
            max_green=self.settings.max_green,
            reward_fn=self.settings.reward,
            fixed_ts=self.settings.fixed_time,
            sumo_warnings=False,
            **sumo_rl_options,
        )
        if len(env.ts_ids) != 1:
            env.close()
            raise ValueError(f"expected one traffic light, found {len(env.ts_ids)}: {env.ts_ids}")
        super().__init__(env)
        self._base_sumo_cmd = env.additional_sumo_cmd
        self._rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Start a new episode, see the class docstring for ``seed`` and ``options``."""
        options = options or {}
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        route = options.get("route_file")
        if route is None:
            route = self.route_files[int(self._rng.integers(len(self.route_files)))]
        self.route_file = Path(route)

        sumo_env: Any = self.env.unwrapped
        sumo_env._route = str(self.route_file)
        sumo_env.sim_max_time = sumo_env.begin_time + self._episode_seconds(self.route_file)
        sumo_env.additional_sumo_cmd = self._sumo_cmd(options.get("tripinfo"))
        # Without a seed, as during training, every episode still gets its own SUMO seed.
        sumo_seed = seed if seed is not None else int(self._rng.integers(SUMO_MAX_SEED))
        return self.env.reset(seed=sumo_seed)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Apply an action. With ``fixed_time`` the action is ignored."""
        if self.settings.fixed_time:
            action = None
        return self.env.step(action)  # pyright: ignore[reportReturnType]

    def _episode_seconds(self, route_file: Path) -> int:
        return self.settings.num_seconds or last_departure(route_file)

    def _sumo_cmd(self, tripinfo: str | Path | None) -> str | None:
        """Extra SUMO options of an episode. sumo-rl splits them at whitespace."""
        if tripinfo is None:
            return self._base_sumo_cmd
        path = str(Path(tripinfo).resolve())
        if any(character.isspace() for character in path):
            raise ValueError(f"the tripinfo path must not contain whitespace: {path}")
        options = f"--tripinfo-output {path} --tripinfo-output.write-unfinished"
        return f"{self._base_sumo_cmd} {options}" if self._base_sumo_cmd else options


def make_env(
    files: ScenarioFiles | Sequence[ScenarioFiles],
    settings: EnvSettings | None = None,
    **sumo_rl_options: Any,
) -> SignalControlEnv:
    """Create a signal control environment from scenario files.

    Args:
        files: Files of one scenario or run, or of several runs on the same network.
        settings: Environment settings. Defaults to ``EnvSettings()``.
        **sumo_rl_options: Other arguments of ``sumo_rl.SumoEnvironment``.

    Returns:
        The environment. Call ``close`` when done, to stop SUMO.

    Raises:
        ValueError: If the runs use different networks, or the network does not have
            exactly one traffic light.
    """
    runs = [files] if isinstance(files, ScenarioFiles) else list(files)
    if not runs:
        raise ValueError("at least one scenario or run is needed")
    networks = {run.net_file.resolve() for run in runs}
    if len(networks) != 1:
        raise ValueError(f"all runs must use the same network, found {len(networks)}")
    return SignalControlEnv(
        runs[0].net_file, [run.route_file for run in runs], settings, **sumo_rl_options
    )
