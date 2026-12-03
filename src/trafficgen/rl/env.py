"""Reinforcement learning environments for traffic signal control in SUMO.

The environments wrap ``SumoEnvironment`` from sumo-rl. Every traffic light is controlled
by an agent: every ``delta_time`` seconds it chooses the next green phase, and sumo-rl
inserts the yellow phase and enforces the minimum and maximum green time.

- ``SignalControlEnv``: a network with one traffic light, as a standard Gymnasium
  environment.
- ``MultiSignalControlEnv``: a network with several traffic lights, such as ``grid-2x2``,
  with one agent per light. ``trafficgen.rl.multi_agent`` lets one shared policy learn
  from all of them.

For every traffic light:

- Observation: a one-hot vector of the current green phase, a flag telling whether the
  minimum green time has passed, and the density and queue of each incoming lane.
- Action: index of the next green phase, taken from the ``tlLogic`` of the network.
- Reward: by default the decrease of the waiting time at the light since the previous
  decision.

Traffic comes from one or more route files: the fixed demand of a scenario, or the routes
of runs of the traffic generator. With several files, every episode draws one of them, so
an agent can be trained on different days, hours or volumes.

With ``fixed_time=True`` the actions are ignored and the traffic lights run the programs of
the network, or the programs of ``additional_files``. This is the fixed-time baseline in
the same environment, so it is measured exactly like an agent.

Sources:

- sumo-rl: https://github.com/LucasAlegre/sumo-rl
- Gymnasium API: https://gymnasium.farama.org/api/env/
"""

import contextlib
import io
import os
import sys
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator, Sequence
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
        net_file: Road network with traffic lights.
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
        fixed_time: Run the programs of the network and ignore the actions.
        gui: Whether to show the simulation in SUMO-GUI.
        additional_files: SUMO additional files loaded in every episode, for example the
            tuned fixed-time programs ``controllers/<name>/programs.add.xml`` of a scenario.
    """

    num_seconds: int | None = None
    delta_time: int = 5
    yellow_time: int = 3
    min_green: int = 5
    max_green: int = 60
    reward: str = "diff-waiting-time"
    fixed_time: bool = False
    gui: bool = False
    additional_files: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        """Check that the settings are consistent.

        Raises:
            ValueError: If a value is out of range or an additional file is missing.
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
        for path in self.additional_files:
            if not Path(path).is_file():
                raise ValueError(f"additional file not found: {path}")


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


def count_traffic_lights(net_file: Path) -> int:
    """Count the traffic lights of a SUMO network without starting SUMO.

    Args:
        net_file: SUMO network.

    Returns:
        The number of distinct ``tlLogic`` ids.
    """
    ids = set()
    for _, element in ElementTree.iterparse(net_file):
        if element.tag == "tlLogic":
            ids.add(element.get("id"))
    return len(ids)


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


def _no_whitespace(path: str) -> str:
    """Check a path that goes into the SUMO options of sumo-rl, which splits at whitespace."""
    if any(character.isspace() for character in path):
        raise ValueError(f"a path passed to SUMO must not contain whitespace: {path}")
    return path


@contextlib.contextmanager
def _quiet(processes: bool = False) -> Iterator[None]:
    """Hide what TraCI prints while it connects to SUMO, such as ``Retrying in 1 seconds``.

    Args:
        processes: Also hide the standard output of SUMO processes started meanwhile.
            sumo-rl starts SUMO once with only the network, to read the traffic lights,
            and that process prints its step log. Errors go to standard error and stay
            visible.
    """
    sys.stdout.flush()
    saved: int | None = None
    if processes:
        try:
            saved = os.dup(1)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
            os.close(devnull)
        except OSError:  # No standard output to redirect.
            if saved is not None:
                os.close(saved)
            saved = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        if saved is not None:
            os.dup2(saved, 1)
            os.close(saved)


class _Episodes:
    """What the single and multi agent environments share: network, routes and episodes.

    Every episode draws one route file, sets its length and seeds SUMO. sumo-rl reads its
    route file, end time and extra SUMO options when an episode starts, so they are set on
    the sumo-rl environment right before its ``reset``.
    """

    def __init__(
        self,
        net_file: Path,
        route_files: Path | Sequence[Path],
        settings: EnvSettings | None,
        single_agent: bool,
        sumo_rl_options: dict[str, Any],
    ) -> None:
        self.net_file = Path(net_file)
        files = [route_files] if isinstance(route_files, Path | str) else list(route_files)
        self.route_files = [Path(path) for path in files]
        if not self.route_files:
            raise ValueError("at least one route file is needed")
        self.settings = settings or EnvSettings()
        self.route_file = self.route_files[0]
        self._rng = np.random.default_rng()

        # Without the step log SUMO prints only warnings, not a line per 100 simulated seconds.
        extra = sumo_rl_options.pop("additional_sumo_cmd", None) or ""
        base_cmd = f"--no-step-log {extra}"
        if self.settings.additional_files:
            paths = [_no_whitespace(str(Path(p).resolve())) for p in self.settings.additional_files]
            option = f"--additional-files {','.join(paths)}"
            base_cmd = f"{base_cmd} {option}"
        self._base_sumo_cmd = base_cmd.strip()

        set_sumo_home()
        from sumo_rl import SumoEnvironment

        with _quiet(processes=True):
            self.sumo_env = SumoEnvironment(
                net_file=str(self.net_file),
                route_file=str(self.route_file),
                single_agent=single_agent,
                use_gui=self.settings.gui,
                num_seconds=self.episode_seconds(self.route_file),
                delta_time=self.settings.delta_time,
                yellow_time=self.settings.yellow_time,
                min_green=self.settings.min_green,
                max_green=self.settings.max_green,
                reward_fn=self.settings.reward,
                fixed_ts=self.settings.fixed_time,
                sumo_warnings=False,
                additional_sumo_cmd=self._base_sumo_cmd,
                **sumo_rl_options,
            )

    def prepare(self, seed: int | None, options: dict[str, Any] | None) -> int:
        """Choose the route file of the next episode and return its SUMO seed."""
        options = options or {}
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        route = options.get("route_file")
        if route is None:
            route = self.route_files[int(self._rng.integers(len(self.route_files)))]
        self.route_file = Path(route)

        sumo_env: Any = self.sumo_env
        sumo_env._route = str(self.route_file)
        sumo_env.sim_max_time = sumo_env.begin_time + self.episode_seconds(self.route_file)
        sumo_env.additional_sumo_cmd = self._sumo_cmd(options.get("tripinfo"))
        # Without a seed, as during training, every episode still gets its own SUMO seed.
        return seed if seed is not None else int(self._rng.integers(SUMO_MAX_SEED))

    def episode_seconds(self, route_file: Path) -> int:
        return self.settings.num_seconds or last_departure(route_file)

    def _sumo_cmd(self, tripinfo: str | Path | None) -> str:
        """Extra SUMO options of an episode."""
        if tripinfo is None:
            return self._base_sumo_cmd
        path = _no_whitespace(str(Path(tripinfo).resolve()))
        return f"{self._base_sumo_cmd} --tripinfo-output {path} --tripinfo-output.write-unfinished"


class SignalControlEnv(gym.Wrapper):
    """Single agent signal control on a network with one traffic light.

    Pass a seed to ``reset`` for a reproducible episode: it chooses the route file and
    seeds SUMO. ``reset(options={"route_file": path})`` runs a given route file instead.
    ``options={"tripinfo": path}`` makes SUMO write the trips of the episode to that file,
    including the vehicles that are still on the way when the episode ends.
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
        self._episodes = _Episodes(net_file, route_files, settings, True, sumo_rl_options)
        env = self._episodes.sumo_env
        if len(env.ts_ids) != 1:
            env.close()
            raise ValueError(f"expected one traffic light, found {len(env.ts_ids)}: {env.ts_ids}")
        super().__init__(env)
        self.ts_ids: list[str] = list(env.ts_ids)

    @property
    def net_file(self) -> Path:
        """Road network of every episode."""
        return self._episodes.net_file

    @property
    def route_files(self) -> list[Path]:
        """Route files that episodes draw from."""
        return self._episodes.route_files

    @property
    def settings(self) -> EnvSettings:
        """Settings of the environment."""
        return self._episodes.settings

    @property
    def route_file(self) -> Path:
        """Route file of the current episode."""
        return self._episodes.route_file

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Start a new episode, see the class docstring for ``seed`` and ``options``."""
        seed = self._episodes.prepare(seed, options)
        with _quiet():
            return self.env.reset(seed=seed)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Apply an action. With ``fixed_time`` the action is ignored."""
        if self.settings.fixed_time:
            action = None
        return self.env.step(action)  # pyright: ignore[reportReturnType]


class MultiSignalControlEnv:
    """Signal control with one agent per traffic light, for networks such as ``grid-2x2``.

    Every traffic light has its own observation, action and reward, and all of them decide
    at the same time. Observations, actions and rewards are dicts keyed by the traffic light
    id. ``reset`` takes the same seed and options as ``SignalControlEnv``.

    All traffic lights must have the same observation and action space, so that one policy
    can control every one of them (parameter sharing, see ``trafficgen.rl.multi_agent``).

    Attributes:
        ts_ids: Ids of the traffic lights, sorted.
        observation_space: Observation space of every traffic light.
        action_space: Action space of every traffic light.
        unwrapped: The sumo-rl environment.
    """

    render_mode = None

    def __init__(
        self,
        net_file: Path,
        route_files: Path | Sequence[Path],
        settings: EnvSettings | None = None,
        **sumo_rl_options: Any,
    ) -> None:
        """Create the environment and check the network with a first SUMO start.

        Args:
            net_file: Road network with traffic lights.
            route_files: One route file, or several to draw from per episode.
            settings: Environment settings. Defaults to ``EnvSettings()``.
            **sumo_rl_options: Other arguments of ``sumo_rl.SumoEnvironment``.

        Raises:
            ValueError: If no route file is given, the network has no traffic light, or the
                traffic lights differ in their observation or action space.
        """
        self._episodes = _Episodes(net_file, route_files, settings, False, sumo_rl_options)
        env = self._episodes.sumo_env
        self.unwrapped: Any = env
        self.ts_ids: list[str] = sorted(env.ts_ids)
        if not self.ts_ids:
            env.close()
            raise ValueError("expected at least one traffic light, found 0")
        observation_spaces = [env.observation_spaces(ts) for ts in self.ts_ids]
        action_spaces = [env.action_spaces(ts) for ts in self.ts_ids]
        if any(space != observation_spaces[0] for space in observation_spaces) or any(
            space != action_spaces[0] for space in action_spaces
        ):
            env.close()
            raise ValueError("all traffic lights must have the same observation and action space")
        self.observation_space: gym.spaces.Box = observation_spaces[0]
        self.action_space: gym.spaces.Discrete = action_spaces[0]
        self._observations: dict[str, np.ndarray] = {}

    @property
    def net_file(self) -> Path:
        """Road network of every episode."""
        return self._episodes.net_file

    @property
    def route_files(self) -> list[Path]:
        """Route files that episodes draw from."""
        return self._episodes.route_files

    @property
    def settings(self) -> EnvSettings:
        """Settings of the environment."""
        return self._episodes.settings

    @property
    def route_file(self) -> Path:
        """Route file of the current episode."""
        return self._episodes.route_file

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start a new episode.

        Returns:
            The observation of every traffic light, and an empty info dict.
        """
        seed = self._episodes.prepare(seed, options)
        with _quiet():
            result = self.unwrapped.reset(seed=seed)
        observations = result[0] if isinstance(result, tuple) else result
        self._observations = {ts: observations[ts] for ts in self.ts_ids}
        return dict(self._observations), {}

    def step(
        self, actions: dict[str, int] | None
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, dict[str, Any]]:
        """Apply one action per traffic light and run until the next decision.

        Args:
            actions: Next green phase of every traffic light. Ignored with ``fixed_time``.

        Returns:
            The observation and reward of every traffic light, whether the episode has
            ended (always at its time limit), and the info of sumo-rl.
        """
        if self.settings.fixed_time:
            actions = None
        observations, rewards, dones, info = self.unwrapped.step(actions or {})
        # sumo-rl only reports the lights that decide now. With one delta_time they all do,
        # but the last observation of a light is kept in case it does not.
        self._observations.update({ts: observations[ts] for ts in observations})
        return (
            dict(self._observations),
            {ts: float(rewards.get(ts, 0.0)) for ts in self.ts_ids},
            bool(dones["__all__"]),
            info,
        )

    def close(self) -> None:
        """Stop SUMO."""
        self.unwrapped.close()


def make_env(
    files: ScenarioFiles | Sequence[ScenarioFiles],
    settings: EnvSettings | None = None,
    **sumo_rl_options: Any,
) -> SignalControlEnv | MultiSignalControlEnv:
    """Create a signal control environment from scenario files.

    A network with one traffic light gets a ``SignalControlEnv``. A network with several
    gets a ``MultiSignalControlEnv``, with one agent per light.

    Args:
        files: Files of one scenario or run, or of several runs on the same network.
        settings: Environment settings. Defaults to ``EnvSettings()``.
        **sumo_rl_options: Other arguments of ``sumo_rl.SumoEnvironment``.

    Returns:
        The environment. Call ``close`` when done, to stop SUMO.

    Raises:
        ValueError: If the runs use different networks, or the network has no traffic
            light.
    """
    runs = [files] if isinstance(files, ScenarioFiles) else list(files)
    if not runs:
        raise ValueError("at least one scenario or run is needed")
    networks = {run.net_file.resolve() for run in runs}
    if len(networks) != 1:
        raise ValueError(f"all runs must use the same network, found {len(networks)}")
    net_file, route_files = runs[0].net_file, [run.route_file for run in runs]
    lights = count_traffic_lights(net_file)
    if lights == 0:
        raise ValueError(f"expected at least one traffic light, found 0 in {net_file.name}")
    if lights == 1:
        return SignalControlEnv(net_file, route_files, settings, **sumo_rl_options)
    return MultiSignalControlEnv(net_file, route_files, settings, **sumo_rl_options)
