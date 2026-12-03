"""Measure controllers in the signal control environment, on the same traffic and seeds.

Every controller runs the same episodes: the same route file and SUMO seed per episode.
The measures come from the trips SUMO writes for every vehicle, so they describe what
drivers experience and do not depend on the reward of an agent:

- ``waiting_time_s``: time spent standing, mean per vehicle.
- ``time_loss_s``: time lost against driving at the desired speed all the way.
- ``travel_time_s``: time from departure to arrival.
- ``depart_delay_s``: time waited outside the network, because the entry lane was full.

Vehicles still on the way at the end of an episode are included with the values they have
reached so far, and counted in ``unfinished``.

Every episode is logged at level INFO, with the ``logging`` logger of this module.

Sources:

- SUMO trip information: https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html
"""

import logging
import tempfile
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trafficgen.rl.env import MultiSignalControlEnv, SignalControlEnv
from trafficgen.scenarios import traffic_name
from trafficgen.timeutils import format_duration

logger = logging.getLogger(__name__)

Policy = Callable[[np.ndarray], Any]
"""Chooses an action for an observation."""

MEASURES = ("waiting_time_s", "time_loss_s", "travel_time_s", "depart_delay_s")


def read_tripinfo(path: Path) -> dict[str, float]:
    """Summarize the trips of one episode.

    Args:
        path: Trip information written by SUMO.

    Returns:
        Number of vehicles and unfinished vehicles, and the mean of every measure in
        ``MEASURES``. The means are NaN when the file has no trips.
    """
    rows = []
    for _, element in ElementTree.iterparse(path):
        if element.tag == "tripinfo":
            rows.append(
                {
                    "waiting_time_s": float(element.get("waitingTime", "nan")),
                    "time_loss_s": float(element.get("timeLoss", "nan")),
                    "travel_time_s": float(element.get("duration", "nan")),
                    "depart_delay_s": float(element.get("departDelay", "nan")),
                    "unfinished": float(element.get("arrival", "-1")) < 0,
                }
            )
            element.clear()
    trips = pd.DataFrame(rows, columns=[*MEASURES, "unfinished"])
    summary = {"vehicles": float(len(trips)), "unfinished": float(trips["unfinished"].sum())}
    summary.update({name: float(trips[name].mean()) for name in MEASURES})
    return summary


def run_episode(
    env: SignalControlEnv | MultiSignalControlEnv,
    policy: Policy | None,
    seed: int,
    route_file: Path | None = None,
    tripinfo: Path | None = None,
) -> dict[str, float]:
    """Run one episode and measure it.

    Args:
        env: The environment. With ``fixed_time`` the policy is not used. With several
            traffic lights, the policy chooses the action of each light from its own
            observation.
        policy: Chooses the actions. ``None`` takes random actions, seeded with ``seed``.
        seed: Seed of the episode: it chooses the route file and seeds SUMO.
        route_file: Route file to run, instead of drawing one.
        tripinfo: File to keep the trips SUMO writes. By default they go to a temporary
            file, which is deleted after the measures are read.

    Returns:
        The trip measures of ``read_tripinfo``, the number of decisions (of one light)
        and the total reward of all lights.
    """
    if policy is None:
        env.action_space.seed(seed)
        choose: Policy = lambda _: env.action_space.sample()  # noqa: E731
    else:
        choose = policy

    with tempfile.TemporaryDirectory() as directory:
        trips = tripinfo if tripinfo is not None else Path(directory) / "tripinfo.xml"
        options: dict[str, Any] = {"tripinfo": trips}
        if route_file is not None:
            options["route_file"] = route_file
        if isinstance(env, MultiSignalControlEnv):
            decisions, total_reward = _run_multi_agent(env, choose, seed, options)
        else:
            decisions, total_reward = _run_single_agent(env, choose, seed, options)
        # SUMO writes the last trips when it stops.
        env.unwrapped.close()
        result = read_tripinfo(trips)
    result["decisions"] = float(decisions)
    result["reward"] = total_reward
    return result


def _run_single_agent(
    env: SignalControlEnv, choose: Policy, seed: int, options: dict[str, Any]
) -> tuple[int, float]:
    observation, _ = env.reset(seed=seed, options=options)
    decisions, total_reward, done = 0, 0.0, False
    while not done:
        observation, reward, terminated, truncated, _ = env.step(choose(observation))
        decisions += 1
        total_reward += float(reward)
        done = terminated or truncated
    return decisions, total_reward


def _run_multi_agent(
    env: MultiSignalControlEnv, choose: Policy, seed: int, options: dict[str, Any]
) -> tuple[int, float]:
    observations, _ = env.reset(seed=seed, options=options)
    decisions, total_reward, done = 0, 0.0, False
    while not done:
        actions = {ts: choose(observations[ts]) for ts in env.ts_ids}
        observations, rewards, done, _ = env.step(actions)
        decisions += 1
        total_reward += sum(rewards.values())
    return decisions, total_reward


def evaluate(
    controllers: Mapping[str, tuple[SignalControlEnv | MultiSignalControlEnv, Policy | None]],
    seeds: Sequence[int],
    route_files: Sequence[Path] | None = None,
) -> pd.DataFrame:
    """Run every controller on the same episodes.

    Args:
        controllers: Name of each controller, with its environment and policy. A fixed-time
            controller is an environment created with ``fixed_time=True``.
        seeds: One episode per seed.
        route_files: Route files to run, each with every seed. ``None`` lets every
            episode draw one of the files of its environment.

    Returns:
        One row per controller and episode, with the columns ``controller``, ``seed``,
        ``route_file`` and the measures of ``run_episode``.
    """
    rows = []
    routes: Sequence[Path | None] = route_files if route_files is not None else [None]
    total = len(controllers) * len(routes) * len(seeds)
    traffic = f"{len(routes)} route files" if route_files is not None else "drawn route files"
    logger.info(
        f"evaluating {len(controllers)} controllers on {traffic} with {len(seeds)} seeds: "
        f"{total} episodes"
    )
    for name, (env, policy) in controllers.items():
        for route in routes:
            for seed in seeds:
                started = time.perf_counter()
                result = run_episode(env, policy, seed, route)
                logger.info(
                    f"[{len(rows) + 1:>{len(str(total))}}/{total}] {name}, "
                    f"{traffic_name(env.route_file)}, seed {seed}: waiting "
                    f"{result['waiting_time_s']:.1f} s per vehicle, {result['vehicles']:.0f} "
                    f"vehicles ({format_duration(time.perf_counter() - started)})"
                )
                rows.append(
                    {"controller": name, "seed": seed, "route_file": str(env.route_file), **result}
                )
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Average the episodes of every controller.

    Args:
        results: Output of ``evaluate``.

    Returns:
        One row per controller, in the order of ``results``: the mean of every measure
        and its standard deviation over the episodes, and the number of episodes.
    """
    columns = ["vehicles", "unfinished", *MEASURES, "reward"]
    groups = results.groupby("controller", sort=False)[columns]
    summary = groups.mean()
    spread = groups.std(ddof=1).add_suffix("_std")[[f"{name}_std" for name in MEASURES]]
    summary = summary.join(spread)
    summary["episodes"] = results.groupby("controller", sort=False).size()
    return summary
