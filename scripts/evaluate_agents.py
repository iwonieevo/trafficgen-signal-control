"""Compare traffic light controllers on the same traffic: network programs, tuned programs,
random actions and trained agents.

Every controller runs one episode per seed and route file. The table shows the mean per
vehicle over the episodes, measured from the trips SUMO writes. Controllers are named as in
simulate.py: network, random, or a controller in controllers/ of the scenario. Described
in docs/rl.md.
"""

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from trafficgen.control import controller_settings, describe_controller, find_controller
from trafficgen.rl import evaluate, make_env, scenario_files, summarize
from trafficgen.rl.env import MultiSignalControlEnv, SignalControlEnv
from trafficgen.rl.evaluation import Policy
from trafficgen.scenarios import find_config

Environment = SignalControlEnv | MultiSignalControlEnv


def build_controllers(
    names: list[str], runs, seconds: int | None
) -> dict[str, tuple[Environment, Policy | None]]:
    """Create the environment and policy of every controller.

    Args:
        names: Names of the controllers, see ``trafficgen.control.find_controller``.
        runs: Scenario files of the traffic, all on one network.
        seconds: Episode length, or None for the last departure of each route file.

    Returns:
        Name of each controller with its environment and policy.

    Raises:
        ValueError: If a controller does not exist or an agent does not fit the network.
    """
    built: dict[str, tuple[Environment, Policy | None]] = {}
    try:
        for name in names:
            controller = find_controller(name, runs[0].net_file)
            logging.info(f"{name}: {describe_controller(controller)}")
            settings, policy, lights = controller_settings(controller)
            settings = replace(settings, num_seconds=seconds)
            env = make_env(runs, settings)
            built[name] = (env, policy)
            if lights is not None and lights != list(env.ts_ids):
                raise ValueError(f"agent {name} was trained for the traffic lights {lights}")
    except ValueError:
        for env, _ in built.values():
            env.close()
        raise
    return built


def main() -> None:
    """Evaluate the controllers, print the summary and optionally save all episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traffic", nargs="+", help="scenario names or .sumocfg files of runs")
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=["network", "random"],
        help="network, random, or names of controllers of the scenario (default: network random)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    parser.add_argument("--seconds", type=int, help="episode length, default: last departure")
    parser.add_argument("--output", type=Path, help="CSV file for the results of every episode")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    controllers: dict[str, tuple[Environment, Policy | None]] = {}
    try:
        runs = [scenario_files(find_config(traffic)) for traffic in args.traffic]
        controllers = build_controllers(args.controllers, runs, args.seconds)
        results = evaluate(controllers, args.seeds, route_files=[run.route_file for run in runs])
    except ValueError as error:
        sys.exit(f"error: {error}")
    finally:
        for env, _ in controllers.values():
            env.close()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False, lineterminator="\n")
    columns = ["episodes", "vehicles", "waiting_time_s", "time_loss_s", "depart_delay_s"]
    with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 120):
        print("\nmean per vehicle over the episodes of every controller:")
        print(summarize(results)[columns])


if __name__ == "__main__":
    main()
