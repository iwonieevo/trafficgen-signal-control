"""Compare traffic light controllers on the same traffic: fixed-time, random and trained agents.

Every controller runs one episode per seed and route file. The table shows the mean per
vehicle over the episodes, measured from the trips SUMO writes.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
from run_sumo import find_config

from trafficgen.rl import EnvSettings, evaluate, make_env, scenario_files, summarize
from trafficgen.rl.env import MultiSignalControlEnv, SignalControlEnv
from trafficgen.rl.evaluation import Policy

BASELINES = ("fixed", "random")
Environment = SignalControlEnv | MultiSignalControlEnv


def build_controllers(
    controllers: list[str], runs, settings: EnvSettings
) -> dict[str, tuple[Environment, Policy | None]]:
    """Create the environment and policy of every controller.

    Args:
        controllers: ``fixed``, ``random``, or the directory or ``model.zip`` of an agent.
        runs: Scenario files of the traffic.
        settings: Environment settings shared by all controllers.

    Returns:
        Name of each controller with its environment and policy.
    """
    built: dict[str, tuple[Environment, Policy | None]] = {}
    for controller in controllers:
        if controller == "fixed":
            built["fixed"] = (make_env(runs, replace(settings, fixed_time=True)), None)
        elif controller == "random":
            built["random"] = (make_env(runs, settings), None)
        else:
            from trafficgen.rl.training import load_agent

            path = Path(controller)
            name = path.parent.name if path.suffix == ".zip" else path.name
            _, policy = load_agent(path)
            built[name] = (make_env(runs, settings), policy)
    return built


def main() -> None:
    """Evaluate the controllers, print the summary and optionally save all episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traffic", nargs="+", help="scenario names or .sumocfg files of runs")
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=list(BASELINES),
        help="fixed, random, or directories of trained agents (default: fixed random)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    parser.add_argument("--seconds", type=int, help="episode length, default: last departure")
    parser.add_argument(
        "--additional",
        type=Path,
        nargs="+",
        default=[],
        help="SUMO additional files, for example tuned fixed-time programs tls.<name>.add.xml",
    )
    parser.add_argument("--output", type=Path, help="CSV file for the results of every episode")
    args = parser.parse_args()

    runs = [scenario_files(find_config(traffic)) for traffic in args.traffic]
    settings = EnvSettings(num_seconds=args.seconds, additional_files=tuple(args.additional))
    controllers = build_controllers(args.controllers, runs, settings)
    try:
        results = evaluate(controllers, args.seeds, route_files=[run.route_file for run in runs])
    finally:
        for env, _ in controllers.values():
            env.close()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False, lineterminator="\n")
    columns = ["episodes", "vehicles", "waiting_time_s", "time_loss_s", "depart_delay_s"]
    with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 120):
        print(summarize(results)[columns])


if __name__ == "__main__":
    main()
