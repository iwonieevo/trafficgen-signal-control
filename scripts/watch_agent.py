"""Watch a controller run the traffic lights in SUMO-GUI: a trained agent, fixed-time or random.

The window opens, the simulation starts at once and the window closes at the end of the
episode. ``--delay`` slows it down so that the switching of the lights can be followed.
The measures of the episode are printed at the end, as in evaluate_agents.py.
"""

import argparse
from pathlib import Path

from run_sumo import find_config

from trafficgen.rl import EnvSettings, make_env, run_episode, scenario_files


def main() -> None:
    """Run one episode with the GUI and print its measures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traffic", help="scenario name or .sumocfg file of a run")
    parser.add_argument(
        "controller", help="directory or model.zip of a trained agent, or fixed or random"
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--seconds", type=int, help="episode length, default: last departure")
    parser.add_argument(
        "--additional",
        type=Path,
        nargs="+",
        default=[],
        help="SUMO additional files, for example tuned fixed-time programs tls.<name>.add.xml",
    )
    parser.add_argument(
        "--delay", type=int, default=50, help="milliseconds per simulated second (default 50)"
    )
    args = parser.parse_args()

    files = scenario_files(find_config(args.traffic))
    settings = EnvSettings(
        num_seconds=args.seconds,
        gui=True,
        fixed_time=args.controller == "fixed",
        additional_files=tuple(args.additional),
    )
    policy = None
    if args.controller not in ("fixed", "random"):
        from trafficgen.rl.training import load_agent

        _, policy = load_agent(Path(args.controller))

    env = make_env(files, settings, additional_sumo_cmd=f"--delay {args.delay}")
    try:
        result = run_episode(env, policy, seed=args.seed)
    finally:
        env.close()
    print(
        f"{args.controller}: {result['vehicles']:.0f} vehicles, "
        f"waiting time {result['waiting_time_s']:.1f} s, "
        f"time loss {result['time_loss_s']:.1f} s per vehicle"
    )


if __name__ == "__main__":
    main()
