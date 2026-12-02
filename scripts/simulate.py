"""Simulate a generated run with a chosen traffic light controller, or replay a simulation.

  simulate.py RUN_DIR [--controller C] [--seed N] [--gui] [--delay MS]
  simulate.py --replay SIM_DIR [--gui] [--delay MS]

The run comes from generate_traffic.py. The outcome is stored in
RUN_DIR/sim/<controller>-seed<N>/ and a replay of it writes nothing. Controllers are
chosen, not fitted: network, random, a tuned program of the scenario such as fixed-x12,
or the directory of an agent from train_agent.py. Described in docs/simulation.md.
"""

import argparse
import sys
from pathlib import Path

from trafficgen.control import DEFAULT_GUI_DELAY_MS, DEFAULT_SEED, replay, simulate

MEASURES = (
    ("vehicles", "vehicles", "{:.0f}"),
    ("unfinished", "still on the way at the end", "{:.0f}"),
    ("waiting_time_s", "waiting time per vehicle", "{:.1f} s"),
    ("time_loss_s", "time loss per vehicle", "{:.1f} s"),
    ("travel_time_s", "travel time per vehicle", "{:.1f} s"),
    ("depart_delay_s", "depart delay per vehicle", "{:.1f} s"),
)


def print_measures(measures: dict) -> None:
    """Print the measures of a simulation."""
    for key, label, form in MEASURES:
        value = measures.get(key)
        print(f"  {label:<29} {'n/a' if value is None else form.format(value)}")


def main() -> None:
    """Run the simulation or the replay, print its measures and where it is stored."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", nargs="?", type=Path, help="run directory of generate_traffic.py")
    parser.add_argument(
        "--replay", type=Path, metavar="SIM_DIR", help="simulation directory to run again"
    )
    parser.add_argument(
        "--controller",
        default="network",
        help="network (default), random, a tls.<name>.add.xml of the scenario such as "
        "fixed-x12, or the directory of a trained agent",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"SUMO seed (default {DEFAULT_SEED})"
    )
    parser.add_argument("--gui", action="store_true", help="show the simulation in sumo-gui")
    parser.add_argument(
        "--delay",
        type=int,
        default=DEFAULT_GUI_DELAY_MS,
        help=f"with --gui: milliseconds per simulated second (default {DEFAULT_GUI_DELAY_MS})",
    )
    args = parser.parse_args()

    if (args.run is None) == (args.replay is None):
        parser.error("give either a run directory or --replay SIM_DIR")
    if args.replay is not None and (
        args.controller != parser.get_default("controller") or args.seed != DEFAULT_SEED
    ):
        parser.error("--controller and --seed come from the simulation with --replay")

    try:
        if args.replay is None:
            sim_dir, record = simulate(args.run, args.controller, args.seed, args.gui, args.delay)
            print(f"{record['controller']['name']}, seed {record['seed']}:")
            print_measures(record["measures"])
            print(f"saved to {sim_dir}")
        else:
            result = replay(args.replay, args.gui, args.delay)
            print(f"replay of {result.record['controller']['name']}, seed {result.record['seed']}:")
            print_measures(result.measures)
            for path in result.changed:
                print(f"note: {path} has changed since the simulation")
            for difference in result.differences:
                print(f"differs: {difference}")
            if result.differences:
                sys.exit("the replay differs from the stored simulation")
            print("same as the stored simulation")
    except ValueError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
