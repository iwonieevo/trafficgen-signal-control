"""Step 5: simulate a simulation config with one traffic light controller and one SUMO seed.

SIMULATION_CONFIG is a SUMO config with one network and one route file, written by
generate_flows.py or by hand. The controller is network (the programs of the network),
random, or the controller.json of tuned programs or a trained agent. Everything is checked
before SUMO starts. With --output-dir the simulation is stored there as simulation.json and
tripinfo.xml; if that directory already holds a simulation of the same inputs, the new one
is compared with it first. Described in docs/simulation.md.
"""

import argparse
import logging
import sys
from pathlib import Path

from signalcontrol.messages import short_path
from signalcontrol.simulation import DEFAULT_GUI_DELAY_MS, DEFAULT_SEED, simulate

MEASURES = (
    ("vehicles", "vehicles", "{:.0f}"),
    ("unfinished", "still on the way at the end", "{:.0f}"),
    ("waiting_time_s", "waiting time per vehicle", "{:.1f} s"),
    ("time_loss_s", "time loss per vehicle", "{:.1f} s"),
    ("travel_time_s", "travel time per vehicle", "{:.1f} s"),
    ("depart_delay_s", "depart delay per vehicle", "{:.1f} s"),
)


def main() -> None:
    """Run the simulation, print its measures and how it compares with a stored one."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("simulation_config", type=Path, help="SUMO config (.sumocfg)")
    parser.add_argument(
        "--controller",
        default="network",
        help="network (default), random, or the path of a controller.json",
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
    parser.add_argument(
        "--output-dir", type=Path, help="directory to store the simulation (default: not saved)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        simulation = simulate(
            args.simulation_config,
            args.controller,
            args.seed,
            args.gui,
            args.delay,
            args.output_dir,
        )
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")

    record = simulation.record
    print(f"measures of {record['controller']['name']}, seed {record['seed']}:")
    for key, label, form in MEASURES:
        value = record["measures"].get(key)
        print(f"  {label:<29} {'n/a' if value is None else form.format(value)}")

    comparison = simulation.comparison
    if comparison is not None:
        if comparison.controller_changed:
            print("note: the controller file has changed since the stored simulation")
        for difference in comparison.differences:
            print(f"differs: {difference}")
        if not comparison.differences:
            print("same as the stored simulation")
    if simulation.output_dir is None:
        print("not saved: give --output-dir to keep the simulation")
    else:
        print(f"saved to {short_path(simulation.output_dir)}")
    if comparison is not None and comparison.differences and not comparison.controller_changed:
        sys.exit("the same inputs gave different measures than the stored simulation")


if __name__ == "__main__":
    main()
