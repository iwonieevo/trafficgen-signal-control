"""Run a stored simulation again exactly as it was, and check that it comes out the same.

SIMULATION_DIR is an output directory of simulate.py. The simulation config, the controller
and the seed come from its simulation.json, so the replay runs the same simulation, for
example in sumo-gui to watch one that ran headless. Nothing is written. The measures are
compared with the stored ones; if they differ, the script says which inputs changed since
(network, routes, the controller file or its settings) and, if none did, exits with an
error. Described in docs/simulation.md.
"""

import argparse
import logging
import sys
from pathlib import Path

from signalcontrol.messages import format_measures
from signalcontrol.simulation import DEFAULT_GUI_DELAY_MS, replay


def main() -> None:
    """Replay the simulation and print how it compares with the stored one."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("simulation_dir", type=Path, help="directory with simulation.json")
    parser.add_argument("--gui", action="store_true", help="show the replay in sumo-gui")
    parser.add_argument(
        "--delay",
        type=int,
        default=DEFAULT_GUI_DELAY_MS,
        help=f"with --gui: milliseconds per simulated second (default {DEFAULT_GUI_DELAY_MS})",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        result = replay(args.simulation_dir, args.gui, args.delay)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")

    record = result.record
    print(f"measures of {record['controller']['name']}, seed {record['seed']}:")
    print("\n".join(format_measures(record["measures"])))
    if result.same:
        print("same as the stored simulation")
        return
    for difference in result.differences:
        print(f"differs: {difference}")
    if result.changed:
        print(f"changed since the stored simulation: {', '.join(result.changed)}")
    else:
        sys.exit("the same inputs gave different measures than the stored simulation")


if __name__ == "__main__":
    main()
