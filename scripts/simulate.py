"""Step 5: simulate a simulation config with one traffic light controller and one SUMO seed.

SIMULATION_CONFIG is a SUMO config with one network and one route file, written by
generate_flows.py or by hand. The controller is network (the programs of the network),
random, or the controller.json of tuned programs or a trained agent. Everything is checked
before SUMO starts. With --output-dir the simulation is stored there as simulation.json and
tripinfo.xml; a simulation of the same inputs stored there before is replaced. Run a stored
simulation again with replay.py. Described in docs/simulation.md.
"""

import argparse
import logging
import sys
from pathlib import Path

from signalcontrol.messages import format_measures, short_path
from signalcontrol.simulation import DEFAULT_GUI_DELAY_MS, DEFAULT_SEED, simulate


def main() -> None:
    """Run the simulation and print its measures."""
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
    print("\n".join(format_measures(record["measures"])))
    if simulation.output_dir is None:
        print("not saved: give --output-dir to keep the simulation")
    else:
        print(f"saved to {short_path(simulation.output_dir)}")
        replay = f"uv run python scripts/replay.py {short_path(simulation.output_dir)}"
        print(f"run it again with: {replay}")

if __name__ == "__main__":
    main()
