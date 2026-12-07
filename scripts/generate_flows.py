"""Step 3 (optional): turn hourly junction counts into SUMO routes on the network of a config.

The counts come from a CSV file with a datetime column and one column per junction, such
as counts.csv of generate_counts.py. They are spread over the roads and turns of the
network of the flows config, and jtrrouter draws the departure and route of every vehicle.
With --output-dir the result is a SUMO config, simulation.sumocfg, with routes.rou.xml,
the record flows.json and, in generation/, the flow tables and jtrrouter input. Without it
only a summary is printed. A SUMO config and routes written by hand work as well.
Described in docs/network-flows.md.
"""

import argparse
import sys
import warnings
from pathlib import Path

from trafficgen.flows.result import FlowWarning
from trafficgen.paths import short_path
from trafficgen.pipeline import DEFAULT_SEED, generate_flows
from trafficgen.routes.files import DEPARTURES


def main() -> None:
    """Generate the flows and routes and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="flows config, a TOML file")
    parser.add_argument(
        "--counts", type=Path, required=True, help="CSV file with the counts of every junction"
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"seed (default {DEFAULT_SEED})"
    )
    parser.add_argument(
        "--departures",
        choices=DEPARTURES,
        default="poisson",
        help="random (poisson, default) or evenly spaced (uniform) departures",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="directory for the SUMO config (default: not saved)"
    )
    args = parser.parse_args()

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FlowWarning)
            result = generate_flows(
                args.config, args.counts, args.seed, args.departures, args.output_dir
            )
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")

    for message in result.flows.warnings:
        print(f"warning: {message}", file=sys.stderr)
    record = result.record
    hours = len(result.flows.junction_balance["datetime"].unique())
    print(f"{hours} hours, {result.vehicles} vehicles, seed {args.seed}, {args.departures}")
    print(f"{record['adjusted_hours']} hours use shares other than the preferred ones")
    if result.config_file is None:
        print("not saved: give --output-dir to keep the SUMO config")
    else:
        print(f"saved to {short_path(result.config_file)}")


if __name__ == "__main__":
    main()
