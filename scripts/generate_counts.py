"""Step 2 (optional): generate hourly vehicle counts for the junctions of a counts config.

The counts are sampled from models fitted on the historical data of every junction. With
--output-dir they are written as counts.csv, with a datetime column and one column per
junction, the input of generate_flows.py, together with the record counts.json. Without it
they are only printed. Counts from any other source in the same format work as well.
Described in docs/junction-counts.md.
"""

import argparse
import sys
from pathlib import Path

from trafficgen.paths import short_path
from trafficgen.pipeline import DEFAULT_SEED, generate_counts


def main() -> None:
    """Generate the counts, then write or print them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="counts config, a TOML file")
    parser.add_argument("--start", required=True, help="first hour, e.g. 2017-04-03T00:00")
    parser.add_argument(
        "--end", required=True, help="hour after the last one, e.g. 2017-04-04T00:00"
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"seed (default {DEFAULT_SEED})"
    )
    parser.add_argument(
        "--scale", type=float, default=1.0, help="multiplier of the volume (default 1)"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="directory for counts.csv and counts.json (default: print)"
    )
    args = parser.parse_args()

    try:
        result = generate_counts(
            args.config, args.start, args.end, args.seed, args.scale, args.output_dir
        )
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"error: {error}")

    if result.output_dir is None:
        # A fixed line ending: on Windows, text mode stdout would turn \r\n into \r\r\n.
        result.counts.to_csv(sys.stdout, lineterminator="\n")
        return
    counts = result.counts
    print(f"{len(counts)} hours of {', '.join(counts.columns)}, seed {args.seed}")
    print(f"saved to {short_path(result.output_dir)}")


if __name__ == "__main__":
    main()
