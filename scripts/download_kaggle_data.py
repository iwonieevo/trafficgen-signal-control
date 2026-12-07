"""Step 1 (optional): download the Kaggle Traffic Prediction Dataset.

Writes raw/kaggle_traffic.csv and one file per junction, processed/kaggle_junction_<N>.csv,
with the columns datetime and vehicles: the historical data that counts configs name. Any
other data in this format works too. Described in docs/junction-counts.md.
"""

import argparse
from pathlib import Path

from trafficgen.data import DEFAULT_DATA_DIR, download_kaggle_data
from trafficgen.paths import short_path


def main() -> None:
    """Download the dataset and split it into junctions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"data directory (default: {short_path(DEFAULT_DATA_DIR)})",
    )
    args = parser.parse_args()
    for path in download_kaggle_data(args.output_dir):
        print(f"wrote {short_path(path)}")


if __name__ == "__main__":
    main()
