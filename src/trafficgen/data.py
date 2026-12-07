"""Download the Kaggle data and read hourly vehicle counts from CSV files.

Two formats are used:

- Historical counts of one junction, the input of the junction counts models:
  ``datetime,vehicles``. ``download_kaggle_data`` writes them for the Kaggle dataset.
- Counts of several junctions, the output of the junction counts and the input of the
  network flows: ``datetime`` and one column per junction id.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATETIME_COLUMN = "datetime"
VEHICLES_COLUMN = "vehicles"

KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/fedesoriano/traffic-prediction-dataset"
)
KAGGLE_ARCHIVE_FILE = "traffic.csv"
KAGGLE_RAW_FILE = "kaggle_traffic.csv"
KAGGLE_JUNCTIONS = (1, 2, 3, 4)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def kaggle_files(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[Path]:
    """The files ``download_kaggle_data`` writes: the raw dataset, then one per junction."""
    data_dir = Path(data_dir)
    return [
        data_dir / "raw" / KAGGLE_RAW_FILE,
        *(data_dir / "processed" / f"kaggle_junction_{j}.csv" for j in KAGGLE_JUNCTIONS),
    ]


def download_kaggle_data(
    data_dir: str | Path = DEFAULT_DATA_DIR, overwrite: bool = True
) -> list[Path]:
    """Download the Kaggle Traffic Prediction Dataset and split it into one file per junction.

    No Kaggle account is needed. Writes ``raw/kaggle_traffic.csv`` and
    ``processed/kaggle_junction_<N>.csv`` with the columns ``datetime`` and ``vehicles``.

    Args:
        data_dir: Directory of the data, by default ``data/`` of the repository.
        overwrite: Download again even if every file is there already.

    Returns:
        The written files, as ``kaggle_files``.
    """
    files = kaggle_files(data_dir)
    if not overwrite and all(path.is_file() for path in files):
        return files
    request = urllib.request.Request(KAGGLE_URL, headers={"User-Agent": "trafficgen"})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = response.read()
    raw_file = files[0]
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as zip_file:
        raw_file.write_bytes(zip_file.read(KAGGLE_ARCHIVE_FILE))

    frame = pd.read_csv(raw_file)
    files[1].parent.mkdir(parents=True, exist_ok=True)
    for junction, rows in frame.groupby("Junction"):
        target = Path(data_dir) / "processed" / f"kaggle_junction_{junction}.csv"
        renamed = rows.rename(columns={"DateTime": DATETIME_COLUMN, "Vehicles": VEHICLES_COLUMN})
        renamed[[DATETIME_COLUMN, VEHICLES_COLUMN]].to_csv(target, index=False)
    return files


def load_counts(path: str | Path) -> pd.Series:
    """Load the historical hourly counts of one junction.

    The file must have the columns ``datetime`` and ``vehicles``. Models check the rest
    when fitting: whole hours, no duplicate datetimes, non-negative counts and at least one
    full week of consecutive hours.

    Args:
        path: CSV file with the counts of a single junction.

    Returns:
        Vehicle counts indexed by datetime and sorted by time.

    Raises:
        ValueError: If a column is missing.
    """
    frame = pd.read_csv(path)
    missing = {DATETIME_COLUMN, VEHICLES_COLUMN} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    index = pd.DatetimeIndex(frame[DATETIME_COLUMN], name=DATETIME_COLUMN)
    counts = pd.Series(frame[VEHICLES_COLUMN].to_numpy(), index=index, name=VEHICLES_COLUMN)
    return counts.sort_index()


def load_junction_counts(path: str | Path) -> pd.DataFrame:
    """Load hourly counts of several junctions, one column per junction.

    Args:
        path: CSV file with a ``datetime`` column and one column per junction id.

    Returns:
        Counts indexed by datetime and sorted by time, with junction ids as columns.

    Raises:
        ValueError: If the ``datetime`` column is missing.
    """
    frame = pd.read_csv(path)
    if DATETIME_COLUMN not in frame.columns:
        raise ValueError(f"{path} is missing the column {DATETIME_COLUMN!r}")
    frame.index = pd.DatetimeIndex(frame.pop(DATETIME_COLUMN), name=DATETIME_COLUMN)
    frame.columns = frame.columns.astype(str)
    return frame.sort_index()
