"""The junction counts config: the historical data of each junction.

A counts config has only ``[[junctions]]`` tables with ``id`` and ``data``. The time range,
seed and scale of the generated counts are chosen per call. The format is described in
docs/junction-counts.md.
"""

from dataclasses import dataclass
from pathlib import Path

from trafficgen.config import junction_ids, parse_table, read_config
from trafficgen.counts.models import StatisticalCountModel
from trafficgen.data import load_counts

CONFIG_KEYS = ("junctions",)
JUNCTION_KEYS = ("id", "data")


@dataclass(frozen=True)
class JunctionData:
    """Historical data of one junction.

    Attributes:
        id: Unique name of the junction.
        data: CSV file with the historical counts of this junction, with the columns
            ``datetime`` and ``vehicles``.
    """

    id: str
    data: Path


@dataclass(frozen=True)
class CountsConfig:
    """Everything the junction counts need from a config file.

    Attributes:
        junctions: The junctions to generate counts for, in the order of the file.
    """

    junctions: tuple[JunctionData, ...]

    @property
    def junction_ids(self) -> list[str]:
        """Ids of the junctions, in the order of the file."""
        return [junction.id for junction in self.junctions]


def load_counts_config(path: str | Path) -> CountsConfig:
    """Read a junction counts config file.

    Args:
        path: TOML config file. Relative data paths inside it are resolved against the
            directory of the config file.

    Returns:
        The junctions with the absolute paths of their data files.

    Raises:
        ValueError: If the file has other keys, or the junctions are invalid. The message
            names the file.
    """
    path = Path(path)
    config_tables = read_config(path, CONFIG_KEYS)
    try:
        junction_ids(config_tables, JUNCTION_KEYS)
        junctions = tuple(
            _parse_junction(table, path.parent) for table in config_tables["junctions"]
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    return CountsConfig(junctions=junctions)


def fit_count_models(config: CountsConfig) -> dict[str, StatisticalCountModel]:
    """Fit one statistical model per configured junction on its historical data.

    Args:
        config: The junctions and their data files.

    Returns:
        Fitted models by junction id, in the order of the config.

    Raises:
        FileNotFoundError: If a data file does not exist.
    """
    for junction in config.junctions:
        if not junction.data.is_file():
            raise FileNotFoundError(
                f"data of junction {junction.id} not found: {junction.data}. "
                "Download the Kaggle data with scripts/download_kaggle_data.py"
            )
    return {
        junction.id: StatisticalCountModel().fit(load_counts(junction.data))
        for junction in config.junctions
    }


def _parse_junction(table: dict, config_dir: Path) -> JunctionData:
    """Read one ``[[junctions]]`` table, resolving its data path.

    Raises:
        ValueError: If the junction has no ``data``.
    """
    junction = parse_table(table, JunctionData, f"junction {table['id']!r}")
    return JunctionData(id=junction.id, data=(config_dir / junction.data).resolve())
