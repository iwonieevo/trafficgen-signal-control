"""The two steps of the traffic generator, each one call that writes one output directory.

1. ``generate_counts``: hourly counts per junction, sampled from models fitted on the
   historical data named in a counts config. Writes::

       counts.csv      hourly counts, one column per junction
       counts.json     record: the config, data files, time range, seed and scale

2. ``generate_flows``: counts from any source spread over the roads and turns of the network
   of a flows config, and turned into vehicles with routes. Writes::

       simulation.sumocfg   SUMO config: the network and the routes, relative paths
       routes.rou.xml       every vehicle with its departure time and route
       flows.json           record: the config, network, counts, seed and departures
       generation/          what was used to make the routes, kept to inspect them:
         flows/*.csv          the tables of the network flows
         jtrrouter/*.xml      the flow and turn files that jtrrouter read

The steps do not need each other: counts can come from anywhere, and a SUMO config with
routes can be written by hand. Without an output directory a step only returns its result
and writes nothing. Records hold absolute paths; they are outputs and never read back.
"""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from trafficgen.counts.config import fit_count_models, load_counts_config
from trafficgen.counts.sampling import sample_junctions
from trafficgen.data import load_junction_counts
from trafficgen.flows.config import load_flows_config
from trafficgen.flows.result import NetworkFlows
from trafficgen.flows.solver import FlowSolver
from trafficgen.routes.feed import CONFIG_FILE, write_sumo_input
from trafficgen.routes.files import Departures
from trafficgen.timeutils import TimeLike

COUNTS_FILE = "counts.csv"
COUNTS_RECORD = "counts.json"
FLOWS_RECORD = "flows.json"
GENERATION_DIR = "generation"
DEFAULT_SEED = 1


@dataclass(frozen=True)
class GeneratedCounts:
    """The result of ``generate_counts``.

    Attributes:
        counts: Hourly counts per junction, the index is the hour.
        record: What was generated and how, as in ``counts.json``.
        output_dir: Directory the counts were written to, or None.
    """

    counts: pd.DataFrame
    record: dict[str, Any]
    output_dir: Path | None


@dataclass(frozen=True)
class GeneratedFlows:
    """The result of ``generate_flows``.

    Attributes:
        flows: The network flows of the counts.
        vehicles: Number of vehicles in the routes.
        record: What was generated and how, as in ``flows.json``.
        output_dir: Directory the SUMO config and routes were written to, or None.
    """

    flows: NetworkFlows
    vehicles: int
    record: dict[str, Any]
    output_dir: Path | None

    @property
    def config_file(self) -> Path | None:
        """The SUMO config, ``simulation.sumocfg``, or None when nothing was written."""
        return None if self.output_dir is None else self.output_dir / CONFIG_FILE


def generate_counts(
    config_path: str | Path,
    start: TimeLike,
    end: TimeLike,
    seed: int = DEFAULT_SEED,
    scale: float = 1.0,
    output_dir: str | Path | None = None,
) -> GeneratedCounts:
    """Sample hourly counts for the junctions of a counts config.

    Args:
        config_path: Counts config, see ``trafficgen.counts.config``.
        start: First hour.
        end: Hour after the last one.
        seed: Seed of the sampling.
        scale: Multiplier of the volume.
        output_dir: Directory for ``counts.csv`` and ``counts.json``, see
            ``prepare_output_dir``. Nothing is written if None.

    Returns:
        The counts and their record.

    Raises:
        ValueError: If the config, the time range or the output directory is invalid.
        FileNotFoundError: If the data of a junction is missing.
    """
    if not scale > 0:
        raise ValueError(f"scale must be positive, not {scale}")
    config = load_counts_config(config_path)
    directory = prepare_output_dir(output_dir, COUNTS_RECORD)
    counts = sample_junctions(fit_count_models(config), start, end, seed=seed, scale=scale)
    record = {
        "config": _absolute(config_path),
        "data": {junction.id: junction.data.as_posix() for junction in config.junctions},
        "start": str(counts.index[0]),
        "end": str(counts.index[-1] + pd.Timedelta(hours=1)),
        "seed": seed,
        "scale": scale,
    }
    if directory is not None:
        counts.to_csv(directory / COUNTS_FILE, lineterminator="\n")
        _write_record(directory / COUNTS_RECORD, record)
    return GeneratedCounts(counts=counts, record=record, output_dir=directory)


def generate_flows(
    config_path: str | Path,
    counts: pd.DataFrame | str | Path,
    seed: int = DEFAULT_SEED,
    departures: Departures = "poisson",
    output_dir: str | Path | None = None,
) -> GeneratedFlows:
    """Spread counts over the network of a flows config and write the SUMO input.

    Args:
        config_path: Flows config, see ``trafficgen.flows.config``.
        counts: Hourly counts with one column per junction and the hours as index, or a
            CSV file of them, such as ``counts.csv`` of ``generate_counts``.
        seed: Seed of the departures and turns of the vehicles, drawn by ``jtrrouter``.
        departures: ``poisson`` or ``uniform``, see ``trafficgen.routes.files.Departures``.
        output_dir: Directory of the output, see the module docstring and
            ``prepare_output_dir``. Nothing is kept if None.

    Returns:
        The flows, the number of vehicles and the record.

    Raises:
        ValueError: If the config, the counts or the output directory is invalid.
        RuntimeError: If ``jtrrouter`` fails.
        FileNotFoundError: If SUMO is not installed.
    """
    counts_file = None
    if not isinstance(counts, pd.DataFrame):
        counts_file = Path(counts)
        if not counts_file.is_file():
            raise ValueError(f"counts file not found: {counts_file}")
        counts = load_junction_counts(counts_file)
    config = load_flows_config(config_path)
    directory = prepare_output_dir(output_dir, FLOWS_RECORD)

    flows = FlowSolver(config.network).solve(counts)
    with tempfile.TemporaryDirectory() as temporary:
        target = directory if directory is not None else Path(temporary)
        generation = target / GENERATION_DIR
        flows.write_tables(generation / "flows")
        sumo = write_sumo_input(
            flows, config.net_file, target, seed, departures, work_dir=generation / "jtrrouter"
        )
    record = {
        "config": _absolute(config_path),
        "network": config.net_file.as_posix(),
        "counts": None if counts_file is None else _absolute(counts_file),
        "start": str(counts.index[0]),
        "end": str(counts.index[-1] + pd.Timedelta(hours=1)),
        "seed": seed,
        "departures": departures,
        "vehicles": sumo.vehicles,
        "adjusted_hours": len(flows.adjusted_hours),
    }
    if directory is not None:
        _write_record(directory / FLOWS_RECORD, record)
    return GeneratedFlows(flows=flows, vehicles=sumo.vehicles, record=record, output_dir=directory)


def prepare_output_dir(output_dir: str | Path | None, record_name: str) -> Path | None:
    """Check and create the output directory of a step.

    A directory is only written into when it is new or empty, or when it holds an earlier
    output of the same step, recognized by its record. Its files are then replaced. So a
    mistyped path never overwrites unrelated files.

    Args:
        output_dir: The directory, or None for no output.
        record_name: Name of the record file of the step, such as ``counts.json``.

    Returns:
        The directory, or None.

    Raises:
        ValueError: If the path is a file, or a directory with other content.
    """
    if output_dir is None:
        return None
    directory = Path(output_dir)
    if directory.exists():
        if not directory.is_dir():
            raise ValueError(f"output directory is a file: {directory}")
        if any(directory.iterdir()) and not (directory / record_name).is_file():
            raise ValueError(
                f"output directory {directory} is not empty and holds no {record_name}: "
                "choose a new or empty directory"
            )
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _absolute(path: str | Path) -> str:
    return Path(path).resolve().as_posix()


def _write_record(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, indent=2) + "\n")
