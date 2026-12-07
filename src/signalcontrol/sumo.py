"""SUMO files and programs: simulation configs, networks, routes and output directories.

A simulation config is a SUMO ``.sumocfg`` file that names exactly one network and one
route file. It is the traffic input of every script of the signal control: tuning,
training and simulating. It can come from the traffic generator or be written by hand.
"""

import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUMO_MAX_SEED = 2**31 - 1


@dataclass(frozen=True)
class SimulationFiles:
    """The files of a simulation config.

    Attributes:
        config_file: The ``.sumocfg`` file, absolute.
        net_file: Road network, absolute.
        route_file: Vehicles, routes and flows, absolute.
    """

    config_file: Path
    net_file: Path
    route_file: Path

    @property
    def name(self) -> str:
        """Name of the traffic for messages: the directory of the config."""
        return self.config_file.parent.name


def read_simulation_config(config: str | Path) -> SimulationFiles:
    """Read and check the network and route file of a SUMO config.

    Args:
        config: A ``.sumocfg`` file.

    Returns:
        Absolute paths of the config and its files.

    Raises:
        ValueError: If the file does not exist or is not a SUMO config, or it does not name
            exactly one network and one route file, or one of them does not exist.
    """
    config = Path(config).resolve()
    if not config.is_file():
        raise ValueError(f"SUMO config not found: {config}")
    try:
        root = ElementTree.parse(config).getroot()
    except ElementTree.ParseError as error:
        raise ValueError(f"{config} is not a SUMO config: {error}") from None
    files = {}
    for option in ("net-file", "route-files"):
        element = root.find(f"input/{option}")
        names = [] if element is None else element.get("value", "").split(",")
        names = [name.strip() for name in names if name.strip()]
        if len(names) != 1:
            raise ValueError(f"{config} must name exactly one {option}, found {len(names)}")
        path = (config.parent / names[0]).resolve()
        if not path.is_file():
            raise ValueError(f"{config} names a missing {option}: {path}")
        files[option] = path
    return SimulationFiles(config, files["net-file"], files["route-files"])


def last_departure(route_file: Path) -> int:
    """Find when the last vehicle of a route file departs.

    Args:
        route_file: SUMO routes with ``vehicle``, ``trip`` or ``flow`` elements.

    Returns:
        The latest ``depart`` of a vehicle or trip, or ``end`` of a flow, in whole
        seconds rounded up.

    Raises:
        ValueError: If the file has no vehicles with numeric times.
    """
    times = []
    for _, element in ElementTree.iterparse(route_file):
        if element.tag not in ("vehicle", "trip", "flow"):
            continue
        attribute = "end" if element.tag == "flow" else "depart"
        try:
            times.append(float(element.get(attribute, "")))
        except ValueError:
            continue
        finally:
            element.clear()
    if not times:
        raise ValueError(f"{route_file.name} has no vehicles with a numeric departure time")
    return int(-(-max(times) // 1))


def traffic_lights(net_file: Path) -> list[str]:
    """Ids of the traffic lights of a SUMO network, sorted, read without starting SUMO."""
    ids = set()
    for _, element in ElementTree.iterparse(net_file):
        if element.tag == "tlLogic":
            ids.add(str(element.get("id")))
    return sorted(ids)


def checksum(path: Path) -> str:
    """SHA-256 of a file, to notice when a network or controller has changed."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_sumo_program(name: str) -> str:
    """Find a SUMO program, preferring the ``eclipse-sumo`` Python package.

    When the package is found, this also sets ``SUMO_HOME`` for the started program.

    Args:
        name: Program name without extension, for example ``sumo`` or ``sumo-gui``.

    Returns:
        Path of the program. It includes the file extension on Windows.

    Raises:
        FileNotFoundError: If SUMO is not installed.
    """
    try:
        import sumo  # pyright: ignore[reportMissingImports]
    except ImportError:
        program = shutil.which(name)
    else:
        sumo_home = sumo.SUMO_HOME  # pyright: ignore[reportAttributeAccessIssue]
        os.environ["SUMO_HOME"] = sumo_home
        program = shutil.which(name, path=str(Path(sumo_home) / "bin"))

    if program is None:
        raise FileNotFoundError(f"SUMO program not found: {name}. Install it with: uv sync")
    return program


def set_sumo_home() -> None:
    """Point ``SUMO_HOME`` to the ``eclipse-sumo`` package, which sumo-rl requires.

    A ``SUMO_HOME`` that is already set is kept, so a separate SUMO installation works too.

    Raises:
        RuntimeError: If ``SUMO_HOME`` is not set and the package is not installed.
    """
    if "SUMO_HOME" in os.environ:
        return
    try:
        import sumo  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise RuntimeError("SUMO not found. Install it with: uv sync, or set SUMO_HOME") from error
    os.environ["SUMO_HOME"] = sumo.SUMO_HOME  # pyright: ignore[reportAttributeAccessIssue]


def prepare_output_dir(output_dir: str | Path, record_name: str) -> Path:
    """Check and create the output directory of a script.

    A directory is only written into when it is new or empty, or when it holds an earlier
    output of the same kind, recognized by its record. Its files are then replaced. So a
    mistyped path never overwrites unrelated files.

    Args:
        output_dir: The directory.
        record_name: Name of the record file, such as ``controller.json``.

    Returns:
        The directory, absolute.

    Raises:
        ValueError: If the path is a file, or a directory with other content.
    """
    directory = Path(output_dir).resolve()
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


def read_record(path: Path) -> dict[str, Any]:
    """Read a JSON record.

    Raises:
        ValueError: If the file is missing or not a JSON object.
    """
    if not path.is_file():
        raise ValueError(f"not found: {path}")
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from None
    if not isinstance(record, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return record


def write_record(path: Path, record: dict[str, Any]) -> None:
    """Write a JSON record."""
    path.write_text(json.dumps(record, indent=2) + "\n")
