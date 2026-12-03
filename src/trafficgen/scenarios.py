"""Where the files of a scenario and of its controllers are.

A scenario is a directory in ``scenarios/`` with exactly one ``.sumocfg`` file. Controllers
made for a scenario, tuned fixed-time programs and trained agents, are generated and
ignored by git. They live next to the network they were made for:

    scenarios/<name>/controllers/<controller>/
        programs.add.xml, tuning.json                tune_fixed_time.py
        model.zip, training.json, monitor.csv        train_agent.py

The names ``network`` and ``random`` are taken by the controllers that need no files.
"""

import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SCENARIOS_DIR = Path(__file__).resolve().parents[2] / "scenarios"
CONTROLLERS_DIR_NAME = "controllers"
RESERVED_CONTROLLERS = ("network", "random")
_CONTROLLER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def short_path(path: str | Path) -> str:
    """A path for messages: relative to the working directory when it is inside it."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(Path.cwd()))
    except ValueError:
        return str(resolved)


def traffic_name(route_file: str | Path) -> str:
    """Name of the traffic of a route or SUMO config file, for messages.

    The name of its run for ``runs/<run>/sumo/``, otherwise of its directory: the scenario
    for the demo demand.
    """
    route = Path(route_file).resolve()
    return route.parents[1].name if route.parent.name == "sumo" else route.parent.name


def find_config(scenario: str) -> Path:
    """Find the SUMO config of a scenario.

    Args:
        scenario: Name of a directory in ``scenarios/``, or the path of a ``.sumocfg`` file,
            for example ``run.sumocfg`` of a run of the traffic generator.

    Returns:
        The only ``.sumocfg`` file of the scenario, or the given file.

    Raises:
        ValueError: If the scenario or file does not exist, or the scenario does not have
            exactly one config.
    """
    if scenario.endswith(".sumocfg"):
        path = Path(scenario)
        if not path.is_file():
            raise ValueError(f"SUMO config not found: {path}")
        return path

    directory = SCENARIOS_DIR / scenario
    if not scenario or not directory.is_dir():
        available = ", ".join(
            sorted(path.name for path in SCENARIOS_DIR.iterdir() if path.is_dir())
        )
        raise ValueError(f"unknown scenario {scenario!r}. Available: {available}")
    configs = list(directory.glob("*.sumocfg"))
    if len(configs) != 1:
        raise ValueError(f"expected exactly one .sumocfg file in {directory}")
    return configs[0]


def config_inputs(config: Path, option: str) -> list[Path]:
    """Read the files of an input option of a SUMO config, such as ``net-file``.

    Returns:
        Absolute paths of the files, or an empty list if the config does not have the option.
    """
    element = ET.parse(config).getroot().find(f"input/{option}")
    if element is None:
        return []
    names = [name.strip() for name in element.attrib["value"].split(",") if name.strip()]
    return [(config.parent / name).resolve() for name in names]


def controllers_dir(net_file: Path) -> Path:
    """The directory of the controllers made for a network."""
    return Path(net_file).resolve().parent / CONTROLLERS_DIR_NAME


def available_controllers(net_file: Path) -> list[str]:
    """Names of all controllers of a network: ``network``, ``random`` and the generated ones."""
    directory = controllers_dir(net_file)
    made = (
        sorted(path.name for path in directory.iterdir() if path.is_dir())
        if directory.is_dir()
        else []
    )
    return [*RESERVED_CONTROLLERS, *made]


def new_controller_dir(net_file: Path, name: str) -> Path:
    """Create an empty directory for a controller, replacing an earlier one of that name.

    Args:
        net_file: Network the controller is made for.
        name: Name of the controller, such as ``fixed-x12`` or ``dqn-x12``.

    Returns:
        The empty directory.

    Raises:
        ValueError: If the name is taken by ``network`` or ``random``, or is not a plain
            name of letters, digits, ``.``, ``_`` and ``-``.
    """
    if name in RESERVED_CONTROLLERS:
        raise ValueError(f"the controller name {name!r} is reserved")
    if not _CONTROLLER_NAME.fullmatch(name):
        raise ValueError(f"a controller name has only letters, digits, '.', '_' and '-': {name!r}")
    directory = controllers_dir(net_file) / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory
