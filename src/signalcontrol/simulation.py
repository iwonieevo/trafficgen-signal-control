"""Simulate a simulation config with one traffic light controller and one SUMO seed.

The traffic is a simulation config: a SUMO config with a network and a route file, every
vehicle with its departure time and route. The controller is ``network``, ``random`` or a
``controller.json`` (see ``signalcontrol.controllers``). Everything is checked before SUMO
starts: the files of the config, the controller and its file, that the controller was made
for this network, and the output directory.

With an output directory the simulation is stored there::

    simulation.json    every input (absolute paths), the settings and the measures
    tripinfo.xml       the trip of every vehicle as SUMO wrote it

A simulation is deterministic for its inputs: the routes are fixed, SUMO is seeded, an agent
always picks its most likely action and ``random`` is seeded with the SUMO seed. So when the
output directory already holds a simulation of the same inputs, the new one is compared with
it, which shows whether it came out the same or what changed, and then replaces it. A
directory with a simulation of other inputs is never overwritten.

On a network with traffic lights every controller runs in the signal control environment of
``signalcontrol.rl`` until the last departure; vehicles still on the way then are counted as
``unfinished``. A network without traffic lights runs in plain SUMO with the same SUMO
options, until every vehicle has arrived.
"""

import logging
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from signalcontrol.controllers import (
    Controller,
    check_fits,
    controller_settings,
    describe_controller,
    load_controller,
)
from signalcontrol.messages import format_duration
from signalcontrol.rl.env import EnvSettings, make_env
from signalcontrol.rl.evaluation import Policy, read_tripinfo, run_episode
from signalcontrol.sumo import (
    SimulationFiles,
    find_sumo_program,
    last_departure,
    read_record,
    read_simulation_config,
    traffic_lights,
    write_record,
)

logger = logging.getLogger(__name__)

DEFAULT_SEED = 1000
DEFAULT_GUI_DELAY_MS = 50
SIMULATION_FILE = "simulation.json"
TRIPINFO_FILE = "tripinfo.xml"

# Inputs that must match for a stored simulation to be compared and replaced.
SAME_INPUTS = ("simulation_config", "seed")
SAME_CONTROLLER = ("name", "kind", "path")

# The options sumo-rl starts SUMO with, so that plain SUMO runs measure the same way:
# vehicles wait to enter as long as needed, nothing is teleported.
PLAIN_SUMO_OPTIONS = (
    "--max-depart-delay", "-1",
    "--waiting-time-memory", "1000",
    "--time-to-teleport", "-1",
    "--no-warnings",
    "--no-step-log",
)  # fmt: skip


@dataclass(frozen=True)
class Comparison:
    """How a simulation compares with the one stored before it.

    Attributes:
        controller_changed: ``programs.add.xml`` or ``model.zip`` changed since.
        differences: Measures that came out different.
    """

    controller_changed: bool
    differences: list[str]


@dataclass(frozen=True)
class Simulation:
    """A simulation.

    Attributes:
        record: Its inputs, settings and measures, as in ``simulation.json``.
        output_dir: Where it is stored, or None.
        comparison: The comparison with the simulation stored there before, or None.
    """

    record: dict[str, Any]
    output_dir: Path | None
    comparison: Comparison | None


def simulate(
    simulation_config: str | Path,
    controller: str | Path = "network",
    seed: int = DEFAULT_SEED,
    gui: bool = False,
    delay_ms: int = DEFAULT_GUI_DELAY_MS,
    output_dir: str | Path | None = None,
) -> Simulation:
    """Simulate a simulation config with a controller.

    Args:
        simulation_config: A ``.sumocfg`` file with one network and one route file.
        controller: ``network``, ``random`` or the path of a ``controller.json``.
        seed: SUMO seed. It also seeds ``random``.
        gui: Show the simulation in sumo-gui.
        delay_ms: Milliseconds per simulated second in sumo-gui.
        output_dir: Directory to store the simulation in, or None to store nothing.

    Returns:
        The simulation.

    Raises:
        ValueError: If an input does not fit, see the module docstring. Nothing is run then.
    """
    files = read_simulation_config(simulation_config)
    resolved = load_controller(controller)
    check_fits(resolved, files)
    lights = bool(traffic_lights(files.net_file))
    settings, policy = controller_settings(resolved, gui) if lights else (None, None)
    inputs: dict[str, Any] = {
        "simulation_config": files.config_file.as_posix(),
        "network": files.net_file.as_posix(),
        "routes": files.route_file.as_posix(),
        "controller": {
            "name": resolved.name,
            "kind": resolved.kind,
            "path": None if resolved.record_file is None else resolved.record_file.as_posix(),
            "checksum": resolved.checksum,
        },
        "seed": seed,
    }
    directory = None if output_dir is None else Path(output_dir).resolve()
    stored = _stored_simulation(directory, inputs)

    with tempfile.TemporaryDirectory() as temporary:
        tripinfo = Path(temporary) / TRIPINFO_FILE
        outcome = _run(files, resolved, settings, policy, seed, gui, delay_ms, tripinfo)
        record = {**inputs, **outcome}
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tripinfo, directory / TRIPINFO_FILE)
            write_record(directory / SIMULATION_FILE, record)
    comparison = None if stored is None else _compare(stored, record)
    return Simulation(record, directory, comparison)


def _stored_simulation(directory: Path | None, inputs: dict[str, Any]) -> dict[str, Any] | None:
    """Check the output directory and return the simulation stored there, if any.

    Raises:
        ValueError: If the directory is a file, holds other files, or holds a simulation
            of other inputs.
    """
    if directory is None or not directory.exists():
        return None
    if not directory.is_dir():
        raise ValueError(f"output directory is a file: {directory}")
    record_file = directory / SIMULATION_FILE
    if not record_file.is_file():
        if any(directory.iterdir()):
            raise ValueError(
                f"output directory {directory} is not empty and holds no {SIMULATION_FILE}: "
                "choose a new or empty directory"
            )
        return None
    stored = read_record(record_file)
    different = [key for key in SAME_INPUTS if stored.get(key) != inputs[key]]
    stored_controller = stored.get("controller", {})
    different += [
        f"controller {key}"
        for key in SAME_CONTROLLER
        if stored_controller.get(key) != inputs["controller"][key]
    ]
    if different:
        raise ValueError(
            f"{directory} holds a simulation of other inputs ({', '.join(different)}): "
            "choose another output directory"
        )
    return stored


def _compare(stored: dict[str, Any], record: dict[str, Any]) -> Comparison:
    """Compare the measures of a simulation with those stored for the same inputs."""
    changed = stored["controller"].get("checksum") != record["controller"]["checksum"]
    differences = []
    for key, expected in stored.get("measures", {}).items():
        value = record["measures"].get(key)
        if value is None or expected is None:
            same = value is expected
        else:
            same = math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9)
        if not same:
            differences.append(f"{key}: stored {expected}, now {value}")
    return Comparison(changed, differences)


def _run(
    files: SimulationFiles,
    controller: Controller,
    settings: EnvSettings | None,
    policy: Policy | None,
    seed: int,
    gui: bool,
    delay_ms: int,
    tripinfo: Path,
) -> dict[str, Any]:
    """Run one simulation and return its length, settings and measures, as stored."""
    where = f"in sumo-gui, {delay_ms} ms per simulated second" if gui else "headless"
    logger.info(
        f"simulating {files.name} with {controller.name} "
        f"({describe_controller(controller)}), seed {seed}, {where}"
    )
    started = time.perf_counter()
    if settings is None:
        measures = _run_plain(files.config_file, seed, gui, delay_ms, tripinfo)
        outcome = {"seconds": None, "settings": None, "measures": _json_measures(measures)}
    else:
        outcome = _run_in_env(files, settings, policy, seed, gui, delay_ms, tripinfo)
    logger.info(f"simulated in {format_duration(time.perf_counter() - started)}")
    return outcome


def _run_in_env(
    files: SimulationFiles,
    settings: EnvSettings,
    policy: Policy | None,
    seed: int,
    gui: bool,
    delay_ms: int,
    tripinfo: Path,
) -> dict[str, Any]:
    env = make_env(files, settings, additional_sumo_cmd=f"--delay {delay_ms}" if gui else None)
    try:
        measures = run_episode(env, policy, seed, tripinfo=tripinfo)
    finally:
        env.close()
    return {
        "seconds": last_departure(files.route_file),
        # The program file is the controller; the GUI does not change the outcome.
        "settings": {
            key: value
            for key, value in asdict(settings).items()
            if key not in ("gui", "additional_files")
        },
        "measures": _json_measures(measures),
    }


def _run_plain(
    config: Path, seed: int, gui: bool, delay_ms: int, tripinfo: Path
) -> dict[str, float]:
    """Run a config in plain SUMO until every vehicle has arrived, and measure the trips."""
    command = [
        find_sumo_program("sumo-gui" if gui else "sumo"),
        "-c", str(config),
        "--seed", str(seed),
        "--tripinfo-output", str(tripinfo),
        "--tripinfo-output.write-unfinished",
        *PLAIN_SUMO_OPTIONS,
    ]  # fmt: skip
    if gui:
        command += ["--start", "--quit-on-end", "--delay", str(delay_ms)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ValueError(f"SUMO failed on {config}:\n{result.stderr}")
    return read_tripinfo(tripinfo)


def _json_measures(measures: dict[str, float]) -> dict[str, float | None]:
    return {key: None if math.isnan(value) else value for key, value in measures.items()}
