"""Simulate a simulation config with one traffic light controller and one SUMO seed.

The traffic is a simulation config: a SUMO config with a network and a route file, every
vehicle with its departure time and route. The controller is ``network``, ``random`` or a
``controller.json`` (see ``signalcontrol.controllers``). Everything is checked before SUMO
starts: the files of the config, the controller and its file, that the controller was made
for this network, and the output directory.

With an output directory the simulation is stored there::

    simulation.json    every input (absolute paths), the settings and the measures
    tripinfo.xml       the trip of every vehicle as SUMO wrote it

An output directory that already holds a simulation of the same inputs gets the new one
instead; a simulation of other inputs is never overwritten.

A simulation is deterministic for its inputs: the routes are fixed, SUMO is seeded, an agent
always picks its most likely action and ``random`` is seeded with the SUMO seed. ``replay``
runs a stored simulation again exactly as it was, stores nothing, and compares the measures.
``simulation.json`` holds the SHA-256 of the network, the routes and the controller file, so
a replay that comes out different also says which of them changed since.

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
    checksum,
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

# Inputs that must match for a stored simulation to be replaced.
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
class Simulation:
    """A simulation.

    Attributes:
        record: Its inputs, settings and measures, as in ``simulation.json``.
        output_dir: Where it is stored, or None.
    """

    record: dict[str, Any]
    output_dir: Path | None


@dataclass(frozen=True)
class Replay:
    """A stored simulation run again, and how it compares with the stored one.

    Attributes:
        stored: The stored ``simulation.json``.
        record: The record of the replay, stored nowhere.
        changed: Inputs that changed since: ``network``, ``routes``, ``controller`` (its
            programs or model file) or ``settings``.
        differences: Measures that came out different, as ``key: stored x, now y``.
    """

    stored: dict[str, Any]
    record: dict[str, Any]
    changed: list[str]
    differences: list[str]

    @property
    def same(self) -> bool:
        """Whether every measure came out as stored."""
        return not self.differences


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
        "network_sha256": checksum(files.net_file),
        "routes": files.route_file.as_posix(),
        "routes_sha256": checksum(files.route_file),
        "controller": {
            "name": resolved.name,
            "kind": resolved.kind,
            "path": None if resolved.record_file is None else resolved.record_file.as_posix(),
            "checksum": resolved.checksum,
        },
        "seed": seed,
    }
    directory = None if output_dir is None else Path(output_dir).resolve()
    _check_output_dir(directory, inputs)

    with tempfile.TemporaryDirectory() as temporary:
        tripinfo = Path(temporary) / TRIPINFO_FILE
        outcome = _run(files, resolved, settings, policy, seed, gui, delay_ms, tripinfo)
        record = {**inputs, **outcome}
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tripinfo, directory / TRIPINFO_FILE)
            write_record(directory / SIMULATION_FILE, record)
    return Simulation(record, directory)


def replay(
    simulation_dir: str | Path, gui: bool = False, delay_ms: int = DEFAULT_GUI_DELAY_MS
) -> Replay:
    """Run a stored simulation again exactly as it was, and compare its measures.

    The simulation config, the controller and the seed come from its ``simulation.json``.
    Nothing is written.

    Args:
        simulation_dir: Directory of a stored simulation, with ``simulation.json``.
        gui: Show the replay in sumo-gui. The GUI does not change the outcome.
        delay_ms: Milliseconds per simulated second in sumo-gui.

    Returns:
        The replay and its comparison with the stored simulation.

    Raises:
        ValueError: If the directory holds no simulation, or its simulation config or
            controller can no longer be found or no longer fit. Nothing is run then.
    """
    directory = Path(simulation_dir).resolve()
    record_file = directory / SIMULATION_FILE
    if not record_file.is_file():
        raise ValueError(f"no stored simulation in {directory}: {SIMULATION_FILE} is missing")
    stored = read_record(record_file)
    stored_controller = stored.get("controller", {})
    controller = stored_controller.get("path") or stored_controller.get("name")
    if not stored.get("simulation_config") or not controller or "seed" not in stored:
        raise ValueError(f"{record_file} does not name a simulation config, controller and seed")
    record = simulate(stored["simulation_config"], controller, stored["seed"], gui, delay_ms).record

    changed = [
        name
        for name, key in (("network", "network_sha256"), ("routes", "routes_sha256"))
        if key in stored and stored[key] != record[key]
    ]
    if stored_controller.get("checksum") != record["controller"]["checksum"]:
        changed.append("controller")
    if stored.get("settings") != record["settings"]:
        changed.append("settings")
    return Replay(stored, record, changed, _differences(stored, record))


def _check_output_dir(directory: Path | None, inputs: dict[str, Any]) -> None:
    """Check that the output directory is new, empty or holds a simulation of the same inputs.

    Raises:
        ValueError: If the directory is a file, holds other files, or holds a simulation
            of other inputs.
    """
    if directory is None or not directory.exists():
        return
    if not directory.is_dir():
        raise ValueError(f"output directory is a file: {directory}")
    record_file = directory / SIMULATION_FILE
    if not record_file.is_file():
        if any(directory.iterdir()):
            raise ValueError(
                f"output directory {directory} is not empty and holds no {SIMULATION_FILE}: "
                "choose a new or empty directory"
            )
        return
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


def _differences(stored: dict[str, Any], record: dict[str, Any]) -> list[str]:
    """The measures of a simulation that differ from those stored for it."""
    differences = []
    for key, expected in stored.get("measures", {}).items():
        value = record["measures"].get(key)
        if value is None or expected is None:
            same = value is expected
        else:
            same = math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9)
        if not same:
            differences.append(f"{key}: stored {expected}, now {value}")
    return differences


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
