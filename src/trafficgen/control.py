"""Simulate traffic with a chosen traffic light controller, and replay stored simulations.

A run of the traffic generator holds the demand: every vehicle with its departure time
and route, the same for every controller. A simulation adds the outcome of one controller
with one SUMO seed and is stored inside the run, so one run can hold the simulations of
many controllers:

    runs/<run>/sim/<controller>-seed<seed>/
        tripinfo.xml       trips SUMO wrote for every vehicle
        simulation.json    controller, seed, episode length and measures

The demo demand of a scenario can be simulated too, for a first look. Nothing is stored
then, since it has no run to store into.

Controllers are chosen by name, never fitted here. Tuned programs and trained agents are
made beforehand by ``scripts/tune_fixed_time.py`` and ``scripts/train_agent.py`` into the
``controllers/`` directory of the scenario (see ``trafficgen.scenarios``):

- ``network``: the programs in the network file, or no traffic lights if it has none.
- ``random``: a random green phase at every decision, seeded with the SUMO seed.
- ``<name>`` of tuned programs: ``controllers/<name>/programs.add.xml``.
- ``<name>`` of a trained agent: ``controllers/<name>/model.zip``. The agent runs with the
  environment settings it was trained with.

On a network with traffic lights every controller runs in the signal control environment
of ``trafficgen.rl``, so the measures are the same as those of
``scripts/evaluate_agents.py``. A network without traffic lights runs in plain SUMO with
the same SUMO options, until every vehicle has arrived. A simulation is deterministic for
its traffic, controller and seed, so a replay reruns it, for example in sumo-gui, and
checks that the measures come out the same.
"""

import hashlib
import json
import logging
import math
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trafficgen.rl.env import (
    EnvSettings,
    count_traffic_lights,
    last_departure,
    make_env,
    scenario_files,
)
from trafficgen.rl.evaluation import Policy, read_tripinfo, run_episode
from trafficgen.scenarios import (
    RESERVED_CONTROLLERS,
    available_controllers,
    config_inputs,
    controllers_dir,
    find_config,
    short_path,
    traffic_name,
)
from trafficgen.simulation.tools import find_sumo_program
from trafficgen.timeutils import format_duration

logger = logging.getLogger(__name__)

DEFAULT_SEED = 1000
DEFAULT_GUI_DELAY_MS = 50
SIMULATION_FILE = "simulation.json"
PROGRAMS_FILE = "programs.add.xml"
MODEL_FILE = "model.zip"

# Settings that belong to an agent. The rest of EnvSettings describes the episode.
AGENT_SETTINGS = ("delta_time", "yellow_time", "min_green", "max_green", "reward")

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
class Controller:
    """A controller of the traffic lights, resolved for one network.

    Attributes:
        name: Name of the controller, used in the directory of a simulation.
        kind: ``network``, ``random``, ``program`` or ``agent``.
        path: ``programs.add.xml`` of tuned programs, or the directory of an agent.
        checksum: SHA-256 of ``programs.add.xml`` or ``model.zip``, so a replay notices
            when the controller has changed since.
    """

    name: str
    kind: str
    path: Path | None = None
    checksum: str | None = None


@dataclass(frozen=True)
class Simulation:
    """A simulation and where it is stored.

    Attributes:
        sim_dir: Directory of the simulation in its run, or None for the demo demand of a
            scenario, which is not stored.
        record: What was simulated and its measures, as in ``simulation.json``.
    """

    sim_dir: Path | None
    record: dict[str, Any]


@dataclass(frozen=True)
class Replay:
    """The outcome of a replay.

    Attributes:
        record: The stored record of the simulation.
        measures: The measures of the replay.
        changed: Controller files that changed since the simulation.
        differences: Measures that came out different from the stored ones.
    """

    record: dict[str, Any]
    measures: dict[str, float]
    changed: list[str]
    differences: list[str]


def find_controller(name: str, net_file: Path) -> Controller:
    """Resolve the name of a controller for a network.

    Args:
        name: ``network``, ``random``, or the name of a directory in ``controllers/`` of
            the scenario of the network.
        net_file: Network of the traffic.

    Returns:
        The controller.

    Raises:
        ValueError: If the network has no such controller.
    """
    if name in RESERVED_CONTROLLERS:
        return Controller(name, name)
    directory = controllers_dir(net_file) / name
    if (directory / PROGRAMS_FILE).is_file():
        return Controller(
            name, "program", directory / PROGRAMS_FILE, _checksum(directory / PROGRAMS_FILE)
        )
    if (directory / MODEL_FILE).is_file():
        return Controller(name, "agent", directory, _checksum(directory / MODEL_FILE))
    available = ", ".join(available_controllers(net_file))
    raise ValueError(f"unknown controller {name!r} for {net_file.name}. Available: {available}")


def describe_controller(controller: Controller) -> str:
    """Describe a controller in a few words for messages, from its ``tuning.json`` or
    ``training.json`` when it has one."""
    if controller.kind == "network":
        return "the signal programs of the network"
    if controller.kind == "random":
        return "a random green phase at every decision"
    assert controller.path is not None
    if controller.kind == "program":
        info = _read_json(controller.path.parent / "tuning.json")
        text = "tuned fixed-time programs"
        if "cycle_s" in info:
            text += f", cycle {info['cycle_s']} s"
        if "run" in info:
            text += f", tuned on {Path(info['run']).name}"
        return text
    info = _read_json(controller.path / "training.json")
    text = f"{info.get('algorithm', 'trained')} agent"
    if "total_timesteps" in info:
        text += f", trained for {info['total_timesteps']} decisions"
    names = sorted({traffic_name(route) for route in info.get("route_files", [])})
    if names:
        more = f" and {len(names) - 3} more" if len(names) > 3 else ""
        text += " on " + ", ".join(names[:3]) + more
    return text


def controller_settings(
    controller: Controller, gui: bool = False
) -> tuple[EnvSettings, Policy | None, list[str] | None]:
    """The environment settings and policy that run a controller.

    Args:
        controller: The controller.
        gui: Show the simulation in sumo-gui.

    Returns:
        The settings, the policy (None for fixed-time programs, which ignore it, and for
        ``random``), and the traffic lights an agent was trained for (None otherwise).
    """
    if controller.kind == "network":
        return EnvSettings(gui=gui, fixed_time=True), None, None
    if controller.kind == "program":
        assert controller.path is not None
        return (
            EnvSettings(gui=gui, fixed_time=True, additional_files=(controller.path,)),
            None,
            None,
        )
    if controller.kind == "agent":
        assert controller.path is not None
        logger.info(f"loading the agent {controller.name}, PyTorch takes a few seconds")
        from trafficgen.rl.training import load_agent  # PyTorch takes a few seconds to load.

        _, policy = load_agent(controller.path)
        info = _read_json(controller.path / "training.json")
        trained = info.get("env_settings", {})
        own = {key: trained[key] for key in AGENT_SETTINGS if key in trained}
        return EnvSettings(gui=gui, **own), policy, info.get("traffic_lights")
    return EnvSettings(gui=gui), None, None


def find_traffic(traffic: str | Path) -> tuple[Path, Path | None]:
    """Find the SUMO config of the traffic to simulate.

    Args:
        traffic: Directory of a run of the traffic generator, or the name of a scenario
            for its demo demand.

    Returns:
        The SUMO config, and the run directory, or None for a scenario.

    Raises:
        ValueError: If the traffic is neither.
    """
    path = Path(traffic)
    config = path / "sumo" / "run.sumocfg"
    if config.is_file():
        return config, path.resolve()
    if path.is_dir():
        raise ValueError(f"not a run of the traffic generator, {config} is missing")
    return find_config(str(traffic)), None


def simulate(
    traffic: str | Path,
    controller: str = "network",
    seed: int = DEFAULT_SEED,
    gui: bool = False,
    delay_ms: int = DEFAULT_GUI_DELAY_MS,
) -> Simulation:
    """Simulate traffic with a controller. A run stores the outcome, a scenario does not.

    An earlier simulation of the run with the same controller and seed is replaced.

    Args:
        traffic: Directory of a run of the traffic generator, or the name of a scenario.
        controller: See ``find_controller``.
        seed: SUMO seed. It also seeds ``random``.
        gui: Show the simulation in sumo-gui.
        delay_ms: Milliseconds per simulated second in sumo-gui.

    Returns:
        The simulation.
    """
    config, run_dir = find_traffic(traffic)
    resolved = find_controller(controller, _network(config))
    record: dict[str, Any] = {
        "run": None,
        "controller": {"name": resolved.name, "kind": resolved.kind, "checksum": resolved.checksum},
        "seed": seed,
    }
    if run_dir is None:
        with tempfile.TemporaryDirectory() as directory:
            outcome = _run(config, resolved, seed, gui, delay_ms, Path(directory) / "tripinfo.xml")
        return Simulation(None, {**record, **outcome})

    sim_dir = run_dir / "sim" / f"{resolved.name}-seed{seed}"
    sim_dir.mkdir(parents=True, exist_ok=True)
    outcome = _run(config, resolved, seed, gui, delay_ms, sim_dir / "tripinfo.xml")
    record = {**record, "run": "../..", **outcome}
    (sim_dir / SIMULATION_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return Simulation(sim_dir, record)


def replay(sim_dir: Path, gui: bool = False, delay_ms: int = DEFAULT_GUI_DELAY_MS) -> Replay:
    """Run a stored simulation again and compare its measures. Nothing is written.

    Args:
        sim_dir: Directory of a simulation, with ``simulation.json``.
        gui: Show the simulation in sumo-gui.
        delay_ms: Milliseconds per simulated second in sumo-gui.

    Returns:
        The replay, with what changed and differs since the simulation.

    Raises:
        ValueError: If the directory has no simulation, or its run or controller is gone.
    """
    sim_dir = Path(sim_dir).resolve()
    record_file = sim_dir / SIMULATION_FILE
    if not record_file.is_file():
        raise ValueError(f"not a simulation, {record_file} is missing")
    logger.info(f"replaying {short_path(sim_dir)}")
    record = json.loads(record_file.read_text())
    config, _ = find_traffic((sim_dir / record["run"]).resolve())

    stored = record["controller"]
    controller = find_controller(stored["name"], _network(config))
    if controller.kind != stored["kind"]:
        raise ValueError(
            f"{stored['name']} was a {stored['kind']} controller, now a {controller.kind}"
        )
    changed = [str(controller.path)] if controller.checksum != stored["checksum"] else []

    with tempfile.TemporaryDirectory() as directory:
        tripinfo = Path(directory) / "tripinfo.xml"
        measures = _run(config, controller, record["seed"], gui, delay_ms, tripinfo)["measures"]

    differences = []
    for key, expected in record["measures"].items():
        value = measures.get(key)
        if value is None or expected is None:
            same = value is expected
        else:
            same = math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9)
        if not same:
            differences.append(f"{key}: stored {expected}, replay {value}")
    return Replay(record, measures, changed, differences)


def _run(
    config: Path, controller: Controller, seed: int, gui: bool, delay_ms: int, tripinfo: Path
) -> dict[str, Any]:
    """Run one simulation and return its length, settings and measures, as stored."""
    where = f"in sumo-gui, {delay_ms} ms per simulated second" if gui else "headless"
    logger.info(
        f"simulating {traffic_name(config)} with {controller.name} "
        f"({describe_controller(controller)}), seed {seed}, {where}"
    )
    started = time.perf_counter()
    outcome = _run_controller(config, controller, seed, gui, delay_ms, tripinfo)
    logger.info(f"simulated in {format_duration(time.perf_counter() - started)}")
    return outcome


def _run_controller(
    config: Path, controller: Controller, seed: int, gui: bool, delay_ms: int, tripinfo: Path
) -> dict[str, Any]:
    net_file = _network(config)
    if count_traffic_lights(net_file) == 0:
        if controller.kind != "network":
            raise ValueError(f"{net_file.name} has no traffic lights, only 'network' can run it")
        measures = _run_plain(config, seed, gui, delay_ms, tripinfo)
        return {"seconds": None, "env_settings": None, "measures": _json_measures(measures)}

    files = scenario_files(config)
    settings, policy, lights = controller_settings(controller, gui)
    env = make_env(files, settings, additional_sumo_cmd=f"--delay {delay_ms}" if gui else None)
    try:
        if lights is not None and lights != list(env.ts_ids):
            raise ValueError(
                f"agent {controller.name} was trained for the traffic lights {lights}, "
                f"the network has {list(env.ts_ids)}"
            )
        measures = run_episode(env, policy, seed, tripinfo=tripinfo)
    finally:
        env.close()
    return {
        "seconds": last_departure(files.route_file),
        # The program file is the controller; the GUI does not change the outcome.
        "env_settings": {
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


def _network(config: Path) -> Path:
    networks = config_inputs(config, "net-file")
    if len(networks) != 1:
        raise ValueError(f"{config} must name exactly one net-file")
    return networks[0]


def _json_measures(measures: dict[str, float]) -> dict[str, float | None]:
    return {key: None if math.isnan(value) else value for key, value in measures.items()}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.is_file() else {}


def _checksum(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
