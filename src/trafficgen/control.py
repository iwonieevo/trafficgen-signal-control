"""Simulate a run of the traffic generator with a chosen traffic light controller.

A run holds the demand: every vehicle with its departure time and route, the same for
every controller. A simulation adds the outcome of one controller with one SUMO seed and
is stored inside the run, so one run can hold the simulations of many controllers:

    runs/<run>/sim/<controller>-seed<seed>/
        tripinfo.xml       trips SUMO wrote for every vehicle
        simulation.json    controller, seed, episode length and measures

Controllers are chosen, never fitted here: tuned programs and trained agents are made
beforehand by ``scripts/tune_fixed_time.py`` and ``scripts/train_agent.py``.

- ``network``: the programs in the network file.
- ``random``: a random green phase at every decision, seeded with the SUMO seed.
- ``<name>``: the programs in ``tls.<name>.add.xml`` next to the network, such as
  ``fixed-x12``.
- the directory of a trained agent, with ``model.zip`` and ``training.json``. The agent
  runs with the environment settings it was trained with.

Every controller runs in the signal control environment of ``trafficgen.rl``, so the
measures are the same as those of ``scripts/evaluate_agents.py``. A simulation is
deterministic for its run, controller and seed, so a replay reruns it, for example in
SUMO-GUI, and checks that the measures come out the same.
"""

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trafficgen.rl.env import EnvSettings, last_departure, make_env, scenario_files
from trafficgen.rl.evaluation import Policy, run_episode

BASELINES = ("network", "random")
DEFAULT_SEED = 1000
DEFAULT_GUI_DELAY_MS = 50
SIMULATION_FILE = "simulation.json"

# Settings that belong to an agent. The rest of EnvSettings describes the episode.
AGENT_SETTINGS = ("delta_time", "yellow_time", "min_green", "max_green", "reward")


@dataclass(frozen=True)
class Controller:
    """A controller of the traffic lights, resolved for one network.

    Attributes:
        name: Name of the controller, used in the directory of a simulation.
        kind: ``network``, ``random``, ``program`` or ``agent``.
        path: The program file, or the directory of the agent.
        checksum: SHA-256 of the program file or of ``model.zip`` of the agent, so a replay
            notices when the controller has changed since.
    """

    name: str
    kind: str
    path: Path | None = None
    checksum: str | None = None


def find_controller(controller: str, net_file: Path) -> Controller:
    """Resolve the name of a controller for a network.

    Args:
        controller: ``network``, ``random``, the name of a ``tls.<name>.add.xml`` next to
            the network, or the directory of a trained agent.
        net_file: Network of the run.

    Returns:
        The controller.

    Raises:
        ValueError: If the controller is none of these.
    """
    if controller in BASELINES:
        return Controller(controller, controller)
    program = net_file.parent / f"tls.{controller}.add.xml"
    if program.is_file():
        return Controller(controller, "program", program.resolve(), _checksum(program))
    agent = Path(controller)
    if (agent / "model.zip").is_file():
        agent = agent.resolve()
        return Controller(agent.name, "agent", agent, _checksum(agent / "model.zip"))

    programs = sorted(
        path.name.removeprefix("tls.").removesuffix(".add.xml")
        for path in net_file.parent.glob("tls.*.add.xml")
    )
    raise ValueError(
        f"unknown controller {controller!r}: not {', '.join(BASELINES)}, not a program of "
        f"{net_file.parent.name} ({', '.join(programs) or 'none'}), and not a directory "
        "with model.zip"
    )


def run_config(run_dir: Path) -> Path:
    """Find the SUMO config of a run.

    Raises:
        ValueError: If the directory is not a run of the traffic generator.
    """
    config = Path(run_dir) / "sumo" / "run.sumocfg"
    if not config.is_file():
        raise ValueError(f"not a run of the traffic generator, {config} is missing")
    return config


def simulate(
    run_dir: Path,
    controller: str = "network",
    seed: int = DEFAULT_SEED,
    gui: bool = False,
    delay_ms: int = DEFAULT_GUI_DELAY_MS,
) -> tuple[Path, dict[str, Any]]:
    """Simulate a run with a controller and store the outcome in the run.

    An earlier simulation with the same controller and seed is replaced.

    Args:
        run_dir: Directory of a run of the traffic generator.
        controller: See ``find_controller``.
        seed: SUMO seed. It also seeds ``random``.
        gui: Show the simulation in SUMO-GUI.
        delay_ms: Milliseconds per simulated second in SUMO-GUI.

    Returns:
        The directory of the simulation, and its record as stored in ``simulation.json``.
    """
    run_dir = Path(run_dir).resolve()
    files = scenario_files(run_config(run_dir))
    resolved = find_controller(controller, files.net_file)
    sim_dir = run_dir / "sim" / f"{resolved.name}-seed{seed}"
    sim_dir.mkdir(parents=True, exist_ok=True)

    measures, settings = _run(run_dir, resolved, seed, gui, delay_ms, sim_dir / "tripinfo.xml")
    record = {
        "run": _relative(run_dir, sim_dir),
        "controller": {
            "name": resolved.name,
            "kind": resolved.kind,
            "path": None if resolved.path is None else _relative(resolved.path, sim_dir),
            "checksum": resolved.checksum,
        },
        "seed": seed,
        "seconds": last_departure(files.route_file),
        # The program file is the path of the controller; the GUI does not change the outcome.
        "env_settings": {
            key: value
            for key, value in asdict(settings).items()
            if key not in ("gui", "additional_files")
        },
        "measures": {key: None if math.isnan(value) else value for key, value in measures.items()},
    }
    (sim_dir / SIMULATION_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return sim_dir, record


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


def replay(sim_dir: Path, gui: bool = False, delay_ms: int = DEFAULT_GUI_DELAY_MS) -> Replay:
    """Run a stored simulation again and compare its measures. Nothing is written.

    Args:
        sim_dir: Directory of a simulation, with ``simulation.json``.
        gui: Show the simulation in SUMO-GUI.
        delay_ms: Milliseconds per simulated second in SUMO-GUI.

    Returns:
        The replay, with what changed and differs since the simulation.

    Raises:
        ValueError: If the directory has no simulation, or its run or controller is gone.
    """
    sim_dir = Path(sim_dir).resolve()
    record_file = sim_dir / SIMULATION_FILE
    if not record_file.is_file():
        raise ValueError(f"not a simulation, {record_file} is missing")
    record = json.loads(record_file.read_text())
    run_dir = (sim_dir / record["run"]).resolve()
    run_config(run_dir)  # The run must still be there.

    stored = record["controller"]
    changed = []
    if stored["kind"] in BASELINES:
        controller = Controller(stored["name"], stored["kind"])
    else:
        path = (sim_dir / stored["path"]).resolve()
        source = path / "model.zip" if stored["kind"] == "agent" else path
        if not source.is_file():
            raise ValueError(f"the controller of this simulation is gone: {source}")
        controller = Controller(stored["name"], stored["kind"], path, _checksum(source))
        if controller.checksum != stored["checksum"]:
            changed.append(str(source))

    with tempfile.TemporaryDirectory() as directory:
        tripinfo = Path(directory) / "tripinfo.xml"
        measures, _ = _run(run_dir, controller, record["seed"], gui, delay_ms, tripinfo)

    differences = []
    for key, expected in record["measures"].items():
        value = measures.get(key, math.nan)
        same = (
            math.isnan(value)
            if expected is None
            else math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9)
        )
        if not same:
            differences.append(f"{key}: stored {expected}, replay {value}")
    return Replay(record, measures, changed, differences)


def _run(
    run_dir: Path,
    controller: Controller,
    seed: int,
    gui: bool,
    delay_ms: int,
    tripinfo: Path,
) -> tuple[dict[str, float], EnvSettings]:
    """Run one episode of a run with a controller and return its measures and settings."""
    files = scenario_files(run_config(run_dir))
    policy: Policy | None = None
    lights: list[str] | None = None
    settings = EnvSettings(gui=gui)
    if controller.kind == "network":
        settings = EnvSettings(gui=gui, fixed_time=True)
    elif controller.kind == "program":
        assert controller.path is not None
        settings = EnvSettings(gui=gui, fixed_time=True, additional_files=(controller.path,))
    elif controller.kind == "agent":
        assert controller.path is not None
        settings, policy, lights = _load_agent(controller.path, gui)

    # Without the step log SUMO prints only warnings, not a line per 100 simulated seconds.
    sumo_cmd = f"--no-step-log --delay {delay_ms}" if gui else "--no-step-log"
    env = make_env(files, settings, additional_sumo_cmd=sumo_cmd)
    try:
        if lights is not None and lights != list(env.ts_ids):
            raise ValueError(
                f"agent {controller.name} was trained for the traffic lights {lights}, "
                f"the network of the run has {list(env.ts_ids)}"
            )
        measures = run_episode(env, policy, seed, tripinfo=tripinfo)
    finally:
        env.close()
    return measures, settings


def _load_agent(path: Path, gui: bool) -> tuple[EnvSettings, Policy, list[str] | None]:
    """Load an agent with the environment settings it was trained with."""
    from trafficgen.rl.training import load_agent  # PyTorch takes a few seconds to load.

    _, policy = load_agent(path)
    info_file = path / "training.json"
    info = json.loads(info_file.read_text()) if info_file.is_file() else {}
    trained = info.get("env_settings", {})
    own = {key: trained[key] for key in AGENT_SETTINGS if key in trained}
    settings = EnvSettings(gui=gui, **own)
    return settings, policy, info.get("traffic_lights")


def _checksum(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _relative(path: Path, start: Path) -> str:
    """A path relative to ``start`` with forward slashes, or absolute on another drive."""
    try:
        return Path(os.path.relpath(path, start)).as_posix()
    except ValueError:  # Windows: a path on another drive has no relative form.
        return Path(path).resolve().as_posix()
