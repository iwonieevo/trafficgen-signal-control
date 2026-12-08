"""Controllers of the traffic lights: built-in ones and those described by a controller.json.

A controller is chosen with ``network``, ``random`` or the path of a ``controller.json``:

- ``network``: the signal programs stored in the network file, as netgenerate or netedit
  wrote them. On a network without traffic lights the vehicles simply drive.
- ``random``: a random next green phase for every light at every decision, with the
  default settings of ``EnvSettings``, seeded with the SUMO seed.
- ``controller.json``: a controller made by ``scripts/tune_fixed_time.py`` or
  ``scripts/train_agent.py``, in a directory of its own, whose name is the name of the
  controller::

      controller.json       what the controller is and how it was made
      programs.add.xml      kind "program": fixed-time signal programs
      model.zip             kind "agent": a trained DQN or PPO agent
      monitor.csv           kind "agent": reward and length of every training episode
      progress.csv          kind "agent": waiting time and stopped vehicles per episode

``controller.json`` holds:

- ``kind``: ``program`` or ``agent``. It decides which file is loaded and how.
- ``network`` and ``network_sha256``: the network it was made for. A controller only runs
  on a network with the same SHA-256, so programs and agents never meet a network they do
  not fit. If a network changed in a way that does not matter to a controller, updating
  ``network_sha256`` by hand is a conscious decision to use it anyway.
- ``traffic_lights``: ids of the traffic lights it controls.
- ``agent`` (agents only): ``algorithm`` and the ``env_settings`` it was trained with, which
  it also runs with.
- ``made_by``: how it was made, for the record. Not read when the controller runs.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from signalcontrol.messages import short_path
from signalcontrol.rl.env import EnvSettings
from signalcontrol.rl.evaluation import Policy
from signalcontrol.sumo import (
    SimulationFiles,
    checksum,
    read_record,
    traffic_lights,
    write_record,
)

logger = logging.getLogger(__name__)

CONTROLLER_FILE = "controller.json"
PROGRAMS_FILE = "programs.add.xml"
MODEL_FILE = "model.zip"
BUILT_IN = ("network", "random")
FILE_OF_KIND = {"program": PROGRAMS_FILE, "agent": MODEL_FILE}

# Settings that belong to an agent. The rest of EnvSettings describes the episode.
AGENT_SETTINGS = ("delta_time", "yellow_time", "min_green", "max_green", "reward")


@dataclass(frozen=True)
class Controller:
    """A controller, loaded and checked.

    Attributes:
        name: ``network``, ``random``, or the name of the directory of ``controller.json``.
        kind: ``network``, ``random``, ``program`` or ``agent``.
        record_file: ``controller.json``, or None for a built-in controller.
        file: ``programs.add.xml`` or ``model.zip``, or None for a built-in controller.
        record: Contents of ``controller.json``.
    """

    name: str
    kind: str
    record_file: Path | None = None
    file: Path | None = None
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def checksum(self) -> str | None:
        """SHA-256 of ``programs.add.xml`` or ``model.zip``, None for a built-in one."""
        return None if self.file is None else checksum(self.file)


def load_controller(controller: str | Path) -> Controller:
    """Load a controller and check that it is complete.

    Args:
        controller: ``network``, ``random`` or the path of a ``controller.json``.

    Returns:
        The controller.

    Raises:
        ValueError: If the file is missing or incomplete, or names an unknown kind, or the
            file of its kind is missing.
    """
    if str(controller) in BUILT_IN:
        return Controller(str(controller), str(controller))
    path = Path(controller).resolve()
    if path.is_dir():
        raise ValueError(f"give the controller.json of a controller, not its directory: {path}")
    if not path.is_file():
        raise ValueError(
            f"controller not found: {path}. Give network, random or the path of a "
            "controller.json"
        )
    record = read_record(path)
    kind = record.get("kind")
    if kind not in FILE_OF_KIND:
        raise ValueError(f"{path}: unknown kind {kind!r}, expected one of {list(FILE_OF_KIND)}")
    missing = [key for key in ("network", "network_sha256", "traffic_lights") if key not in record]
    if kind == "agent":
        agent = record.get("agent", {})
        missing += [f"agent.{key}" for key in ("algorithm", "env_settings") if key not in agent]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    file = path.parent / FILE_OF_KIND[kind]
    if not file.is_file():
        raise ValueError(f"{path} is a {kind} controller, but {file.name} is missing next to it")
    return Controller(path.parent.name, kind, path, file, record)


def check_fits(controller: Controller, files: SimulationFiles) -> None:
    """Check that a controller can run the network of a simulation config.

    Raises:
        ValueError: If the network has no traffic lights for a controller that needs them,
            or the network is not the one the controller was made for.
    """
    if not traffic_lights(files.net_file) and controller.kind != "network":
        raise ValueError(
            f"{files.net_file.name} has no traffic lights, only 'network' can run it"
        )
    if controller.record_file is None:
        return
    actual = checksum(files.net_file)
    if actual != controller.record["network_sha256"]:
        raise ValueError(
            f"controller {controller.name} was made for the network "
            f"{short_path(controller.record['network'])}, but {short_path(files.net_file)} "
            f"differs from it (SHA-256 {actual}). If you are sure the controller fits, set "
            f"network_sha256 in {short_path(controller.record_file)} to this value"
        )


def write_controller(
    output_dir: Path,
    kind: str,
    net_file: Path,
    made_by: dict[str, Any],
    agent: dict[str, Any] | None = None,
) -> Path:
    """Write the ``controller.json`` of a controller next to its file.

    Args:
        output_dir: Directory of the controller.
        kind: ``program`` or ``agent``.
        net_file: The network it was made for.
        made_by: How it was made, for the record.
        agent: For an agent, its ``algorithm`` and ``env_settings``.

    Returns:
        The written ``controller.json``.
    """
    record: dict[str, Any] = {
        "kind": kind,
        "network": Path(net_file).resolve().as_posix(),
        "network_sha256": checksum(net_file),
        "traffic_lights": traffic_lights(net_file),
    }
    if agent is not None:
        record["agent"] = agent
    record["made_by"] = made_by
    path = Path(output_dir) / CONTROLLER_FILE
    write_record(path, record)
    return path


def describe_controller(controller: Controller) -> str:
    """Describe a controller in a few words for messages."""
    if controller.kind == "network":
        return "the signal programs of the network"
    if controller.kind == "random":
        return "a random green phase at every decision"
    made_by = controller.record.get("made_by", {})
    if controller.kind == "program":
        text = "tuned fixed-time programs"
        if "cycle_s" in made_by:
            text += f", cycle {made_by['cycle_s']} s"
        return text
    text = f"{controller.record['agent']['algorithm']} agent"
    if "total_timesteps" in made_by:
        text += f", trained for {made_by['total_timesteps']} decisions"
    configs = made_by.get("simulation_configs", [])
    if configs:
        names = [Path(path).parent.name for path in configs]
        more = f" and {len(names) - 3} more" if len(names) > 3 else ""
        text += " on " + ", ".join(names[:3]) + more
    return text


def controller_settings(
    controller: Controller, gui: bool = False
) -> tuple[EnvSettings, Policy | None]:
    """The environment settings and policy that run a controller.

    Args:
        controller: The controller.
        gui: Show the simulation in sumo-gui.

    Returns:
        The settings, and the policy: None for fixed-time programs, which ignore it, and
        for ``random``.
    """
    if controller.kind == "network":
        return EnvSettings(gui=gui, fixed_time=True), None
    if controller.kind == "program":
        assert controller.file is not None
        return EnvSettings(gui=gui, fixed_time=True, additional_files=(controller.file,)), None
    if controller.kind == "agent":
        assert controller.file is not None
        logger.info(f"loading the agent {controller.name}, PyTorch takes a few seconds")
        from signalcontrol.rl.training import load_agent  # PyTorch takes a few seconds to load.

        agent = controller.record["agent"]
        _, policy = load_agent(controller.file, agent["algorithm"])
        trained = agent["env_settings"]
        own = {key: trained[key] for key in AGENT_SETTINGS if key in trained}
        return EnvSettings(gui=gui, **own), policy
    return EnvSettings(gui=gui), None
