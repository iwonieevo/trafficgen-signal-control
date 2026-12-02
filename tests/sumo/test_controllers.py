"""Tuned fixed-time programs in the real SUMO simulator: tuning, phases and activation."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from trafficgen import find_sumo_program, generate_traffic

REPO_ROOT = Path(__file__).parents[2]
JUNCTIONS = ("A0", "A1", "B0", "B1")
MIN_YELLOW_S = 3.0
START, END = "2024-03-04T06:00", "2024-03-04T08:00"


def run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run a script of the repository."""
    command = [sys.executable, str(REPO_ROOT / "scripts" / f"{name}.py"), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=False)


@pytest.fixture
def grid_run_dir(tmp_path, grid_config_path) -> Path:
    """Two hours of generated traffic on a copy of the grid, with synthetic counts."""
    run = generate_traffic(grid_config_path, START, END, tmp_path / "run", seed=3, scale=8.0)
    return run.output_dir


@pytest.fixture
def tuned(tmp_path, grid_run_dir) -> Path:
    """Programs tuned for the run, in the controllers of the copy of the grid."""
    result = run_script("tune_fixed_time", str(grid_run_dir), "--name", "tuned")
    assert result.returncode == 0, result.stderr
    return tmp_path / "grid-2x2" / "controllers" / "tuned" / "programs.add.xml"


def test_tuned_programs_keep_the_phases_of_the_network(tmp_path, tuned):
    network = ET.parse(tmp_path / "grid-2x2" / "grid.net.xml").getroot()
    states_in_network = {
        program.attrib["id"]: [phase.attrib["state"] for phase in program.iter("phase")]
        for program in network.iter("tlLogic")
    }
    programs = ET.parse(tuned).getroot().findall("tlLogic")
    assert sorted(program.attrib["id"] for program in programs) == sorted(JUNCTIONS)

    cycles = set()
    for program in programs:
        junction = program.attrib["id"]
        # SUMO activates a program with a new id, which is the name of the controller.
        assert program.attrib["programID"] == "tuned"
        phases = program.findall("phase")
        # The green phases are the actions of an RL agent, and the network has yellow after
        # every green, so only the durations may differ.
        assert [phase.attrib["state"] for phase in phases] == states_in_network[junction]
        for phase in phases:
            if "y" in phase.attrib["state"]:
                assert float(phase.attrib["duration"]) >= MIN_YELLOW_S, junction
        cycle = sum(float(phase.attrib["duration"]) for phase in phases)
        assert 0 <= float(program.attrib["offset"]) < cycle, junction
        cycles.add(cycle)
    # Offsets only keep the junctions in step if all of them have the same cycle.
    assert len(cycles) == 1
    # The junctions next to the busy one start later, so its vehicles arrive on green.
    assert any(float(program.attrib["offset"]) > 0 for program in programs)

    info = json.loads((tuned.parent / "tuning.json").read_text())
    assert info["cycle_s"] == next(iter(cycles))


def test_tuned_programs_are_active_and_run_without_teleports(tmp_path, grid_run_dir, tuned):
    saved = {junction: tmp_path / f"{junction}.xml" for junction in JUNCTIONS}
    events = tmp_path / "save.add.xml"
    events.write_text(
        "<additional>"
        + "".join(
            f'<timedEvent type="SaveTLSProgram" source="{junction}" dest="{path.as_posix()}"/>'
            for junction, path in saved.items()
        )
        + "</additional>"
    )
    statistics = tmp_path / "statistics.xml"
    command = [
        find_sumo_program("sumo"),
        "-c", str(grid_run_dir / "sumo" / "run.sumocfg"),
        "--additional-files", f"{tuned},{events}",
        "--statistic-output", str(statistics),
        "--no-step-log",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

    for junction, path in saved.items():
        programs = {logic.attrib["programID"] for logic in ET.parse(path).getroot().iter("tlLogic")}
        assert programs == {"tuned"}, junction
    assert ET.parse(statistics).getroot().find("teleports").get("total") == "0"  # pyright: ignore[reportOptionalMemberAccess]


def test_run_is_simulated_with_the_tuned_programs(grid_run_dir, tuned):
    result = run_script("simulate", str(grid_run_dir), "--controller", "tuned")
    assert result.returncode == 0, result.stderr
    record = json.loads((grid_run_dir / "sim" / "tuned-seed1000" / "simulation.json").read_text())
    assert record["controller"]["kind"] == "program"
