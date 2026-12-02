"""Choosing a controller and checking the inputs of a simulation, without SUMO."""

import sys
from pathlib import Path

import pytest

from trafficgen.control import find_controller, replay, run_config

SCENARIOS_DIR = Path(__file__).parents[2] / "scenarios"
GRID_NET = SCENARIOS_DIR / "grid-2x2" / "grid.net.xml"


@pytest.mark.parametrize("name", ["network", "random"])
def test_baselines_need_no_files(name):
    controller = find_controller(name, GRID_NET)
    assert (controller.name, controller.kind, controller.path) == (name, name, None)


def test_program_is_found_next_to_the_network():
    controller = find_controller("fixed-x12", GRID_NET)
    assert controller.kind == "program"
    assert controller.path == (SCENARIOS_DIR / "grid-2x2" / "tls.fixed-x12.add.xml").resolve()
    assert controller.checksum is not None and len(controller.checksum) == 64


def test_agent_is_a_directory_with_a_model(tmp_path):
    agent = tmp_path / "dqn-x12"
    agent.mkdir()
    (agent / "model.zip").write_bytes(b"model")
    controller = find_controller(str(agent), GRID_NET)
    assert (controller.name, controller.kind, controller.path) == ("dqn-x12", "agent", agent)


def test_unknown_controller_lists_the_programs(tmp_path):
    with pytest.raises(ValueError, match="fixed-x1, fixed-x12"):
        find_controller(str(tmp_path / "missing"), GRID_NET)


def test_directory_without_sumo_input_is_not_a_run(tmp_path):
    with pytest.raises(ValueError, match="not a run"):
        run_config(tmp_path)


def test_replay_needs_a_stored_simulation(tmp_path):
    with pytest.raises(ValueError, match="not a simulation"):
        replay(tmp_path)


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["run", "--replay", "sim"],
        ["--replay", "sim", "--controller", "random"],
        ["--replay", "sim", "--seed", "1"],
    ],
)
def test_script_needs_a_run_or_a_replay(load_script, monkeypatch, arguments):
    script = load_script("simulate")
    monkeypatch.setattr(sys, "argv", ["simulate.py", *arguments])
    with pytest.raises(SystemExit) as raised:
        script.main()
    assert raised.value.code == 2
