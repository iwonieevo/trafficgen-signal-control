"""Choosing a controller and the traffic of a simulation, without SUMO."""

import sys

import pytest

from trafficgen.control import find_controller, find_traffic, replay


@pytest.fixture
def grid(scenario_copy):
    """A copy of the grid, with tuned programs and an agent in its controllers."""
    scenario = scenario_copy("grid-2x2")
    programs = scenario / "controllers" / "fixed-x12"
    programs.mkdir(parents=True)
    (programs / "programs.add.xml").write_text("<additional/>")
    agent = scenario / "controllers" / "dqn-x12"
    agent.mkdir()
    (agent / "model.zip").write_bytes(b"model")
    return scenario


@pytest.mark.parametrize("name", ["network", "random"])
def test_baselines_need_no_files(grid, name):
    controller = find_controller(name, grid / "grid.net.xml")
    assert (controller.name, controller.kind, controller.path) == (name, name, None)


def test_tuned_programs_are_found_by_name(grid):
    controller = find_controller("fixed-x12", grid / "grid.net.xml")
    assert controller.kind == "program"
    assert controller.path == grid / "controllers" / "fixed-x12" / "programs.add.xml"
    assert controller.checksum is not None and len(controller.checksum) == 64


def test_agent_is_found_by_name(grid):
    controller = find_controller("dqn-x12", grid / "grid.net.xml")
    assert (controller.kind, controller.path) == ("agent", grid / "controllers" / "dqn-x12")


def test_unknown_controller_lists_the_available_ones(grid):
    with pytest.raises(ValueError, match="Available: network, random, dqn-x12, fixed-x12"):
        find_controller("nope", grid / "grid.net.xml")


def test_traffic_is_a_run_or_a_scenario(tmp_path):
    config, run_dir = find_traffic("grid-2x2")
    assert config.name == "grid.sumocfg"
    assert run_dir is None
    with pytest.raises(ValueError, match="not a run"):
        find_traffic(tmp_path)
    with pytest.raises(ValueError, match="unknown scenario"):
        find_traffic("no-such-scenario")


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
def test_script_needs_traffic_or_a_replay(load_script, monkeypatch, arguments):
    script = load_script("simulate")
    monkeypatch.setattr(sys, "argv", ["simulate.py", *arguments])
    with pytest.raises(SystemExit) as raised:
        script.main()
    assert raised.value.code == 2
