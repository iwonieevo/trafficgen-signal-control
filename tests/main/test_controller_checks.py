"""Tests of controller.json and of the checks of a simulation before SUMO starts."""

import json
from pathlib import Path

import pytest

from signalcontrol.controllers import (
    check_fits,
    describe_controller,
    load_controller,
    write_controller,
)
from signalcontrol.simulation import simulate
from signalcontrol.sumo import checksum, read_simulation_config

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"
GRID_NET = EXAMPLES_DIR / "nets" / "grid-2x2.net.xml"
GRID = EXAMPLES_DIR / "simulation_configs" / "grid-2x2-x12" / "simulation.sumocfg"
SINGLE = EXAMPLES_DIR / "simulation_configs" / "single-intersection-manual" / "simulation.sumocfg"


@pytest.fixture
def program(tmp_path) -> Path:
    """A program controller for the grid, with a placeholder programs file."""
    directory = tmp_path / "fixed-test"
    directory.mkdir()
    (directory / "programs.add.xml").write_text("<additional/>")
    return write_controller(directory, "program", GRID_NET, made_by={"cycle_s": 60})


def test_built_in_controllers_need_no_file():
    for name in ("network", "random"):
        controller = load_controller(name)
        assert (controller.name, controller.kind, controller.record_file) == (name, name, None)
        assert controller.checksum is None


def test_written_controller_is_loaded_by_its_kind(program):
    record = json.loads(program.read_text())
    assert record["kind"] == "program"
    assert record["network"] == GRID_NET.resolve().as_posix()
    assert record["network_sha256"] == checksum(GRID_NET)
    assert record["traffic_lights"] == ["A0", "A1", "B0", "B1"]

    controller = load_controller(program)
    assert (controller.name, controller.kind) == ("fixed-test", "program")
    assert controller.file == program.parent / "programs.add.xml"
    assert controller.file is not None
    assert controller.checksum == checksum(controller.file)
    assert describe_controller(controller) == "tuned fixed-time programs, cycle 60 s"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "actuated"}, "unknown kind 'actuated'"),
        ({"kind": "agent"}, r"missing \['agent.algorithm', 'agent.env_settings'\]"),
        ({"network_sha256": None}, r"missing \['network_sha256'\]"),
    ],
)
def test_incomplete_controller_json_is_rejected(program, change, message):
    record = json.loads(program.read_text())
    record.update(change)
    record = {key: value for key, value in record.items() if value is not None}
    program.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=message):
        load_controller(program)


def test_controller_needs_its_file_and_is_named_by_its_json(program):
    with pytest.raises(ValueError, match="not its directory"):
        load_controller(program.parent)
    (program.parent / "programs.add.xml").unlink()
    with pytest.raises(ValueError, match="programs.add.xml is missing next to it"):
        load_controller(program)
    with pytest.raises(ValueError, match="not found"):
        load_controller(program.parent / "other.json")


def test_controller_only_fits_the_network_it_was_made_for(program):
    controller = load_controller(program)
    check_fits(controller, read_simulation_config(GRID))
    with pytest.raises(ValueError, match="made for the network .*set network_sha256"):
        check_fits(controller, read_simulation_config(SINGLE))


def test_network_without_lights_only_runs_with_network(tmp_path):
    (tmp_path / "plain.net.xml").write_text("<net/>")
    (tmp_path / "routes.rou.xml").write_text("<routes/>")
    config = tmp_path / "plain.sumocfg"
    config.write_text(
        '<configuration><input><net-file value="plain.net.xml"/>'
        '<route-files value="routes.rou.xml"/></input></configuration>'
    )
    files = read_simulation_config(config)
    check_fits(load_controller("network"), files)
    with pytest.raises(ValueError, match="no traffic lights, only 'network'"):
        check_fits(load_controller("random"), files)


def test_simulation_refuses_an_output_dir_with_other_content(tmp_path):
    (tmp_path / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError, match="not empty and holds no simulation.json"):
        simulate(GRID, output_dir=tmp_path)


def test_simulation_refuses_an_output_dir_of_other_inputs(tmp_path, program):
    stored = {
        "simulation_config": GRID.resolve().as_posix(),
        "controller": {"name": "network", "kind": "network", "path": None},
        "seed": 1000,
    }
    (tmp_path / "simulation.json").write_text(json.dumps(stored))
    with pytest.raises(ValueError, match=r"other inputs \(seed\)"):
        simulate(GRID, seed=1001, output_dir=tmp_path)
    with pytest.raises(ValueError, match=r"other inputs \(simulation_config\)"):
        simulate(SINGLE, output_dir=tmp_path)
    with pytest.raises(ValueError, match="other inputs .*controller name"):
        simulate(GRID, program, output_dir=tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["fixed-test", "simulation.json"]
