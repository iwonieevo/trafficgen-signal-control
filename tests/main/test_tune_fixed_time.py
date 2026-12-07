"""Tests of the tuning of fixed-time signal programs, without SUMO."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

import pytest

GRID_NET = Path(__file__).parents[2] / "examples" / "nets" / "grid-2x2.net.xml"


@pytest.fixture
def tuning(load_script) -> ModuleType:
    """Import the tuning script as a module."""
    return load_script("tune_fixed_time")


@pytest.fixture
def programs(tuning):
    """The programs of the grid network."""
    return tuning.read_programs(GRID_NET)


def flows_into_a0(vehicles_per_hour: float) -> dict[str, float]:
    """The same flow on the two entry roads of A0, which use different phases."""
    return {"bottom0A0": vehicles_per_hour, "left0A0": vehicles_per_hour}


def greens(program) -> list[int]:
    return [phase.duration for phase in program.phases if phase.approaches]


def test_programs_are_read_with_the_approaches_of_every_green_phase(programs):
    assert [program.junction for program in programs] == ["A0", "A1", "B0", "B1"]
    a0 = programs[0]
    assert a0.cycle == 90
    assert [phase.approaches for phase in a0.phases] == [
        {"A1A0": 1, "bottom0A0": 1},
        {},
        {"B0A0": 1, "left0A0": 1},
        {},
    ]


def write_routes(path: Path, body: str) -> Path:
    path.write_text(f"<routes>{body}</routes>")
    return path


def test_design_flows_count_the_routes_by_hour_of_departure(tuning, tmp_path):
    routes = write_routes(
        tmp_path / "r.rou.xml",
        '<route id="west" edges="left0A0 A0B0"/>'
        '<vehicle id="a" depart="10"><route edges="bottom0A0 A0A1"/></vehicle>'
        '<vehicle id="b" depart="3700" route="west"/>'
        '<vehicle id="c" depart="3800" route="west"/>'
        # Just after the last full hour, as jtrrouter can write it: an hour of one vehicle.
        '<vehicle id="d" depart="7200.1" route="west"/>',
    )
    assert tuning.hourly_road_flows(routes) == {
        0: {"bottom0A0": 1.0, "A0A1": 1.0},
        1: {"left0A0": 2.0, "A0B0": 2.0},
        2: {"left0A0": 1.0, "A0B0": 1.0},
    }
    assert tuning.design_flows(routes) == (1, {"left0A0": 2.0, "A0B0": 2.0})
    assert tuning.design_flows(routes, 0) == (0, {"bottom0A0": 1.0, "A0A1": 1.0})
    with pytest.raises(ValueError, match="no vehicles in hour 5"):
        tuning.design_flows(routes, 5)


def test_design_flows_of_traffic_shorter_than_an_hour_are_per_hour(tuning, tmp_path):
    routes = write_routes(
        tmp_path / "r.rou.xml",
        '<route id="west" edges="left0A0"/>'
        '<vehicle id="a" depart="0" route="west"/><vehicle id="b" depart="600" route="west"/>',
    )
    assert tuning.hourly_road_flows(routes) == {0: {"left0A0": pytest.approx(12.0)}}


def test_design_flows_take_the_expected_number_of_flows(tuning, tmp_path):
    routes = write_routes(
        tmp_path / "r.rou.xml",
        '<route id="west" edges="left0A0"/>'
        '<flow id="a" route="west" begin="0" end="7200" vehsPerHour="300"/>'
        '<flow id="b" route="west" begin="0" end="3600" period="exp(0.01)"/>'
        '<flow id="c" route="west" begin="0" end="3600" period="12"/>'
        '<flow id="d" route="west" begin="3600" end="7200" number="60"/>',
    )
    assert tuning.hourly_road_flows(routes) == {
        0: {"left0A0": pytest.approx(300 + 36 + 300)},
        1: {"left0A0": pytest.approx(300 + 60)},
    }


def test_design_flows_need_routes(tuning, tmp_path):
    routes = write_routes(
        tmp_path / "r.rou.xml", '<flow id="f" from="left0A0" to="A0B0" begin="0" end="60"/>'
    )
    with pytest.raises(ValueError, match="flow 'f' has no route"):
        tuning.hourly_road_flows(routes)


def test_flow_ratio_of_a_phase_is_that_of_its_busiest_approach(tuning, programs):
    flows = {"A1A0": 100.0, "bottom0A0": 400.0, "left0A0": 200.0}
    ratios = tuning.flow_ratios(programs[0], flows, saturation_flow=1600)
    assert ratios == pytest.approx([0.25, 0.125])


def test_cycle_follows_the_formula_of_webster(tuning, programs):
    # Y = 2 * 0.4 and L = 2 * 3 s: (1.5 * 6 + 5) / (1 - 0.8) = 70 s.
    cycle = tuning.webster_cycle(
        programs, flows_into_a0(640), saturation_flow=1600, lost_time=3, max_cycle=120
    )
    assert cycle == 70


def test_cycle_stays_between_the_minimum_greens_and_the_maximum(tuning, programs):
    # Two greens of 8 s and two yellows of 3 s.
    assert tuning.webster_cycle(programs, {}, min_green=8) == 22
    assert tuning.webster_cycle(programs, flows_into_a0(780), max_cycle=120) == 120
    # At a flow ratio sum of 1 or more the formula has no answer.
    assert tuning.webster_cycle(programs, flows_into_a0(2000), max_cycle=120) == 120


def test_green_time_is_split_by_flow_ratio(tuning, programs):
    program = tuning.retime(programs[0], {"bottom0A0": 600.0, "left0A0": 300.0}, cycle=66)

    assert greens(program) == [40, 20]
    assert program.cycle == 66
    assert [phase.state for phase in program.phases] == [
        phase.state for phase in programs[0].phases
    ]
    assert [phase.duration for phase in program.phases if not phase.approaches] == [3, 3]


def test_every_phase_gets_at_least_the_minimum_green(tuning, programs):
    assert greens(tuning.retime(programs[0], {"bottom0A0": 600.0}, cycle=66, min_green=8)) == [
        52,
        8,
    ]
    assert greens(tuning.retime(programs[0], {}, cycle=37)) == [16, 15]
    with pytest.raises(ValueError, match="too short for A0"):
        tuning.retime(programs[0], {}, cycle=21, min_green=8)


def test_all_junctions_get_the_cycle_of_the_busiest_one(tuning, programs):
    tuned = tuning.tune(programs, flows_into_a0(640), saturation_flow=1600, lost_time=3)

    assert {program.cycle for program in tuned} == {70}
    assert greens(tuned[0]) == [32, 32]
    # A junction without traffic splits the green equally.
    assert greens(tuned[3]) == [32, 32]


def test_script_writes_programs_and_controller_json(tuning, monkeypatch, tmp_path, capsys):
    write_routes(
        tmp_path / "routes.rou.xml",
        '<route id="west" edges="left0A0 A0B0 B0right0"/>'
        '<route id="south" edges="bottom0A0 A0A1 A1top0"/>'
        '<flow id="w" route="west" begin="0" end="3600" vehsPerHour="600"/>'
        '<flow id="s" route="south" begin="0" end="3600" vehsPerHour="300"/>',
    )
    config = tmp_path / "simulation.sumocfg"
    config.write_text(
        f'<configuration><input><net-file value="{GRID_NET.as_posix()}"/>'
        '<route-files value="routes.rou.xml"/></input></configuration>'
    )
    output = tmp_path / "controllers" / "fixed-test"
    arguments = [str(config), "--output-dir", str(output), "--no-offsets"]
    monkeypatch.setattr(sys, "argv", ["tune_fixed_time.py", *arguments])

    tuning.main()

    assert "design hour 0" in capsys.readouterr().out
    assert sorted(path.name for path in output.iterdir()) == ["controller.json", "programs.add.xml"]
    record = json.loads((output / "controller.json").read_text())
    assert record["kind"] == "program"
    assert record["network"] == GRID_NET.resolve().as_posix()
    assert record["traffic_lights"] == ["A0", "A1", "B0", "B1"]
    assert record["made_by"]["simulation_config"] == config.resolve().as_posix()
    assert record["made_by"]["design_hour"] == 0
    assert record["made_by"]["offsets"] is False
    programs = output / "programs.add.xml"
    logics = {logic.attrib["id"]: logic for logic in ET.parse(programs).getroot().iter("tlLogic")}
    assert sorted(logics) == ["A0", "A1", "B0", "B1"]
    for logic in logics.values():
        assert logic.attrib["programID"] == "fixed-test"
        assert logic.attrib["offset"] == "0"
    durations = {
        junction: [int(phase.attrib["duration"]) for phase in logic.iter("phase")]
        for junction, logic in logics.items()
    }
    assert len({sum(phases) for phases in durations.values()}) == 1
    # West and east have twice the flow of north and south at A0, and all of it at B0.
    north_south, _, west_east, _ = durations["A0"]
    assert west_east > north_south
    assert durations["B0"][0] == 8


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda tmp: tmp / "missing.sumocfg", "SUMO config not found"),
        (lambda tmp: tmp, "is not a SUMO config|SUMO config not found"),
    ],
)
def test_script_rejects_what_is_not_a_simulation_config(
    tuning, monkeypatch, tmp_path, make, message
):
    arguments = [str(make(tmp_path)), "--output-dir", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", ["tune_fixed_time.py", *arguments])
    with pytest.raises(SystemExit, match=message):
        tuning.main()
    assert not (tmp_path / "out").exists()
