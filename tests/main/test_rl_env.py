"""Tests of the signal control environment that do not start SUMO."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trafficgen.rl.env import (
    EnvSettings,
    count_traffic_lights,
    last_departure,
    scenario_files,
    set_sumo_home,
)

SCENARIOS_DIR = Path(__file__).parents[2] / "scenarios"


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_scenario_files_reads_the_inputs():
    files = scenario_files(SCENARIOS_DIR / "single-intersection" / "intersection.sumocfg")
    expected = SCENARIOS_DIR.resolve() / "single-intersection" / "intersection.net.xml"
    assert files.net_file == expected
    assert files.route_file.name == "intersection.rou.xml"


def test_scenario_files_requires_one_route_file(tmp_path):
    write(tmp_path / "a.net.xml", "<net/>")
    config = write(
        tmp_path / "a.sumocfg",
        '<configuration><input><net-file value="a.net.xml"/>'
        '<route-files value="x.rou.xml, y.rou.xml"/></input></configuration>',
    )
    with pytest.raises(ValueError, match="exactly one route-files, found 2"):
        scenario_files(config)


def test_scenario_files_reports_a_missing_file(tmp_path):
    config = write(
        tmp_path / "a.sumocfg",
        '<configuration><input><net-file value="a.net.xml"/>'
        '<route-files value="a.rou.xml"/></input></configuration>',
    )
    with pytest.raises(ValueError, match="missing file: a.net.xml"):
        scenario_files(config)


def test_last_departure_of_the_scenario():
    assert last_departure(SCENARIOS_DIR / "single-intersection" / "intersection.rou.xml") == 600


def test_last_departure_covers_vehicles_trips_and_flows(tmp_path):
    routes = write(
        tmp_path / "r.rou.xml",
        '<routes><route id="r" edges="a"/><vehicle id="v" route="r" depart="99.2"/>'
        '<trip id="t" from="a" to="b" depart="12"/>'
        '<flow id="f" route="r" begin="0" end="50" period="2"/></routes>',
    )
    assert last_departure(routes) == 100


def test_last_departure_requires_vehicles(tmp_path):
    routes = write(tmp_path / "r.rou.xml", '<routes><route id="r" edges="a"/></routes>')
    with pytest.raises(ValueError, match="no vehicles"):
        last_departure(routes)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_seconds": 0}, "num_seconds"),
        ({"delta_time": 3, "yellow_time": 3}, "delta_time"),
        ({"min_green": 0}, "min_green"),
        ({"min_green": 70, "max_green": 60}, "min_green"),
        ({"reward": "speed"}, "unknown reward 'speed'"),
    ],
)
def test_settings_reject_invalid_values(options, message):
    with pytest.raises(ValueError, match=message):
        EnvSettings(**options)


def test_set_sumo_home_keeps_an_existing_value(monkeypatch):
    monkeypatch.setenv("SUMO_HOME", "/opt/sumo")
    monkeypatch.setitem(sys.modules, "sumo", SimpleNamespace(SUMO_HOME="/other"))
    set_sumo_home()
    assert os.environ["SUMO_HOME"] == "/opt/sumo"


def test_set_sumo_home_uses_the_python_package(monkeypatch, tmp_path):
    monkeypatch.delenv("SUMO_HOME", raising=False)
    monkeypatch.setitem(sys.modules, "sumo", SimpleNamespace(SUMO_HOME=str(tmp_path)))
    set_sumo_home()
    assert os.environ["SUMO_HOME"] == str(tmp_path)


def test_set_sumo_home_reports_a_missing_installation(monkeypatch):
    monkeypatch.delenv("SUMO_HOME", raising=False)
    monkeypatch.setitem(sys.modules, "sumo", None)
    with pytest.raises(RuntimeError, match="SUMO not found"):
        set_sumo_home()


@pytest.mark.parametrize(
    ("scenario", "lights"),
    [("hello-world/hello.net.xml", 0), ("single-intersection/intersection.net.xml", 1)],
)
def test_count_traffic_lights(scenario, lights):
    assert count_traffic_lights(SCENARIOS_DIR / scenario) == lights


def test_count_traffic_lights_of_the_grid():
    assert count_traffic_lights(SCENARIOS_DIR / "grid-2x2" / "grid.net.xml") == 4


def test_settings_require_existing_additional_files(tmp_path):
    with pytest.raises(ValueError, match="additional file not found"):
        EnvSettings(additional_files=(tmp_path / "tls.fixed.add.xml",))
