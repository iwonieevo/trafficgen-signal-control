"""Tests of simulation configs, SUMO helpers and environment settings that do not start SUMO."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from signalcontrol.rl.env import EnvSettings
from signalcontrol.sumo import (
    last_departure,
    prepare_output_dir,
    read_simulation_config,
    set_sumo_home,
    traffic_lights,
)

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"
MANUAL = EXAMPLES_DIR / "simulation_configs" / "single-intersection-manual"
SIMULATION_CONFIGS = sorted(EXAMPLES_DIR.glob("simulation_configs/*/simulation.sumocfg"))


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_simulation_config_is_read_with_absolute_paths(monkeypatch):
    monkeypatch.chdir(EXAMPLES_DIR)
    files = read_simulation_config(
        "simulation_configs/single-intersection-manual/simulation.sumocfg"
    )
    assert files.config_file == (MANUAL / "simulation.sumocfg").resolve()
    assert files.net_file == (EXAMPLES_DIR / "nets" / "single-intersection.net.xml").resolve()
    assert files.route_file == (MANUAL / "routes.rou.xml").resolve()
    assert files.name == "single-intersection-manual"


@pytest.mark.parametrize("path", SIMULATION_CONFIGS, ids=lambda path: path.parent.name)
def test_example_simulation_configs_are_valid(path):
    files = read_simulation_config(path)
    assert traffic_lights(files.net_file)
    assert last_departure(files.route_file) > 0


def test_simulation_config_requires_one_route_file(tmp_path):
    write(tmp_path / "a.net.xml", "<net/>")
    config = write(
        tmp_path / "a.sumocfg",
        '<configuration><input><net-file value="a.net.xml"/>'
        '<route-files value="x.rou.xml, y.rou.xml"/></input></configuration>',
    )
    with pytest.raises(ValueError, match="exactly one route-files, found 2"):
        read_simulation_config(config)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "SUMO config not found"),
        ("not xml", "is not a SUMO config"),
        (
            '<configuration><input><net-file value="a.net.xml"/>'
            '<route-files value="a.rou.xml"/></input></configuration>',
            "names a missing net-file",
        ),
    ],
)
def test_simulation_config_reports_what_is_wrong(tmp_path, text, message):
    config = tmp_path / "a.sumocfg"
    if text is not None:
        write(config, text)
    with pytest.raises(ValueError, match=message):
        read_simulation_config(config)


def test_last_departure_of_the_manual_example():
    assert last_departure(MANUAL / "routes.rou.xml") == 600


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
    ("net", "lights"),
    [("single-intersection.net.xml", ["J0"]), ("grid-2x2.net.xml", ["A0", "A1", "B0", "B1"])],
)
def test_traffic_lights(net, lights):
    assert traffic_lights(EXAMPLES_DIR / "nets" / net) == lights


def test_output_dir_must_be_new_empty_or_of_the_same_kind(tmp_path):
    assert prepare_output_dir(tmp_path / "new", "controller.json") == (tmp_path / "new").resolve()
    write(tmp_path / "new" / "controller.json", "{}")
    assert prepare_output_dir(tmp_path / "new", "controller.json").is_dir()
    with pytest.raises(ValueError, match="holds no simulation.json"):
        prepare_output_dir(tmp_path / "new", "simulation.json")
    with pytest.raises(ValueError, match="is a file"):
        prepare_output_dir(tmp_path / "new" / "controller.json", "controller.json")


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


def test_settings_require_existing_additional_files(tmp_path):
    with pytest.raises(ValueError, match="additional file not found"):
        EnvSettings(additional_files=(tmp_path / "tls.fixed.add.xml",))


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
