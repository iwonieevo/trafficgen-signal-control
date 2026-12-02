"""Check that the SUMO scenarios are complete, and finding their files, without running SUMO."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from trafficgen import scenarios
from trafficgen.scenarios import find_config, new_controller_dir

SCENARIOS_DIR = Path(__file__).parents[2] / "scenarios"
SCENARIOS = sorted(path for path in SCENARIOS_DIR.iterdir() if path.is_dir())


def test_scenarios_exist():
    assert SCENARIOS


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda path: path.name)
def test_scenario_config_is_valid(scenario):
    # find_config requires exactly one config per scenario.
    configs = list(scenario.glob("*.sumocfg"))
    assert len(configs) == 1

    input_section = ET.parse(configs[0]).getroot().find("input")
    assert input_section is not None

    for option in input_section:
        for name in option.attrib["value"].split(","):
            path = scenario / name.strip()
            assert path.is_file(), f"missing input file: {path.name}"
            ET.parse(path)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda path: path.name)
def test_additional_files_are_valid_and_name_existing_traffic_lights(scenario):
    # Additional files that are not listed in the config are checked here.
    additional_files = sorted(scenario.glob("*.add.xml"))
    if not additional_files:
        return
    network = ET.parse(next(scenario.glob("*.net.xml"))).getroot()
    traffic_lights = {logic.attrib["id"] for logic in network.iter("tlLogic")}

    for path in additional_files:
        for logic in ET.parse(path).getroot().iter("tlLogic"):
            assert logic.attrib["id"] in traffic_lights, path.name


def test_find_config_returns_the_scenario_config():
    assert find_config("single-intersection").name == "intersection.sumocfg"


def test_find_config_lists_available_scenarios():
    with pytest.raises(ValueError, match="unknown scenario 'nope'. Available: .*hello-world"):
        find_config("nope")


@pytest.mark.parametrize("config_count", [0, 2])
def test_find_config_requires_exactly_one_config(monkeypatch, tmp_path, config_count):
    monkeypatch.setattr(scenarios, "SCENARIOS_DIR", tmp_path)
    (tmp_path / "broken").mkdir()
    for number in range(config_count):
        (tmp_path / "broken" / f"{number}.sumocfg").touch()
    with pytest.raises(ValueError, match="exactly one"):
        find_config("broken")


def test_new_controller_dir_replaces_an_earlier_one(tmp_path):
    net_file = tmp_path / "grid.net.xml"
    first = new_controller_dir(net_file, "fixed-x12")
    (first / "old.xml").touch()
    second = new_controller_dir(net_file, "fixed-x12")
    assert second == tmp_path / "controllers" / "fixed-x12"
    assert list(second.iterdir()) == []


@pytest.mark.parametrize("name", ["network", "random", "../up", "a b", ""])
def test_new_controller_dir_rejects_reserved_and_unsafe_names(tmp_path, name):
    with pytest.raises(ValueError):
        new_controller_dir(tmp_path / "grid.net.xml", name)
