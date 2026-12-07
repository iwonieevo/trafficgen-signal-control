"""Tests of the network flows config, the network read from SUMO and the network checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from trafficgen import FlowSettings, NetworkConfig, RoadConfig, TurnConfig, load_flows_config

NETS_DIR = Path(__file__).parents[2] / "examples" / "nets"
SINGLE_NET = NETS_DIR / "single-intersection.net.xml"
GRID_NET = NETS_DIR / "grid-2x2.net.xml"

# A line network A -> B, described in code: the checks of NetworkConfig do not need SUMO.
ROADS = (
    RoadConfig("in_A", to_junction="A", preference=1.0),
    RoadConfig(
        "A_B", "A", "B", length_m=300, lanes=1, speed_limit_kmh=50, through_share=0.9
    ),
    RoadConfig("A_out", from_junction="A"),
    RoadConfig("B_out", from_junction="B"),
)
TURNS = (
    TurnConfig("in_A", "A_B", 3.0),
    TurnConfig("in_A", "A_out", 1.0),
    TurnConfig("A_B", "B_out", 1.0),
)


def line_network(roads=ROADS, turns=TURNS, settings=None) -> NetworkConfig:
    return NetworkConfig(("A", "B"), tuple(roads), tuple(turns), settings or FlowSettings())


def change(items, index, **changes):
    return tuple(replace(item, **changes) if i == index else item for i, item in enumerate(items))


def test_line_network_is_valid():
    config = line_network(settings=FlowSettings(tolerance_vph=0.1))
    assert [road.kind for road in config.roads] == ["entry", "internal", "exit", "exit"]
    assert config.roads_by_id["A_B"].free_flow_time_s == pytest.approx(21.6)
    np.testing.assert_allclose(config.preferred_turn_shares(), [0.75, 0.25, 1.0])
    np.testing.assert_allclose(config.preferred_entry_shares(), [1.0, 0, 0, 0])


@pytest.mark.parametrize(
    ("roads", "turns", "message"),
    [
        (change(ROADS, 3, id="in_A"), TURNS, "duplicate road ids"),
        (change(ROADS, 1, to_junction="C"), TURNS, "unknown junction 'C'"),
        (change(ROADS, 3, from_junction=None), TURNS, "neither 'from' nor 'to'"),
        (change(ROADS, 0, preference=None), TURNS, "has no 'preference'"),
        (change(ROADS, 2, preference=1.0), TURNS, "applies only to entry roads"),
        (change(ROADS, 1, through_share=1.5), TURNS, r"through_share must be in \(0, 1\]"),
        (change(ROADS, 1, lanes=0), TURNS, "lanes must be positive"),
        (ROADS, change(TURNS, 0, preference=-1.0), "preference must not be negative"),
        (ROADS, change(TURNS, 2, to_road="nowhere"), "unknown road 'nowhere'"),
        (ROADS, change(TURNS, 1, to_road="B_out"), "'B_out' starts at 'B'"),
        (
            ROADS,
            change(change(TURNS, 0, preference=0.0), 1, preference=0.0),
            "preferences of the turns from road 'in_A' are all 0",
        ),
        (ROADS, TURNS[:2], "'A_B' ends at a junction but has no turns"),
        (ROADS[:3], TURNS, "'B' has no road leading out of it"),
    ],
)
def test_invalid_networks_fail_with_a_clear_message(roads, turns, message):
    with pytest.raises(ValueError, match=message):
        line_network(roads, turns)


def test_closed_loop_is_rejected():
    roads = (
        RoadConfig("in_A", to_junction="A", preference=1.0),
        RoadConfig("A_B", "A", "B"),
        RoadConfig("B_A", "B", "A"),
        RoadConfig("B_out", from_junction="B"),
    )
    turns = (
        TurnConfig("in_A", "A_B", 1.0),
        TurnConfig("A_B", "B_A", 1.0),
        TurnConfig("B_A", "A_B", 1.0),
    )
    with pytest.raises(ValueError, match="can never leave the network"):
        line_network(roads, turns)


def test_invalid_flow_settings_fail():
    with pytest.raises(ValueError, match="tolerance_vph must be positive"):
        FlowSettings(tolerance_vph=0)


def write(directory: Path, text: str) -> Path:
    path = directory / "flows.toml"
    path.write_text(text)
    return path


def write_single(directory: Path, extra: str = "", node: str = "J0", top: str = "") -> Path:
    """Write a flows config of the single intersection."""
    text = (
        f'network = "{SINGLE_NET.as_posix()}"\n{top}\n'
        f'[[junctions]]\nid = "J1"\nnode = "{node}"\n\n{extra}'
    )
    return write(directory, text)


def test_network_is_read_from_the_sumo_file(tmp_path):
    config = load_flows_config(write_single(tmp_path, "[flows]\ntolerance_vph = 0.1\n"))
    network = config.network

    assert config.net_file == SINGLE_NET.resolve()
    assert network.junction_ids == ("J1",)
    assert network.settings.tolerance_vph == 0.1
    assert network.roads_by_id["-E0"].kind == "entry"
    assert network.roads_by_id["-E0"].preference == 1.0
    assert network.roads_by_id["E0"].kind == "exit"
    assert network.roads_by_id["-E0"].length_m == pytest.approx(92.8)
    assert network.roads_by_id["-E0"].speed_limit_kmh == pytest.approx(50.0)
    preferences = {(turn.from_road, turn.to_road): turn.preference for turn in network.turns}
    assert len(preferences) == 12
    assert preferences[("-E0", "E3")] == pytest.approx(0.7)
    assert preferences[("-E0", "E2")] == pytest.approx(0.15)


def test_network_path_is_relative_to_the_config_file(tmp_path, monkeypatch):
    directory = tmp_path / "configs"
    directory.mkdir()
    (tmp_path / "net.net.xml").write_bytes(SINGLE_NET.read_bytes())
    path = write(directory, 'network = "../net.net.xml"\n\n[[junctions]]\nid = "J1"\nnode = "J0"\n')
    monkeypatch.chdir("/")
    assert load_flows_config(path).net_file == (tmp_path / "net.net.xml").resolve()


def test_turn_preferences_can_be_changed(tmp_path):
    config = load_flows_config(write_single(tmp_path, top="turn_preferences = { straight = 0.5 }"))
    preferences = {(turn.from_road, turn.to_road): turn.preference for turn in config.network.turns}
    assert preferences[("-E0", "E3")] == pytest.approx(0.5)
    assert preferences[("-E0", "E2")] == pytest.approx(0.15)


@pytest.mark.parametrize(
    ("extra", "node", "top", "message"),
    [
        ("", "X", "", r"has no nodes \['X'\]"),
        ('[[roads]]\nid = "-E0"\npreference = 3.0\n', "J0", "", r"unknown keys \['roads'\]"),
        ("[counts]\nscale = 2\n", "J0", "", r"unknown keys \['counts'\]"),
        ("", "J0", "turn_preferences = { uturn = 1.0 }", r"unknown directions \['uturn'\]"),
        ("", "J0", "turn_preferences = { left = -1.0 }", "turn preference of 'left' is negative"),
        ("[flows]\ntolerance_vph = 0\n", "J0", "", "tolerance_vph must be positive"),
    ],
)
def test_invalid_configs_fail_and_name_the_file(tmp_path, extra, node, top, message):
    with pytest.raises(ValueError, match=message):
        load_flows_config(write_single(tmp_path, extra, node, top))


def test_network_is_required_and_must_exist(tmp_path):
    with pytest.raises(ValueError, match="flows.toml: 'network'.* is required"):
        load_flows_config(write(tmp_path, '[[junctions]]\nid = "J1"\nnode = "J0"\n'))
    with pytest.raises(ValueError, match="network file not found"):
        load_flows_config(
            write(tmp_path, 'network = "x.net.xml"\n\n[[junctions]]\nid = "J1"\nnode = "J0"\n')
        )


def test_junction_needs_a_node(tmp_path):
    path = write(tmp_path, f'network = "{SINGLE_NET.as_posix()}"\n\n[[junctions]]\nid = "J1"\n')
    with pytest.raises(ValueError, match="junction 'J1' needs the 'node'"):
        load_flows_config(path)


def test_junction_data_belongs_to_the_counts_config(tmp_path):
    path = write_single(tmp_path)
    path.write_text(path.read_text() + 'data = "data.csv"\n')
    with pytest.raises(ValueError, match=r"junction 'J1' has unknown keys \['data'\]"):
        load_flows_config(path)


def test_every_inner_node_needs_a_junction(tmp_path):
    path = write(
        tmp_path, f'network = "{GRID_NET.as_posix()}"\n\n[[junctions]]\nid = "J1"\nnode = "A0"\n'
    )
    with pytest.raises(ValueError, match="node 'A1' of grid-2x2.net.xml is not a dead end"):
        load_flows_config(path)
