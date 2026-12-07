"""Tests of the SUMO input files, the pipeline and output directories, without running SUMO."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trafficgen import (
    FlowSolver,
    fit_count_models,
    generate_counts,
    generate_flows,
    load_counts_config,
    load_flows_config,
    sample_junctions,
    write_sumo_input,
)
from trafficgen.pipeline import prepare_output_dir
from trafficgen.routes.feed import check_through_shares
from trafficgen.routes.files import write_entry_flows, write_sumo_config, write_turn_ratios

GRID_FLOWS_CONFIG = (
    Path(__file__).parents[2] / "examples" / "traffic_generator_configs" / "flows" / "grid-2x2.toml"
)
START = pd.Timestamp("2024-03-04")


def entry_flows(vehicles_per_hour: dict[str, list[float]]) -> pd.DataFrame:
    """An ``entry_flows`` table with the given flows per road and hour."""
    rows = [
        {"datetime": START + pd.Timedelta(hours=hour), "road": road, "vehicles_per_hour": value}
        for road, values in vehicles_per_hour.items()
        for hour, value in enumerate(values)
    ]
    return pd.DataFrame(rows)


def flow_elements(path: Path) -> list[dict[str, str]]:
    return [flow.attrib for flow in ET.parse(path).getroot().iter("flow")]


def test_random_departures_have_the_rate_of_each_hour(tmp_path):
    path = tmp_path / "flows.xml"
    write_entry_flows(
        entry_flows({"in": [36.0, 72.0], "quiet": [0.001, 0.0]}), START, path, "poisson"
    )

    flows = flow_elements(path)
    assert [(flow["from"], flow["begin"], flow["end"]) for flow in flows] == [
        ("in", "0", "3600"),
        ("in", "3600", "7200"),
    ]
    assert [flow["period"] for flow in flows] == ["exp(0.01)", "exp(0.02)"]
    assert flows[0]["departLane"] == "best"


def test_uniform_departures_carry_fractions_over_to_the_next_hour(tmp_path):
    path = tmp_path / "flows.xml"
    write_entry_flows(entry_flows({"in": [1.4] * 5, "other": [0.2] * 5}), START, path, "uniform")

    numbers = {(flow["from"], flow["begin"]): int(flow["number"]) for flow in flow_elements(path)}
    assert [numbers[("in", str(hour * 3600))] for hour in range(5)] == [1, 2, 1, 2, 1]
    # 0.2 per hour adds up to one vehicle in the third hour.
    assert [key for key in numbers if key[0] == "other"] == [("other", "7200")]


def test_turn_ratios_follow_the_used_shares_of_every_hour(tmp_path):
    network = load_flows_config(GRID_FLOWS_CONFIG).network
    counts = pd.DataFrame(
        {"J1": [120.0, 80.0], "J2": [30.0, 60.0], "J3": [40.0, 20.0], "J4": [10.0, 30.0]},
        index=pd.date_range(START, periods=2, freq="h", name="datetime"),
    )
    flows = FlowSolver(network).solve(counts)
    path = tmp_path / "turns.xml"
    write_turn_ratios(flows.turn_flows, START, path)

    intervals = list(ET.parse(path).getroot().iter("interval"))
    assert [(interval.get("begin"), interval.get("end")) for interval in intervals] == [
        ("0", "3600"),
        ("3600", "7200"),
    ]
    for interval, (_, hour) in zip(intervals, flows.turn_flows.groupby("datetime"), strict=True):
        relations = interval.findall("edgeRelation")
        assert len(relations) == len(network.turns)
        written = {(r.get("from"), r.get("to")): float(r.get("probability", "")) for r in relations}
        used = dict(
            zip(zip(hour["from_road"], hour["to_road"], strict=True), hour["share"], strict=True)
        )
        assert written == pytest.approx(used, abs=1e-7)
        per_road = pd.Series(written).groupby(level=0).sum()
        np.testing.assert_allclose(per_road.to_numpy(), 1.0, atol=1e-6)


def test_sumo_config_points_at_the_network_and_routes_relatively(tmp_path):
    net_file = tmp_path / "examples" / "nets" / "net.net.xml"
    route_file = tmp_path / "outputs" / "one" / "routes.rou.xml"
    for path in (net_file, route_file):
        path.parent.mkdir(parents=True)
        path.touch()
    config = route_file.parent / "simulation.sumocfg"
    write_sumo_config(config, net_file, route_file)

    inputs = {option.tag: option.get("value") for option in ET.parse(config).getroot()[0]}
    assert inputs == {
        "net-file": "../../examples/nets/net.net.xml",
        "route-files": "routes.rou.xml",
    }
    assert (config.parent / inputs["net-file"]).resolve() == net_file.resolve()


def test_sampled_counts_are_met_by_the_network_flows(counts_config):
    models = fit_count_models(load_counts_config(counts_config))
    counts = sample_junctions(models, "2024-03-04", "2024-03-06", seed=1)
    counts["J1"] *= 3  # Different counts per junction, so that shares must be adjusted.
    flows = FlowSolver(load_flows_config(GRID_FLOWS_CONFIG).network).solve(counts)

    achieved = flows.junction_balance.pivot(index="datetime", columns="junction", values="achieved")
    np.testing.assert_allclose(achieved[counts.columns].to_numpy(), counts.to_numpy(), atol=1e-6)
    assert flows.unbalanced_hours.empty


def test_through_share_below_one_is_rejected():
    check_through_shares({"A0B0": 1.0})
    with pytest.raises(ValueError, match=r"roads \['A0B0'\] have through_share < 1"):
        check_through_shares({"A0B0": 0.9, "A0A1": 1.0})


def test_unknown_departures_are_rejected_before_anything_is_written(tmp_path, day_counts):
    flows = FlowSolver(load_flows_config(GRID_FLOWS_CONFIG).network).solve(
        pd.read_csv(day_counts, index_col="datetime", parse_dates=True)
    )
    with pytest.raises(ValueError, match="departures must be one of"):
        write_sumo_input(flows, "net.net.xml", tmp_path / "out", 1, "random")  # pyright: ignore[reportArgumentType]
    assert not (tmp_path / "out").exists()


def test_output_dir_must_be_new_empty_or_of_the_same_step(tmp_path):
    assert prepare_output_dir(None, "counts.json") is None
    assert prepare_output_dir(tmp_path / "new" / "dir", "counts.json") == tmp_path / "new" / "dir"
    assert (tmp_path / "new" / "dir").is_dir()
    (tmp_path / "earlier").mkdir()
    (tmp_path / "earlier" / "counts.json").write_text("{}")
    (tmp_path / "earlier" / "counts.csv").write_text("")
    assert prepare_output_dir(tmp_path / "earlier", "counts.json") == tmp_path / "earlier"
    with pytest.raises(ValueError, match="not empty and holds no flows.json"):
        prepare_output_dir(tmp_path / "earlier", "flows.json")
    with pytest.raises(ValueError, match="is a file"):
        prepare_output_dir(tmp_path / "earlier" / "counts.csv", "counts.json")


def test_steps_check_the_output_dir_before_they_generate(tmp_path, counts_config, day_counts):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError, match="holds no counts.json"):
        generate_counts(counts_config, "2024-03-04", "2024-03-05", output_dir=tmp_path / "taken")
    with pytest.raises(ValueError, match="holds no flows.json"):
        generate_flows(GRID_FLOWS_CONFIG, day_counts, output_dir=tmp_path / "taken")
    assert sorted(path.name for path in (tmp_path / "taken").iterdir()) == ["notes.txt"]


def test_generate_flows_rejects_counts_without_a_junction_or_a_file(tmp_path, day_counts):
    counts = pd.read_csv(day_counts).drop(columns="J4")
    counts.to_csv(tmp_path / "three.csv", index=False)
    with pytest.raises(ValueError, match=r"no column for junctions \['J4'\]"):
        generate_flows(GRID_FLOWS_CONFIG, tmp_path / "three.csv")
    with pytest.raises(ValueError, match="counts file not found"):
        generate_flows(GRID_FLOWS_CONFIG, tmp_path / "missing.csv")
