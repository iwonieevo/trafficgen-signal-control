"""Generated traffic in the real SUMO simulator: routes, the output of a step and accuracy.

Accuracy is measured as the vehicles that enter each junction in each hour of the
simulation, compared with the requested junction counts.
"""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from trafficgen import (
    GeneratedFlows,
    find_sumo_program,
    generate_counts,
    generate_flows,
    load_flows_config,
)

REPO_ROOT = Path(__file__).parents[2]
FLOWS_CONFIGS = REPO_ROOT / "examples" / "traffic_generator_configs" / "flows"
GRID = FLOWS_CONFIGS / "grid-2x2.toml"
SINGLE = FLOWS_CONFIGS / "single-intersection.toml"
START, END = "2024-03-04T06:00", "2024-03-04T10:00"


def simulate(run: GeneratedFlows, directory: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run SUMO on generated traffic and count the vehicles entering each junction per hour.

    Args:
        run: The generated flows, written to an output directory.
        directory: Directory for the measurement files.

    Returns:
        Vehicles per hour and junction, in the shape of the requested counts, and the
        vehicle and teleport statistics of SUMO.
    """
    assert run.config_file is not None
    edge_data = directory / "edge_data.xml"
    additional = directory / "measure.add.xml"
    additional.write_text(
        f'<additional><edgeData id="hourly" period="3600" file="{edge_data.as_posix()}"/>'
        "</additional>"
    )
    statistics_file = directory / "statistics.xml"
    command = [
        find_sumo_program("sumo"),
        "-c", str(run.config_file),
        "--additional-files", str(additional),
        "--statistic-output", str(statistics_file),
        "--no-step-log",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

    statistics = ET.parse(statistics_file).getroot()
    numbers = {
        f"vehicles_{key}": int(value)
        for key, value in statistics.find("vehicles").attrib.items()  # pyright: ignore[reportOptionalMemberAccess]
    }
    numbers["teleports"] = int(statistics.find("teleports").get("total", "0"))  # pyright: ignore[reportOptionalMemberAccess]

    counts = requested(run)
    junction_of_road = run.flows.roads.set_index("road")["to_junction"].dropna()
    rows = [
        (float(interval.get("begin", "0")), edge.get("id"), int(edge.get("left", "0")))
        for interval in ET.parse(edge_data).getroot().iter("interval")
        for edge in interval.iter("edge")
        if edge.get("id") in junction_of_road.index
    ]
    table = pd.DataFrame(rows, columns=["begin", "road", "vehicles"])
    table["junction"] = table["road"].map(junction_of_road)
    simulated = table.pivot_table(
        index="begin", columns="junction", values="vehicles", aggfunc="sum"
    )
    simulated.index = counts.index[0] + pd.to_timedelta(simulated.index, unit="s")
    simulated = simulated.reindex(index=counts.index, columns=counts.columns)
    return simulated.fillna(0), numbers


def requested(run: GeneratedFlows) -> pd.DataFrame:
    """The requested counts of every junction and hour."""
    balance = run.flows.junction_balance
    table = balance.pivot(index="datetime", columns="junction", values="requested")
    table.columns.name = None
    return table


def vehicles(route_file: Path) -> list[tuple[str, str, str]]:
    """Id, departure time and route of every vehicle of a route file."""
    return [
        (vehicle.get("id", ""), vehicle.get("depart", ""), vehicle.find("route").get("edges", ""))  # pyright: ignore[reportOptionalMemberAccess]
        for vehicle in ET.parse(route_file).getroot().iter("vehicle")
    ]


@pytest.fixture
def grid_counts(tmp_path, counts_config) -> Path:
    """Four hours of counts for J1 to J4, from synthetic data."""
    output = tmp_path / "counts"
    generate_counts(counts_config, START, END, seed=7, output_dir=output)
    return output / "counts.csv"


@pytest.fixture
def grid_run(tmp_path, grid_counts) -> GeneratedFlows:
    """Four hours of generated traffic on the grid, with random departures."""
    return generate_flows(GRID, grid_counts, seed=7, output_dir=tmp_path / "run")


def test_flows_write_a_sumo_config_with_routes_and_a_record(grid_run, grid_counts):
    directory = grid_run.output_dir
    assert directory is not None
    assert sorted(path.name for path in directory.iterdir()) == [
        "flows.json",
        "generation",
        "routes.rou.xml",
        "simulation.sumocfg",
    ]
    assert len(list((directory / "generation" / "flows").glob("*.csv"))) == 5
    assert sorted(path.name for path in (directory / "generation" / "jtrrouter").iterdir()) == [
        "entry_flows.xml",
        "turn_ratios.xml",
    ]
    assert grid_run.config_file is not None
    root = ET.parse(grid_run.config_file).getroot()
    inputs = {option.tag: option.get("value") for option in root[0]}
    assert inputs["route-files"] == "routes.rou.xml"
    assert not Path(inputs["net-file"] or "").is_absolute()
    assert "generated on" not in (directory / "routes.rou.xml").read_text()

    record = json.loads((directory / "flows.json").read_text())
    assert record["config"] == GRID.resolve().as_posix()
    assert record["network"] == load_flows_config(GRID).net_file.as_posix()
    assert record["counts"] == grid_counts.resolve().as_posix()
    assert (record["start"], record["end"]) == ("2024-03-04 06:00:00", "2024-03-04 10:00:00")
    assert (record["seed"], record["departures"]) == (7, "poisson")
    assert record["vehicles"] == grid_run.vehicles > 0


def test_flows_without_an_output_dir_write_nothing(tmp_path, grid_counts):
    run = generate_flows(GRID, grid_counts, seed=7)
    assert run.output_dir is None and run.config_file is None
    assert run.vehicles > 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["counts", "counts.toml", "data.csv"]


def test_every_route_goes_from_an_entry_to_an_exit_over_connected_roads(grid_run):
    assert grid_run.output_dir is not None
    network = load_flows_config(GRID).network
    kinds = {road.id: road.kind for road in network.roads}
    turns = {(turn.from_road, turn.to_road) for turn in network.turns}

    for vehicle_id, depart, route in vehicles(grid_run.output_dir / "routes.rou.xml"):
        edges = route.split()
        assert kinds[edges[0]] == "entry", vehicle_id
        assert kinds[edges[-1]] == "exit", vehicle_id
        assert all((a, b) in turns for a, b in zip(edges, edges[1:], strict=False)), vehicle_id
        assert 0 <= float(depart) < 4 * 3600


def test_same_seed_gives_the_same_vehicles(tmp_path, grid_counts, grid_run):
    assert grid_run.output_dir is not None
    again = generate_flows(GRID, grid_counts, seed=7, output_dir=tmp_path / "again")
    generate_flows(GRID, grid_counts, seed=8, output_dir=tmp_path / "other")
    routes = vehicles(grid_run.output_dir / "routes.rou.xml")
    assert vehicles(tmp_path / "again" / "routes.rou.xml") == routes
    assert vehicles(tmp_path / "other" / "routes.rou.xml") != routes
    assert again.vehicles == grid_run.vehicles


def test_generated_traffic_runs_in_sumo(tmp_path, grid_run):
    simulated, numbers = simulate(grid_run, tmp_path)
    counts = requested(grid_run)

    assert numbers["vehicles_loaded"] == grid_run.vehicles
    assert numbers["vehicles_inserted"] == grid_run.vehicles
    assert numbers["vehicles_running"] == numbers["vehicles_waiting"] == 0
    assert numbers["teleports"] == 0
    # Random departures and turns on a few hours: totals follow the counts, but not exactly.
    total_ratio = simulated.to_numpy().sum() / counts.to_numpy().sum()
    assert 0.9 <= total_ratio <= 1.1
    ratio = simulated.sum() / counts.sum()
    assert ratio.between(0.7, 1.3).all(), ratio


def test_simulated_junction_traffic_matches_different_counts(tmp_path):
    hours = pd.date_range(START, periods=6, freq="h", name="datetime")
    counts = pd.DataFrame(
        {
            "J1": [400, 450, 500, 450, 400, 350],
            "J2": [150, 200, 250, 200, 150, 100],
            "J3": [200, 200, 150, 150, 200, 200],
            "J4": [80, 120, 160, 120, 80, 60],
        },
        index=hours,
        dtype=float,
    )
    run = generate_flows(GRID, counts, seed=1, departures="uniform", output_dir=tmp_path / "run")
    assert run.record["counts"] is None
    assert len(run.flows.adjusted_hours) > 0
    simulated, numbers = simulate(run, tmp_path)

    assert numbers["teleports"] == 0
    total_ratio = simulated.sum() / counts.sum()
    assert total_ratio.between(0.95, 1.05).all(), total_ratio
    hourly_ratio = simulated / counts
    assert ((hourly_ratio >= 0.8) & (hourly_ratio <= 1.2)).to_numpy().all(), hourly_ratio


def test_single_intersection_gets_every_requested_vehicle(tmp_path, counts_config):
    counts = generate_counts(counts_config, START, END, seed=3, scale=3.0).counts
    run = generate_flows(SINGLE, counts, seed=3, departures="uniform", output_dir=tmp_path / "run")
    simulated, numbers = simulate(run, tmp_path)

    assert numbers["teleports"] == 0
    # Every vehicle passes the junction once. Only the rounding to whole vehicles per entry
    # road, and vehicles crossing an hour boundary on the way, make a difference.
    assert abs(simulated["J1"].sum() - counts["J1"].sum()) <= 4
    assert (simulated["J1"] - counts["J1"]).abs().max() <= 3


def run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(REPO_ROOT / "scripts" / f"{name}.py"), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def test_scripts_generate_counts_then_flows_then_simulate(tmp_path, counts_config):
    result = run_script(
        "generate_counts", str(counts_config), "--start", START, "--end", END,
        "--seed", "5", "--output-dir", str(tmp_path / "counts"),
    )  # fmt: skip
    assert result.returncode == 0, result.stderr

    flows = [
        str(GRID), "--counts", str(tmp_path / "counts" / "counts.csv"), "--seed", "5",
        "--departures", "uniform",
    ]  # fmt: skip
    result = run_script("generate_flows", *flows)
    assert result.returncode == 0, result.stderr
    assert "not saved" in result.stdout
    assert sorted(path.name for path in tmp_path.iterdir()) == ["counts", "counts.toml", "data.csv"]

    result = run_script("generate_flows", *flows, "--output-dir", str(tmp_path / "run"))
    assert result.returncode == 0, result.stderr
    config = tmp_path / "run" / "simulation.sumocfg"
    assert "saved to" in result.stdout
    assert json.loads((tmp_path / "run" / "flows.json").read_text())["departures"] == "uniform"

    result = run_script("simulate", str(config), "--output-dir", str(tmp_path / "sim"))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "sim" / "simulation.json").is_file()
