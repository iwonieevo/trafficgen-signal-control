"""Simulate a run with every kind of controller in SUMO, and replay the simulations."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from trafficgen.control import replay, simulate
from trafficgen.rl import EnvSettings, make_env, scenario_files
from trafficgen.rl.training import train_agent

REPO_ROOT = Path(__file__).parents[2]
SCENARIOS = REPO_ROOT / "scenarios"


def make_run(directory: Path, scenario: str, routes: str) -> Path:
    """A run directory as the traffic generator writes it, with the demo routes of a scenario.

    The demo routes keep the test independent of the Kaggle data.
    """
    sumo = directory / "sumo"
    sumo.mkdir(parents=True)
    (sumo / "run.sumocfg").write_text(
        "<configuration><input>"
        f'<net-file value="{(SCENARIOS / scenario / routes.replace(".rou", ".net")).as_posix()}"/>'
        f'<route-files value="{(SCENARIOS / scenario / routes).as_posix()}"/>'
        "</input></configuration>",
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def grid_run(tmp_path) -> Path:
    return make_run(tmp_path / "run", "grid-2x2", "grid.rou.xml")


def train_short_agent(directory: Path, scenario_config: Path, delta_time: int = 5) -> Path:
    """Train a DQN agent for a few decisions: enough to save and load it."""
    settings = EnvSettings(num_seconds=120, delta_time=delta_time)
    env = make_env(scenario_files(scenario_config), settings)
    try:
        train_agent("dqn", env, 48, directory, 0, {})
    finally:
        env.close()
    return directory


@pytest.mark.parametrize("controller", ["network", "fixed-x1", "random"])
def test_simulation_is_stored_in_the_run_and_replays_the_same(grid_run, controller):
    sim_dir, record = simulate(grid_run, controller, seed=3)

    assert sim_dir == grid_run.resolve() / "sim" / f"{controller}-seed3"
    assert (sim_dir / "tripinfo.xml").is_file()
    assert json.loads((sim_dir / "simulation.json").read_text()) == record
    assert record["run"] == "../.."
    assert record["controller"]["name"] == controller
    assert record["seed"] == 3
    assert record["measures"]["vehicles"] > 0

    result = replay(sim_dir)
    assert result.changed == []
    assert result.differences == []


def test_controllers_change_the_outcome_of_the_same_demand(grid_run):
    _, network = simulate(grid_run, "network")
    _, tuned = simulate(grid_run, "fixed-x1")
    assert network["seconds"] == tuned["seconds"]
    assert network["measures"]["waiting_time_s"] != tuned["measures"]["waiting_time_s"]


def test_agent_runs_with_the_settings_it_was_trained_with(grid_run, tmp_path):
    agent = train_short_agent(tmp_path / "agent", SCENARIOS / "grid-2x2" / "grid.sumocfg", 10)

    sim_dir, record = simulate(grid_run, str(agent))

    assert record["controller"]["kind"] == "agent"
    assert record["env_settings"]["delta_time"] == 10
    assert record["measures"]["decisions"] == pytest.approx(record["seconds"] / 10, abs=1)
    assert replay(sim_dir).differences == []


def test_agent_for_other_traffic_lights_is_rejected(grid_run, tmp_path):
    agent = train_short_agent(
        tmp_path / "agent", SCENARIOS / "single-intersection" / "intersection.sumocfg"
    )
    with pytest.raises(ValueError, match="trained for the traffic lights"):
        simulate(grid_run, str(agent))


def test_script_simulates_and_replays(grid_run):
    script = str(REPO_ROOT / "scripts" / "simulate.py")
    run = subprocess.run(
        [sys.executable, script, str(grid_run), "--controller", "fixed-x1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "waiting time per vehicle" in run.stdout

    again = subprocess.run(
        [sys.executable, script, "--replay", str(grid_run / "sim" / "fixed-x1-seed1000")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert again.returncode == 0, again.stderr
    assert "same as the stored simulation" in again.stdout
