"""Simulate generated traffic with every kind of controller in SUMO, and replay it.

Everything runs on a copy of the grid in ``tmp_path``: the run, the tuned programs and the
agents are made by the tests and deleted with it. Agents are trained for a few decisions
only, enough to save, load and run them.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from trafficgen import generate_traffic
from trafficgen.control import replay, simulate
from trafficgen.rl import EnvSettings, make_env, scenario_files
from trafficgen.rl.training import train_agent
from trafficgen.scenarios import new_controller_dir

REPO_ROOT = Path(__file__).parents[2]
START, END = "2024-03-04T06:00", "2024-03-04T07:00"


def run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run a script of the repository."""
    command = [sys.executable, str(REPO_ROOT / "scripts" / f"{name}.py"), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=False)


@pytest.fixture
def run_dir(tmp_path, grid_config_path) -> Path:
    """One hour of generated traffic on a copy of the grid, with synthetic counts."""
    return generate_traffic(grid_config_path, START, END, tmp_path / "run", seed=3).output_dir


@pytest.fixture
def net_file(tmp_path) -> Path:
    """The copy of the network of the run; its controllers are in ``controllers/`` next to it."""
    return tmp_path / "grid-2x2" / "grid.net.xml"


def tune(run_dir: Path, name: str, *options: str) -> None:
    result = run_script("tune_fixed_time", str(run_dir), "--name", name, *options)
    assert result.returncode == 0, result.stderr


def train_short_agent(net_file: Path, name: str, config: Path, delta_time: int = 5) -> None:
    """Train a DQN agent on the traffic of a config for a few decisions."""
    env = make_env(scenario_files(config), EnvSettings(num_seconds=120, delta_time=delta_time))
    try:
        train_agent("dqn", env, 48, new_controller_dir(net_file, name), 0, {})
    finally:
        env.close()


@pytest.mark.parametrize("controller", ["network", "random", "tuned"])
def test_simulation_is_stored_in_the_run_and_replays_the_same(run_dir, controller):
    tune(run_dir, "tuned")

    simulation = simulate(run_dir, controller, seed=3)

    sim_dir = simulation.sim_dir
    assert sim_dir is not None
    assert sim_dir == run_dir.resolve() / "sim" / f"{controller}-seed3"
    assert (sim_dir / "tripinfo.xml").is_file()
    record = json.loads((sim_dir / "simulation.json").read_text())
    assert record == simulation.record
    assert record["run"] == "../.."
    assert record["controller"]["name"] == controller
    assert record["seed"] == 3
    assert record["measures"]["vehicles"] > 0

    result = replay(sim_dir)
    assert result.changed == []
    assert result.differences == []


def test_replay_notices_a_changed_controller(run_dir):
    tune(run_dir, "tuned")
    sim_dir = simulate(run_dir, "tuned").sim_dir
    assert sim_dir is not None
    tune(run_dir, "tuned", "--min-green", "20")

    result = replay(sim_dir)

    assert len(result.changed) == 1
    assert result.changed[0].endswith("programs.add.xml")


def test_agent_runs_with_the_settings_it_was_trained_with(run_dir, net_file):
    train_short_agent(net_file, "dqn-test", run_dir / "sumo" / "run.sumocfg", delta_time=10)

    simulation = simulate(run_dir, "dqn-test")

    record = simulation.record
    assert record["controller"]["kind"] == "agent"
    assert record["env_settings"]["delta_time"] == 10
    assert record["measures"]["decisions"] == pytest.approx(record["seconds"] / 10, abs=1)
    assert simulation.sim_dir is not None
    assert replay(simulation.sim_dir).differences == []


def test_agent_for_other_traffic_lights_is_rejected(run_dir, net_file, scenario_copy):
    single = scenario_copy("single-intersection") / "intersection.sumocfg"
    train_short_agent(net_file, "wrong", single)
    with pytest.raises(ValueError, match="trained for the traffic lights"):
        simulate(run_dir, "wrong")


def test_scenario_demo_is_simulated_but_not_stored():
    simulation = simulate("single-intersection", "random")
    assert simulation.sim_dir is None
    assert simulation.record["measures"]["vehicles"] > 0


def test_network_without_traffic_lights_runs_only_as_it_is():
    simulation = simulate("hello-world")
    assert simulation.record["env_settings"] is None
    assert simulation.record["measures"]["vehicles"] > 0
    with pytest.raises(ValueError, match="no traffic lights"):
        simulate("hello-world", "random")


def test_script_simulates_and_replays(run_dir):
    result = run_script("simulate", str(run_dir), "--controller", "random")
    assert result.returncode == 0, result.stderr
    assert "waiting time per vehicle" in result.stdout

    again = run_script("simulate", "--replay", str(run_dir / "sim" / "random-seed1000"))
    assert again.returncode == 0, again.stderr
    assert "same as the stored simulation" in again.stdout

    unknown = run_script("simulate", str(run_dir), "--controller", "nope")
    assert unknown.returncode != 0
    assert "Available: network, random" in unknown.stderr
