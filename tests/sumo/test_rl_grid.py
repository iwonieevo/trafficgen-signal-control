"""Run the multi agent environment and shared policy training on the 2x2 grid in SUMO."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from signalcontrol.rl import EnvSettings, MultiSignalControlEnv, make_env, run_episode
from signalcontrol.rl.multi_agent import SharedPolicyVecEnv
from signalcontrol.rl.training import load_agent, train_agent
from signalcontrol.sumo import read_simulation_config

GRID = read_simulation_config(
    Path(__file__).parents[2] / "examples" / "simulation_configs" / "grid-2x2-manual"
    / "simulation.sumocfg"
)  # fmt: skip
SHORT = EnvSettings(num_seconds=120)
LIGHTS = ["A0", "A1", "B0", "B1"]


@pytest.fixture
def grid():
    """A short episode of the grid: 120 s, so 24 decisions per light."""
    environment = make_env(GRID, SHORT)
    assert isinstance(environment, MultiSignalControlEnv)
    yield environment
    environment.close()


def test_grid_has_one_agent_per_traffic_light(grid):
    assert grid.ts_ids == LIGHTS
    assert grid.action_space.n == 2
    observations, _ = grid.reset(seed=0)
    assert set(observations) == set(LIGHTS)
    assert all(grid.observation_space.contains(obs) for obs in observations.values())


def test_grid_episode_ends_after_num_seconds(grid):
    grid.reset(seed=0)
    steps, done = 0, False
    while not done:
        observations, rewards, done, _ = grid.step({ts: 1 for ts in LIGHTS})
        steps += 1
        assert set(rewards) == set(LIGHTS)
    assert steps == 24


def test_shared_policy_vec_env_steps_every_light(grid):
    vec = SharedPolicyVecEnv(grid)
    vec.seed(0)
    observations = vec.reset()
    assert observations.shape == (4, *grid.observation_space.shape)
    for _ in range(23):
        observations, rewards, dones, _ = vec.step(np.zeros(4, dtype=int))
        assert rewards.shape == (4,)
        assert not dones.any()
    observations, rewards, dones, infos = vec.step(np.zeros(4, dtype=int))
    # The last step ends the episode for every light and starts the next one.
    assert dones.all()
    assert all(info["TimeLimit.truncated"] for info in infos)
    assert all("terminal_observation" in info for info in infos)


def test_fixed_time_runs_every_light_on_its_program():
    fixed = make_env(GRID, EnvSettings(num_seconds=120, fixed_time=True))
    try:
        result = run_episode(fixed, None, seed=0)
    finally:
        fixed.close()
    assert result["decisions"] == 24
    assert result["vehicles"] > 0


def test_shared_policy_is_trained_saved_and_loaded(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="signalcontrol.rl.training")
    model_file = train_agent(
        "ppo", make_env(GRID, SHORT), 192, tmp_path, 0, {"n_steps": 24, "batch_size": 32}
    )
    record = json.loads((tmp_path / "controller.json").read_text())
    assert record["traffic_lights"] == LIGHTS
    # One monitor row per light and episode: 192 decisions are two episodes of four lights.
    assert len((tmp_path / "monitor.csv").read_text().splitlines()) == 2 + 8
    # The progress of every episode shows the traffic of the whole network.
    episodes = [line for line in caplog.messages if line.lstrip().startswith(("1 ", "2 "))]
    assert len(episodes) == 2
    # progress.csv has the same episodes, with the traffic of the whole network.
    progress = (tmp_path / "progress.csv").read_text().splitlines()
    assert progress[0] == "episode,traffic,decisions,waiting_time_s,stopped,elapsed_s"
    assert [line.split(",")[:3] for line in progress[1:]] == [
        ["1", GRID.route_file.parent.name, "96"],
        ["2", GRID.route_file.parent.name, "192"],
    ]
    assert all(" s " in line for line in episodes)

    _, policy = load_agent(model_file, "ppo")
    environment = make_env(GRID, SHORT)
    try:
        first = run_episode(environment, policy, seed=1)
        second = run_episode(environment, policy, seed=1)
    finally:
        environment.close()
    assert first == second
