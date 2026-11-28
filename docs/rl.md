# Reinforcement learning

An agent learns to control the traffic light of a junction in SUMO. It is trained with DQN and PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) in a [Gymnasium](https://gymnasium.farama.org/) environment built on [sumo-rl](https://github.com/LucasAlegre/sumo-rl), and compared with fixed-time control on the same traffic.

```
scenario or generated runs --> environment --> training (DQN, PPO) --> models/<agent>/
                                    |                                       |
                                    +---------- evaluation <----------------+
                                       fixed-time, random and trained agents
```

The environment controls one traffic light, so it works on `single-intersection` and on runs of it. `grid-2x2` has four traffic lights and needs a multi-agent setup, see [next steps](#next-steps).

## Running

Generate traffic first, as described in [traffic-generation.md](traffic-generation.md#running). The example below trains on ten hours of the first week of April and tests on three hours of the next week, all at 20 times the Kaggle volume:

```bash
# Training traffic: 10:00 and 16:00 on five weekdays. Test traffic: 10:00 on three days of the next week.
uv run python scripts/generate_traffic.py --config scenarios/single-intersection/scenario.toml --start 2017-04-03T10:00 --end 2017-04-03T11:00 --seed 1 --scale 20 --run train-x20-0403-10
# ... the same for the other hours, each with its own seed and run name

# Train. Each episode draws one of the runs.
uv run python scripts/train_agent.py scenarios/single-intersection/runs/train-x20-*/sumo/run.sumocfg --algorithm dqn --timesteps 36000 --output-dir models/single-intersection/dqn-x20
uv run python scripts/train_agent.py scenarios/single-intersection/runs/train-x20-*/sumo/run.sumocfg --algorithm ppo --timesteps 36000 --output-dir models/single-intersection/ppo-x20

# Compare on the test hours: every controller runs every run with every seed.
uv run python scripts/evaluate_agents.py scenarios/single-intersection/runs/test-x20-*/sumo/run.sumocfg --controllers fixed random models/single-intersection/dqn-x20 models/single-intersection/ppo-x20 --seeds 1000 1001 1002 --output results/single-intersection-x20.csv
```

Watch a controller in SUMO-GUI. `--delay` is in milliseconds per simulated second; raise it to follow the switching of the lights:

```bash
uv run python scripts/watch_agent.py scenarios/single-intersection/runs/test-x20-0410-10/sumo/run.sumocfg models/single-intersection/dqn-x20 --seconds 600 --delay 50
uv run python scripts/watch_agent.py scenarios/single-intersection/runs/test-x20-0410-10/sumo/run.sumocfg fixed --seconds 600
```

A scenario name such as `single-intersection` can be used instead of the `.sumocfg` files, which runs its small fixed demand. `models/` and `results/` are ignored by git.

| Script | Options |
|---|---|
| `train_agent.py` | `--algorithm dqn\|ppo` (required), `--timesteps` (decisions, default 50000), `--seed`, `--seconds` (episode length, default: the last departure of the run), `--reward`, `--hyperparameters` (JSON, changes to the defaults), `--output-dir` |
| `evaluate_agents.py` | `--controllers` (`fixed`, `random` or agent directories, default `fixed random`), `--seeds` (default 1000 1001 1002), `--seconds`, `--output` (CSV of every episode) |

A trained agent is a directory with `model.zip`, `training.json` (algorithm, hyperparameters, traffic, settings, training time) and `monitor.csv` (the total reward and length of every training episode, for a learning curve).

## Environment

`trafficgen.rl.make_env` creates the environment from one or more `ScenarioFiles`, read from a `.sumocfg` with `scenario_files`. Every `delta_time` seconds the agent chooses the next green phase. sumo-rl inserts the yellow phase and keeps every green between `min_green` and `max_green`.

| | |
|---|---|
| Observation | 11 values from 0 to 1 on the single intersection: the current green phase (one-hot, 2), whether the minimum green has passed (1), and the density (4) and queue (4) of every incoming lane |
| Action | Index of the next green phase: one per green phase of the `tlLogic` of the network, 2 on the single intersection |
| Reward | `diff-waiting-time` by default: the decrease of the total waiting time since the previous decision. Also `average-speed`, `queue`, `pressure` |
| Episode | Ends, as truncated, after `num_seconds`, by default at the last departure of the route file of the episode |

| Setting | Default | Meaning |
|---|---|---|
| `delta_time` | 5 s | Time between two decisions |
| `yellow_time` | 3 s | Yellow between two greens, as in the programs of the networks |
| `min_green`, `max_green` | 5 s, 60 s | Shortest and longest green |
| `fixed_time` | off | Run the program of the network and ignore the actions: the fixed-time baseline |

With several route files, `reset(seed=...)` draws one of them and seeds SUMO, so a seed fixes the whole episode. Without a seed, as during training, every episode still draws a route file and a SUMO seed from the generator of the last seed. `reset(options={"route_file": path})` runs a given file.

```python
from pathlib import Path

from trafficgen.rl import EnvSettings, make_env, scenario_files

files = scenario_files(Path("scenarios/single-intersection/intersection.sumocfg"))
env = make_env(files, EnvSettings(num_seconds=600))
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

## Training

`trafficgen.rl.training.train_agent` trains DQN or PPO with an `MlpPolicy`, a small fully connected network on the observation. The defaults are a starting point for tuning, not tuned values:

| Algorithm | Defaults | Source |
|---|---|---|
| DQN | learning rate 0.001, learning from the first step, an update every decision, target network every 500 decisions, exploration from 5% to 1% | The single intersection example of sumo-rl |
| PPO | updates every 720 decisions (one hour of traffic), batches of 60, otherwise the Stable-Baselines3 defaults | Stable-Baselines3 |

PyTorch is installed as a CPU build: the networks are small, and SUMO takes most of the training time. One hour of traffic, 720 decisions, takes about 25 seconds of DQN training on a laptop.

## Evaluation

`trafficgen.rl.evaluate` runs every controller on the same episodes: the same route file and SUMO seed. The measures come from the trips SUMO writes for every vehicle, so they do not depend on the reward an agent was trained on:

| Measure | Meaning |
|---|---|
| `waiting_time_s` | Time standing, mean per vehicle |
| `time_loss_s` | Time lost against driving at the desired speed |
| `travel_time_s` | Time from departure to arrival |
| `depart_delay_s` | Time waited outside the network because the entry lane was full |

Vehicles still on the way when an episode ends are included with what they have reached so far, and counted in `unfinished`. Vehicles that could not enter the network before the end are not counted at all, so with long queues outside the network, compare `vehicles` too.

Trained agents choose the most likely action. `fixed` is the program of the network: on the single intersection, 42 s of green per direction in a 90 s cycle. `random` takes a random action every decision.

## Results

[RESULTS]

## Next steps

- **A tuned fixed-time baseline.** The 90 s program of the network is not tuned for any volume. The programs from Webster's method for `grid-2x2` ([#23](https://github.com/iwonieevo/trafficgen-signal-control/pull/23)) show how much tuning changes; the single intersection needs the same, or the comparison runs on the grid.
- **The grid.** `grid-2x2` has four traffic lights: one agent per light, with shared or separate networks, through the multi-agent interface of sumo-rl.
- **Tuning.** Training length, learning rates, `delta_time`, the reward, and several training seeds per algorithm, since one seed shows a direction and not a result.
- **More traffic levels.** Training and testing at the levels of the fixed-time baselines, x1, x7, x12 and x16, and across the day.
- **The actuated baseline** for the comparison of milestone E5.

## Code

| Path | Contents |
|---|---|
| `src/trafficgen/rl/env.py` | The environment, settings, and reading the scenario files |
| `src/trafficgen/rl/training.py` | DQN and PPO, their default hyperparameters, saving and loading agents |
| `src/trafficgen/rl/evaluation.py` | Running episodes, reading the trips, comparing and summarizing controllers |
| `scripts/train_agent.py`, `scripts/evaluate_agents.py`, `scripts/watch_agent.py` | Training, evaluation and watching a controller in SUMO-GUI from the command line |
| `tests/main/test_rl_*.py`, `tests/sumo/test_rl_env_simulation.py` | Tests without and with SUMO, including short training of both algorithms |
