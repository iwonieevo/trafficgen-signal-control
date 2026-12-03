# Reinforcement learning

Agents learn to control the traffic lights of a network in SUMO, one agent per light. It is trained with DQN and PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) in a [Gymnasium](https://gymnasium.farama.org/) environment built on [sumo-rl](https://github.com/LucasAlegre/sumo-rl), and compared with fixed-time control on the same traffic.

```
scenario or generated runs --> environment --> training (DQN, PPO) --> scenarios/<name>/controllers/<agent>/
                                    |                                       |
                                    +---------- evaluation <----------------+
                              network and tuned programs, random, trained agents
```

Every scenario with traffic lights works, and its runs of the traffic generator: `single-intersection` with one agent, `grid-2x2` with four, which share one policy (see [Several traffic lights](#several-traffic-lights)). The scripts choose the setup from the number of traffic lights in the network.

## Running

Generate traffic first, as described in [traffic-generation.md](traffic-generation.md#running). The example below trains on ten hours of the first week of April and tests on three hours of the next week, all at 20 times the Kaggle volume:

```bash
# Training traffic: 10:00 and 16:00 on five weekdays. Test traffic: 10:00 on three days of the next week.
uv run python scripts/generate_traffic.py --config scenarios/single-intersection/scenario.toml --start 2017-04-03T10:00 --end 2017-04-03T11:00 --seed 1 --scale 20 --run train-x20-0403-10
# ... the same for the other hours, each with its own seed and run name

# Train. Each episode draws one of the runs.
uv run python scripts/train_agent.py scenarios/single-intersection/runs/train-x20-*/sumo/run.sumocfg --algorithm dqn --timesteps 36000 --name dqn-x20
uv run python scripts/train_agent.py scenarios/single-intersection/runs/train-x20-*/sumo/run.sumocfg --algorithm ppo --timesteps 36000 --name ppo-x20

# Compare on the test hours: every controller runs every run with every seed.
uv run python scripts/evaluate_agents.py scenarios/single-intersection/runs/test-x20-*/sumo/run.sumocfg --controllers network random dqn-x20 ppo-x20 --seeds 1000 1001 1002 --output results/single-intersection-x20.csv
```

The agents are saved as controllers of the scenario, in `scenarios/single-intersection/controllers/dqn-x20/` and `ppo-x20/`, and every script chooses them by name. Simulate one run with one controller, store the outcome in the run and watch it in sumo-gui with `scripts/simulate.py`, described in [simulation.md](simulation.md). `--delay` is in milliseconds per simulated second; raise it to follow the switching of the lights:

```bash
uv run python scripts/simulate.py scenarios/single-intersection/runs/test-x20-0410-10 --controller dqn-x20 --gui --delay 50
uv run python scripts/simulate.py scenarios/single-intersection/runs/test-x20-0410-10 --controller network --gui
```

The grid works the same way, with its own runs and agents:

```bash
uv run python scripts/generate_traffic.py --config scenarios/grid-2x2/scenario.toml --start 2017-04-03T10:00 --end 2017-04-03T11:00 --seed 1 --scale 12 --run train-x12-0403-10
# ... the other training and test hours
uv run python scripts/train_agent.py scenarios/grid-2x2/runs/train-x12-*/sumo/run.sumocfg --algorithm ppo --timesteps 57600 --name ppo-x12
uv run python scripts/evaluate_agents.py scenarios/grid-2x2/runs/test-x12-*/sumo/run.sumocfg --controllers network fixed-x12 random ppo-x12
uv run python scripts/simulate.py scenarios/grid-2x2/runs/test-x12-0410-10 --controller ppo-x12 --gui
```

`fixed-x12` is the fixed-time program tuned for that level; the tuned programs are made once with `scripts/tune_fixed_time.py`, see [sumo.md](sumo.md#fixed-time-baselines). Controllers and `results/` are generated and ignored by git. All options of the scripts are in [Scripts](#scripts).

## Scripts

Both take the traffic as scenario names, for the small demo demand of a scenario, or as `.sumocfg` files of runs of the traffic generator, `scenarios/<name>/runs/<run>/sumo/run.sumocfg`. All of it must be on one network.

### train_agent.py

Trains a DQN or PPO agent and saves it as a controller of the scenario of the traffic, in `controllers/<name>/`. An earlier controller of that name is replaced.

```bash
uv run python scripts/train_agent.py <traffic> [<traffic> ...] --algorithm dqn|ppo [options]
```

| Option | Meaning |
|---|---|
| `<traffic>` | Scenario names or `.sumocfg` files of runs. Each training episode draws one of them |
| `--algorithm` | `dqn` or `ppo`, required |
| `--name` | Name of the controller. Default `<algorithm>-seed<seed>`. Not `network` or `random` |
| `--timesteps` | Decisions to train on, counted over all lights, default 50000 |
| `--seed` | Seed of the training, default 0 |
| `--seconds` | Episode length. Default: the last departure of the route file of the episode |
| `--reward` | `diff-waiting-time` (default), `average-speed`, `queue` or `pressure` |
| `--hyperparameters` | Changes to the default hyperparameters as JSON, for example `'{"learning_rate": 0.0005}'` |

It prints what it trains on, then one line per training episode and where the agent was saved:

```text
training dqn agent dqn-x12: 57600 decisions, seed 0
  network     scenarios/grid-2x2/grid.net.xml, traffic lights A0, A1, B0, B1
  traffic     10 route files, one per episode: train-x12-0403-10, ...
  episodes    3597 s, a decision every 5 s per light: 2880 decisions per episode, about 20.0 episodes
  reward      diff-waiting-time
  output      scenarios/grid-2x2/controllers/dqn-x12
per episode: mean waiting time of the vehicles in the network and mean number of stopped vehicles, both lower is better
episode        decisions    waiting   stopped      elapsed         left
      1       2880   5%      2.3 s       9.0         43 s  13 min 37 s
...
```

`waiting` and `stopped` are means over the decisions of the episode, for the whole network, as sumo-rl reports them. They fall as the agent learns, but differ between route files, so compare episodes on the same traffic, or use `evaluate_agents.py` for the measures of [Evaluation](#evaluation). The total reward is not shown: the default reward, the change in waiting time, sums up to about 0 over an episode. PPO trains in whole rollouts of `n_steps` decisions per light, so it can run a little past `--timesteps`; the first line says by how much.

A trained agent is a directory with `model.zip`, `training.json` (algorithm, hyperparameters, traffic lights, traffic, settings, training time) and `monitor.csv` (the total reward and length of every training episode, for a learning curve).

### evaluate_agents.py

Runs every controller on every route file with every seed and prints the mean of every measure per controller.

```bash
uv run python scripts/evaluate_agents.py <traffic> [<traffic> ...] [options]
```

| Option | Meaning |
|---|---|
| `<traffic>` | Scenario names or `.sumocfg` files of runs. Every controller runs all of them |
| `--controllers` | Names of controllers, as in `simulate.py`: `network`, `random`, tuned programs or trained agents of the scenario. Default `network random` |
| `--seeds` | SUMO seeds, one episode each, default 1000 1001 1002 |
| `--seconds` | Episode length. Default: the last departure of each route file |
| `--output` | CSV file with one row per controller, route file and seed |

It prints each controller, then every episode with its waiting time as it finishes, then the table. Trained agents run with the settings they were trained with. One run with one controller, stored and replayable, also in sumo-gui, is `scripts/simulate.py`, see [simulation.md](simulation.md).

## Environment

`trafficgen.rl.make_env` creates the environment from one or more `ScenarioFiles`, read from a `.sumocfg` with `scenario_files`: a `SignalControlEnv`, a standard Gymnasium environment, for a network with one traffic light, and a `MultiSignalControlEnv` for several. Every `delta_time` seconds every agent chooses the next green phase of its light. sumo-rl inserts the yellow phase and keeps every green between `min_green` and `max_green`.

| | |
|---|---|
| Observation | 11 values from 0 to 1 on the single intersection: the current green phase (one-hot, 2), whether the minimum green has passed (1), and the density (4) and queue (4) of every incoming lane |
| Action | Index of the next green phase: one per green phase of the `tlLogic` of the network, 2 on the single intersection |
| Reward | `diff-waiting-time` by default: the decrease of the total waiting time on the incoming lanes of the light since the previous decision. Also `average-speed`, `queue`, `pressure` |
| Episode | Ends, as truncated, after `num_seconds`, by default at the last departure of the route file of the episode |

| Setting | Default | Meaning |
|---|---|---|
| `delta_time` | 5 s | Time between two decisions |
| `yellow_time` | 3 s | Yellow between two greens, as in the programs of the networks |
| `min_green`, `max_green` | 5 s, 60 s | Shortest and longest green |
| `fixed_time` | off | Run the programs of the network and ignore the actions: the fixed-time baseline |
| `additional_files` | none | SUMO additional files of every episode, for example tuned fixed-time programs |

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

### Several traffic lights

`MultiSignalControlEnv` has one agent per traffic light: `ts_ids` are the lights, sorted, and observations, actions and rewards are dicts keyed by them. All lights decide at the same time. On `grid-2x2` the four lights have the same phases and four incoming lanes each, so every light has the observation and action space of the single intersection.

```python
files = scenario_files(Path("scenarios/grid-2x2/grid.sumocfg"))
env = make_env(files, EnvSettings(num_seconds=600))
observations, _ = env.reset(seed=0)                      # {"A0": array, "A1": ..., "B0": ..., "B1": ...}
observations, rewards, done, info = env.step({ts: 0 for ts in env.ts_ids})
env.close()
```

Training uses **parameter sharing**: one network controls every light from the observation of that light. `trafficgen.rl.multi_agent.SharedPolicyVecEnv` presents the lights to Stable-Baselines3 as the environments of a vectorized environment, so DQN and PPO need no change and learn from four decisions per step. Each light maximizes its own reward, so the lights cooperate only through the traffic they send each other. The lights must have the same observation and action space, which `MultiSignalControlEnv` checks.

## Training

`trafficgen.rl.training.train_agent` trains DQN or PPO with an `MlpPolicy`, a small fully connected network on the observation. The defaults are a starting point for tuning, not tuned values:

| Algorithm | Defaults | Source |
|---|---|---|
| DQN | learning rate 0.001, learning from the first step, an update every decision, target network every 500 decisions, exploration from 5% to 1% | The single intersection example of sumo-rl |
| PPO | updates every 720 decisions (one hour of traffic), batches of 60, otherwise the Stable-Baselines3 defaults | Stable-Baselines3 |

On a network with several lights, `total_timesteps` counts the decisions of all lights, so 2880 timesteps are one hour of traffic on the grid, and `monitor.csv` has one row per light and episode. PPO collects `n_steps` decisions per light, 2880 per update on the grid.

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

Trained agents choose the most likely action. `network` is the program of the network: on both scenarios, 42 s of green per direction in a 90 s cycle, with offset 0 on the grid. `random` takes a random action every decision.

## Results

### Single intersection, x20

The commands of [Running](#running): DQN and PPO trained for 36000 decisions (50 hours of traffic, about 30 minutes each on a laptop) on ten hours of 2017-04-03 to 2017-04-07, 10:00 and 16:00, at 20 times the Kaggle volume, about 1500 to 2150 vehicles per hour. Tested on 10:00 of 2017-04-10, 11 and 12, which no agent saw in training, with three SUMO seeds each: nine episodes per controller.

| Controller | Waiting time | Time loss | Depart delay | Vehicles |
|---|---|---|---|---|
| Fixed-time, 90 s cycle | 32.1 s (+/- 7.6) | 45.1 s | 47.3 s | 1581 |
| Random | 21.1 s (+/- 7.3) | 39.0 s | 15.6 s | 1622 |
| DQN | **13.8 s** (+/- 6.0) | 33.3 s | 8.4 s | 1625 |
| PPO | **14.0 s** (+/- 5.5) | 33.7 s | 6.6 s | 1627 |

Means per vehicle over the nine episodes, in brackets the standard deviation between episodes. Per test day, the waiting time of DQN is 9.9 s, 21.8 s and 9.7 s, against 27.2 s, 42.1 s and 27.1 s with the fixed-time program: the order of the controllers is the same on every day.

What this shows, and what it does not:

- Both agents wait less than half as long as with the fixed-time program, and about a third less than with random actions. DQN and PPO end up close to each other.
- Random actions beat the fixed-time program. With a decision every 5 s and at least 5 s of green, random switching works like a short cycle, and the 90 s cycle is too long for this volume: the tuning of the grid in [sumo.md](sumo.md) found the same. So the fixed-time program here is a weak baseline, and the gain against a tuned program will be smaller.
- One training seed per algorithm and three test hours: a direction, not a result to report without more seeds.
- Fewer vehicles enter the network with the fixed-time program, because its queues block the entry lanes; the waiting time of the vehicles that never entered is not counted, so it favours the fixed-time program, not the agents.

### Grid 2x2, x12

The grid commands of [Running](#running): one shared policy for the four lights, DQN and PPO trained for 57600 decisions over all lights (20 hours of traffic, about 16 minutes each on a laptop) on the same ten hours as the single intersection, at 12 times the Kaggle volume, about 890 to 1320 vehicles per hour in the whole grid. Tested on 10:00 of 2017-04-10, 11 and 12 with three SUMO seeds each, on the network as it was before [#22](https://github.com/iwonieevo/trafficgen-signal-control/pull/22), with 100 m entry roads, and the default programs, offset 0. The entry roads are 300 m long now, so these numbers come from the earlier network.

| Controller | Waiting time | Time loss | Depart delay | Vehicles |
|---|---|---|---|---|
| Fixed-time, 90 s cycle | 24.3 s (+/- 2.2) | 35.5 s | 1.3 s | 977 |
| Random | 17.2 s (+/- 3.1) | 33.3 s | 3.9 s | 976 |
| DQN, shared | **6.9 s** (+/- 3.5) | 19.0 s | 2.0 s | 976 |
| PPO, shared | **7.7 s** (+/- 2.8) | 20.2 s | 1.1 s | 978 |

Per test day, DQN waits 4.7 s, 11.5 s and 4.4 s, against 25.9 s, 25.5 s and 21.4 s with the fixed-time programs. As on the single intersection, both agents wait about a third as long as with the default programs, and the default programs are untuned. The tuned programs of [sumo.md](sumo.md#fixed-time-baselines) halve the waiting time at x12 on their run (28.6 s to 14.6 s, on the network with 300 m entries and six morning hours), so they are the baseline to compare with: `--controllers fixed-x12`. The same limits as above apply: one training seed and three test hours.

## Next steps

- **A tuned fixed-time baseline.** The 90 s program of the network is not tuned for any volume. The programs from Webster's method for `grid-2x2` ([sumo.md](sumo.md#fixed-time-baselines)) show how much tuning changes; the single intersection needs the same, or the comparison runs on the grid.
- **Cooperation on the grid.** The shared policy sees only its own junction. Observations of neighbouring lights, or a reward of the whole network, may let the lights coordinate, as the offsets of the fixed-time programs do.
- **Tuning.** Training length, learning rates, `delta_time`, the reward, and several training seeds per algorithm, since one seed shows a direction and not a result.
- **More traffic levels.** Training and testing at the levels of the fixed-time baselines, x1, x7, x12 and x16, and across the day.
- **The actuated baseline** for the comparison of milestone E5.

## Code

| Path | Contents |
|---|---|
| `src/trafficgen/rl/env.py` | The single and multi agent environments, settings, and reading the scenario files |
| `src/trafficgen/rl/multi_agent.py` | One shared policy for all lights: the lights as a vectorized environment |
| `src/trafficgen/rl/training.py` | DQN and PPO, their default hyperparameters, saving and loading agents |
| `src/trafficgen/rl/evaluation.py` | Running episodes, reading the trips, comparing and summarizing controllers |
| `scripts/train_agent.py`, `scripts/evaluate_agents.py` | Training and evaluation from the command line, see [Scripts](#scripts). Simulating one run with an agent, also in sumo-gui, is `scripts/simulate.py`, see [simulation.md](simulation.md) |
| `tests/main/test_rl_*.py`, `tests/sumo/test_rl_*.py` | Tests without and with SUMO, including short training on the single intersection and the grid |
