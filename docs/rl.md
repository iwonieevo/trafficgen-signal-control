# Reinforcement learning

Agents learn to control the traffic lights of a network in SUMO, one agent per light. It is trained with DQN and PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) in a [Gymnasium](https://gymnasium.farama.org/) environment built on [sumo-rl](https://github.com/LucasAlegre/sumo-rl), and compared with fixed-time control on the same traffic.

```
simulation configs --> environment --> training (DQN, PPO) --> <output dir>/controller.json, model.zip
                            |                                       |
                            +------ simulate.py, one controller <----+
                      network, random, tuned programs, trained agents
```

Every network with traffic lights works: `single-intersection` with one agent, `grid-2x2` with four, which share one policy (see [Several traffic lights](#several-traffic-lights)). The traffic is given as simulation configs, `.sumocfg` files written by `scripts/generate_flows.py` or by hand, as described in [simulation.md](simulation.md). The scripts choose the setup from the number of traffic lights in the network.

## Running

A short demo agent on the generated example traffic of the grid, about a minute of training:

```bash
uv run python scripts/train_agent.py examples/simulation_configs/grid-2x2-x12/simulation.sumocfg --algorithm dqn --timesteps 2880 --output-dir outputs/controllers/dqn-demo
uv run python scripts/simulate.py examples/simulation_configs/grid-2x2-x12/simulation.sumocfg --controller outputs/controllers/dqn-demo/controller.json --gui
```

For experiments, generate training and test traffic first, as described in [traffic-generation.md](traffic-generation.md#running). The example below trains on ten hours of the first week of April and tests on three hours of the next week, all at 20 times the Kaggle volume. Every hour is a simulation config of its own, so every training episode draws one hour:

```bash
# Training traffic: 10:00 and 16:00 on five weekdays, each hour with its own seed.
uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-03T10:00 --end 2017-04-03T11:00 --seed 1 --scale 20 --output-dir outputs/counts/x20-0403-10
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/single-intersection.toml --counts outputs/counts/x20-0403-10/counts.csv --seed 1 --output-dir outputs/traffic/single-train-x20-0403-10
# ... the same for the other training hours, and for the test hours into outputs/traffic/single-test-x20-*

# Train. Each episode draws one of the simulation configs.
uv run python scripts/train_agent.py outputs/traffic/single-train-x20-*/simulation.sumocfg --algorithm dqn --timesteps 36000 --output-dir outputs/controllers/single-dqn-x20
uv run python scripts/train_agent.py outputs/traffic/single-train-x20-*/simulation.sumocfg --algorithm ppo --timesteps 36000 --output-dir outputs/controllers/single-ppo-x20

# Simulate one test hour with an agent, and watch it in sumo-gui.
uv run python scripts/simulate.py outputs/traffic/single-test-x20-0410-10/simulation.sumocfg --controller outputs/controllers/single-dqn-x20/controller.json --gui --delay 50
```

`--delay` is in milliseconds per simulated second; raise it to follow the switching of the lights. The grid works the same way, with the flows config `grid-2x2.toml`, its own traffic and agents, and `--timesteps` counted over its four lights:

```bash
uv run python scripts/train_agent.py outputs/traffic/grid-train-x12-*/simulation.sumocfg --algorithm ppo --timesteps 57600 --output-dir outputs/controllers/grid-ppo-x12
```

Comparing the agents with other controllers is described in [Evaluation](#evaluation). The tuned fixed-time programs of the grid, such as `fixed-x12`, are made with `scripts/tune_fixed_time.py`, see [sumo.md](sumo.md#fixed-time-baselines). Everything in `outputs/` is generated and ignored by git.

## Scripts

### train_agent.py

Trains a DQN or PPO agent and saves it as a controller in `--output-dir`.

```bash
uv run python scripts/train_agent.py SIMULATION_CONFIG [SIMULATION_CONFIG ...] --output-dir DIR --algorithm dqn|ppo [options]
```

| Option | Meaning |
|---|---|
| `SIMULATION_CONFIG` | `.sumocfg` files, all on one network. Each training episode draws one of them |
| `--output-dir` | Directory of the controller, required. Its name is the name of the controller |
| `--algorithm` | `dqn` or `ppo`, required |
| `--timesteps` | Decisions to train on, counted over all lights, default 50000 |
| `--seed` | Seed of the training, default 0 |
| `--seconds` | Episode length. Default: the last departure of the routes of the episode |
| `--reward` | `diff-waiting-time` (default), `average-speed`, `queue` or `pressure` |
| `--hyperparameters` | Changes to the default hyperparameters as JSON, for example `'{"learning_rate": 0.0005}'` |

It prints what it trains on, then one line per training episode, where the agent was saved and how to simulate it:

```text
training dqn agent grid-dqn-x12: 57600 decisions, seed 0
  network     examples/nets/grid-2x2.net.xml, traffic lights A0, A1, B0, B1
  traffic     10 simulation configs, one per episode: grid-train-x12-0403-10, ... and 6 more
  episodes    3597 s, a decision every 5 s per light: 2880 decisions per episode, about 20.0 episodes
  reward      diff-waiting-time
  output      outputs/controllers/grid-dqn-x12
per episode: mean waiting time of the vehicles in the network and mean number of stopped vehicles, both lower is better
episode        decisions    waiting   stopped      elapsed         left
      1       2880   5%      2.3 s       9.0         43 s  13 min 37 s
...
```

`waiting` and `stopped` are means over the decisions of the episode, for the whole network, as sumo-rl reports them. They fall as the agent learns, but differ between simulation configs, so compare episodes on the same traffic, or simulate the agent for the measures of [Evaluation](#evaluation). The total reward is not shown: the default reward, the change in waiting time, sums up to about 0 over an episode. PPO trains in whole rollouts of `n_steps` decisions per light, so it can run a little past `--timesteps`; the first line says by how much.

A trained agent is a directory with `model.zip`, `controller.json`, `monitor.csv` (the total reward and length of every training episode, from Stable-Baselines3) and `progress.csv` (the lines above as a table, for a learning curve: `episode`, `traffic` (the name of the simulation config the episode drew), `decisions` so far, `waiting_time_s`, `stopped`, `elapsed_s`). Both CSV files grow while the agent trains, so a long training can be followed with them. `controller.json` has the kind `agent`, the network and its SHA-256, the traffic lights, under `agent` the algorithm and the environment settings it runs with, and under `made_by` the simulation configs, timesteps, seed, episode length, hyperparameters and training time. See [simulation.md](simulation.md#controllers).

## Environment

`signalcontrol.rl.make_env` creates the environment from one or more `SimulationFiles`, read from a `.sumocfg` with `signalcontrol.sumo.read_simulation_config`: a `SignalControlEnv`, a standard Gymnasium environment, for a network with one traffic light, and a `MultiSignalControlEnv` for several. Every `delta_time` seconds every agent chooses the next green phase of its light. sumo-rl inserts the yellow phase and keeps every green between `min_green` and `max_green`.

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

With several simulation configs, `reset(seed=...)` draws the route file of one of them and seeds SUMO, so a seed fixes the whole episode. Without a seed, as during training, every episode still draws a route file and a SUMO seed from the generator of the last seed. `reset(options={"route_file": path})` runs a given file.

```python
from signalcontrol.rl import EnvSettings, make_env
from signalcontrol.sumo import read_simulation_config

files = read_simulation_config("examples/simulation_configs/single-intersection-manual/simulation.sumocfg")
env = make_env(files, EnvSettings(num_seconds=600))
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

### Several traffic lights

`MultiSignalControlEnv` has one agent per traffic light: `ts_ids` are the lights, sorted, and observations, actions and rewards are dicts keyed by them. All lights decide at the same time. On `grid-2x2` the four lights have the same phases and four incoming lanes each, so every light has the observation and action space of the single intersection.

```python
files = read_simulation_config("examples/simulation_configs/grid-2x2-manual/simulation.sumocfg")
env = make_env(files, EnvSettings(num_seconds=600))
observations, _ = env.reset(seed=0)                      # {"A0": array, "A1": ..., "B0": ..., "B1": ...}
observations, rewards, done, info = env.step({ts: 0 for ts in env.ts_ids})
env.close()
```

Training uses **parameter sharing**: one network controls every light from the observation of that light. `signalcontrol.rl.multi_agent.SharedPolicyVecEnv` presents the lights to Stable-Baselines3 as the environments of a vectorized environment, so DQN and PPO need no change and learn from four decisions per step. Each light maximizes its own reward, so the lights cooperate only through the traffic they send each other. The lights must have the same observation and action space, which `MultiSignalControlEnv` checks.

## Training

`signalcontrol.rl.training.train_agent` trains DQN or PPO with an `MlpPolicy`, a small fully connected network on the observation. The defaults are a starting point for tuning, not tuned values:

| Algorithm | Defaults | Source |
|---|---|---|
| DQN | learning rate 0.001, learning from the first step, an update every decision, target network every 500 decisions, exploration from 5% to 1% | The single intersection example of sumo-rl |
| PPO | updates every 720 decisions (one hour of traffic), batches of 60, otherwise the Stable-Baselines3 defaults | Stable-Baselines3 |

On a network with several lights, `total_timesteps` counts the decisions of all lights, so 2880 timesteps are one hour of traffic on the grid, and `monitor.csv` has one row per light and episode. PPO collects `n_steps` decisions per light, 2880 per update on the grid.

PyTorch is installed as a CPU build: the networks are small, and SUMO takes most of the training time. One hour of traffic, 720 decisions, takes about 25 seconds of DQN training on a laptop.

## Evaluation

Controllers are compared on the same traffic: the same simulation config and SUMO seed. `scripts/simulate.py` runs one simulation config with one controller and one seed, and `signalcontrol.simulation.simulate` does the same from code, so a comparison is a loop over them. Storing every simulation keeps its `simulation.json` and `tripinfo.xml`:

```python
from pathlib import Path

import pandas as pd

from signalcontrol.simulation import simulate

configs = sorted(Path("outputs/traffic").glob("single-test-x20-*/simulation.sumocfg"))
controllers = ["network", "random", "outputs/controllers/single-dqn-x20/controller.json", "outputs/controllers/single-ppo-x20/controller.json"]
rows = []
for config in configs:
    for controller in controllers:
        for seed in (1000, 1001, 1002):
            name = Path(controller).parent.name if controller.endswith(".json") else controller
            output = Path("outputs/sim") / f"{config.parent.name}-{name}-seed{seed}"
            record = simulate(config, controller, seed=seed, output_dir=output).record
            rows.append({"controller": name, "traffic": config.parent.name, "seed": seed, **record["measures"]})
results = pd.DataFrame(rows)
results.groupby("controller", sort=False).mean(numeric_only=True)
```

The measures come from the trips SUMO writes for every vehicle, so they do not depend on the reward an agent was trained on:

| Measure | Meaning |
|---|---|
| `waiting_time_s` | Time standing, mean per vehicle |
| `time_loss_s` | Time lost against driving at the desired speed |
| `travel_time_s` | Time from departure to arrival |
| `depart_delay_s` | Time waited outside the network because the entry lane was full |

Vehicles still on the way when an episode ends are included with what they have reached so far, and counted in `unfinished`. Vehicles that could not enter the network before the end are not counted at all, so with long queues outside the network, compare `vehicles` too.

Trained agents choose the most likely action, with the settings they were trained with. `network` is the program of the network: on both example networks, 42 s of green per direction in a 90 s cycle, with offset 0 on the grid. `random` takes a random action every decision, seeded with the SUMO seed.

## Results

### Single intersection, x20

Trained with the setup of [Running](#running), measured with the scripts of that time (`evaluate_agents.py`, since replaced by the loop of [Evaluation](#evaluation), with the same measures): DQN and PPO trained for 36000 decisions (50 hours of traffic, about 30 minutes each on a laptop) on ten hours of 2017-04-03 to 2017-04-07, 10:00 and 16:00, at 20 times the Kaggle volume, about 1500 to 2150 vehicles per hour. Tested on 10:00 of 2017-04-10, 11 and 12, which no agent saw in training, with three SUMO seeds each: nine episodes per controller.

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

The grid setup of [Running](#running), measured the same way: one shared policy for the four lights, DQN and PPO trained for 57600 decisions over all lights (20 hours of traffic, about 16 minutes each on a laptop) on the same ten hours as the single intersection, at 12 times the Kaggle volume, about 890 to 1320 vehicles per hour in the whole grid. Tested on 10:00 of 2017-04-10, 11 and 12 with three SUMO seeds each, on the network as it was before [#22](https://github.com/iwonieevo/trafficgen-signal-control/pull/22), with 100 m entry roads, and the default programs, offset 0. The entry roads are 300 m long now, so these numbers come from the earlier network.

| Controller | Waiting time | Time loss | Depart delay | Vehicles |
|---|---|---|---|---|
| Fixed-time, 90 s cycle | 24.3 s (+/- 2.2) | 35.5 s | 1.3 s | 977 |
| Random | 17.2 s (+/- 3.1) | 33.3 s | 3.9 s | 976 |
| DQN, shared | **6.9 s** (+/- 3.5) | 19.0 s | 2.0 s | 976 |
| PPO, shared | **7.7 s** (+/- 2.8) | 20.2 s | 1.1 s | 978 |

Per test day, DQN waits 4.7 s, 11.5 s and 4.4 s, against 25.9 s, 25.5 s and 21.4 s with the fixed-time programs. As on the single intersection, both agents wait about a third as long as with the default programs, and the default programs are untuned. The tuned programs of [sumo.md](sumo.md#fixed-time-baselines) nearly halve the waiting time at x12 on their run (29.0 s to 16.6 s, on the network with 300 m entries and six morning hours), so they are the baseline to compare with. The same limits as above apply: one training seed and three test hours.

## Next steps

- **Against the tuned fixed-time programs.** The results above are against the 90 s program of the network, which is not tuned for any volume. The grid has tuned programs for every traffic level ([sumo.md](sumo.md#fixed-time-baselines)) and the single intersection has none, so the comparison with them runs on the grid.
- **Cooperation on the grid.** The shared policy sees only its own junction. Observations of neighbouring lights, or a reward of the whole network, may let the lights coordinate, as the offsets of the fixed-time programs do.
- **Tuning.** Training length, learning rates, `delta_time`, the reward, and several training seeds per algorithm, since one seed shows a direction and not a result.
- **More traffic levels.** Training and testing at the levels of the fixed-time baselines, x1, x7, x12 and x16, and across the day.
- **The actuated baseline** for the comparison of milestone E5.

## Code

| Path | Contents |
|---|---|
| `src/signalcontrol/rl/env.py` | The single and multi agent environments and their settings |
| `src/signalcontrol/rl/multi_agent.py` | One shared policy for all lights: the lights as a vectorized environment |
| `src/signalcontrol/rl/training.py` | DQN and PPO, their default hyperparameters, saving an agent as a controller and loading it |
| `src/signalcontrol/rl/evaluation.py` | Running an episode, reading the trips |
| `scripts/train_agent.py` | Training from the command line, see [Scripts](#scripts). Simulating with an agent, also in sumo-gui, is `scripts/simulate.py`, see [simulation.md](simulation.md) |
| `tests/main/test_rl_*.py`, `tests/sumo/test_rl_*.py` | Tests without and with SUMO, including short training on the single intersection and the grid |
