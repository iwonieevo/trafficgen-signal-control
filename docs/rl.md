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

`notebooks/rl_training.ipynb` walks through these steps on the grid: training a DQN and a PPO agent on three hours of generated traffic, their progress per episode from `progress.csv` and `monitor.csv`, `controller.json`, simulating and replaying an agent, an agent refused on another network, and watching it in sumo-gui, with screenshots.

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

Vehicles still on the way when an episode ends are included with what they have reached so far, and counted in `unfinished`. Vehicles that could not enter the network before the end are not counted at all, so with long queues outside the network, compare `vehicles` too. The waiting time only covers the time inside the network: a controller can lower it by letting vehicles wait to enter. With heavy traffic, compare the delay of the whole trip as well, `time_loss_s` plus `depart_delay_s`, as in [Results](#results).

Trained agents choose the most likely action, with the settings they were trained with. `network` is the program of the network: on both example networks, 42 s of green per direction in a 90 s cycle, with offset 0 on the grid. `random` takes a random action every decision, seeded with the SUMO seed.

## Results

`notebooks/grid_experiments.ipynb` runs the experiments for the report on the 2x2 grid and holds the tables, plots and discussion. In short:

- **Setup.** DQN and PPO agents with the shared policy, the default reward and hyperparameters and training seed 0, trained once for 28,800 decisions (10 hours of traffic) and once for 144,000 (50 hours), on 30 one-hour configs of 2017-04-03 to 04-07 at x7, x12 and x16. They are compared with `random` and the fixed-time programs `fixed-x7` and `fixed-x12` of [sumo.md](sumo.md#fixed-time-baselines). The test days, 2017-04-10 to 04-12, 07:00 to 13:00, run in three scenarios: x7, x12, and mixed (x7, x7, x12, x16, x12, x7), each with SUMO seeds 1000 and 1001.
- **Light traffic.** At x7 the agents match the program tuned for x7: `dqn-long` waits 4.8 s per vehicle against 4.6 s, with a delay (time loss plus depart delay) of 15.6 s against 15.4 s.
- **Heavy traffic.** At x12 and in the mixed scenario the agents wait less inside the network than the fixed-time programs, but let queues grow on the entry roads of `A0`, where almost all traffic enters. Counted with that time, `fixed-x12` has by far the lowest delay: 29 s against 118 to 168 s at x12, and 58 s against 451 to 509 s in the mixed scenario. The agents are worse than `random` there. Their reward, the decrease of the waiting time on the lanes into a light, does not see vehicles that cannot enter the network.
- **Training length.** Five times more training changes little; most of the learning happens in the first hours of traffic.
- **Measures.** The ranking depends on the measure: by waiting time alone the agents would look best in every scenario. Compare the delay and the depart delay as well, see [Evaluation](#evaluation).

Earlier results, against the untuned 90 s programs of the networks and with the scripts of that time, are in the history of this file.

## Next steps

- **A reward that sees the queues outside the network.** With heavy traffic the agents let vehicles wait to enter, which their reward does not count (see [Results](#results)). The `pressure` reward, a reward with the depart delay or the queues of the entry roads, or such queues in the observation may fix this.
- **Cooperation on the grid.** The shared policy sees only its own junction. Observations of neighbouring lights, or a reward of the whole network, may let the lights coordinate, as the offsets of the fixed-time programs do.
- **Tuning.** Training length, learning rates, `delta_time`, the reward, and several training seeds per algorithm, since one seed shows a direction and not a result.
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
