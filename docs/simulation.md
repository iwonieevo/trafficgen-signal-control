# Simulation

How the parts of the project lead to a simulated run with a chosen traffic light controller, what is stored where, and how to simulate and replay traffic with `scripts/simulate.py`.

## The flow

Every step reads only what earlier steps wrote, and has its own scripts and doc:

| Step | What | Done by | Writes | Doc |
|---|---|---|---|---|
| 0. Data | The Kaggle dataset, one file per junction | `scripts/download_kaggle_data.py` | `data/raw/`, `data/processed/` | [junction-counts.md](junction-counts.md#running) |
| 1. Scenario | The SUMO network, its config, a small demo demand, the traffic generator config | By hand or with SUMO tools such as `netgenerate` | `scenarios/<name>/` | [sumo.md](sumo.md) |
| 2. Traffic | Junction counts, network flows and SUMO input: every vehicle with its departure time and route | `scripts/generate_traffic.py` | `scenarios/<name>/runs/<run>/` | [traffic-generation.md](traffic-generation.md) |
| 3. Controllers | Tuned fixed-time programs and trained RL agents. Optional: `network` and `random` need nothing | `scripts/tune_fixed_time.py`, `scripts/train_agent.py` | `scenarios/<name>/controllers/<controller>/` | [sumo.md](sumo.md#fixed-time-baselines), [rl.md](rl.md) |
| 4. Simulation | One run with one controller and one SUMO seed | `scripts/simulate.py` | `scenarios/<name>/runs/<run>/sim/<controller>-seed<seed>/` | this doc |

`simulate.py` only does step 4. It generates no traffic, tunes no programs and trains no agents: it takes traffic and a controller that already exist. The length of a simulation, the vehicles and the network all come from the traffic.

## Demand and outcome

A run holds the **demand**: every vehicle with its departure time and route, in `sumo/routes.rou.xml`. It is made before a controller is chosen and is the same for every controller, so controllers are compared on the same traffic.

A simulation holds the **outcome** of one controller on that demand: when each vehicle really entered the network, how long it waited, when it arrived, and which vehicles were still on the way at the end. It is stored inside the run, so one run can hold the simulations of many controllers side by side.

## What is stored where

| Path | Contents | Written by | Git |
|---|---|---|---|
| `scenarios/<name>/*.net.xml`, `*.sumocfg`, `*.rou.xml` | Network, SUMO config, a small demo demand | By hand or SUMO tools | Committed |
| `scenarios/<name>/scenario.toml` | Traffic generator config | By hand | Committed |
| `data/` | Kaggle data | `download_kaggle_data.py` | Local |
| `scenarios/<name>/runs/<run>/` | `counts.csv`, `flows/`, `sumo/`, `run.json` | `generate_traffic.py` | Local |
| `scenarios/<name>/controllers/<controller>/` | Tuned programs: `programs.add.xml`, `tuning.json`. Agents: `model.zip`, `training.json`, `monitor.csv` | `tune_fixed_time.py`, `train_agent.py` | Local |
| `scenarios/<name>/runs/<run>/sim/<controller>-seed<seed>/` | `tripinfo.xml`, `simulation.json` | `simulate.py` | Local |
| `results/` | Tables of many controllers and seeds | `evaluate_agents.py` | Local |

The repository commits only what cannot be generated: the scenarios. Runs, controllers, data and results are ignored by git and made again with the scripts. Controllers belong to the network of their scenario, so they live next to it. Nothing that a script writes is meant to be edited by hand.

The choices of a call, such as the time range, the scale, the seeds or the controller, are command line options and not config. They are recorded where their output goes: `run.json` of a run, `tuning.json` or `training.json` of a controller, `simulation.json` of a simulation.

## Running simulate.py

All commands run from the repository root. There are two forms:

```bash
# Simulate traffic with a controller. A run stores the outcome, a scenario name does not.
uv run python scripts/simulate.py <traffic> [--controller <controller>] [--seed <N>] [--gui] [--delay <ms>]

# Run a stored simulation again, optionally in sumo-gui, and check that it comes out the same.
uv run python scripts/simulate.py --replay <run dir>/sim/<controller>-seed<N> [--gui] [--delay <ms>]
```

| Option | Meaning |
|---|---|
| `<traffic>` | A run directory of `generate_traffic.py`, such as `scenarios/grid-2x2/runs/week-14`, or the name of a scenario, such as `grid-2x2`, for a first look at its demo demand. A run stores the simulation; a scenario name only prints the measures |
| `--controller` | Which controller runs the traffic lights, see below. Default `network` |
| `--seed` | SUMO seed, which also seeds `random`. Default 1000, the first default seed of `evaluate_agents.py` |
| `--gui` | Show the simulation in sumo-gui. Without it, SUMO runs headless |
| `--delay` | With `--gui`: milliseconds per simulated second, default 50. Raise it to follow the lights, `0` runs as fast as possible |
| `--replay` | A stored simulation to run again. Its run, controller and seed come from its `simulation.json`, so `--controller` and `--seed` are not allowed with it |

| Controller | Runs the lights with | Made by |
|---|---|---|
| `network` | The programs in the network file. On a network without traffic lights, such as `hello-world`, the vehicles simply drive | Nothing |
| `random` | A random green phase at every decision | Nothing, only the seed |
| Tuned programs, such as `fixed-x12` | `controllers/fixed-x12/programs.add.xml` of the scenario | `tune_fixed_time.py` |
| A trained agent, such as `dqn-x12` | `controllers/dqn-x12/model.zip` of the scenario. It chooses the next green phase of every light, with the settings it was trained with, from its `training.json`: time between decisions, green and yellow times | `train_agent.py` |

An unknown name lists the controllers of the scenario. An agent has to fit the network: the traffic lights it was trained for must be those of the network, or the script stops with an error.

Examples, for a run of the grid at the x12 level, once `fixed-x12` and `dqn-x12` have been made as described in [sumo.md](sumo.md#fixed-time-baselines) and [rl.md](rl.md#running):

```bash
uv run python scripts/generate_traffic.py --config scenarios/grid-2x2/scenario.toml --start 2017-04-10T10:00 --end 2017-04-10T11:00 --seed 5 --scale 12 --run test-x12
uv run python scripts/simulate.py scenarios/grid-2x2/runs/test-x12
uv run python scripts/simulate.py scenarios/grid-2x2/runs/test-x12 --controller fixed-x12
uv run python scripts/simulate.py scenarios/grid-2x2/runs/test-x12 --controller dqn-x12 --gui
uv run python scripts/simulate.py --replay scenarios/grid-2x2/runs/test-x12/sim/fixed-x12-seed1000 --gui --delay 100
uv run python scripts/simulate.py grid-2x2 --gui
```

On a network with traffic lights, a simulation lasts until the last departure of the traffic. Vehicles still on the way then are counted with what they reached so far, as `unfinished`. Every controller runs in the RL environment of [rl.md](rl.md#environment), so the measures of `simulate.py` and `evaluate_agents.py` agree. A network without traffic lights runs in plain SUMO with the same SUMO options, until every vehicle has arrived. Simulating the same run with the same controller and seed again replaces the stored simulation.

## Output

A simulation prints its measures. For a run, it also stores them in `runs/<run>/sim/<controller>-seed<seed>/`:

| File | Contents |
|---|---|
| `tripinfo.xml` | The trip of every vehicle as SUMO writes it: departure, arrival, waiting time, time loss, depart delay. See [TripInfo](https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html) |
| `simulation.json` | What was simulated and what came out, below |

| Field of `simulation.json` | Meaning |
|---|---|
| `run` | The run, relative to the simulation directory |
| `controller` | `name`, `kind` (`network`, `random`, `program` or `agent`) and the SHA-256 `checksum` of `programs.add.xml` or `model.zip` |
| `seed` | SUMO seed |
| `seconds` | Length of the simulation: the last departure of the run. Empty on a network without traffic lights, which runs until every vehicle has arrived |
| `env_settings` | Settings of the environment, for an agent those it was trained with. Empty on a network without traffic lights |
| `measures` | `vehicles`, `unfinished`, and the means per vehicle `waiting_time_s`, `time_loss_s`, `travel_time_s` and `depart_delay_s`, as described in [rl.md](rl.md#evaluation). With traffic lights also the number of `decisions` and the total `reward` of all lights |

Vehicles that could not enter the network before the end are not in `tripinfo.xml`. When a controller lets queues grow out of the network, compare `vehicles` too.

## Replay

A simulation is deterministic for its traffic, controller and seed: the vehicles and their routes are fixed in the run, SUMO is seeded, an agent always picks its most likely action, and `random` is seeded with the SUMO seed. So a replay simply runs the simulation again, typically with `--gui` to watch a run that was simulated headless.

A replay writes nothing. It finds the controller by its name again, compares its measures with the stored ones and prints `same as the stored simulation`, or the measures that differ and exits with an error. If `programs.add.xml` or `model.zip` changed since the simulation, for example because the agent was trained again, it says so first. A replay needs the run and the controller to still be there.

## sumo-gui

`uv sync` installs sumo-gui together with SUMO, so `--gui` needs nothing else on Linux with a desktop session and on Windows. On macOS, the SUMO documentation lists [XQuartz](https://sumo.dlr.de/docs/Installing/index.html) as a requirement for sumo-gui, and Intel Macs need a separate SUMO installation (see the [README](../README.md#setup)).

The window opens, the simulation starts at once and the window closes at the end. The GUI does not change the outcome: a replay in sumo-gui gives the same measures as the simulation without it. The GUI cannot be tested in CI, so the tests run SUMO headless; check the GUI by hand after changes to it.

## From code

```python
from pathlib import Path

from trafficgen.control import replay, simulate

simulation = simulate(Path("scenarios/grid-2x2/runs/test-x12"), "fixed-x12", seed=1000)
print(simulation.record["measures"]["waiting_time_s"])

result = replay(simulation.sim_dir)
assert not result.differences
```

`trafficgen.scenarios` finds the config of a scenario and the directory of its controllers.

The scripts print what they do, such as the controller, the progress of training and of every episode, with Python's `logging`, at level INFO of the logger `trafficgen`. From code nothing is shown by default; `logging.basicConfig(level=logging.INFO, format="%(message)s")` shows the same messages. What SUMO and TraCI print while starting is hidden; errors of SUMO still appear.

## Related scripts

| Script | Use it for |
|---|---|
| `scripts/simulate.py` | One run or scenario with one controller and seed, stored and replayable for a run, headless or in sumo-gui |
| `scripts/evaluate_agents.py` | Experiments: many controllers on many runs and seeds, one table, nothing stored in the runs. See [rl.md](rl.md#scripts) |
| `scripts/tune_fixed_time.py`, `scripts/train_agent.py` | Making controllers. See [sumo.md](sumo.md#scripts) and [rl.md](rl.md#scripts) |

## Code

| Path | Contents |
|---|---|
| `src/trafficgen/control.py` | Choosing a controller, simulating traffic, replaying a simulation |
| `src/trafficgen/scenarios.py` | The config of a scenario and the directory of its controllers |
| `scripts/simulate.py` | The command line |
| `tests/main/test_control.py`, `tests/main/test_scenarios.py`, `tests/sumo/test_simulate.py` | Tests without and with SUMO: every kind of controller, stored output, replays |
