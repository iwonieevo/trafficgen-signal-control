# Simulation

How the steps of the project lead to a simulation with a chosen traffic light controller, which examples are committed, what is stored where, how to simulate with `scripts/simulate.py` and how to replay a stored simulation with `scripts/replay.py`.

## The steps

Every step is one script with one job. It reads the files named on its command line and writes into the `--output-dir` it is given, so any step can start from files made by hand or by another tool. Only the last one is needed: the examples give a simulation config to start from.

| Step | Script | Reads | Writes | Doc |
|---|---|---|---|---|
| 1. Data (optional) | `download_kaggle_data.py` | Kaggle | `data/raw/`, `data/processed/` | [junction-counts.md](junction-counts.md#running) |
| 2. Counts (optional) | `generate_counts.py` | Counts config, historical data | `counts.csv`, `counts.json` | [junction-counts.md](junction-counts.md#running) |
| 3. Flows (optional) | `generate_flows.py` | Flows config, network, `counts.csv` | `simulation.sumocfg`, `routes.rou.xml`, `flows.json`, `generation/` | [network-flows.md](network-flows.md#running) |
| 4. Controllers (optional) | `tune_fixed_time.py`, `train_agent.py` | Simulation configs | `controller.json` with `programs.add.xml`, or with `model.zip`, `monitor.csv` and `progress.csv` | [sumo.md](sumo.md#fixed-time-baselines), [rl.md](rl.md) |
| 5. Simulation | `simulate.py` | A simulation config, a controller | `simulation.json`, `tripinfo.xml` | this doc |
| Replay (optional) | `replay.py` | A stored simulation | Nothing | [Replay](#replay) |

The traffic generator, steps 1 to 3, is the package `trafficgen`; the controllers and the simulation, steps 4 and 5, are the package `signalcontrol`. The two do not import each other: they meet only in the files, a counts CSV and a SUMO config.

The **simulation config** is what joins them: a SUMO `.sumocfg` that names one network and one route file, every vehicle with its departure time and route. `generate_flows.py` writes one, and one written by hand works just as well. It holds the demand, which is the same for every controller, so controllers are compared on the same traffic. A simulation holds the outcome of one controller on that demand.

## Examples

`examples/` holds inputs for every step, so each one can be run without the steps before it. They are committed; the JSON records and the `generation/` directories of the generated ones are not, because they hold absolute paths of the machine that made them.

| Path | What | Case |
|---|---|---|
| `nets/single-intersection.net.xml` | A four-way intersection with one traffic light, `J0` | One light, one agent |
| `nets/grid-2x2.net.xml` | Four traffic lights, `A0`, `A1`, `B0`, `B1`, 300 m apart, see [sumo.md](sumo.md#grid-2x2) | Several lights, a shared policy |
| `traffic_generator_configs/counts/kaggle.toml` | Counts config of the four Kaggle junctions J1 to J4 | Historical data |
| `traffic_generator_configs/flows/grid-2x2.toml` | Flows config: J1 to J4 on the grid, 15/70/15 turn preferences | Counts that only fit with adjusted shares |
| `traffic_generator_configs/flows/single-intersection.toml` | Flows config: J1 on the intersection, default turn preferences | One junction, counts met exactly |
| `counts/kaggle-x12-2017-04-10-10h/counts.csv` | One hour of J1 to J4, sampled from the Kaggle models at 12 times the volume | Generated counts |
| `counts/manual-morning/counts.csv` | Three morning hours of J1, written by hand | Counts from any other source |
| `simulation_configs/grid-2x2-x12/` | The grid with the x12 counts above, random departures, 1154 vehicles | Generated, the main example |
| `simulation_configs/single-intersection-uniform/` | The intersection with the hand-written counts, evenly spaced departures, 2052 vehicles | Generated from hand-written counts |
| `simulation_configs/grid-2x2-manual/` | Ten minutes of six flows on the grid, routed by SUMO between their edges | Written by hand |
| `simulation_configs/single-intersection-manual/` | Ten minutes of straight-through flows, 180 vehicles | Written by hand |

The generated examples were made with:

```bash
uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-10T10:00 --end 2017-04-10T11:00 --seed 5 --scale 12 --output-dir examples/counts/kaggle-x12-2017-04-10-10h
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts examples/counts/kaggle-x12-2017-04-10-10h/counts.csv --seed 5 --output-dir examples/simulation_configs/grid-2x2-x12
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/single-intersection.toml --counts examples/counts/manual-morning/counts.csv --seed 1 --departures uniform --output-dir examples/simulation_configs/single-intersection-uniform
```

Running them again gives the same files. `tests/sumo/test_sumo_simulation.py` runs every example simulation config in SUMO.

## What is stored where

| Path | Contents | Git |
|---|---|---|
| `examples/` | The examples above | Committed |
| `data/` | Kaggle data, written by `download_kaggle_data.py` | Ignored |
| `outputs/` | A place for everything the scripts write: counts, flows, controllers, simulations. Any other directory works too | Ignored |

No script has a default output directory, apart from `download_kaggle_data.py` with `data/`. Without `--output-dir`, `generate_counts.py`, `generate_flows.py` and `simulate.py` save nothing and only print what they made, which is handy for a first look; `tune_fixed_time.py` and `train_agent.py` require it. An output directory must be new, empty, or hold the output of the same step before, so a script never mixes its files with others or deletes anything it did not write.

Configs hold what stays the same between runs: which data, which network, which preferences. The choices of one call, such as the time range, the scale, the seeds, the departures or the controller, are command line options. Every step records its inputs and options in a JSON file next to its output, with absolute paths, so it is clear what made it: `counts.json`, `flows.json`, `controller.json`, `simulation.json`. The generated `simulation.sumocfg` names its network and routes with relative paths instead, so it keeps working when the directory is moved together with the network. Nothing that a script writes is meant to be edited by hand, apart from the conscious update of `network_sha256` described [below](#controllers).

## Controllers

| Controller | Runs the lights with | Made by |
|---|---|---|
| `network` | The signal programs stored in the `.net.xml` that the simulation config names, as `netgenerate` or `netedit` wrote them. On a network without traffic lights the vehicles simply drive | Nothing |
| `random` | A random next green phase for every light every 5 s, with the default yellow, minimum and maximum green of [rl.md](rl.md#environment), seeded with the SUMO seed | Nothing |
| A `controller.json` of kind `program` | `programs.add.xml` next to it: tuned fixed-time programs | `tune_fixed_time.py`, see [sumo.md](sumo.md#fixed-time-baselines) |
| A `controller.json` of kind `agent` | `model.zip` next to it: a trained DQN or PPO agent, with the settings it was trained with | `train_agent.py`, see [rl.md](rl.md) |

A made controller is a directory of its own, and the name of the directory is the name of the controller. `controller.json` declares what it is:

| Field | Meaning |
|---|---|
| `kind` | `program` or `agent`: which file is loaded and how |
| `network` | The network it was made for, absolute path, for the record |
| `network_sha256` | SHA-256 of that network file. The controller only runs on a network with the same checksum |
| `traffic_lights` | Ids of the lights it controls |
| `agent` | Agents only: `algorithm` and `env_settings`, the time between decisions, yellow, minimum and maximum green and reward it was trained with, which it also runs with |
| `made_by` | How it was made: the script, the simulation configs and its options. Not read when it runs |

The checksum keeps programs and agents from meeting a network they were not made for: a rebuilt network with other ids or phases would otherwise fail late or, worse, run with wrong signals. If a network changed in a way that does not matter to a controller, for example a longer road, and you are sure it still fits, set `network_sha256` in its `controller.json` to the checksum in the error message. That is a conscious decision, made once, and visible in the file.

## Running simulate.py

```bash
uv run python scripts/simulate.py SIMULATION_CONFIG [--controller CONTROLLER] [--seed N] [--gui] [--delay MS] [--output-dir DIR]
```

| Option | Meaning |
|---|---|
| `SIMULATION_CONFIG` | A `.sumocfg` with one network and one route file |
| `--controller` | `network` (default), `random`, or the path of a `controller.json`, see [Controllers](#controllers) |
| `--seed` | SUMO seed, which also seeds `random`. Default 1000 |
| `--gui` | Show the simulation in sumo-gui. Without it, SUMO runs headless |
| `--delay` | With `--gui`: milliseconds per simulated second, default 50. Raise it to follow the lights, `0` runs as fast as possible |
| `--output-dir` | Directory to store the simulation in. Without it, the measures are only printed |

One call simulates one config with one controller and one seed. Everything is checked before SUMO starts: the files of the config, the controller and its file, that the controller fits the network, and the output directory. An output directory that holds a simulation of the same simulation config, seed and controller gets the new one instead; one with a simulation of other inputs is refused.

```bash
# A first look, nothing stored.
uv run python scripts/simulate.py examples/simulation_configs/grid-2x2-x12/simulation.sumocfg --gui

# Tuned programs, stored.
uv run python scripts/tune_fixed_time.py examples/simulation_configs/grid-2x2-x12/simulation.sumocfg --output-dir outputs/controllers/fixed-demo
uv run python scripts/simulate.py examples/simulation_configs/grid-2x2-x12/simulation.sumocfg --controller outputs/controllers/fixed-demo/controller.json --output-dir outputs/sim/grid-x12-fixed-demo

# Watch the stored simulation in sumo-gui: nothing is written, the measures are compared.
uv run python scripts/replay.py outputs/sim/grid-x12-fixed-demo --gui --delay 100
```

On a network with traffic lights, every controller runs in the RL environment of [rl.md](rl.md#environment) until the last departure of the routes. Vehicles still on the way then are counted with what they reached so far, as `unfinished`. A network without traffic lights runs in plain SUMO with the same SUMO options, until every vehicle has arrived.

Comparing controllers is a loop over this: one output directory per simulation config, controller and seed, and a table made from their `simulation.json` files. See [rl.md](rl.md#evaluation).

## Output

A simulation prints its measures. With `--output-dir` it also stores:

| File | Contents |
|---|---|
| `tripinfo.xml` | The trip of every vehicle as SUMO writes it: departure, arrival, waiting time, time loss, depart delay. See [TripInfo](https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html) |
| `simulation.json` | What was simulated and what came out, below |

| Field of `simulation.json` | Meaning |
|---|---|
| `simulation_config`, `network`, `routes` | The simulation config and the files it names, absolute paths |
| `network_sha256`, `routes_sha256` | SHA-256 of the network and the routes, so a [replay](#replay) can tell whether they changed |
| `controller` | `name`, `kind` (`network`, `random`, `program` or `agent`), `path` of the `controller.json`, and the SHA-256 `checksum` of `programs.add.xml` or `model.zip` |
| `seed` | SUMO seed |
| `seconds` | Length of the simulation: the last departure of the routes. Empty on a network without traffic lights, which runs until every vehicle has arrived |
| `settings` | Settings of the environment, for an agent those it was trained with. Empty on a network without traffic lights |
| `measures` | `vehicles`, `unfinished`, and the means per vehicle `waiting_time_s`, `time_loss_s`, `travel_time_s` and `depart_delay_s`, as described in [rl.md](rl.md#evaluation). With traffic lights also the number of `decisions` and the total `reward` of all lights |

Vehicles that could not enter the network before the end are not in `tripinfo.xml`. When a controller lets queues grow out of the network, compare `vehicles` too.

## Replay

A simulation is deterministic for its inputs: the routes are fixed, SUMO is seeded, an agent always picks its most likely action, and `random` is seeded with the SUMO seed. `scripts/replay.py` runs a stored simulation again exactly as it was, for example in sumo-gui to watch one that ran headless, and checks that it comes out the same:

```bash
uv run python scripts/replay.py SIMULATION_DIR [--gui] [--delay MS]
```

| Option | Meaning |
|---|---|
| `SIMULATION_DIR` | An output directory of `simulate.py`, with `simulation.json` |
| `--gui` | Show the replay in sumo-gui |
| `--delay` | With `--gui`: milliseconds per simulated second, default 50 |

The simulation config, the controller and the seed come from `simulation.json`; the config and a `controller.json` must still be where they were. A replay writes nothing. It prints the measures and `same as the stored simulation`, or every measure that differs. Then it names what changed since, from the checksums in `simulation.json`: the `network`, the `routes`, the `controller` file (`programs.add.xml` or `model.zip`, for example after training again) or its `settings`. If the measures differ and nothing changed, it exits with an error, because the same inputs should always give the same simulation.

## sumo-gui

`uv sync` installs sumo-gui together with SUMO, so `--gui` needs nothing else on Linux with a desktop session and on Windows. On macOS, the SUMO documentation lists [XQuartz](https://sumo.dlr.de/docs/Installing/index.html) as a requirement for sumo-gui, and Intel Macs need a separate SUMO installation (see the [README](../README.md#setup)).

The window opens, the simulation starts at once and the window closes at the end. The GUI does not change the outcome. The Delay field of the window is safe to change; its Scale Traffic field is not the `--scale` of `generate_counts.py`, and changing it makes the simulation incomparable with others. The GUI cannot be tested in CI, so the tests run SUMO headless; check the GUI by hand after changes to it.

## From code

```python
from signalcontrol.simulation import replay, simulate

simulation = simulate(
    "examples/simulation_configs/grid-2x2-x12/simulation.sumocfg",
    "outputs/controllers/fixed-demo/controller.json",
    seed=1000,
    output_dir="outputs/sim/grid-x12-fixed-demo",
)
print(simulation.record["measures"]["waiting_time_s"])

again = replay("outputs/sim/grid-x12-fixed-demo")  # writes nothing
print(again.same, again.differences, again.changed)
```

The scripts print what they do, such as the controller and the progress of training and of every episode, with Python's `logging`, at level INFO of the loggers `trafficgen` and `signalcontrol`. From code nothing is shown by default; `logging.basicConfig(level=logging.INFO, format="%(message)s")` shows the same messages. What SUMO and TraCI print while starting is hidden; errors of SUMO still appear.

## Code

| Path | Contents |
|---|---|
| `src/signalcontrol/simulation.py` | Simulating a config with a controller, storing simulations, replaying them |
| `src/signalcontrol/controllers.py` | `network`, `random` and `controller.json`: loading, checking against the network, writing |
| `src/signalcontrol/sumo.py` | Reading simulation configs, traffic lights, checksums, output directories, finding SUMO |
| `scripts/simulate.py`, `scripts/replay.py` | The command line |
| `tests/main/test_controller_checks.py`, `tests/sumo/test_simulate.py` | Tests without and with SUMO: every kind of controller, checks before SUMO starts, stored output, replays |
