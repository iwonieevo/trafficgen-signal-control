# Traffic generation

The traffic generator, the package `trafficgen`, turns historical junction counts into traffic that runs in SUMO. It has two steps, each with its own config and script, which can be used on their own or one after the other:

| Step | Script | Config | Input | Output | Details |
|---|---|---|---|---|---|
| Junction counts | `generate_counts.py` | Counts config | Historical hourly counts of each junction | `counts.csv`: hourly vehicle counts per junction, for any time range | [junction-counts.md](junction-counts.md) |
| Network flows | `generate_flows.py` | Flows config, with a SUMO network | Hourly counts per junction, from any source | `simulation.sumocfg` and `routes.rou.xml`: every vehicle with its departure time and route | [network-flows.md](network-flows.md) |

```
historical counts --> junction counts --> network flows ----> SUMO input --> simulate.py, tune_fixed_time.py, train_agent.py
  data/processed/       counts.csv        generation/flows/  routes.rou.xml, simulation.sumocfg
```

The junction counts are random: they are sampled from models fitted on the data. The network flows are deterministic: the same counts always give the same flows. Turning them into SUMO input is random again: the departure times and the turns of every vehicle are drawn. Each script takes a `--seed`, so its output can be reproduced exactly.

The output of the second step is a simulation config, the input of every later step: tuning, training and simulation, described in [simulation.md](simulation.md). The generator knows nothing about them, and they know nothing about the generator: a counts file or a simulation config written by hand works the same way.

## Running

From the repository root, with the configs of `examples/traffic_generator_configs/`. Download the Kaggle data first, as described in the README.

```bash
# One week of counts of the four Kaggle junctions, at twelve times the volume.
uv run python scripts/generate_counts.py examples/traffic_generator_configs/counts/kaggle.toml --start 2017-04-03T00:00 --end 2017-04-10T00:00 --seed 42 --scale 12 --output-dir outputs/counts/week-14-x12

# The same week on the 2x2 grid.
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts outputs/counts/week-14-x12/counts.csv --seed 42 --output-dir outputs/traffic/grid-week-14-x12

# Simulate it with the signal programs of the network.
uv run python scripts/simulate.py outputs/traffic/grid-week-14-x12/simulation.sumocfg
```

Without `--output-dir`, `generate_counts.py` prints the counts and `generate_flows.py` a summary, and nothing is saved. All options and the output of each script are in the doc of its step. `examples/counts/` and `examples/simulation_configs/` hold the output of both steps for a few cases, listed in [simulation.md](simulation.md#examples).

## Configs

Each step has its own TOML config and reads nothing else. A config holds what stays the same between runs; the time range, seed, scale and departures are options of the scripts, so one config serves any number of runs. A key that the step does not know, for example a typo, is an error, and relative paths are resolved against the directory of the config file.

The counts config names the historical data of every junction ([junction-counts.md](junction-counts.md#config)):

```toml
[[junctions]]
id = "J1"
data = "../../../data/processed/kaggle_junction_1.csv"

# ... J2, J3 and J4 in the same way
```

The flows config names the SUMO network, the node every junction stands for and the preferred turn shares ([network-flows.md](network-flows.md#config)):

```toml
network = "../../nets/grid-2x2.net.xml"
turn_preferences = { right = 0.15, straight = 0.7, left = 0.15 }

[[junctions]]
id = "J1"
node = "A0"

# ... J2, J3 and J4 in the same way

[flows]
tolerance_vph = 0.5
```

The junction ids are what joins the two: the counts CSV has one column per id, and the flows config places each id on a node. Roads and turns are read from the network file each time the config is loaded, so a changed network needs no change in the config, unless a node was renamed. Road ids are the SUMO edge ids.

## SUMO input

The network flows give vehicles per hour on every entry road and the used share of every turn in every hour. `generate_flows.py` turns them into single vehicles:

1. Every entry road gets one SUMO `<flow>` per hour with the vehicles of its entry flow (`generation/jtrrouter/entry_flows.xml`).
2. Every hour gets one interval of turn ratios with the used shares (`generation/jtrrouter/turn_ratios.xml`).
3. [`jtrrouter`](https://sumo.dlr.de/docs/jtrrouter.html) builds one route per vehicle: at every junction it draws the next road with the turn shares of the hour, until the vehicle reaches an exit road (`routes.rou.xml`). Routes may pass a road twice, as the shares allow.
4. `simulation.sumocfg` combines the network with the routes. Its paths are relative, so the output directory stays valid when it is moved together with the network.

Simulation second 0 is the start of the first hour, and every hour is 3600 seconds.

| Option | Default | Meaning |
|---|---|---|
| `--departures` | `poisson` | `poisson`: the vehicles of an hour depart at random times, so the number per hour varies around the flow, as in real traffic. `uniform`: they depart evenly spaced, and fractions of a vehicle are carried over to the next hour, so the number per hour follows the flow as closely as whole vehicles can |

Two things in the network flows have no equivalent in this input:

- Roads with `through_share` below 1 are rejected: in SUMO, every vehicle on a road reaches its end.
- Flows are rates. With `poisson`, a flow below 0.01 vehicles per hour is left out of its hour.

### How close the simulation gets to the counts

The traffic through a junction in the simulation is the number of vehicles that leave the roads ending at it. With the Kaggle data on the grid for one day (`notebooks/traffic_generation.ipynb`), the simulated daily totals are within 4% of the requested ones at J1 to J3, and J4, the quietest junction with 136 vehicles a day, gets 7 more (5%). Hour by hour they differ, because departures and turns are random and vehicles take some time to reach a junction. With `uniform` departures, J1, where almost all traffic enters, matches within one vehicle per hour on average; the quieter junctions still vary, because their traffic comes from their neighbours through random turns. `tests/sumo/test_generated_traffic.py` checks these bounds with SUMO.

## Using it from code

```python
from trafficgen import generate_counts, generate_flows

counts = generate_counts(
    "examples/traffic_generator_configs/counts/kaggle.toml", "2017-04-03", "2017-04-10",
    seed=42, scale=12, output_dir="outputs/counts/week-14-x12",
)
flows = generate_flows(
    "examples/traffic_generator_configs/flows/grid-2x2.toml", counts.counts,
    seed=42, output_dir="outputs/traffic/grid-week-14-x12",
)
counts.counts           # hourly counts per junction, a DataFrame
flows.flows.turn_flows  # network flows, see network-flows.md
flows.vehicles          # number of vehicles in the routes
flows.config_file       # simulation.sumocfg, for simulate.py or sumo -c
flows.record            # what flows.json holds
```

Both take `output_dir=None` too: then nothing is written, and the result is only returned. `generate_flows` takes counts as a DataFrame or as the path of a CSV file. `trafficgen.find_sumo_program("sumo")` finds the SUMO programs on every platform.

The steps inside can also be called one by one:

```python
from trafficgen import FlowSolver, fit_count_models, load_counts_config, load_flows_config, sample_junctions, write_sumo_input

counts = sample_junctions(fit_count_models(load_counts_config("examples/traffic_generator_configs/counts/kaggle.toml")), "2017-04-03", "2017-04-10", seed=42)
config = load_flows_config("examples/traffic_generator_configs/flows/grid-2x2.toml")
flows = FlowSolver(config.network).solve(counts)
sumo = write_sumo_input(flows, config.net_file, "outputs/traffic/week-14", seed=42)
```

## Code

| Path | Contents |
|---|---|
| `src/trafficgen/config.py` | Reading a TOML config and checking its keys |
| `src/trafficgen/data.py` | Downloading the Kaggle data, reading count CSV files |
| `src/trafficgen/timeutils.py` | Time constants and hourly ranges |
| `src/trafficgen/counts/` | Junction counts: models, sampling, their config, fit checks |
| `src/trafficgen/flows/` | Network flows: the network and reading it from a SUMO file, their config and checks, the solver, the result tables |
| `src/trafficgen/routes/` | SUMO input: the flow, turn and config files, `jtrrouter`, finding the SUMO programs |
| `src/trafficgen/pipeline.py` | `generate_counts` and `generate_flows`: the steps with their output directories and records |
| `scripts/download_kaggle_data.py`, `scripts/generate_counts.py`, `scripts/generate_flows.py` | The steps from the command line |

The junction counts and the network flows do not import each other. The SUMO input uses only the output of the network flows. The shared modules know nothing about any step, and nothing in `trafficgen` imports `signalcontrol`.

## Notebooks

- `notebooks/kaggle_data_eda.ipynb`: exploratory analysis of the Kaggle data.
- `notebooks/junction_counts_fit.ipynb`: how well the junction counts models fit the data.
- `notebooks/network_flows.ipynb`: what the network flows do with a week of counts, on the single intersection and the 2x2 grid.
- `notebooks/traffic_generation.ipynb`: both steps for one day on the 2x2 grid, run in SUMO and compared with the requested counts. It writes to `outputs/notebook/`.

Each notebook has its settings in its first code cell and downloads the Kaggle data to `data/` if it is missing. Open them with `uv run jupyter lab`.
