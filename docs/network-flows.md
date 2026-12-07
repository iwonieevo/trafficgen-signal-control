# Network flows

The network flows turn hourly counts per junction into hourly flows on every road and turn of a network, so that the traffic through every junction matches its count. The counts can come from the [junction counts](junction-counts.md) or from anywhere else. How the two parts fit together is described in [traffic-generation.md](traffic-generation.md).

The solver itself does not need SUMO. It reads the network from a SUMO network file, so that road ids are SUMO edge ids, and `scripts/generate_flows.py` turns its output into SUMO input as described in [traffic-generation.md](traffic-generation.md#sumo-input): entry flows into `<flow>` definitions and the used turn shares into turn ratios for `jtrrouter`, which draws a route for every vehicle.

## The problem

A count is the number of vehicles that pass a junction in an hour. In a network, a vehicle passes several junctions and is counted at each of them, so the traffic that leaves one junction towards a neighbour is already part of the neighbour's count. The counts therefore cannot simply be inserted on the outer roads: in the 2x2 grid, a vehicle passes two junctions on average, and that would double the traffic.

The data has no roads, lanes, directions or turns, so the network and the preferred way vehicles move through it are modelling assumptions in the config.

## Model

The flow `f_r` of a road is the number of vehicles per hour that reach its end. Every turn `q` from road `a` onto road `b` carries `t_q` vehicles per hour, and its share is `t_q / f_a`. For every hour:

```
entry road r:              f_r = vehicles entering the network on r
internal or exit road r:   f_r = through_share_r * sum of t_q over the turns onto r
every road r into a junction:  f_r = sum of t_q over the turns from r
junction j:                T_j = sum of f_r over the roads that end at j  =  count of j
```

Every turn has a preference, from its direction and the `turn_preferences` of the config, and every entry road the preference 1. They are divided by their sum per road or junction, which gives the preferred shares. The flows of an hour are found in two steps:

1. **Preferred flows.** Vehicles enter at the boundary and follow the preferred shares. In matrix form `f = A f + B E`, so `f = (I - A)^-1 B E`, and the junction totals are `T = C f = M E`. `M[i, j]` is how often a vehicle entering at junction `j` passes junction `i`. The entry flows `E >= 0` are fitted with non-negative least squares, `min ||M E - counts||` (`scipy.optimize.nnls`).
2. **Exact totals.** If a junction total is missed by more than `tolerance_vph`, the flows closest to those of step 1, in the sum of squared differences, that meet every total exactly and are not negative are used instead (`scipy.optimize.minimize` with SLSQP). Only the shares change, never the totals.

Step 2 is needed whenever neighbouring counts differ a lot. With the preferred 70% straight, a busy junction next to a quiet one would send the quiet one more vehicles than its own count. Step 2 then lowers the shares towards the quiet junction, so that vehicles leave the network sooner. The output reports, for every turn and entry road and every hour, both the preferred and the used share.

The totals cannot be met at all only when a junction cannot receive enough traffic: for example a junction without entry roads whose count is above what its neighbours can send it. Then the flows of step 1 are kept, no flow is negative, and the difference is reported in `junction_balance`, in `NetworkFlows.unbalanced_hours` and as a warning.

Flows are rates and need not be integers. Given the counts, the result is deterministic. Travel times between junctions are ignored, since they are far below an hour; they are reported, with a warning when a road takes more than `max_travel_time_fraction` of an hour. Flows per lane are reported with a warning above `lane_capacity_vph`, but are not limited: queues are measured by the simulation.

`notebooks/network_flows.ipynb` shows the result for a week of counts on both example networks, how far the used shares are from the preferred ones, and how the result reacts to the config.

## Config

The flows config is a TOML file that names a SUMO network and places the junctions of the counts on its nodes, for example `examples/traffic_generator_configs/flows/grid-2x2.toml`:

```toml
network = "../../nets/grid-2x2.net.xml"   # relative to the config file
turn_preferences = { right = 0.15, straight = 0.7, left = 0.15 }

[[junctions]]
id = "J1"
node = "A0"            # the SUMO node of this junction

# ... J2, J3 and J4 in the same way

[flows]
tolerance_vph = 0.5
```

The network file is required and is the only source of roads and turns. Every edge that is not internal becomes a road with the edge id, the length, lanes and speed limit of its lanes, and the junctions of its end nodes. Dead-end nodes are the boundary of the network, so an edge from a dead end is an entry road and an edge to one is an exit road. Every other node needs a junction with its `node`, otherwise the config is rejected. Every connection between two roads becomes a turn, with the preference of its SUMO direction (`dir`); U-turns are left out, and several turns of one direction from one road share its preference. Entry roads get preference 1, so the entry roads of a junction share its entry traffic equally. SUMO itself is not needed: the file is only read.

A different network, or different roads or turns, means a different `.net.xml`, made with `netgenerate` or `netedit`. That keeps the flows and the simulation on exactly the same network.

| Key | Where | Default | Meaning |
|---|---|---|---|
| `network` | top level | required | SUMO network file, relative to the config file |
| `turn_preferences` | top level | 0.15, 0.7, 0.15 | Preferences of the `right`, `straight` and `left` turns. Directions that are left out keep their default |
| `id` | `[[junctions]]` | required | Unique name of the junction, the name of its column in the counts |
| `node` | `[[junctions]]` | required | The node of the network that is this junction |
| `tolerance_vph` | `[flows]` | 0.5 | Largest difference between requested and achieved totals that counts as met |
| `max_travel_time_fraction` | `[flows]` | 0.1 | Warn when the travel time at the speed limit is above this share of an hour |
| `lane_capacity_vph` | `[flows]` | 1800 | Warn when the flow per lane is above this |

Preferences are relative: 0.15/0.7/0.15 and 3/14/3 give the same shares. Invalid configs fail with a message naming the file and the problem, for example an unknown key or node, a node used by two junctions, a node that is not a dead end and has no junction, a negative preference, or a junction with no way in or out.

Code can also build a `NetworkConfig` with its own `RoadConfig`s and `TurnConfig`s and solve it, as the tests do; `through_share`, the share of vehicles that reach the end of a road between junctions, exists only there. The SUMO input needs it to be 1.

## Running

```bash
uv run python scripts/generate_flows.py examples/traffic_generator_configs/flows/grid-2x2.toml --counts examples/counts/kaggle-x12-2017-04-10-10h/counts.csv --seed 5 --output-dir outputs/traffic/grid-x12
```

| Option | Meaning |
|---|---|
| `CONFIG` | Flows config |
| `--counts` | CSV file with a `datetime` column and one column per junction id, as written by `scripts/generate_counts.py` or by hand. Other columns are ignored. Required |
| `--seed` | Seed of the departures and routes, default 1 |
| `--departures` | `poisson` (default) or `uniform`, see [traffic-generation.md](traffic-generation.md#sumo-input) |
| `--output-dir` | Directory for the output below. Without it, only a summary is printed and nothing is saved |

The script prints how many hours use shares other than the preferred ones and how many vehicles the routes have, and writes warnings to stderr. The output directory holds:

| File | Contents |
|---|---|
| `simulation.sumocfg` | The network and the routes, with relative paths: the input of `simulate.py`, `tune_fixed_time.py` and `train_agent.py` |
| `routes.rou.xml` | Every vehicle with its departure time and route |
| `flows.json` | The record: `config`, `network` and `counts` as absolute paths, `start`, `end`, `seed`, `departures`, `vehicles` and the number of `adjusted_hours` |
| `generation/flows/*.csv` | The five tables of the network flows, [below](#output) |
| `generation/jtrrouter/` | `entry_flows.xml` and `turn_ratios.xml`, the input of `jtrrouter` |

`examples/simulation_configs/grid-2x2-x12/` and `single-intersection-uniform/` are outputs of this script, without the record and `generation/`.

From Python:

```python
from trafficgen import FlowSolver, generate_flows, load_flows_config, load_junction_counts

config = "examples/traffic_generator_configs/flows/grid-2x2.toml"
counts = "examples/counts/kaggle-x12-2017-04-10-10h/counts.csv"
result = generate_flows(config, counts, seed=5)  # nothing written
flows = FlowSolver(load_flows_config(config).network).solve(load_junction_counts(counts))
flows.turn_flows, flows.junction_balance, flows.adjusted_hours, flows.unbalanced_hours
```

## Output

Every table except `roads` has one row per hour and item.

| Table | Columns |
|---|---|
| `entry_flows` | `datetime, road, junction, preferred_share, share, vehicles_per_hour`: vehicles entering the network on each entry road |
| `road_flows` | `datetime, road, from_junction, to_junction, kind, vehicles_per_hour`: vehicles reaching the end of each road. `kind` is `entry`, `internal` or `exit` |
| `turn_flows` | `datetime, junction, from_road, to_road, preferred_share, share, vehicles_per_hour`: vehicles of each turn |
| `junction_balance` | `datetime, junction, requested, achieved, difference`: how well the counts were met, `difference = achieved - requested` |
| `roads` | `road, kind, from_junction, to_junction, preference, length_m, lanes, speed_limit_kmh, through_share, free_flow_time_s, max_flow_per_lane, hours_over_capacity` |

`share` is the share actually used. When no vehicles reach a road or junction in an hour, it is the preferred share.

## Code

| Module | Contents |
|---|---|
| `trafficgen.flows.network` | `RoadConfig`, `TurnConfig`, `FlowSettings`, `NetworkConfig` |
| `trafficgen.flows.sumo_network` | Reading roads and turns from a SUMO network file |
| `trafficgen.flows.config` | `load_flows_config`: the config above |
| `trafficgen.flows.validation` | Checks of the network config |
| `trafficgen.flows.solver` | `FlowSolver`: the two steps above |
| `trafficgen.flows.result` | `NetworkFlows`: the output tables and warnings, `FlowWarning` |
| `trafficgen.routes` | SUMO input: entry flows, turn ratios, `jtrrouter` and the SUMO config |
| `trafficgen.pipeline` | `generate_flows`: all of it with its output directory and record |
