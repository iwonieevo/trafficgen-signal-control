"""Step 4 (optional): tune fixed-time signal programs for a simulation config with Webster.

The design flows are counted from the routes of the simulation config, in its busiest hour
or the one given. The programs keep the phases of the network and get new green times, one
cycle length for all junctions and, unless switched off, offsets from the SUMO tool
tlsCoordinator.py. They are saved as a controller in --output-dir: programs.add.xml and
controller.json. They run with:
uv run python scripts/simulate.py <simulation config> --controller <output dir>/controller.json
The method and its limits are described in docs/sumo.md.
"""

import argparse
import math
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from signalcontrol.controllers import CONTROLLER_FILE, PROGRAMS_FILE, write_controller
from signalcontrol.messages import short_path
from signalcontrol.sumo import prepare_output_dir, read_simulation_config

SECONDS_PER_HOUR = 3600
SATURATION_FLOW_VPH = 1580.0
LOST_TIME_S = 3.3
MIN_GREEN_S = 8
MAX_CYCLE_S = 120


@dataclass(frozen=True)
class Phase:
    """One phase of a signal program.

    Attributes:
        state: Signal of every connection of the junction.
        duration: Duration in seconds.
        approaches: Edges that have green in this phase, with their lanes. Empty for a
            phase without green, and for the yellow phase after a green one.
    """

    state: str
    duration: int
    approaches: dict[str, int]


@dataclass(frozen=True)
class Program:
    """The signal program of one junction, with the start time of its cycle."""

    junction: str
    phases: tuple[Phase, ...]
    offset: float = 0.0

    @property
    def cycle(self) -> int:
        """Length of the cycle in seconds."""
        return sum(phase.duration for phase in self.phases)


def read_programs(net_file: Path) -> list[Program]:
    """Read the signal program of every junction of a SUMO network.

    Args:
        net_file: SUMO network file.

    Returns:
        The programs, with the approaches that every green phase serves.
    """
    network = ET.parse(net_file).getroot()
    lanes = {
        edge.attrib["id"]: len(edge.findall("lane"))
        for edge in network.iter("edge")
        if edge.get("function") != "internal"
    }
    approach_of_link: dict[tuple[str, int], str] = {}
    for connection in network.iter("connection"):
        if "tl" in connection.attrib:
            link = (connection.attrib["tl"], int(connection.attrib["linkIndex"]))
            approach_of_link[link] = connection.attrib["from"]

    programs = []
    for logic in network.iter("tlLogic"):
        junction = logic.attrib["id"]
        phases = []
        for phase in logic.iter("phase"):
            state = phase.attrib["state"]
            green = (
                set() if "y" in state else {i for i, signal in enumerate(state) if signal in "Gg"}
            )
            approaches = sorted({approach_of_link[junction, link] for link in green})
            phases.append(
                Phase(
                    state=state,
                    duration=round(float(phase.attrib["duration"])),
                    approaches={approach: lanes[approach] for approach in approaches},
                )
            )
        programs.append(Program(junction, tuple(phases)))
    return programs


def hourly_road_flows(route_file: Path) -> dict[int, dict[str, float]]:
    """Count the vehicles on every road per hour of the simulation, from a route file.

    A vehicle counts on every road of its route, in the hour it departs: hour 0 is seconds
    0 to 3600. On short roads, as in the example networks, a vehicle reaches the roads of
    its route within a minute or two, so the hour of departure is close enough. Vehicles
    with an inline or a named route are counted one by one, and a ``flow`` with a route
    contributes its expected number per hour (``vehsPerHour``, ``period``, ``exp(...)``,
    ``number`` or ``probability``). Traffic shorter than an hour is scaled to vehicles per
    hour; longer traffic is counted per whole hour.

    Args:
        route_file: SUMO route file.

    Returns:
        Vehicles per hour on each road, by hour.

    Raises:
        ValueError: If the file has trips or flows without a route, which need routing first.
    """
    root = ET.parse(route_file).getroot()
    named = {
        route.attrib["id"]: route.attrib["edges"].split()
        for route in root.findall("route")
        if "id" in route.attrib
    }

    def edges_of(element: ET.Element) -> list[str]:
        inline = element.find("route")
        if inline is not None:
            return inline.attrib["edges"].split()
        if element.get("route") in named:
            return named[element.attrib["route"]]
        raise ValueError(
            f"{route_file.name}: {element.tag} {element.get('id')!r} has no route; only "
            "vehicles and flows with routes can be counted"
        )

    counts: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    last = 0.0
    for vehicle in root.iter("vehicle"):
        depart = float(vehicle.attrib["depart"])
        last = max(last, depart)
        for edge in edges_of(vehicle):
            counts[int(depart // SECONDS_PER_HOUR)][edge] += 1.0
    for flow in root.iter("flow"):
        edges = edges_of(flow)
        begin, end = float(flow.get("begin", "0")), float(flow.attrib["end"])
        last = max(last, end)
        per_second = _flow_rate(flow, end - begin)
        hour = int(begin // SECONDS_PER_HOUR)
        while hour * SECONDS_PER_HOUR < end:
            overlap = min(end, (hour + 1) * SECONDS_PER_HOUR) - max(begin, hour * SECONDS_PER_HOUR)
            for edge in edges:
                counts[hour][edge] += per_second * overlap
            hour += 1
    for trip in root.iter("trip"):
        raise ValueError(f"{route_file.name}: trip {trip.get('id')!r} has no route")

    # Traffic shorter than an hour, such as 600 s of demo traffic, is scaled to a rate per
    # hour. Longer traffic is counted per whole hour as it is: a vehicle that departs just
    # after the last full hour must not become an hour of its own.
    factor = SECONDS_PER_HOUR / max(last, 1.0) if last < SECONDS_PER_HOUR else 1.0
    return {
        hour: {road: n * factor for road, n in road_counts.items()}
        for hour, road_counts in sorted(counts.items())
    }


def _flow_rate(flow: ET.Element, seconds: float) -> float:
    """Expected vehicles per second of a SUMO ``flow``."""
    if "vehsPerHour" in flow.attrib:
        return float(flow.attrib["vehsPerHour"]) / SECONDS_PER_HOUR
    if "period" in flow.attrib:
        period = flow.attrib["period"]
        if period.startswith("exp(") and period.endswith(")"):
            return float(period[4:-1])
        return 1.0 / float(period)
    if "number" in flow.attrib:
        return float(flow.attrib["number"]) / seconds if seconds > 0 else 0.0
    if "probability" in flow.attrib:
        return float(flow.attrib["probability"])
    raise ValueError(f"flow {flow.get('id')!r} has no vehsPerHour, period, number or probability")


def design_flows(route_file: Path, hour: int | None = None) -> tuple[int, dict[str, float]]:
    """The flow of every road in the design hour of a route file.

    Args:
        route_file: SUMO route file.
        hour: Design hour, counted from 0 at the start of the simulation. The hour with the
            most traffic if None.

    Returns:
        The design hour, and the vehicles per hour on each road.

    Raises:
        ValueError: If the routes have no vehicles in that hour.
    """
    flows = hourly_road_flows(route_file)
    if not flows:
        raise ValueError(f"{route_file.name} has no vehicles")
    if hour is None:
        hour = max(flows, key=lambda h: sum(flows[h].values()))
    if hour not in flows:
        raise ValueError(f"{route_file.name} has no vehicles in hour {hour}; it has {list(flows)}")
    return hour, flows[hour]


def flow_ratios(
    program: Program, flows: dict[str, float], saturation_flow: float = SATURATION_FLOW_VPH
) -> list[float]:
    """Flow ratio of every green phase: the highest flow per lane over the saturation flow.

    Args:
        program: Program of a junction.
        flows: Vehicles per hour of each approach.
        saturation_flow: Vehicles per hour that one lane passes during green.

    Returns:
        One ratio per green phase, in the order of the phases.
    """
    return [
        max(flows.get(approach, 0.0) / lanes for approach, lanes in phase.approaches.items())
        / saturation_flow
        for phase in program.phases
        if phase.approaches
    ]


def webster_cycle(
    programs: list[Program],
    flows: dict[str, float],
    saturation_flow: float = SATURATION_FLOW_VPH,
    lost_time: float = LOST_TIME_S,
    min_green: int = MIN_GREEN_S,
    max_cycle: int = MAX_CYCLE_S,
) -> int:
    """Cycle length of Webster for the busiest junction, used by all junctions.

    The optimal cycle is ``(1.5 L + 5) / (1 - Y)``, with the lost time ``L`` of a cycle
    and the sum ``Y`` of the flow ratios of its green phases. It is kept between the
    shortest cycle that the minimum greens allow and ``max_cycle``. At ``Y`` of 1 or more
    the formula has no answer, and ``max_cycle`` is used.

    Args:
        programs: Programs of the network.
        flows: Vehicles per hour of each approach.
        saturation_flow: Vehicles per hour that one lane passes during green.
        lost_time: Seconds per green phase in which no vehicle passes.
        min_green: Shortest green of a phase in seconds.
        max_cycle: Longest cycle in seconds.

    Returns:
        The cycle length in whole seconds.
    """
    cycle = 0.0
    for program in programs:
        ratios = flow_ratios(program, flows, saturation_flow)
        shortest = _fixed_time(program) + min_green * len(ratios)
        total = sum(ratios)
        optimal = (1.5 * lost_time * len(ratios) + 5) / (1 - total) if total < 1 else math.inf
        cycle = max(cycle, shortest, min(optimal, max_cycle))
    # Whole seconds, rounded up. The margin keeps 70.00000000000001 at 70.
    return math.ceil(cycle - 1e-9)


def retime(
    program: Program,
    flows: dict[str, float],
    cycle: int,
    saturation_flow: float = SATURATION_FLOW_VPH,
    min_green: int = MIN_GREEN_S,
) -> Program:
    """Give the green phases of a program new durations for a cycle length.

    The green time of the cycle is split in proportion to the flow ratios of the phases,
    in whole seconds and with at least ``min_green`` for every phase. Without any flow it
    is split equally. Other phases keep their duration.

    Args:
        program: Program of a junction.
        flows: Vehicles per hour of each approach.
        cycle: Cycle length in seconds.
        saturation_flow: Vehicles per hour that one lane passes during green.
        min_green: Shortest green of a phase in seconds.

    Returns:
        The program with the new green times.

    Raises:
        ValueError: If the cycle is too short for the minimum greens.
    """
    ratios = flow_ratios(program, flows, saturation_flow)
    spare = cycle - _fixed_time(program) - min_green * len(ratios)
    if spare < 0:
        raise ValueError(f"a cycle of {cycle} s is too short for {program.junction}")

    # Every phase gets its minimum, and the phases that need more share the rest.
    targets = [ratio / sum(ratios) if sum(ratios) > 0 else 1 / len(ratios) for ratio in ratios]
    needs = [max(target * (cycle - _fixed_time(program)) - min_green, 0.0) for target in targets]
    shares = [need / sum(needs) * spare if sum(needs) > 0 else 0.0 for need in needs]
    extra = [math.floor(share) for share in shares]
    by_remainder = sorted(range(len(shares)), key=lambda i: shares[i] - extra[i], reverse=True)
    for i in by_remainder[: spare - sum(extra)]:
        extra[i] += 1

    greens = iter(min_green + seconds for seconds in extra)
    phases = tuple(
        Phase(phase.state, next(greens), phase.approaches) if phase.approaches else phase
        for phase in program.phases
    )
    return Program(program.junction, phases)


def _fixed_time(program: Program) -> int:
    """Seconds of a cycle that are not green: the yellow and all-red phases."""
    return sum(phase.duration for phase in program.phases if not phase.approaches)


def tune(
    programs: list[Program],
    flows: dict[str, float],
    saturation_flow: float = SATURATION_FLOW_VPH,
    lost_time: float = LOST_TIME_S,
    min_green: int = MIN_GREEN_S,
    max_cycle: int = MAX_CYCLE_S,
) -> list[Program]:
    """Tune the programs of a network for the flows of a design hour.

    Args:
        programs: Programs of the network.
        flows: Vehicles per hour of each approach.
        saturation_flow: Vehicles per hour that one lane passes during green.
        lost_time: Seconds per green phase in which no vehicle passes.
        min_green: Shortest green of a phase in seconds.
        max_cycle: Longest cycle in seconds.

    Returns:
        The programs with one cycle length and new green times, without offsets.
    """
    cycle = webster_cycle(programs, flows, saturation_flow, lost_time, min_green, max_cycle)
    return [retime(program, flows, cycle, saturation_flow, min_green) for program in programs]


def write_programs(path: Path, programs: list[Program], name: str, comment: str) -> None:
    """Write programs as a SUMO additional file.

    Args:
        path: File to write.
        programs: Programs of the junctions.
        name: Id of the programs. A program loaded with a new id replaces the one of the
            network.
        comment: Text for the comment at the top of the file.
    """
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "", f"<!-- {comment} -->", "<additional>"]
    for program in programs:
        lines.append(
            f'    <tlLogic id="{program.junction}" type="static" programID="{name}" '
            f'offset="{program.offset:g}">'
        )
        lines += [
            f'        <phase duration="{phase.duration}" state="{phase.state}"/>'
            for phase in program.phases
        ]
        lines.append("    </tlLogic>")
    path.write_text("\n".join([*lines, "</additional>", ""]), encoding="utf-8", newline="\n")


def coordinate(
    programs: list[Program], name: str, net_file: Path, route_file: Path
) -> list[Program]:
    """Add offsets that let vehicles of the given routes pass several junctions on green.

    The offsets come from tlsCoordinator.py of the SUMO tools.

    Args:
        programs: Programs with one cycle length.
        name: Id of the programs.
        net_file: SUMO network file.
        route_file: Routes of the run that the programs are tuned for.

    Returns:
        The programs with offsets between 0 and the cycle length.

    Raises:
        SystemExit: If SUMO is not installed or the tool fails.
    """
    try:
        import sumo  # pyright: ignore[reportMissingImports]
    except ImportError:
        sys.exit("SUMO is needed for the offsets. Install it with: uv sync")
    sumo_home = sumo.SUMO_HOME  # pyright: ignore[reportAttributeAccessIssue]

    with tempfile.TemporaryDirectory() as directory:
        plain, offsets = Path(directory) / "programs.add.xml", Path(directory) / "offsets.add.xml"
        write_programs(plain, programs, name, "input of tlsCoordinator.py")
        command = [
            sys.executable, str(Path(sumo_home) / "tools" / "tlsCoordinator.py"),
            "--net-file", str(net_file),
            "--route-file", str(route_file),
            "--additional-file", str(plain),
            "--output-file", str(offsets),
        ]  # fmt: skip
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "SUMO_HOME": sumo_home},
        )
        if result.returncode != 0:
            sys.exit(f"tlsCoordinator.py failed:\n{result.stderr}")
        offset_of = {
            logic.attrib["id"]: float(logic.attrib["offset"])
            for logic in ET.parse(offsets).getroot().iter("tlLogic")
        }

    return [
        Program(
            program.junction, program.phases, offset_of.get(program.junction, 0.0) % program.cycle
        )
        for program in programs
    ]


def main() -> None:
    """Tune the programs for a simulation config and save them as a controller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation_config", type=Path, help="SUMO config (.sumocfg)")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="directory of the tuned controller"
    )
    parser.add_argument(
        "--hour",
        type=int,
        help="design hour, counted from 0 at the start of the simulation (default: busiest)",
    )
    parser.add_argument("--saturation-flow", type=float, default=SATURATION_FLOW_VPH)
    parser.add_argument("--lost-time", type=float, default=LOST_TIME_S)
    parser.add_argument("--min-green", type=int, default=MIN_GREEN_S)
    parser.add_argument("--max-cycle", type=int, default=MAX_CYCLE_S)
    parser.add_argument("--no-offsets", action="store_true", help="leave all offsets at 0")
    args = parser.parse_args()

    try:
        files = read_simulation_config(args.simulation_config)
        programs = read_programs(files.net_file)
        if not programs:
            raise ValueError(f"{files.net_file.name} has no traffic lights to tune")
        hour, flows = design_flows(files.route_file, args.hour)
        directory = prepare_output_dir(args.output_dir, CONTROLLER_FILE)
    except ValueError as error:
        sys.exit(f"error: {error}")
    name = directory.name
    programs = tune(
        programs, flows, args.saturation_flow, args.lost_time, args.min_green, args.max_cycle
    )
    if not args.no_offsets:
        programs = coordinate(programs, name, files.net_file, files.route_file)

    comment = (
        f"Fixed-time programs from scripts/tune_fixed_time.py, design hour {hour}, "
        f"saturation flow {args.saturation_flow:g} veh/h, lost time {args.lost_time:g} s per "
        f"phase, minimum green {args.min_green} s, maximum cycle {args.max_cycle} s. "
        "See docs/sumo.md."
    )
    write_programs(directory / PROGRAMS_FILE, programs, name, comment)
    write_controller(
        directory,
        "program",
        files.net_file,
        made_by={
            "script": "tune_fixed_time.py",
            "simulation_config": files.config_file.as_posix(),
            "method": "webster",
            "design_hour": hour,
            "cycle_s": programs[0].cycle,
            "saturation_flow_vph": args.saturation_flow,
            "lost_time_s": args.lost_time,
            "min_green_s": args.min_green,
            "max_cycle_s": args.max_cycle,
            "offsets": not args.no_offsets,
        },
    )

    print(f"design hour {hour}, cycle {programs[0].cycle} s")
    for program in programs:
        greens = ", ".join(f"{phase.duration} s" for phase in program.phases if phase.approaches)
        print(f"  {program.junction}: green {greens}, offset {program.offset:g} s")
    print(f"saved to {short_path(directory)}")


if __name__ == "__main__":
    main()
