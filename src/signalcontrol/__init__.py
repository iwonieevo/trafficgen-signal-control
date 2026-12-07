"""Traffic signal control in SUMO: controllers, simulation and reinforcement learning.

The signal control is one tool of the project, independent of the traffic generator in
``trafficgen``: its traffic input is a simulation config, a SUMO ``.sumocfg`` with one
network and one route file, generated or written by hand.

- ``signalcontrol.sumo``: simulation configs, SUMO programs and output directories.
- ``signalcontrol.controllers``: ``network``, ``random`` and the controllers described by a
  ``controller.json``: tuned fixed-time programs and trained agents.
- ``signalcontrol.simulation``: one simulation config with one controller and seed,
  checked before it starts and optionally stored.
- ``signalcontrol.rl``: the signal control environment, training of DQN and PPO agents and
  the measures of an episode.

Described in docs/simulation.md, docs/sumo.md and docs/rl.md. Needs the ``rl`` and
``sumo`` dependency groups.
"""
