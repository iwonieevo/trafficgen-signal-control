"""Tests of the evaluation and training helpers that do not start SUMO."""

import math

import pandas as pd
import pytest

from trafficgen.rl.evaluation import read_tripinfo, summarize
from trafficgen.rl.training import load_agent, train_agent


def test_read_tripinfo_averages_the_trips(tmp_path):
    path = tmp_path / "tripinfo.xml"
    path.write_text(
        "<tripinfos>"
        '<tripinfo id="a" arrival="60.00" duration="50.00" waitingTime="10.00"'
        ' timeLoss="20.00" departDelay="1.00"/>'
        '<tripinfo id="b" arrival="-1.00" duration="30.00" waitingTime="30.00"'
        ' timeLoss="25.00" departDelay="3.00"/>'
        "</tripinfos>",
        encoding="utf-8",
    )
    assert read_tripinfo(path) == {
        "vehicles": 2.0,
        "unfinished": 1.0,
        "waiting_time_s": 20.0,
        "time_loss_s": 22.5,
        "travel_time_s": 40.0,
        "depart_delay_s": 2.0,
    }


def test_read_tripinfo_without_trips(tmp_path):
    path = tmp_path / "tripinfo.xml"
    path.write_text("<tripinfos/>", encoding="utf-8")
    summary = read_tripinfo(path)
    assert summary["vehicles"] == 0
    assert math.isnan(summary["waiting_time_s"])


def test_summarize_keeps_the_order_of_the_controllers():
    measures = {"vehicles": 10, "unfinished": 0, "time_loss_s": 1, "travel_time_s": 1}
    results = pd.DataFrame(
        [
            {"controller": "fixed", "waiting_time_s": 10.0, "depart_delay_s": 0, **measures},
            {"controller": "fixed", "waiting_time_s": 20.0, "depart_delay_s": 0, **measures},
            {"controller": "dqn", "waiting_time_s": 5.0, "depart_delay_s": 0, **measures},
        ]
    ).assign(reward=0.0)
    summary = summarize(results)
    assert list(summary.index) == ["fixed", "dqn"]
    assert summary.loc["fixed", "waiting_time_s"] == 15.0
    assert summary.loc["fixed", "episodes"] == 2
    assert summary.loc["fixed", "waiting_time_s_std"] == pytest.approx(7.0711, abs=1e-4)


@pytest.mark.parametrize(
    ("algorithm", "timesteps", "message"),
    [("a2c", 10, "unknown algorithm 'a2c'"), ("dqn", 0, "total_timesteps")],
)
def test_train_agent_rejects_invalid_arguments(tmp_path, algorithm, timesteps, message):
    with pytest.raises(ValueError, match=message):
        train_agent(algorithm, None, timesteps, tmp_path)  # pyright: ignore[reportArgumentType]


def test_load_agent_reports_a_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained agent"):
        load_agent(tmp_path)
