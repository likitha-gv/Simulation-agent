"""tools/runner.py (prepare / run / run log / list tool) against the old tools/hh_simulation.py.

The old one-run tool is the reference: for the same inputs the new code must give the same cell,
protocol, provenance and observations. No model is called. Short simulations keep it fast.
Run from hh-tool-sim/:  python -m pytest tests/test_runner.py
"""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

import tools.hh_simulation as old
import tools.runner as new
from sim.analysis import present


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Own run log, own plot folder, counter not yet read: tests never touch outputs/."""
    monkeypatch.setattr(new, "RUN_LOG", tmp_path / "run_log.jsonl")
    monkeypatch.setattr(new, "_last_id", None)
    monkeypatch.setattr(new, "PLOT_DIR", tmp_path / "plots")
    monkeypatch.setattr(old, "PLOT_DIR", tmp_path / "old_plots")


def log_lines():
    return [json.loads(line) for line in new.RUN_LOG.read_text().splitlines()] if new.RUN_LOG.exists() else []


SHORT = {"t_n": "30 ms", "I_inj_delay": "5 ms", "I_inj_duration": "10 ms"}

# (id, spec). Values stated the way the model passes them.
SAME_AS_OLD = [
    ("iclamp defaults", {"mode": "iclamp", **SHORT}),
    ("unit conversion", {"mode": "iclamp", "I_inj_amplitude": "0.01 mA/cm^2", "I_inj_delay": "5 ms",
                         "I_inj_duration": "0.01 s", "t_n": "30 ms"}),
    ("t_n lengthened (pulse would not fit)", {"mode": "iclamp", "I_inj_delay": "5 ms", "I_inj_duration": "500 ms"}),
    ("paper", {"mode": "iclamp", "paper": "hh1952_iclamp"}),
    ("paper + user override (fixture differs from defaults)",
     {"mode": "iclamp", "paper": "test_fixture_iclamp", "I_inj_amplitude": "10 uA/cm^2", "gmax_K": "25 mS/cm^2"}),
    ("vclamp conditioning", {"mode": "vclamp", "vc_condVoltage": "-80 mV", "vc_testVoltage": "0 mV",
                             "vc_delay": "5 ms", "vc_duration": "5 ms", "t_n": "15 ms"}),
    ("paper in the other mode (cell only)", {"mode": "vclamp", "paper": "hh1952_iclamp", "t_n": "15 ms"}),
]

BAD = [
    ("no unit", {"mode": "iclamp", "I_inj_amplitude": "5", **SHORT}),
    ("total current (nA)", {"mode": "iclamp", "I_inj_amplitude": "2 nA", **SHORT}),
    ("wrong-mode field", {"mode": "iclamp", "vc_testVoltage": "0 mV", **SHORT}),
    ("over the amplitude limit", {"mode": "iclamp", "I_inj_amplitude": "5000 uA/cm^2", **SHORT}),
    ("pulse longer than the user's t_n", {"mode": "iclamp", "I_inj_delay": "5 ms", "I_inj_duration": "50 ms", "t_n": "30 ms"}),
]


def new_result(spec):
    p = new.prepare(spec)
    record, _ = new.run(p)
    return p, record


@pytest.mark.parametrize("name, spec", SAME_AS_OLD, ids=[c[0] for c in SAME_AS_OLD])
def test_same_numbers_as_old_tool(name, spec):
    reference = json.loads(old.run_hh_simulation.invoke(spec))
    p, record = new_result(spec)
    got = {k: record[k] for k in ("mode", "as_passed", "converted", "set_by_user", "from_paper",
                                  "computed", "defaulted", "cell", "protocol")}
    got["observations"] = present(record["summary"], p.protocol)
    assert got == reference


@pytest.mark.parametrize("name, spec", BAD, ids=[c[0] for c in BAD])
def test_errors_like_old_tool(name, spec):
    assert old.run_hh_simulation.invoke(spec).startswith("Error")
    with pytest.raises(new.PrepareError):
        new.prepare(spec)
    assert log_lines() == []  # nothing ran


def test_paper_name_must_match_exactly():
    # no match: lists what is available
    with pytest.raises(new.PrepareError, match="not the exact name of a paper.*Available papers"):
        new.prepare({"mode": "iclamp", "paper": "smith2003"})
    # the user's "hh1952" fits two papers: both are offered, nothing is guessed or run
    with pytest.raises(new.PrepareError, match="hh1952_iclamp, hh1952_vclamp") as e:
        new.prepare({"mode": "iclamp", "paper": "hh1952", **SHORT})
    assert "Ask the user which paper" in str(e.value)
    # through the tool: error names the experiment, nothing runs
    out = new.run_hh_simulation.invoke({"experiments": [{"mode": "iclamp", "paper": "hh1952", **SHORT}]})
    assert out.startswith("Error: Experiment 1:") and "hh1952_iclamp" in out and log_lines() == []
    # an exact name still works
    assert new.prepare({"mode": "iclamp", "paper": "hh1952_iclamp", **SHORT}).paper == "hh1952_iclamp"


def test_unknown_field():
    with pytest.raises(new.PrepareError, match="unknown field"):
        new.prepare({"mode": "iclamp", "nonsense": "1 ms"})


def test_run_ids_and_log_continue():
    p = new.prepare({"mode": "iclamp", **SHORT})
    ids = [new.run(p)[0]["run_id"] for _ in range(3)]
    assert ids == ["run_0001", "run_0002", "run_0003"]
    lines = log_lines()
    assert [r["run_id"] for r in lines] == ids
    assert {"thread_id", "timestamp", "mode", "set_by_user", "defaulted", "cell", "protocol", "summary"} <= lines[0].keys()
    new._last_id = None  # a new session: the counter continues from the log, it does not restart
    assert new.run(p, thread_id="abc")[0]["run_id"] == "run_0004"
    assert log_lines()[-1]["thread_id"] == "abc"


def test_parallel_runs_get_distinct_ids():
    p = new.prepare({"mode": "iclamp", **SHORT})
    with ThreadPoolExecutor(8) as pool:
        ids = [r[0]["run_id"] for r in pool.map(lambda _: new.run(p), range(8))]
    assert len(set(ids)) == 8
    assert sorted(r["run_id"] for r in log_lines()) == sorted(ids)  # every line intact


# ---- the tool ----------------------------------------------------------------

def amplitudes(*values):
    return {"experiments": [{"mode": "iclamp", "I_inj_amplitude": f"{v} uA/cm^2", **SHORT} for v in values]}


def test_tool_list_keeps_order_and_echoes_values():
    out = json.loads(new.run_hh_simulation.invoke(amplitudes(10, 20, 30),
                                                  config={"configurable": {"thread_id": "t1"}}))
    results = out["experiments"]
    assert [r["experiment"] for r in results] == [1, 2, 3]
    assert [r["set_by_user"]["I_inj_amplitude"] for r in results] == [10.0, 20.0, 30.0]
    assert len({r["run_id"] for r in results}) == 3
    assert [r["thread_id"] for r in log_lines()] == ["t1"] * 3
    assert all((new.PLOT_DIR / f"{r['run_id']}.png").exists() for r in results)  # plot named by run ID


def test_tool_single_experiment_without_config():
    out = json.loads(new.run_hh_simulation.invoke(amplitudes(10)))
    assert len(out["experiments"]) == 1
    assert log_lines()[0]["thread_id"] is None


def test_tool_one_bad_experiment_runs_nothing():
    args = amplitudes(10, 20)
    args["experiments"][1]["I_inj_amplitude"] = "20"  # no unit
    args["experiments"].append({"mode": "iclamp", "I_inj_amplitude": "3 nA", **SHORT})
    out = new.run_hh_simulation.invoke(args)
    assert out.startswith("Error:") and "Experiment 2" in out and "Experiment 3" in out
    assert "Experiment 1" not in out
    assert log_lines() == []  # the valid experiment did not run either


def test_set_by_model_splits_provenance():
    spec = {"mode": "vclamp", "vc_condVoltage": "-90 mV", "vc_testVoltage": "0 mV", "vc_delay": "5 ms",
            "vc_duration": "5 ms", "t_n": "15 ms", "chosen_by_model": ["vc_condVoltage"]}
    p = new.prepare(spec)
    assert p.set_by_model == {"vc_condVoltage": -90.0}
    assert "vc_condVoltage" not in p.set_by_user and p.set_by_user["vc_testVoltage"] == 0.0
    assert p.protocol.vc_condVoltage == -90.0  # the model's value is used like any other
    assert p.as_passed["vc_condVoltage"] == "-90 mV"
    # same run as without the label: only the provenance differs
    q = new.prepare({k: v for k, v in spec.items() if k != "chosen_by_model"})
    assert (q.protocol, q.cell, q.defaulted) == (p.protocol, p.cell, p.defaulted)
    assert q.set_by_model == {} and q.set_by_user["vc_condVoltage"] == -90.0


def test_chosen_by_model_must_name_a_passed_value():
    with pytest.raises(new.PrepareError, match="chosen_by_model lists vc_condVoltage"):
        new.prepare({"mode": "vclamp", "chosen_by_model": ["vc_condVoltage"]})
    with pytest.raises(new.PrepareError, match="chosen_by_model lists nonsense"):
        new.prepare({"mode": "iclamp", "chosen_by_model": ["nonsense"], **SHORT})


def test_tool_echoes_and_logs_assumptions_and_set_by_model():
    exp = {"mode": "iclamp", "I_inj_amplitude": "7 uA/cm^2", "chosen_by_model": ["I_inj_amplitude"], **SHORT}
    out = json.loads(new.run_hh_simulation.invoke({"experiments": [exp], "assumptions": "user gave no amplitude; chose 7"}))
    assert out["assumptions"] == "user gave no amplitude; chose 7"  # echoed once, at the top
    result = out["experiments"][0]
    assert result["set_by_model"] == {"I_inj_amplitude": 7.0} and "I_inj_amplitude" not in result["set_by_user"]
    record = log_lines()[0]
    assert record["assumptions"] == "user gave no amplitude; chose 7" and record["set_by_model"] == {"I_inj_amplitude": 7.0}
    # without assumptions: no key in the reply, null in the log
    out2 = json.loads(new.run_hh_simulation.invoke(amplitudes(10)))
    assert "assumptions" not in out2 and log_lines()[-1]["assumptions"] is None


def test_tool_limits_and_schema():
    # The limits are in the argument type: the model sees them in the schema, and a call outside
    # them is rejected before the tool runs (the agent's ToolNode turns that into a message).
    with pytest.raises(ValidationError):
        new.run_hh_simulation.invoke({"experiments": []})
    with pytest.raises(ValidationError):
        new.run_hh_simulation.invoke(amplitudes(*range(1, new.MAX_EXPERIMENTS + 2)))
    assert log_lines() == []
    shown = new.run_hh_simulation.args_schema.model_json_schema()["properties"]["experiments"]
    assert (shown["minItems"], shown["maxItems"]) == (1, new.MAX_EXPERIMENTS)
    with pytest.raises(ValidationError):  # extra fields are rejected (agent's ToolNode turns this into a message)
        new.run_hh_simulation.invoke({"experiments": [{"mode": "iclamp", "bogus": "1 ms"}]})
    assert list(new.run_hh_simulation.args) == ["experiments", "assumptions"]  # config is injected, not shown to the model
