"""Experiment runner (PLAN.md step 2): prepare / run / run log, and the list-taking tool.

prepare() and run() are plain functions, not tools: the model only sees what agent/chat.py
registers (the @tool at the bottom). prepare() checks one experiment and builds its provenance
without simulating; run() simulates a prepared experiment, gives it a run ID and logs it.

Built beside tools/hh_simulation.py (the old one-run tool), which stays as the reference until
this one is verified and swapped into agent/chat.py. The merge rule is the same:
user > paper > schema default.
"""

import json
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import matplotlib
matplotlib.use("Agg")  # the tool runs in a worker thread; the macOS GUI backend needs the main thread
import matplotlib.pyplot as plt

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from sim.analysis import present, summarise
from sim.hh import Trace, simulate
from sim.plot import plot
from sim.schema import CurrentClamp, HHCell, VoltageClamp, UNITS, UnitError, to_canonical

ROOT = Path(__file__).resolve().parent.parent  # hh-tool-sim/
PAPER_DIR = ROOT / "paper_extractions"
PAPERS = sorted(p.stem for p in PAPER_DIR.glob("*.json"))  # names the model may pass as `paper`
PLOT_DIR = ROOT / "outputs"
RUN_LOG = ROOT / "outputs" / "run_log.jsonl"  # one JSON record per run, appended
T_N_TAIL = 50.0  # ms simulated after a pulse that would not otherwise fit (project choice)
MAX_EXPERIMENTS = 20  # per call: a runaway guard like the limits in sim/schema.py (project choice)


# --------------------------------------------------------------------------
# prepare: check one experiment, no simulation
# --------------------------------------------------------------------------

class PrepareError(Exception):
    """An experiment that cannot be run as asked (units, unknown paper, values outside the limits)."""


@dataclass
class Prepared:
    """One validated experiment: the objects simulate() needs, and where each value came from."""
    mode: str
    paper: str | None
    as_passed: dict    # strings the model sent, before conversion
    converted: dict    # e.g. {"I_inj_duration": "2000 ms (given as 2 s)"}
    set_by_user: dict   # values the user stated
    set_by_model: dict  # values the user did not state but the model chose (it names them in `chosen_by_model`)
    from_paper: dict   # values taken from the paper (the user's overrides already removed)
    computed: list     # values the tool worked out itself
    defaulted: list
    cell: HHCell
    protocol: CurrentClamp | VoltageClamp


def prepare(spec: dict) -> Prepared:
    """Unit check, paper merge and validation of one experiment. Raises PrepareError.

    `spec` has `mode`, optionally `paper`, and the values as strings with their unit (None means
    "not given"). A value the user did not state but the model chose is also passed, and its name
    is listed in `chosen_by_model`, so the provenance says set_by_model instead of set_by_user.
    Merge order for each value: user (or model) > paper > schema default.
    """
    mode, paper = spec["mode"], spec.get("paper")
    chosen = spec.get("chosen_by_model") or []
    raw = {k: v for k, v in spec.items() if v is not None and k not in ("mode", "paper", "chosen_by_model")}
    unknown = [k for k in raw if k not in UNITS]
    if unknown:
        raise PrepareError(f"unknown field(s): {', '.join(unknown)}.")
    not_passed = [k for k in chosen if k not in raw]
    if not_passed:
        raise PrepareError(f"chosen_by_model lists {', '.join(not_passed)}, but no value for it was passed in this experiment.")

    # Unit check and conversion. Every value is checked, so all bad ones are reported at once.
    given, converted, errors = {}, {}, []
    for name, value in raw.items():
        try:
            given[name], note = to_canonical(name, value)
        except UnitError as e:
            errors.append(str(e))
            continue
        if note:
            converted[name] = note
    if errors:
        raise PrepareError(" ".join(errors))

    # Paper values (if a paper was named) sit under the user's. The paper's protocol is used only
    # if it is the same mode as the request.
    from_paper = {}
    if paper:
        if paper not in PAPERS:  # the model passes the name as the user wrote it; only an exact match runs
            near = [p for p in PAPERS if paper.lower() in p.lower()]
            hint = f"It could be: {', '.join(near)}." if near else f"Available papers: {', '.join(PAPERS)}."
            raise PrepareError(f"'{paper}' is not the exact name of a paper. {hint} "
                               "Ask the user which paper they mean; do not guess.")
        data = json.loads((PAPER_DIR / f"{paper}.json").read_text())
        for name, ev in data["cell"].items():
            if ev.get("status") == "defaulted":  # json says the paper didn't give this value: default
                continue
            if name in UNITS and ev["unit"] != UNITS[name]:  # unit conversion should happen BEFORE filling in json schema (this is an extra check)
                raise PrepareError(f"{paper}: {name} is in '{ev['unit']}', the model needs '{UNITS[name]}'")
            from_paper[name] = ev["value"]
        if data["protocol"]["kind"] == mode:
            from_paper |= {k: v for k, v in data["protocol"].items() if k != "kind"}
    from_paper = {k: v for k, v in from_paper.items() if k not in given}  # drop those the user overrode
    merged = {**from_paper, **given}

    cell_args = {k: merged[k] for k in merged.keys() & HHCell.model_fields.keys()}
    protocol_args = {k: v for k, v in merged.items() if k not in cell_args}
    Protocol = CurrentClamp if mode == "iclamp" else VoltageClamp

    # Pydantic validates here; anything not given takes the schema defaults.
    # A field from the other mode is rejected by extra="forbid".
    computed = []
    try:
        cell = HHCell(**cell_args)
        # Unless the user set the total time, lengthen one that would cut the pulse off.
        if mode == "iclamp" and "t_n" not in given:
            fields = CurrentClamp.model_fields
            delay, duration, t_n = (protocol_args.get(k, fields[k].default)
                                    for k in ("I_inj_delay", "I_inj_duration", "t_n"))
            if delay + duration > t_n:
                protocol_args["t_n"] = delay + duration + T_N_TAIL
                from_paper.pop("t_n", None)  # the paper's value was not used
                computed.append("t_n")
        protocol = Protocol(kind=mode, **protocol_args)
    except ValueError as e:  # ValidationError is a ValueError
        raise PrepareError(str(e)) from None

    all_fields = [*HHCell.model_fields, *(f for f in Protocol.model_fields if f != "kind")]
    return Prepared(
        mode=mode, paper=paper, as_passed=raw, converted=converted,
        set_by_user={k: v for k, v in given.items() if k not in chosen},
        set_by_model={k: v for k, v in given.items() if k in chosen},
        from_paper=from_paper, computed=computed,
        defaulted=[f for f in all_fields if f not in merged and f not in computed],
        cell=cell, protocol=protocol,
    )


# --------------------------------------------------------------------------
# run: simulate a prepared experiment, give it a run ID, log it
# --------------------------------------------------------------------------

# Parallel tool calls run in threads, so the counter and the append are one locked step.
_LOG_LOCK = threading.Lock()
_last_id: int | None = None  # continues from the last line of the log; None = log not read yet


def _log(record: dict) -> dict:
    """Give the record the next run ID (one global counter, never reset by a chat reset) and append it."""
    global _last_id
    with _LOG_LOCK:
        if _last_id is None:  # first run this session: continue from the last line of the log
            lines = RUN_LOG.read_text().splitlines() if RUN_LOG.exists() else []
            _last_id = int(json.loads(lines[-1])["run_id"].removeprefix("run_")) if lines else 0
        _last_id += 1
        record = {"run_id": f"run_{_last_id:04d}", **record}
        RUN_LOG.parent.mkdir(exist_ok=True)
        with RUN_LOG.open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")
    return record


def run(prepared: Prepared, thread_id: str | None = None, assumptions: str | None = None) -> tuple[dict, Trace]:
    """Simulate one prepared experiment and log it. Returns (record, trace).

    `assumptions` is the model's own note on what it chose or assumed; it is stored as written.

    The record is what the log holds (no sentences, no trace). Raises RuntimeError if the
    integration fails; a failed run gets no run ID.
    """
    trace = simulate(prepared.cell, prepared.protocol)
    summary = summarise(trace, prepared.protocol, prepared.cell)
    record = _log({
        "thread_id": thread_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": prepared.mode,
        "as_passed": prepared.as_passed,
        "converted": prepared.converted,
        "set_by_user": prepared.set_by_user,
        "set_by_model": prepared.set_by_model,
        "from_paper": {"paper": prepared.paper, "values": prepared.from_paper} if prepared.paper else None,
        "computed": prepared.computed,
        "defaulted": prepared.defaulted,
        "assumptions": assumptions,
        "cell": prepared.cell.model_dump(),
        "protocol": prepared.protocol.model_dump(),
        "summary": summary,
    })
    return record, trace


# --------------------------------------------------------------------------
# The tool: a predefined list of 1 to N experiments
# --------------------------------------------------------------------------

class Experiment(BaseModel):
    """One experiment. Every value is a string with its unit as the user wrote it, or left out."""
    model_config = ConfigDict(extra="forbid")

    mode: Literal["iclamp", "vclamp"] = Field(description='"iclamp" (current clamp) or "vclamp" (voltage clamp).')
    paper: str | None = Field(None, description="Only if the user named a paper: its name exactly as the user wrote it. Do not complete, shorten or guess a name; if it is not an exact match the tool says so and you ask the user. The user's values override the paper's.")
    I_inj_amplitude: str | None = Field(None, description="iclamp only. Pulse amplitude.")
    I_inj_delay: str | None = Field(None, description="iclamp only. When the pulse starts.")
    I_inj_duration: str | None = Field(None, description="iclamp only. How long the pulse lasts.")
    vc_condVoltage: str | None = Field(None, description="vclamp only. Conditioning (holding) voltage: the voltage held first, from time 0 until the test step starts (for as long as vc_delay).")
    vc_testVoltage: str | None = Field(None, description="vclamp only. Test voltage: the voltage during the test step.")
    vc_returnVoltage: str | None = Field(None, description="vclamp only. Voltage after the test step.")
    vc_delay: str | None = Field(None, description="vclamp only. THE CONDITIONING DURATION: how long the conditioning voltage is held before the test step starts. Use this when the user gives a 'conditioning duration' or 'conditioning time'.")
    vc_duration: str | None = Field(None, description="vclamp only. How long the TEST STEP lasts (the time at the test voltage). This is NOT the conditioning duration; that is vc_delay.")
    t_n: str | None = Field(None, description="Total simulated time.")
    gmax_Na: str | None = Field(None, description="Maximum sodium conductance.")
    gmax_K: str | None = Field(None, description="Maximum potassium conductance.")
    gmax_L: str | None = Field(None, description="Leak conductance.")
    chosen_by_model: list[str] | None = Field(None, description="Names of the values in THIS entry that the user did not state and you chose yourself (e.g. [\"vc_condVoltage\"]). Leave out if the user gave every value.")


@tool(parse_docstring=True)
def run_hh_simulation(
    experiments: Annotated[list[Experiment], Field(min_length=1, max_length=MAX_EXPERIMENTS)],
    config: RunnableConfig,
    assumptions: str | None = None,
) -> str:
    """Simulate a Hodgkin-Huxley squid giant axon membrane patch (HH 1952 model): one run per experiment.

    iclamp (current clamp): inject a current pulse and record the voltage (spikes, firing rate).
    vclamp (voltage clamp): step the voltage and record the sodium and potassium currents.

    Give one entry in `experiments` per run: a single run is a list of one, and a request for
    several values (e.g. currents of 10, 20 and 30 uA/cm^2) is one entry per value, all in one call.
    Every entry is checked before any run starts; if one is invalid, nothing runs.

    Pass only values the user stated, each as a string with the number and unit exactly as
    written (e.g. "2 s"). Do not convert or add units; if there is no unit, pass the number
    alone and the tool will report it. Leave everything else out: the tool fills it in and
    lists every value it used, so do not ask the user for those values or guess them.

    Only mode is required in each entry. Every other value is optional, because the tool has a
    default for each one: call the tool with what the user gave, and never ask for the rest.
    Infer mode from the request: a current to inject means iclamp; a voltage to hold or step to
    means vclamp.

    Relative changes ("halve", "double", "reduce by 30%"): never use a value you remember. If the
    user gave the value to change from (e.g. "halve 36 mS/cm^2"), pass the resulting value with
    its unit. Otherwise call get_settings for that one value (source paper if a paper is named,
    else default), do the arithmetic and pass the result with its unit. Then list it in
    `chosen_by_model` and say in `assumptions` what it was changed from and where that value came from.

    If the user did not give a value and you chose it yourself (for example a list of voltages or
    amplitudes, or taking -65 mV as the resting potential), pass it and list its name in that entry's
    `chosen_by_model`. Describe the choice in the tool's own `assumptions` argument, written once
    for the whole call (it is not a field inside an entry).

    Args:
        experiments: The experiments to run, in the order the results should come back.
        assumptions: Optional. What you chose or assumed that the user did not state, in plain words (e.g. "no step size given; chose -65 to -120 mV in about 10 mV steps; took -65 mV as the resting potential"). Leave out if you chose nothing.
    """
    # Check everything first: the user is asked once, before any run exists.
    prepared, errors = [], []
    for i, exp in enumerate(experiments, 1):
        try:
            prepared.append(prepare(exp.model_dump()))
        except PrepareError as e:
            errors.append(f"Experiment {i}: {e}")
    if errors:
        return (f"Error: {' '.join(errors)} Ask the user about the value(s) above in one message, then call "
                "the tool again with all the original experiments, replacing the bad value(s) with the corrected one(s).")

    thread_id = ((config or {}).get("configurable") or {}).get("thread_id")  # the chat's own thread id
    results = []
    for i, p in enumerate(prepared, 1):
        try:
            record, trace = run(p, thread_id, assumptions)
        except RuntimeError as e:  # odeint failed: only this experiment is lost
            results.append({"experiment": i, "error": str(e)})
            continue
        # Plot for the user, not the model: the path is printed, not added to the tool result.
        # Outside the try so a plotting error isn't reported to the model as a simulation error.
        PLOT_DIR.mkdir(exist_ok=True)
        path = PLOT_DIR / f"{record['run_id']}.png"
        fig = plot(trace, p.cell, title=f"{record['run_id']}  {p.mode}  {p.set_by_user | p.set_by_model}")
        fig.savefig(path, dpi=150)
        plt.close(fig)  # free the figure; otherwise they pile up over a session
        print(f"Plot saved: {path.resolve().as_uri()}")  # file:// link: clickable in more terminals than a bare path
        results.append({
            "experiment": i,
            "run_id": record["run_id"],
            **{k: record[k] for k in ("mode", "as_passed", "converted", "set_by_user", "set_by_model",
                                      "from_paper", "computed", "defaulted", "cell", "protocol")},
            "observations": present(record["summary"], p.protocol),
        })
    reply = {"assumptions": assumptions, "experiments": results} if assumptions else {"experiments": results}
    return json.dumps(reply, indent=2)
