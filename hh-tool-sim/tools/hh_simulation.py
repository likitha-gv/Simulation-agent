"""The run_hh_simulation tool: one Hodgkin-Huxley run from a user's request.

Each cell and protocol value comes from the user, else the named paper (papers/*.json),
else the HH 1952 squid-axon defaults in schema.py. The agent in agent/chat.py calls it.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")  # the tool runs in a worker thread; the macOS GUI backend needs the main thread
import matplotlib.pyplot as plt

from langchain_core.tools import tool

from sim.analysis import present, summarise
from sim.hh import simulate
from sim.plot import plot
from sim.schema import CurrentClamp, HHCell, VoltageClamp, UNITS, UnitError, to_canonical


PAPER_DIR = Path(__file__).resolve().parent.parent / "papers"  # hh-tool-sim/papers/
PAPERS = sorted(p.stem for p in PAPER_DIR.glob("*.json"))  # names the model may pass as `paper`
PLOT_DIR = Path(__file__).resolve().parent.parent / "outputs"  # hh-tool-sim/outputs/
T_N_TAIL = 50.0  # ms simulated after a pulse that would not otherwise fit (project choice)


@tool(parse_docstring=True)
def run_hh_simulation(
    mode: Literal["iclamp", "vclamp"],
    paper: Literal[tuple(PAPERS)] = None,  # type: ignore,
    I_inj_amplitude: str | None = None,
    I_inj_delay: str | None = None,
    I_inj_duration: str | None = None,
    vc_condVoltage: str | None = None,
    vc_testVoltage: str | None = None,
    vc_returnVoltage: str | None = None,
    vc_delay: str | None = None,
    vc_duration: str | None = None,
    t_n: str | None = None,
    gmax_Na: str | None = None,
    gmax_K: str | None = None,
    gmax_L: str | None = None,
) -> str:
    """Simulate a Hodgkin-Huxley squid giant axon membrane patch (HH 1952 model).

    iclamp (current clamp): inject a current pulse and record the voltage (spikes, firing rate).
    vclamp (voltage clamp): step the voltage and record the sodium and potassium currents.

    Pass only values the user stated, each as a string with the number and unit exactly as
    written (e.g. "2 s"). Do not convert or add units; if there is no unit, pass the number
    alone and the tool will report it. Leave everything else out: the tool fills it in and
    lists every value it used, so do not ask the user for those values or guess them.

    Only mode argument is required. Every other argument is optional, because the tool has a default for
    each one: call the tool with what the user gave, and never ask for the rest. Infer mode
    from the request: a current to inject means iclamp; a voltage to hold or step to means vclamp.

    Relative changes ("halve", "double", "reduce by 30%") are the one case where you ask.
    Never use one you remember or assume. If the user gave the value to change from (e.g. "halve
    36 mS/cm^2"), pass the resulting value with its unit. Otherwise do not call the tool and ask
    the user. 

    Pass only values the user stated, each as a string with the number and unit exactly as
    written (e.g. "2 s")

    Args:
        mode: "iclamp" (current clamp) or "vclamp" (voltage clamp).
        paper: Only if the user named a paper. The user's values override the paper's.
        I_inj_amplitude: iclamp only. Pulse amplitude.
        I_inj_delay: iclamp only. When the pulse starts.
        I_inj_duration: iclamp only. How long the pulse lasts.
        vc_condVoltage: vclamp only. Holding voltage before the step.
        vc_testVoltage: vclamp only. Voltage during the step.
        vc_returnVoltage: vclamp only. Voltage after the step.
        vc_delay: vclamp only. When the step starts.
        vc_duration: vclamp only. How long the step lasts.
        t_n: Total simulated time.
        gmax_Na: Maximum sodium conductance.
        gmax_K: Maximum potassium conductance.
        gmax_L: Leak conductance.
    """

    # Locals() here is the arguments passed (either cell conventions or experiment conventions). None = the user didn't say.
    raw = {k: v for k, v in locals().items() if v is not None and k not in ("mode", "paper")}
    given, converted, errors = {}, {}, []

    # Unit check and conversion. Every value is checked, so all bad ones are reported at once.
    for name, value in raw.items():
        try:
            given[name], note = to_canonical(name, value)
        except UnitError as e:
            errors.append(str(e))
            continue
        if note:
            converted[name] = note
    if errors:
        return f"Error: {' '.join(errors)} Ask the user about the value(s) above in one message, then call the tool again with all the original arguments, replacing the bad value(s) with the corrected one(s). "
    # Paper values (if a paper was named) sit under the user's: user > paper > schema default.
    # The paper's protocol is used only if it is the same mode as the request.
    from_paper = {}
    if paper:
        data = json.loads((PAPER_DIR / f"{paper}.json").read_text())
        for name, ev in data["cell"].items():
            if ev.get("status") == "defaulted":  # json says the paper didn't give this value: default
                continue
            if name in UNITS and ev["unit"] != UNITS[name]:  # unit conversion should happen BEFORE filling in json schema (this is an extra check)
                return f"Error: {paper}: {name} is in '{ev['unit']}', the model needs '{UNITS[name]}'"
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
    computed = []  # values the tool worked out itself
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
        trace = simulate(cell, protocol)
        summary = summarise(trace, protocol)
    except (ValueError, RuntimeError) as e:  # ValidationError is a ValueError
        return f"Error: {e}"

    # TODO: move plotting out of the tool when run IDs / the run log are built (the sweep tool would
    # otherwise save a PNG per call): a core function with no file output, a recorder that names the
    # plot by run ID and logs it, and a thin @tool wrapper. Until then the filename has microsecond
    # resolution; a collision needs two runs to reach this line in the same microsecond, which is very
    # unlikely (the odeint lock in sim/hh.py does not guarantee a gap), and run IDs will replace it later.
    # Plot for the user, not the model: the path is printed, not added to the tool result.
    # Outside the try so a plotting error isn't reported to the model as a simulation error.
    PLOT_DIR.mkdir(exist_ok=True)
    path = PLOT_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S_%f}_{mode}.png"
    fig = plot(trace, cell, title=f"{mode}  {given}")  # title records the values the user set
    fig.savefig(path, dpi=150)
    plt.close(fig)  # free the figure; otherwise they pile up over a session
    print(f"Plot saved: {path.resolve().as_uri()}")  # file:// link: clickable in more terminals than a bare path

    all_fields = [*HHCell.model_fields, *(f for f in Protocol.model_fields if f != "kind")]
    return json.dumps({
        "mode": mode,
        "as_passed": raw,          # strings the model sent, before conversion
        "converted": converted,    # e.g. {"I_inj_duration": "2000 ms (given as 2 s)"}
        "set_by_user": given,
        "from_paper": {"paper": paper, "values": from_paper} if paper else None,
        "computed": computed,
        "defaulted": [f for f in all_fields if f not in merged and f not in computed],
        "cell": cell.model_dump(),
        "protocol": protocol.model_dump(),
        "observations": present(summary, protocol),
    }, indent=2)
