"""Chat loop (stage 3): an agent with one tool, run_hh_simulation, which it may call several
times per request (up to the step limit).

Each cell and protocol value comes from the user, else the named paper (papers/*.json),
else the HH 1952 squid-axon defaults in schema.py.

Usage (from hh-tool-sim/, Ollama running):  python -m sim.ask
"""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")  # the tool runs in a worker thread; the macOS GUI backend needs the main thread
import matplotlib.pyplot as plt

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from sim.analysis import present, summarise
from sim.hh import simulate
from sim.plot import plot
from sim.schema import CurrentClamp, HHCell, VoltageClamp, UNITS, UnitError, to_canonical


LLM_MODEL = "qwen3:4b-instruct"  # non-thinking; see root CLAUDE.md
PAPER_DIR = Path(__file__).resolve().parent.parent / "papers"  # hh-tool-sim/papers/
PAPERS = sorted(p.stem for p in PAPER_DIR.glob("*.json"))  # names the model may pass as `paper`
PLOT_DIR = Path(__file__).resolve().parent.parent / "outputs"  # hh-tool-sim/outputs/
T_N_TAIL = 50.0  # ms simulated after a pulse that would not otherwise fit (project choice)

SYSTEM_PROMPT = """You help a researcher run Hodgkin-Huxley simulations. When they ask for one, call run_hh_simulation.
After a simulation, report its observations as they are. Do not explain causes or add conclusions.
If asked why something happens, say you can run simulations but cannot explain causes yet."""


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
    # plot by run ID and logs it, and a thin @tool wrapper. Until then the filename has a 1 s
    # resolution, so two calls in the same second overwrite each other's plot.
    # Plot for the user, not the model: the path is printed, not added to the tool result.
    # Outside the try so a plotting error isn't reported to the model as a simulation error.
    PLOT_DIR.mkdir(exist_ok=True)
    path = PLOT_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_{mode}.png"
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


# Chat loop: one turn per user message; create_agent runs the model/tool loop inside each turn.
def main():
    # num_ctx: Ollama picks its default context window from available memory (4096 tokens on
    # this 16 GB machine according to ollama); set to 8192 here. Each simulation round is ~700 tokens
    # (the tool result alone is ~500), so 8192 fits ~10 simulations. One turn can hold up to 6 rounds
    # (recursion_limit below). When the context overflows, Ollama silently drops the oldest messages,
    # including the system prompt.
    llm = ChatOllama(model=LLM_MODEL, reasoning=False, temperature=0, num_ctx=8192)
    agent = create_agent(
        llm, tools=[run_hh_simulation], system_prompt=SYSTEM_PROMPT, checkpointer=InMemorySaver()
    )
    thread_id = str(uuid.uuid4())  # one conversation per thread; the checkpointer holds its history
    while True:
        try:
            text = input("\nRequest, quit, or reset: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("quit", "exit"):
            break
        if text.lower() == "reset": # use to switch to an unrelated simulation / when exceeding context window and model starts ignoring system prompt
            thread_id = str(uuid.uuid4())
            print("Conversation reset.")
            continue
        if text:
            # recursion_limit counts graph steps (model call or tool run = 1 each): 13 = at most 6 tool rounds.
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 13}
            try:
                for update in agent.stream({"messages": [HumanMessage(text)]}, config, stream_mode="updates"):
                    for step in update.values():  # {"model" | "tools": {"messages": [...]}}
                        for message in step["messages"]:
                            message.pretty_print()
            except GraphRecursionError:
                thread_id = str(uuid.uuid4())  # the old thread ends on an unanswered tool call
                print("Stopped: step limit reached. Conversation reset.")


if __name__ == "__main__":
    main()
