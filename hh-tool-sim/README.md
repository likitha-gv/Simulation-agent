# HH simulator

A classic Hodgkin-Huxley simulator that an LLM can run from a user's request (and, from stage 3, from a paper's parameters). The main entry point is `agent.chat`; the stage 1 command-line runner is described at the bottom. Needs `numpy`, `scipy`, `pydantic` (v2), `pint` and `matplotlib`. Run everything from `hh-tool-sim/`.

## Natural-language requests

```
python -m agent.chat     # interactive chat
```

Needs Ollama running with `qwen3:4b-instruct` pulled (the model is set by `LLM_MODEL` in `agent/chat.py`), and `langchain` (v1, for `create_agent`), `langgraph` and `langchain-ollama`. Type a request, e.g. "inject 5 uA/cm^2 for 20 ms" or "step the voltage to 0 mV". Commands: `reset` clears the conversation, `quit` exits.

The model has one tool, `run_hh_simulation`, with a `mode` argument: `iclamp` (inject current, record voltage) or `vclamp` (hold voltage, record currents). For each request the agent either answers in text (e.g. to ask about a unit) or calls the tool, and may call it again before answering. Each message is printed as it arrives. When it calls the tool, the output shows:

1. the model's tool call (an `Ai Message` block), with the arguments it passed;
2. the result from Python (a `Tool Message` block): values set by the user, defaulted fields, the cell and protocol used, and a summary;
3. the model's reply (a final `Ai Message` block). For now it only restates the observations from Python's result as they are; interpreting them comes later.

Each simulation also saves a trace plot to `outputs/` (git-ignored), named by date, time and mode (e.g. `2026-12-04_143012_iclamp.png`), and prints a `file://` link to it (the plot is not opened automatically; Cmd/Ctrl+click the link in most terminals). The plot title lists the values the user set.

- **Parameters:** each value comes from the first of these that has it: **what the user said > the paper named in the request > the HH 1952 squid-axon defaults** in `sim/schema.py` (`HHCell`, `CurrentClamp`, `VoltageClamp`).
- **Papers:** if the request names a paper (e.g. "run the experiment from hh1952_iclamp"), the tool reads `papers/<name>.json` and takes its cell values and, if the paper's protocol is the same mode as the request (current or voltage clamp), its protocol values. Values the user states override the paper's. The result lists them separately: `set_by_user`, `from_paper` and `defaulted`. The model can only name papers that have a JSON file in `papers/`. A paper value in a different unit from the model's is rejected (no conversion yet). Not yet done: a start from the cell's own resting potential (it always starts at -65 mV's steady state), a table with each value's location in the paper, and comparing several papers.
- **Total time:** a current pulse must end within the simulation. If you don't give a total time and the default (or the paper's) would cut the pulse off, it is extended to 50 ms after the pulse and listed under `computed`. A total time you give that cuts the pulse off is an error.
- **Units:** write values with their units, e.g. "2 s" or "0.005 mA/cm^2"; Python converts them to the model units (uA/cm^2, ms, mS/cm^2, mV) and lists each conversion in the result. A value with no unit is rejected and the model asks for it. A total current (nA) or conductance (nS) can't be converted without the membrane area.
- **Memory:** the conversation is kept for the whole session, so follow-ups work. The context window is set explicitly in `agent/chat.py` (`num_ctx` = 8192; Ollama's default on a 16 GB machine is 4096), which fits about 10 simulations. When the conversation outgrows it, Ollama silently drops the oldest messages, including the system prompt, so the model stops following its rules. If that happens, type `reset`. A single request is limited to 6 tool rounds; if the agent hits that limit it stops and the conversation resets automatically.

## Tests

```
python -m pytest tests
```

`reference/HodgkinHuxley.py` is the OpenWorm tutorial that `tests/test_equivalence.py` checks the simulator against. Its own plotting is commented out, so running it directly shows nothing.

## Stage 1: running a paper JSON from the command line (obsolete)

This was the first stage, built to test the simulator on its own, with no LLM. Everything is now built primarily for `agent.chat`, so `sim/run.py` is no longer developed or tested.

```
python -m sim.run papers/hh1952_iclamp.json     # current clamp
python -m sim.run papers/hh1952_vclamp.json     # voltage clamp
python -m sim.run papers/hh1952_iclamp.json --no-plot   # JSON only, no plot window
```

Prints the cell and protocol used, any defaulted parameters, a summary and a comparison with reported outcomes, then opens a plot with the tutorial's five default panels (injected current, gating variables, conductance densities, ionic currents, membrane voltage; close the window to exit).
