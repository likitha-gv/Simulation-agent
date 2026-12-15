# Hodgkin Huxley simulator

A classic Hodgkin-Huxley simulator that an LLM agent can run from a user's request (and from a paper's parameters, read from the JSON files in `paper_extractions/`; extracting those from PDFs is in progress). The entry point is agent.chat; the stage 1 command-line runner is described at the bottom. Needs numpy, scipy, pydantic (v2), pint, matplotlib, and for the agent langchain (v1, for create_agent), langgraph and langchain-openai. Run everything from hh-tool-sim/.

## Agent 

```
python -m agent.chat     # interactive chat
```

Choosing the model. The agent works with any OpenAI-compatible chat endpoint that supports tool calling. Set three environment variables before starting, either inline or in a .env file you create yourself at the repo root (it's git-ignored; never commit a key):


export LLM_BASE_URL=<endpoint URL>
export LLM_MODEL=<model ID>
export LLM_API_KEY=<your key>

Load the file with source ../.env, or prefix one run: LLM_MODEL=<other model> python -m agent.chat. With no variables set it uses local Ollama (qwen3:4b-instruct at localhost:11434).

Model	Result
DeepSeek V4.1 Flash (hosted, thinking off)	Works. Passed 59 of 60 scored tool-call eval runs (measured on the earlier one-run tool).
Ollama qwen3:4b-instruct	Works but underperforms. Passed 16 of 20 scored eval cases (earlier one-run tool). The pipeline is no longer tailored towards it as the agent needed extra specification to run reliably.
chat.py and the eval send thinking: disabled, which is specific to DeepSeek. Check that setting if you use another model.

Type a request, e.g. "inject 5 uA/cm^2 for 20 ms" or "step the voltage to 0 mV". Commands: reset clears the conversation, quit exits. A single request is currently limited to 6 tool rounds; at the limit the agent stops and the conversation resets.
The model has one tool, `run_hh_simulation` (`tools/runner.py`). It takes a list of 1 to 20 experiments in one call, and each experiment has a `mode`: `iclamp` (inject current, record voltage) or `vclamp` (hold voltage, record currents). A request for several values (e.g. currents of 10, 20 and 30 uA/cm^2) is one call with one entry per value. Every experiment is checked before any runs: if one is invalid (a unit problem, an unknown paper name, a value outside the limits), nothing runs and all the problems come back in one message, so the model asks the user once. For each request the agent either answers in text (e.g. to ask about a unit) or calls the tool, and may call it again before answering. Each message is printed as it arrives. When it calls the tool, the output shows:

1. the model's tool call (an `Ai Message` block), with the arguments it passed;
2. the result from Python (a `Tool Message` block): for each experiment its run ID, the values set by the user, the values the model chose itself (`set_by_model`), values from a paper, values the tool computed, defaulted fields, the cell and protocol used, and the observations (a summary in sentences);
3. the model's reply (a final `Ai Message` block). 

### Examples
- For simple queries it answers the question from the observations in Python's result: it reports the relevant results with their run IDs, says which values it chose itself and what it assumed, and does not explain causes.
- Several runs in one request (a set of currents or voltages) are one tool call with a list of experiments.
- Further interpretation and explanation comes later, should draw and reason from corpus

QUERY: "run a current clamp simulation, with current injections 10uA/cm^2, 20uA/cm^2 and 30uA/cm^2"
FINAL REPLY: "Three current-clamp runs completed (defaults: 100 ms delay, 100 ms pulse, 450 ms total).

**10 uA/cm²** (run_0001)
- Before pulse: no spikes, max −65 mV
- During pulse: 7 spikes (70 Hz, mean interval 14.7 ms), max 40.3 mV
- After pulse: no spikes, max −62.1 mV
- End voltage: −65 mV

**20 uA/cm²** (run_0002)
- Before pulse: no spikes, max −65 mV
- During pulse: 9 spikes (90 Hz, mean interval 11.6 ms), max 41.3 mV
- After pulse: no spikes, max −64.6 mV
- End voltage: −65 mV

**30 uA/cm²** (run_0003)
- Before pulse: no spikes, max −65 mV
- During pulse: 10 spikes (100 Hz, mean interval 10.2 ms), max 41.9 mV
- After pulse: no spikes, max −59.3 mV
- End voltage: −65 mV
"

Each simulation also saves a trace plot to `outputs/` (git-ignored), named by its run ID (e.g. `run_0001.png`), and prints a `file://` link to it (the plot is not opened automatically; Cmd/Ctrl+click OR Cmd+double click the link in most terminals). The plot title lists the values the user or the model set.

- **Parameters:** each value comes from the first of these that has it: **what the user said > the paper named in the request > the HH 1952 squid-axon defaults** in `sim/schema.py` (`HHCell`, `CurrentClamp`, `VoltageClamp`).
- **Papers:** if the request names a paper (e.g. "run the experiment from hh1952_iclamp"), the tool reads `paper_extractions/<name>.json` and takes its cell values and, if the paper's protocol is the same mode as the request (current or voltage clamp), its protocol values. Values the user states override the paper's. The result lists them separately: `set_by_user`, `set_by_model`, `from_paper`, `computed` and `defaulted`. Only a paper with a JSON file in `paper_extractions/` can be used, and the name must match the file name exactly: "hh1952" fits both `hh1952_iclamp` and `hh1952_vclamp`, so the tool rejects it, lists the candidates, and the model asks which one is meant. (The `papers/` folder is for the input paper PDFs, for the extraction work that is not built yet; it is git-ignored.) A paper value in a different unit from the model's is rejected (no conversion yet). Not yet done: a start from the cell's own resting potential (it always starts at -65 mV's steady state), a table with each value's location in the paper, and comparing several papers.
- **Run IDs and run log:** every successful run gets an ID (`run_0001`, `run_0002`, ...) and one line in `outputs/run_log.jsonl` (git-ignored): the parameters and where each came from, the summary numbers, and the chat's thread ID. IDs keep counting across sessions and chat resets. The sentences are not stored; they are rebuilt from the summary. A run that fails gets no ID.
- **Values the model chose:** if the user did not give a value and the model picks it (e.g. a list of voltages between "rest and -120 mV"), it names it in that experiment's `chosen_by_model`, so the result shows it under `set_by_model`, not `set_by_user`. It can also pass an `assumptions` note (e.g. "took -65 mV as the resting potential"), which is stored with each run and shown once at the top of the result. Python cannot check that the model lists everything it chose.
- **Total time:** a current pulse must end within the simulation. If you don't give a total time and the default (or the paper's) would cut the pulse off, it is extended to 50 ms after the pulse and listed under `computed`. A total time you give that cuts the pulse off is an error.
- **Units:** write values with their units, e.g. "2 s" or "0.005 mA/cm^2"; Python converts them to the model units (uA/cm^2, ms, mS/cm^2, mV) and lists each conversion in the result. A value with no unit is rejected and the model asks for it. A total current (nA) or conductance (nS) can't be converted without the membrane area. Relative changes ("halve the potassium conductance") are not supported yet. The model should ask for the value to change from, or for the new value. Until that is built, give the new value or the value to change from.
- **Memory:** the conversation is kept for the whole session, so follow-ups work. Type reset to start over. With local Ollama the context window is the server's OLLAMA_CONTEXT_LENGTH (8192 fits about 10 simulations); when it overflows, Ollama silently drops the oldest messages, including the system prompt, and the model stops following its rules.

## Tests

```
python -m pytest tests
```

`reference/HodgkinHuxley.py` is the OpenWorm tutorial that `tests/test_equivalence.py` checks the simulator against. Its own plotting is commented out, so running it directly shows nothing.

## Evals (call the model)

```
python -m evals.record_transcripts --label my-run            # 16 scripted queries through the real agent
python -m evals.record_transcripts --label my-run --runs 2   # repeat each, to see run-to-run differences
```

Saves every model message, tool call, tool result and final answer to `evals/results/transcripts-<label>.json` and a readable `.md`, plus that recording's own run log (`transcripts-<label>.runlog.jsonl`). Nothing is scored; it is for reading before and after a change. It needs the hosted model (`source ../.env`). `evals/eval_tool_calls.py` was written for the earlier one-run tool and needs updating before it can run again.

## Stage 1: running a paper JSON from the command line (obsolete)

This was the first stage, built to test the simulator on its own, with no LLM. Everything is now built primarily for `agent.chat`, so `sim/run.py` is no longer developed or tested.

```
python -m sim.run paper_extractions/hh1952_iclamp.json     # current clamp
python -m sim.run paper_extractions/hh1952_vclamp.json     # voltage clamp
python -m sim.run paper_extractions/hh1952_iclamp.json --no-plot   # JSON only, no plot window
```

Prints the cell and protocol used, any defaulted parameters, a summary and a comparison with reported outcomes, then opens a plot with the tutorial's five default panels (injected current, gating variables, conductance densities, ionic currents, membrane voltage; close the window to exit).
