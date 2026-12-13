"""STAGE 1 ONLY (OBSOLETE): command-line runner for a hand-written paper JSON, no LLM.

Built to test the simulator on its own. The project is now built around agent/chat.py and tools/hh_simulation.py (the
LLM tool), which does not use this file. Kept only as the stage 1 command-line runner (see the README);
it has no tests. Don't extend it.

Load a paper extraction JSON -> validate -> normalise -> simulate -> summarise -> compare.

Usage (from hh-tool-sim/):
    python -m sim.run papers/hh1952_iclamp.json            # prints JSON, then shows a plot
    python -m sim.run papers/hh1952_iclamp.json --no-plot  # JSON only
"""

import json
import sys
from pathlib import Path

import numpy as np

from sim import hh
from sim.analysis import compare, summarise
from sim.schema import HHCell, PaperExtraction, to_hh_cell

# Chosen by extraction.model_type. Stages B and C add entries here, not if-branches.
NORMALISERS = {"classic_hh": to_hh_cell}
SIMULATORS = {"classic_hh": hh.simulate}


def check_finite(trace: hh.Trace):
    """Raise if any state variable or current is NaN/inf (odeint can return these silently)."""
    for name in ["V", "m", "h", "n", "I_Na", "I_K", "I_L", "I_inj"]:
        bad = ~np.isfinite(getattr(trace, name))
        if bad.any():
            raise RuntimeError(f"simulation produced NaN/inf in {name} at t={trace.t[bad][0]} ms")


def simulate_and_summarise(model_type: str, cell, protocol) -> tuple[dict, hh.Trace]:
    """Shared by the JSON-file CLI and the LLM path (tools/hh_simulation.py)."""
    trace = SIMULATORS[model_type](cell, protocol)
    check_finite(trace)
    return summarise(trace, protocol), trace


def run_with_trace(path) -> tuple[dict, hh.Trace]:
    extraction = PaperExtraction.model_validate_json(Path(path).read_text())
    cell, defaulted = NORMALISERS[extraction.model_type](extraction)
    summary, trace = simulate_and_summarise(extraction.model_type, cell, extraction.protocol)
    result = {
        "paper": extraction.paper,
        "model_type": extraction.model_type,
        "cell": cell.model_dump(),
        "protocol": extraction.protocol.model_dump(),
        "defaulted_fields": defaulted,
        "summary": summary,
        "comparison": compare(summary, extraction.reported_outcomes),
    }
    return result, trace


def run(path) -> dict:
    return run_with_trace(path)[0]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--no-plot"]
    if len(args) != 1:
        sys.exit("usage: python -m sim.run <paper.json> [--no-plot]")
    result, trace = run_with_trace(args[0])
    if result["defaulted_fields"]:
        print(f"WARNING: defaulted fields (squid-axon HH values used): {result['defaulted_fields']}",
              file=sys.stderr)
    print(json.dumps(result, indent=2))
    if "--no-plot" not in sys.argv:
        import matplotlib.pyplot as plt
        from sim.plot import plot
        plot(trace, HHCell(**result["cell"]), title=Path(args[0]).stem)
        plt.show()  # blocks until the window is closed
