"""get_settings: look up only the values asked for, with the simulator default and, if a paper is named,
the paper's value beside it.

Read-only: nothing is simulated and there is no run ID. The parameter names are the ones the
simulator accepts (UNITS in sim/schema.py), so a name that is not one is rejected before the tool
runs. The paper JSON is read as it is (no merge, no validation). The paper is one argument, like
`paper` on the run tool, so the model makes one decision (is a paper named?) and not one per value.
"""

import json
from typing import Annotated, Literal

from langchain_core.tools import tool
from pydantic import Field

from sim.schema import UNITS, CurrentClamp, HHCell, VoltageClamp
from tools.runner import PAPER_DIR, PAPERS


def _default(name: str, mode: str | None):
    """The schema default, or None if it depends on a mode that was not given (only t_n)."""
    if name in HHCell.model_fields:
        return HHCell.model_fields[name].default
    by_mode = {m: cls.model_fields[name].default
               for m, cls in (("iclamp", CurrentClamp), ("vclamp", VoltageClamp)) if name in cls.model_fields}
    return next(iter(by_mode.values())) if len(by_mode) == 1 else by_mode.get(mode)


def _paper_value(data: dict, name: str):
    """(value, location) from the paper JSON; (None, None) if it does not have it or marks it defaulted."""
    ev = data["cell"].get(name)
    if ev is not None:
        return (ev["value"], ev["location"]) if ev["status"] != "defaulted" else (None, None)
    return data["protocol"].get(name), None  # protocol values carry no location


@tool(parse_docstring=True)
def get_settings(
    parameters: Annotated[list[Literal[tuple(UNITS)]], Field(min_length=1)],
    paper: str | None = None,
    mode: Literal["iclamp", "vclamp"] | None = None,
) -> str:
    """Look up only the setting values you need. It runs no simulation.

    Use this, never memory, when the user asks what a value is (the default potassium conductance,
    the pulse duration in a paper), how a paper differs from the defaults, or when you need the value
    a run would use as the base of a relative change. Ask for exactly the parameters needed.

    Every entry has "default" (the simulator's own HH 1952 value). If you pass `paper`, it also has
    "paper" (that paper's value) and "value_the_run_would_use" (the paper's value, or the default if
    the paper file does not have it) with "used_from". Use "value_the_run_would_use" as the base
    for a relative change. To answer a question about a default, read "default"; about the paper,
    read "paper". They can differ within one answer ("gK in the paper, default amplitude").
    "paper": null means the paper file does not have the value; the paper may still report it.

    One paper per call. For two papers, call twice.

    Args:
        parameters: The settings to look up, by name. Only those you need.
        paper: Only if the user named a paper: its name exactly as the user wrote it. Do not complete, shorten or guess a name; if it is not an exact match the tool says so and you ask the user. Pass the same paper to run_hh_simulation.
        mode: Only for the default of t_n (total simulated time) when no paper is named: it differs between the two modes.
    """
    errors, data = [], None
    if paper is not None:
        if paper in PAPERS:
            data = json.loads((PAPER_DIR / f"{paper}.json").read_text())
        else:
            near = [p for p in PAPERS if paper.lower() in p.lower()]
            hint = f"It could be: {', '.join(near)}." if near else f"Available papers: {', '.join(PAPERS)}."
            errors.append(f"'{paper}' is not the exact name of a paper. {hint} Ask the user which paper they mean; do not guess.")
    kind = data["protocol"]["kind"] if data else mode  # a paper's own protocol decides the mode

    found = []
    for name in parameters:
        item = {"parameter": name, "unit": UNITS[name], "default": _default(name, kind)}
        if item["default"] is None:
            errors.append(f"{name}: the default depends on the mode; give mode, or ask the user which.")
            continue
        if data:
            item["paper"], location = _paper_value(data, name)
            if location:
                item["location"] = location
            used = item["paper"] is not None
            item["value_the_run_would_use"], item["used_from"] = (item["paper"], "paper") if used else (item["default"], "default")
        else:
            item["value_the_run_would_use"], item["used_from"] = item["default"], "default"
        found.append(item)
    if errors:
        return f"Error: {' '.join(errors)} Ask the user about the above in one message, then call again."
    return json.dumps({"paper": paper, "settings": found}, indent=2)
