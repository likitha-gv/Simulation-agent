"""Key metrics measured from a Trace output.

summarise() picks the current clamp or voltage clamp summary from the protocol kind.
present() turns a summary into factual sentences for the model and the user.

COMPUTED METRICS:
- Metrics are computed PER window (before the pulse, during the pulse, after the pulse/input?)
- Spikes: Spike count
- Mean rate (Hz): Average number of spikes (!not sure what's the right measure, spikes/second or what i have)
- Mean isi: Average time between spikes 
- Peak V (mV): Peak voltage 

"""

import numpy as np

from sim.hh import Trace
from sim.schema import CurrentClamp, HHCell, ReportedOutcome, VoltageClamp


def spike_times(trace: Trace, threshold: float = 0.0) -> np.ndarray:
    """DEFINITION OF A SPIKE: Times (ms) where V crosses `threshold` upward."""
    up = (trace.V[:-1] < threshold) & (trace.V[1:] >= threshold)
    return trace.t[1:][up]


# TODO (short pulses, low priority): a very brief pulse ends before its spike (1 ms pulse at
# 100 ms -> spike at ~102.3 ms), so the spike is counted in after_pulse. Ideas:
#   1. report mean_rate_hz only for 2+ spikes (one spike / window length depends on t_n, not the cell)
#   2. report the time of the first spike after the pulse starts
#   3. system prompt (ask.py): one spike just after a brief pulse was triggered by it
def compute_in_window_iclamp(trace: Trace, times: np.ndarray, window_start: float, window_end: float) -> dict:
    """PER WINDOW: Spike count, mean rate, mean interspike interval and peak V for window_start <= t < window_end (ms)."""
    in_window = times[(times >= window_start) & (times < window_end)]
    n = len(in_window)
    length = window_end - window_start
    in_w = (trace.t >= window_start) & (trace.t < window_end)
    V, t = trace.V[in_w], trace.t[in_w]
    return {
        "window_ms": [window_start, window_end],
        "spikes": n,
        # Time of the first upward crossing of the spike threshold in this window (to one sample).
        "first_spike_ms": float(in_window[0]) if n else None,
        "mean_rate_hz": n /(length / 1000.0) if length > 0 else None,
        # Average time between spikes in this window; needs at least 2 spikes.
        "mean_isi_ms": float(np.diff(in_window).mean()) if n >= 2 else None,
        # Empty window: pulse starts at t = 0, or ends at t_n.
        "peak_V_mV": float(V.max()) if V.size else None,
        "peak_time_ms": float(t[V.argmax()]) if V.size else None,
        # Lowest voltage in the window: after a spike this is the undershoot (compare with the pre-pulse voltage).
        "min_V_mV": float(V.min()) if V.size else None,
    }


def summarise_iclamp(trace: Trace, protocol: CurrentClamp) -> dict:
    """Split the run into before / during / after the pulse, so spikes the pulse caused
    can be told apart from spikes that happened without it."""
    start, end = protocol.I_inj_delay, protocol.I_inj_delay + protocol.I_inj_duration
    times = spike_times(trace)
    before = trace.t < start
    return {
        "before_pulse": compute_in_window_iclamp(trace, times, 0.0, start),
        "during_pulse": compute_in_window_iclamp(trace, times, start, end),
        "after_pulse": compute_in_window_iclamp(trace, times, end, protocol.t_n),
        # Only a resting potential if there were no spikes before the pulse; otherwise it
        # is wherever V happened to be in its spike cycle. None if the pulse starts at t = 0.
        "V_just_before_pulse_mV": float(trace.V[before][-1]) if before.any() else None,
        "V_at_end_mV": float(trace.V[-1]),
    }


def summarise_vclamp(trace: Trace, protocol: VoltageClamp, cell: HHCell) -> dict:
    """The step window (peaks, end values) plus a snapshot of the cell at the end of conditioning."""
    start, end = protocol.vc_delay, protocol.vc_delay + protocol.vc_duration
    step = (trace.t >= start) & (trace.t < end)
    before = trace.t < start  # the conditioning period
    # Conductances from the gates, so there is no division by a driving force that can reach zero.
    gNa = cell.gmax_Na * trace.m**3 * trace.h
    gK = cell.gmax_K * trace.n**4
    i = trace.I_Na[step].argmin()
    k = np.flatnonzero(before)[-1] if before.any() else None  # last sample before the step
    return {
        # The state the step starts from. None if the step starts at t = 0.
        "end_of_conditioning": None if k is None else {
            "time_ms": float(trace.t[k]),
            "V_mV": float(trace.V[k]),
            "m": float(trace.m[k]),
            "h": float(trace.h[k]),
            "n": float(trace.n[k]),
        },
        "step": {
            "window_ms": [start, end],
            "peak_inward_uA_cm2": float(trace.I_Na[step][i]),
            "peak_inward_time_ms": float(trace.t[step][i]),
            "peak_gNa_mS_cm2": float(gNa[step].max()),
            "peak_outward_uA_cm2": float(trace.I_K[step].max()),
            "peak_gK_mS_cm2": float(gK[step].max()),
            "I_K_end_uA_cm2": float(trace.I_K[step][-1]),
            "h_end": float(trace.h[step][-1]),
            # Should be near protocol.vc_testVoltage if the clamp held.
            "V_end_mV": float(trace.V[step][-1]),
        },
    }


def summarise(trace: Trace, protocol, cell: HHCell) -> dict:
    """MODE ROUTING: Routes to the correct SUMMARISER, current or voltage clamp?"""
    if protocol.kind == "iclamp":
        return summarise_iclamp(trace, protocol)
    return summarise_vclamp(trace, protocol, cell)


# --------------------------------------------------------------------------
# Presentation: a summary as sentences, for the model and the user.
# State only what was measured: no causes, comparisons or interpretations yet (prioritise objective truth, interpretations MUST be scientifically correct so work on this later + potentially using RAG context?)
# --------------------------------------------------------------------------

def sig(x: float, n: int = 7) -> str:
    """x to n significant figures, as text. Adding 0.0 turns -0.0 into 0.

    7 figures is about the precision of the ODE solver, so it only removes float noise and the model
    can still subtract, compare and rank values. Round for display in the model's final answer, not here."""
    return f"{float(f'{x:.{n}g}') + 0.0:.{n}g}"


def _exists(window: dict) -> bool:
    """False if the window has no length (pulse starts at 0, or ends at t_n). A silent window exists."""
    start, end = window["window_ms"]
    return end > start


def _window_sentence(name: str, window: dict, note: str = "") -> str:
    """One window's spikes and maximum voltage, without the final full stop."""
    start, end = window["window_ms"]
    n = window["spikes"]
    if n < 2:  # no rate or interval: one spike / window length says nothing about firing rate
        count = "1 spike" if n else "no spikes"
    else:
        # The rate is spikes / window length, not 1 / interval: say so, so the two are not read as one number.
        count = (f"{n} spikes ({sig(window['mean_rate_hz'])} Hz = {n} spikes in {sig(end - start)} ms; "
                 f"mean interval between spikes {sig(window['mean_isi_ms'])} ms)")
    text = f"{name} the pulse ({start:g} to {end:g} ms{note}): {count}"
    if window["first_spike_ms"] is not None:
        text += f"; first spike at {sig(window['first_spike_ms'])} ms"
    if window["peak_V_mV"] is not None:  # None if the window is shorter than the sample interval
        text += f"; maximum voltage {sig(window['peak_V_mV'])} mV"
        if n:  # in a silent window the peak is just wherever the voltage decayed from, so a time says nothing
            text += f" at {sig(window['peak_time_ms'])} ms"
        text += f"; minimum voltage {sig(window['min_V_mV'])} mV"
    return text


def _present_iclamp(summary: dict) -> list[str]:
    before, during, after = (summary[k] for k in ("before_pulse", "during_pulse", "after_pulse"))
    no_current = ", no injected current"
    sentences = ["A spike is an upward crossing of 0 mV."]

    if _exists(before):
        text = _window_sentence("Before", before, no_current)
        if before["spikes"] == 0:  # with spikes it is just a point in the spike cycle
            text += f"; voltage just before the pulse {sig(summary['V_just_before_pulse_mV'])} mV"
        sentences.append(text + ".")
    else:
        sentences.append("There is no time before the pulse: it starts at 0 ms.")

    sentences.append(_window_sentence("During", during) + ".")

    if _exists(after):
        sentences.append(_window_sentence("After", after, no_current) + ".")
    else:
        sentences.append("There is no time after the pulse: it lasts until the end of the simulation.")

    sentences.append(f"Voltage at the end of the simulation: {sig(summary['V_at_end_mV'])} mV.")
    return sentences


def _present_vclamp(summary: dict, protocol: VoltageClamp) -> list[str]:
    cond, step = summary["end_of_conditioning"], summary["step"]
    set_end = protocol.vc_delay + protocol.vc_duration
    sentences = ["Negative current is inward, positive is outward."]

    if cond is None:
        sentences.append("There is no conditioning period: the step starts at 0 ms.")
    else:
        sentences.append(
            f"End of conditioning ({sig(cond['time_ms'])} ms, target {sig(protocol.vc_condVoltage)} mV): "
            f"voltage {sig(cond['V_mV'])} mV; sodium inactivation gate h {sig(cond['h'])}, "
            f"sodium activation gate m {sig(cond['m'])}, potassium activation gate n {sig(cond['n'])}.")

    start, end = step["window_ms"]
    sentences.append(f"Step from {start:g} to {min(end, protocol.t_n):g} ms: "
                     f"target {sig(protocol.vc_testVoltage)} mV, voltage at the end of the step {sig(step['V_end_mV'])} mV.")
    if set_end > protocol.t_n:
        sentences.append("The step was cut off by the end of the simulation; "
                         f"it was set to end at {set_end:g} ms.")
    sentences += [
        f"Minimum sodium current during the step: {sig(step['peak_inward_uA_cm2'])} uA/cm^2 "
        f"at {sig(step['peak_inward_time_ms'])} ms; peak sodium conductance {sig(step['peak_gNa_mS_cm2'])} mS/cm^2.",
        f"Maximum potassium current during the step: {sig(step['peak_outward_uA_cm2'])} uA/cm^2 "
        f"(peak potassium conductance {sig(step['peak_gK_mS_cm2'])} mS/cm^2); "
        f"at the end of the step: {sig(step['I_K_end_uA_cm2'])} uA/cm^2.",
        f"Sodium inactivation gate h at the end of the step: {sig(step['h_end'])}.",
    ]
    return sentences


def present(summary: dict, protocol) -> list[str]:
    """MODE ROUTING: routes to the correct PRESENTER. Converts trace metrics into readable, objective sentences for the model/user."""
    if protocol.kind == "iclamp":
        return _present_iclamp(summary)
    return _present_vclamp(summary, protocol)


# NOT NEEDED RN, paper comparison kind of thing 

# def compare(summary: dict, reported_outcomes: list[ReportedOutcome]) -> list[dict]:
#     """Simulated vs reported value for each reported outcome."""
#     rows = []
#     for outcome in reported_outcomes:
#         reported = outcome.value.value
#         simulated = summary.get(outcome.measure)  # None if this protocol doesn't produce it
#         abs_diff = None if simulated is None else abs(simulated - reported)
#         rel_diff = None if abs_diff is None or reported == 0 else abs_diff / abs(reported)
#         rows.append({
#             "measure": outcome.measure,
#             "condition": outcome.condition,
#             "unit": outcome.value.unit,
#             "simulated": simulated,
#             "reported": reported,
#             "abs_diff": abs_diff,
#             "rel_diff": rel_diff,
#         })
#     return rows
