"""Plot of a Trace: injected current, gating variables, conductance densities, ionic
currents, membrane voltage.

These are the tutorial's five default panels, in its order, with its colours and labels,
so the two can be compared side by side. (The tutorial's two optional panels, conductance
scaling and driving force, are not drawn.) Works for any protocol.
"""

import threading

import matplotlib.pyplot as plt
import numpy as np

from sim.hh import Trace
from sim.schema import HHCell

# pyplot keeps global figure state and is not thread-safe; the agent can plot from several threads.
_PLOT_LOCK = threading.Lock()


def plot(trace: Trace, cell: HHCell, title: str = ""):
    with _PLOT_LOCK:
        # The cell is needed for the conductance densities (gmax * gating), which Trace doesn't store.
        fig, (ax_inj, ax_gate, ax_g, ax_cur, ax_v) = plt.subplots(5, 1, sharex=True, figsize=(7, 10))

        ax_inj.plot(trace.t, trace.I_inj, "k")
        # The voltage clamp's current spikes to ~7.5e5 for a few samples at each step and would
        # flatten everything else; the tutorial clips this panel too (ylim -2000..3000).
        # Clip to the 0.5-99.5 percentile range so the cut-off spike is the only thing hidden.
        lo, hi = np.percentile(trace.I_inj, [0.5, 99.5])
        pad = 0.05 * (hi - lo) or 1.0
        ax_inj.set_ylim(lo - pad, hi + pad)
        ax_inj.set_ylabel(r"$I_{inj}$ ($\mu A/cm^2$)")
        ax_inj.set_title(title)

        # gating variables (direct)
        ax_gate.plot(trace.t, trace.m, "r", label="$m$")
        ax_gate.plot(trace.t, trace.h, "g", label="$h$")
        ax_gate.plot(trace.t, trace.n, "b", label="$n$")
        ax_gate.set_ylabel("Gating variable")
        ax_gate.legend(loc="upper right")

        # conductance densities (computed at plot time)
        ax_g.plot(trace.t, cell.gmax_Na * trace.m**3 * trace.h, "c", label=r"$g_{Na}$")
        ax_g.plot(trace.t, cell.gmax_K * trace.n**4, "y", label=r"$g_{K}$")
        ax_g.set_ylabel(r"Cond dens ($mS/cm^2$)")
        ax_g.legend(loc="upper right")

        # ionic currents (direct)
        ax_cur.plot(trace.t, trace.I_Na, "c", label=r"$I_{Na}$")
        ax_cur.plot(trace.t, trace.I_K, "y", label=r"$I_{K}$")
        ax_cur.plot(trace.t, trace.I_L, "m", label=r"$I_{L}$")
        ax_cur.set_ylabel(r"Curr dens ($\mu A/cm^2$)")
        ax_cur.legend(loc="upper right")

        # membrane voltage (direct)
        ax_v.plot(trace.t, trace.V, "k")
        ax_v.set_ylabel(r"$V_{m}$ (mV)")
        ax_v.set_xlabel("Time (ms)")

    return fig
