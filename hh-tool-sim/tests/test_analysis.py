"""present(): a summary in, factual sentences out. One test per branch, plus one real run per mode."""

import pytest

from sim.analysis import present, sig, summarise
from sim.hh import simulate
from sim.schema import CurrentClamp, HHCell, VoltageClamp

ICLAMP = CurrentClamp(kind="iclamp")


def window(start, end, spikes=0, rate=None, isi=None, peak=-65.0, trough=None, first=None, peak_time=None):
    """A hand-written window summary. trough (minimum voltage) defaults to the peak: a flat trace."""
    return {"window_ms": [start, end], "spikes": spikes, "mean_rate_hz": rate, "mean_isi_ms": isi,
            "first_spike_ms": first, "peak_V_mV": peak, "peak_time_ms": peak_time,
            "min_V_mV": peak if trough is None else trough}


def sentences(before=None, during=None, after=None):
    """present() on a hand-written current clamp summary (silent unless a window is given)."""
    summary = {
        "before_pulse": before or window(0, 100),
        "during_pulse": during or window(100, 200),
        "after_pulse": after or window(200, 450),
        "V_just_before_pulse_mV": -64.996,
        "V_at_end_mV": -64.996,
    }
    return present(summary, ICLAMP)


@pytest.mark.parametrize("w, count", [
    (window(100, 200), "no spikes; maximum voltage -65 mV; minimum voltage -65 mV"),
    # no rate from a single spike; the peak time is given because there is a spike
    (window(100, 200, spikes=1, rate=10.0, first=102.3, peak=40.1, peak_time=102.6, trough=-72.5),
     "1 spike; first spike at 102.3 ms; maximum voltage 40.1 mV at 102.6 ms; minimum voltage -72.5 mV"),
    # the rate is spikes / window length (2 in 100 ms), stated next to the interval; 7 figures are kept
    (window(100, 200, spikes=2, rate=20.0, isi=12.345678, first=101.9, peak=40.0, peak_time=102.1, trough=-75.0),
     "2 spikes (20 Hz = 2 spikes in 100 ms; mean interval between spikes 12.34568 ms); first spike at 101.9 ms; "
     "maximum voltage 40 mV at 102.1 ms; minimum voltage -75 mV"),
])
def test_spike_count(w, count):
    assert f"During the pulse (100 to 200 ms): {count}." in sentences(during=w)


def test_no_time_before_pulse_vs_silent_baseline():
    missing = sentences(before=window(0, 0, peak=None))
    assert "There is no time before the pulse: it starts at 0 ms." in missing
    assert not any(s.startswith("Before the pulse") or "just before" in s for s in missing)

    silent = sentences()
    assert ("Before the pulse (0 to 100 ms, no injected current): no spikes; maximum voltage -65 mV; "
            "minimum voltage -65 mV; voltage just before the pulse -64.996 mV.") in silent
    assert not any("no time before" in s for s in silent)


def test_no_time_after_pulse_vs_silent_after():
    missing = sentences(after=window(450, 450, peak=None))
    assert "There is no time after the pulse: it lasts until the end of the simulation." in missing
    assert not any(s.startswith("After the pulse") for s in missing)

    silent = sentences()
    assert ("After the pulse (200 to 450 ms, no injected current): no spikes; maximum voltage -65 mV; "
            "minimum voltage -65 mV.") in silent
    assert not any("no time after" in s for s in silent)


def test_no_voltage_before_pulse_when_baseline_has_spikes():
    out = sentences(before=window(0, 100, spikes=5, rate=50.0, isi=19.38, peak=43.32, trough=-70.1,
                                  first=3.5, peak_time=8.2))
    assert ("Before the pulse (0 to 100 ms, no injected current): 5 spikes (50 Hz = 5 spikes in 100 ms; "
            "mean interval between spikes 19.38 ms); first spike at 3.5 ms; maximum voltage 43.32 mV at 8.2 ms; "
            "minimum voltage -70.1 mV.") in out
    assert not any("just before" in s for s in out)


def test_window_without_samples_has_no_maximum():
    assert "During the pulse (100 to 200 ms): no spikes." in sentences(during=window(100, 200, peak=None))


def test_sig():
    """7 figures by default: removes float noise only, so the model can still subtract and compare."""
    assert [sig(x) for x in (-0.0, 120.0, 14.685, -1340.09, 2332.96)] == ["0", "120", "14.685", "-1340.09", "2332.96"]
    assert sig(1 / 3) == "0.3333333"
    assert sig(14.68512345) == "14.68512"
    assert sig(14.685, 3) == "14.7"  # n is still an option


def vclamp_summary(cond=True):
    """A hand-written voltage clamp summary (step 10 to 40 ms)."""
    return {
        "end_of_conditioning": {"time_ms": 9.9995, "V_mV": -65.0, "m": 0.0529, "h": 0.596, "n": 0.318} if cond else None,
        "step": {"window_ms": [10.0, 40.0], "peak_inward_uA_cm2": -1340.0, "peak_inward_time_ms": 10.5,
                 "peak_gNa_mS_cm2": 33.6, "peak_outward_uA_cm2": 2330.0, "peak_gK_mS_cm2": 26.9,
                 "I_K_end_uA_cm2": 2330.0, "h_end": 0.00168, "V_end_mV": 9.77},
    }


def test_vclamp_step_cut_off():
    cut = present(vclamp_summary(), VoltageClamp(kind="vclamp", vc_duration=100))  # t_n is 50
    assert "Step from 10 to 40 ms: target 10 mV, voltage at the end of the step 9.77 mV." in cut
    assert "The step was cut off by the end of the simulation; it was set to end at 110 ms." in cut
    assert not any("cut off" in s for s in present(vclamp_summary(), VoltageClamp(kind="vclamp")))


def test_vclamp_without_conditioning():
    out = present(vclamp_summary(cond=False), VoltageClamp(kind="vclamp", vc_delay=0))
    assert "There is no conditioning period: the step starts at 0 ms." in out
    assert not any("End of conditioning" in s for s in out)


def test_default_current_clamp_run():
    """One real run. The sentences carry 7 figures, so numbers are checked on the summary (approx),
    and the sentences for their structure and the first figures."""
    summary = summarise(simulate(HHCell(), ICLAMP), ICLAMP, HHCell())
    during = summary["during_pulse"]
    assert during["spikes"] == 7
    assert during["mean_rate_hz"] == pytest.approx(70.0)
    assert during["mean_isi_ms"] == pytest.approx(14.685, abs=0.01)
    assert during["peak_V_mV"] == pytest.approx(40.26, abs=0.05)
    assert summary["before_pulse"]["spikes"] == 0 and summary["after_pulse"]["spikes"] == 0

    out = present(summary, ICLAMP)
    assert len(out) == 5
    assert out[0] == "A spike is an upward crossing of 0 mV."
    assert out[1].startswith("Before the pulse (0 to 100 ms, no injected current): no spikes; maximum voltage -64.99")
    assert "voltage just before the pulse -64.99" in out[1]
    assert out[2].startswith("During the pulse (100 to 200 ms): 7 spikes (70 Hz = 7 spikes in 100 ms; "
                             "mean interval between spikes 14.6")
    assert "first spike at 101.9" in out[2] and "maximum voltage 40.2" in out[2]
    assert out[3].startswith("After the pulse (200 to 450 ms, no injected current): no spikes; maximum voltage -62.1")
    assert out[4].startswith("Voltage at the end of the simulation: -64.99")


def test_default_voltage_clamp_run():
    protocol = VoltageClamp(kind="vclamp")
    summary = summarise(simulate(HHCell(), protocol), protocol, HHCell())
    cond, step = summary["end_of_conditioning"], summary["step"]
    assert cond["time_ms"] == pytest.approx(10.0, abs=0.01)  # the last sample before the step
    assert (cond["m"], cond["h"], cond["n"]) == pytest.approx((0.0529, 0.596, 0.318), abs=1e-3)
    assert step["peak_inward_uA_cm2"] == pytest.approx(-1340.09, abs=1.0)
    assert step["peak_outward_uA_cm2"] == pytest.approx(2332.96, abs=1.0)
    assert step["h_end"] == pytest.approx(0.00168, abs=1e-4)

    out = present(summary, protocol)
    assert len(out) == 6
    assert out[0] == "Negative current is inward, positive is outward."
    assert out[1].startswith("End of conditioning (9.99")
    assert "target -65 mV): voltage -65 mV; sodium inactivation gate h 0.596" in out[1]
    assert out[2].startswith("Step from 10 to 40 ms: target 10 mV, voltage at the end of the step 9.76")
    assert out[3].startswith("Minimum sodium current during the step: -1340.0")
    assert out[4].startswith("Maximum potassium current during the step: 2332.9")
    assert out[5].startswith("Sodium inactivation gate h at the end of the step: 0.00168")


def test_conditioning_raises_h_and_peak_sodium():
    """Hyperpolarising conditioning removes inactivation: more h at the step start, a bigger Na peak."""
    def step_summary(cond_voltage):
        p = VoltageClamp(kind="vclamp", vc_delay=15, vc_condVoltage=cond_voltage, vc_testVoltage=0)
        return summarise(simulate(HHCell(), p), p, HHCell())
    rest, hyper = step_summary(-65), step_summary(-95)
    assert hyper["end_of_conditioning"]["h"] > rest["end_of_conditioning"]["h"]
    assert hyper["step"]["peak_inward_uA_cm2"] < rest["step"]["peak_inward_uA_cm2"]  # more negative = bigger

