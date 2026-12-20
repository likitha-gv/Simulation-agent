"""get_settings. No model is called.  Run from hh-tool-sim/:  python -m pytest tests/test_settings.py"""

import json

import pytest
from pydantic import ValidationError

import tools.settings as settings
from sim.schema import UNITS
from tools.settings import get_settings

FIX = "test_fixture_iclamp"  # differs from the defaults: gK 30 (36), amplitude 7 (10); gNa 120 equals the default


def ask(parameters, **kw):
    return get_settings.invoke({"parameters": parameters, **kw})


def items(out):
    return {x["parameter"]: x for x in json.loads(out)["settings"]}


def test_returns_only_what_was_asked():
    out = json.loads(ask(["gmax_K"]))["settings"]
    assert out == [{"parameter": "gmax_K", "unit": "mS/cm^2", "default": 36.0,
                    "value_the_run_would_use": 36.0, "used_from": "default"}]  # one value, no paper keys


def test_paper_next_to_default():
    s = items(ask(["gmax_K", "I_inj_amplitude", "gmax_Na"], paper=FIX))
    assert (s["gmax_K"]["paper"], s["gmax_K"]["default"], s["gmax_K"]["value_the_run_would_use"]) == (30.0, 36.0, 30.0)
    assert (s["I_inj_amplitude"]["paper"], s["I_inj_amplitude"]["default"]) == (7, 10.0)
    assert s["gmax_Na"]["paper"] == s["gmax_Na"]["default"] == 120.0  # equal values are shown too
    assert s["gmax_K"]["used_from"] == "paper"


def test_paper_value_and_default_in_one_call():
    # "gK in the paper, and the default pulse amplitude": both answers are in the same entries
    s = items(ask(["gmax_K", "I_inj_amplitude"], paper=FIX))
    assert s["gmax_K"]["paper"] == 30.0 and s["I_inj_amplitude"]["default"] == 10.0


def test_value_the_paper_does_not_have(tmp_path, monkeypatch):
    data = json.loads((settings.PAPER_DIR / f"{FIX}.json").read_text())
    data["cell"]["gmax_L"]["status"] = "defaulted"
    del data["cell"]["E_L"]
    (tmp_path / "gap.json").write_text(json.dumps(data))
    monkeypatch.setattr(settings, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(settings, "PAPERS", ["gap"])
    s = items(ask(["gmax_L", "E_L", "vc_delay"], paper="gap"))  # vc_delay: an iclamp paper has none
    assert all(x["paper"] is None and x["used_from"] == "default" for x in s.values())
    assert s["gmax_L"]["value_the_run_would_use"] == 0.3


def test_t_n_default_depends_on_mode():
    assert ask(["t_n"]).startswith("Error")  # no paper, no mode
    for mode, expected in (("iclamp", 450.0), ("vclamp", 50.0)):
        assert items(ask(["t_n"], mode=mode))["t_n"]["default"] == expected
    assert items(ask(["t_n"], paper="hh1952_vclamp"))["t_n"]["default"] == 50.0  # the paper's protocol decides


def test_paper_name_must_match_exactly():
    out = ask(["gmax_K"], paper="hh1952")  # fits two papers
    assert out.startswith("Error") and "hh1952_iclamp, hh1952_vclamp" in out and "do not guess" in out
    assert ask(["gmax_K"], paper="smith2003").startswith("Error")


def test_parameter_names_are_the_simulators():
    with pytest.raises(ValidationError):
        ask(["potassium"])
    with pytest.raises(ValidationError):  # delta_t is not a value the simulator tool takes
        ask(["delta_t"])
    enum = get_settings.args_schema.model_json_schema()["properties"]["parameters"]["items"]["enum"]
    assert set(enum) == set(UNITS)
