import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from engine.spec import get_path, load_spec

SPECS = Path(__file__).parent.parent / "specs"


def test_toluene_spec_loads_with_all_sections():
    spec = load_spec(SPECS / "toluene.yaml")
    for section in ("molecule", "environment", "protocol", "data"):
        assert section in spec
    assert len(spec["molecule"]["spins"]) == 9
    assert len(spec["protocol"]["datasets"]) == 5


def test_every_assumption_is_labelled_and_resolves():
    spec = load_spec(SPECS / "toluene.yaml")
    assert spec["assumptions"], "toluene spec must list its assumptions"
    for a in spec["assumptions"]:
        assert a["flag"] in ("Missing", "Check")
        assert a["note"]
        get_path(spec, a["path"])  # raises if the path is stale


def test_bad_assumption_path_is_rejected(tmp_path):
    text = (SPECS / "toluene.yaml").read_text().replace("protocol.reversal,", "protocol.no_such_key,")
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match="no_such_key"):
        load_spec(p)


@pytest.mark.parametrize("old, new, match", [
    ("c13_pulses: identity", "c13_pulses: inverts", "c13_pulses"),
    ("reversal: exact", "reversal: approximate", "reversal"),
    ("normalisation: trace", "normalisation: none", "normalisation"),
    ("  w_hc: 0.2222222", "  w_HC: 0.2222222", "w_HC"),
    ("    - {name: d2, h_khz: 0.099}", "    - {name: d2, h_khz: 0.099, tims_ms: [1.0]}", "tims_ms"),
    ("  poke_axis: [0, 2, 1]", "  poke_axis: [0, 0, 0]", "poke_axis"),
    ("  poke_axis: [0, 2, 1]", "  poke_axis: w", "poke_axis"),
    ("  poke_axis: [0, 2, 1]", "  poke_axis: [0, 2, 1]\n  poke_angle: 1.0", "not both"),
    ("    HM3: -2348", "    HM3: -2348\n    HM4: -2348", "HM4"),
    ("    H4: 559 ", "    M: 559 ", "j_hc_hz"),
])
def test_unbuilt_values_and_unknown_keys_are_rejected(tmp_path, old, new, match):
    text = (SPECS / "toluene.yaml").read_text()
    assert old in text
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new).replace("../data/", str(SPECS.parent / "data") + "/"))
    with pytest.raises(ValueError, match=match):
        load_spec(p)


def test_dataset_names_must_match_both_ways():
    from engine.fit import with_times
    spec = load_spec(SPECS / "toy3.yaml")
    t = (np.array([1.0]), np.array([0.9]))
    with_times(spec["protocol"], {"d1": t, "d2": t})                     # exact match is fine
    with pytest.raises(ValueError, match="in spec but not data: \\['d2'\\]"):
        with_times(spec["protocol"], {"d1": t})
    with pytest.raises(ValueError, match="in data but not spec: \\['D3'\\]"):
        with_times(spec["protocol"], {"d1": t, "d2": t, "D3": t})


@pytest.mark.parametrize("out", ["toluene_curves.csv", "measured.csv"])
def test_make_synthetic_refuses_non_synthetic_targets(tmp_path, out):
    target = tmp_path / out
    target.write_text("dataset,t_ms,signal\nd1,1,0.5\n")
    r = subprocess.run([sys.executable, str(SPECS.parent / "scripts" / "make_synthetic.py"),
                        str(SPECS / "toy3.yaml"), "--out", str(target)], capture_output=True, text=True)
    assert r.returncode != 0 and "refusing" in r.stderr
    assert target.read_text() == "dataset,t_ms,signal\nd1,1,0.5\n"        # untouched


def test_field_in_khz_becomes_the_matching_phase(tmp_path):
    text = (SPECS / "toluene.yaml").read_text()
    assert "    - {name: d2, h_khz: 0.099}" in text
    text = text.replace("../data/", str(SPECS.parent / "data") + "/")
    p = tmp_path / "khz.yaml"
    p.write_text(text)
    spec = load_spec(p)
    d2 = spec["protocol"]["datasets"][1]
    h = 3 * d2["phi"] / (2 * np.pi * spec["protocol"]["t_c_ms"] * 1e-3)   # what the engine uses, rad/s
    assert h == pytest.approx(2 * np.pi * 99.0)
    p.write_text(text.replace("h_khz: 0.099}", "h_khz: 0.099, phi: 0.1}"))
    with pytest.raises(ValueError, match="both phi and h_khz"):
        load_spec(p)
