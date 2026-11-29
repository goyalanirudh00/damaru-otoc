from pathlib import Path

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
    text = (SPECS / "toluene.yaml").read_text().replace("protocol.kappa,", "protocol.no_such_key,")
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match="no_such_key"):
        load_spec(p)
