# damaru-otoc

Fits toluene's ortho-meta H-H distance (z_om) and solvent order parameters to OTOC echo data, using an exact 9-spin simulator (qBraid hackathon, Challenge 1).

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q                       # about 75 s; the toluene fit is the slow test
.venv/bin/python scripts/run_toluene.py   # fit + plots/ (synthetic data until real curves exist)
```

## How it works

One spec file per experiment (`specs/toluene.yaml`) feeds four stages: `engine/geometry.py` → `engine/couplings.py` → `engine/echo/tardis_exact.py` → `engine/fit.py`. Values the physics review hasn't confirmed are listed under `assumptions:` in the spec and printed on every run.
