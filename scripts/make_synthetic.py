"""Write synthetic echo curves from a spec's `params` (build step 3).

    python scripts/make_synthetic.py specs/toluene.yaml [--noise 0.005] [--seed 0] [--out PATH]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.fit import predict  # noqa: E402
from engine.spec import load_spec, write_curves  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian sigma added to every point")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="defaults to the spec's data.curves")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    path = Path(a.out or spec["data"]["curves"]).resolve()
    real = spec["data"].get("real_curves")
    if "synthetic" not in path.name or (real and path == Path(real).resolve()):
        sys.exit(f"refusing to write synthetic curves to {path}: the file name must contain "
                 "'synthetic' and must not be the spec's real_curves (it may hold measured data)")
    curves = predict(spec, {})
    rng = np.random.default_rng(a.seed)
    t = np.asarray(spec["protocol"]["times_ms"], dtype=float)
    out = {}
    for d in spec["protocol"]["datasets"]:
        tt = np.asarray(d.get("times_ms", t), dtype=float)
        out[d["name"]] = (tt, curves[d["name"]] + a.noise * rng.standard_normal(len(tt)))
    write_curves(path, out)
    print(f"wrote {path} at {', '.join(f'{k}={spec['params'][k]}' for k in spec['fit']['params'])}, noise={a.noise}")


if __name__ == "__main__":
    main()
