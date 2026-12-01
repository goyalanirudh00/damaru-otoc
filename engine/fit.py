"""Stage 4: fit the unknowns so predicted curves match measured ones.

Loss = squared gap summed over all points in all datasets.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .couplings import build_couplings
from .echo import simulate_echo
from .geometry import build_geometry
from .spec import load_curves


@dataclass
class FitResult:
    best: dict                 # all params, fitted ones at their best values
    loss: float
    history: list[float]       # loss at every model evaluation
    jac: np.ndarray            # sensitivity d(signal)/d(param): (n_points, n_fit_params)
    stderr: dict               # 1-sigma from (J^T J)^-1 * loss / dof
    predicted: dict            # dataset -> curve at the data's times
    param_names: list[str]
    points: list[tuple[str, float]]   # (dataset, t_ms) for each jac row
    success: bool
    message: str


def with_times(protocol: dict, data: dict) -> dict:
    """Protocol copy whose datasets carry the data's echo times.

    The data's dataset names must match the spec's exactly, both ways: a partial match would
    otherwise fit some datasets and silently ignore the rest.
    """
    in_spec = [d["name"] for d in protocol["datasets"]]
    missing = [n for n in in_spec if n not in data]
    extra = sorted(set(data) - set(in_spec))
    if missing or extra:
        raise ValueError("data and spec datasets differ: "
                         f"in spec but not data: {missing or 'none'}; in data but not spec: {extra or 'none'}")
    ds = [{**d, "times_ms": data[d["name"]][0]} for d in protocol["datasets"]]
    return {**protocol, "datasets": ds}


def predict(spec: dict, params: dict, protocol: dict | None = None, *, return_cone: bool = False):
    p = {**spec["params"], **params}
    spins = spec["molecule"]["spins"]
    pos = build_geometry(spec["molecule"], p)
    D = build_couplings(pos, spec["environment"], p, spins)
    return simulate_echo(D, protocol or spec["protocol"], spins, return_cone=return_cone)


def fit(spec: dict, init: dict | None = None, data: dict | None = None) -> FitResult:
    names = spec["fit"]["params"]
    init = {**spec["fit"]["init"], **(init or {})}
    data = data if data is not None else load_curves(spec["data"]["curves"])
    protocol = with_times(spec["protocol"], data)
    order = [d["name"] for d in protocol["datasets"]]
    measured = np.concatenate([data[n][1] for n in order])
    points = [(n, float(t)) for n in order for t in data[n][0]]
    lo = [spec["fit"]["bounds"][n][0] for n in names]
    hi = [spec["fit"]["bounds"][n][1] for n in names]
    history: list[float] = []

    def residuals(x):
        curves = predict(spec, dict(zip(names, x)), protocol)
        r = np.concatenate([curves[n] for n in order]) - measured
        history.append(float(r @ r))
        return r

    x0 = [init[n] for n in names]
    scan = spec["fit"].get("scan")      # oscillating curves give false minima: start from the best grid point
    if scan:
        k = names.index(scan["param"])
        grid = np.linspace(lo[k], hi[k], scan["n"])
        losses = []
        for g in grid:
            r = residuals([*x0[:k], g, *x0[k + 1:]])
            losses.append(r @ r)
        x0[k] = grid[int(np.argmin(losses))]
    res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac")
    best = {**spec["params"], **dict(zip(names, res.x))}
    loss = float(res.fun @ res.fun)
    dof = max(len(measured) - len(names), 1)
    cov = np.linalg.pinv(res.jac.T @ res.jac) * loss / dof
    stderr = dict(zip(names, np.sqrt(np.clip(np.diag(cov), 0, None))))
    predicted = predict(spec, best, protocol)
    return FitResult(best, loss, history, res.jac, stderr, predicted, names, points,
                     bool(res.success), res.message)
