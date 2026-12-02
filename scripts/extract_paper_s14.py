"""Read the measured toluene OTOC points out of the paper's Figure S14 (arXiv 2510.19550v1).

    curl -sL -o /tmp/s14.svg https://arxiv.org/html/2510.19550v1/SM_all_toluene_otocs_with_fits.svg
    python scripts/extract_paper_s14.py /tmp/s14.svg data/paper_s14_digitised.csv

The figure is a vector SVG, so the points are exact, not read by eye. Each of the 5 panels
(on-site field h_H = 0, 0.099, 0.198, 0.397, 0.661 kHz) has 10 filled circles in one viridis
colour, plus vertical error bars in the same colour (2-sigma, per the caption). Axes are
calibrated from the tick marks: signal 1.0 at y = 91.629 and 0.2 at y = 231.012; t = 0 at the
per-panel x below, 1 ms = 49.773 units. Output columns: dataset, t_ms, signal, sigma, h_khz.

Not yet extracted: the light-grey dash-dot lines (#d3d3d3) are the paper's double-quantum
Hamiltonian approximation, the same kind of model as our engine; matching them is the check
that our echo stage reproduces the paper's model. The grey (#808080) and black lines are the
full TARDIS-2 simulation without and with RF inhomogeneity.
"""
import csv
import re
import sys

Y1, Y02 = 91.629, 231.012
X0 = [62.278, 257.866, 453.454, 649.038, 844.625]
MS = 112.051 - 62.278
COLORS = ["#440154", "#472e7c", "#3a548c", "#1f958b", "#a8db34"]
FIELDS_KHZ = [0.0, 0.099, 0.198, 0.397, 0.661]


def signal(y: float) -> float:
    return 1.0 - (y - Y1) * 0.8 / (Y02 - Y1)


def main(svg_path: str, out_path: str) -> None:
    s = open(svg_path, encoding="utf-8").read()
    paths = re.findall(r"<path[^>]*>", s[s.find("</defs>"):])
    rows = []
    for k, c in enumerate(COLORS):
        pts = []
        for p in paths:
            if f'fill="{c}"' in p and "stroke" not in p:          # filled circle = one data point
                nums = list(map(float, re.findall(r"-?\d+\.?\d*", re.search(r' d="([^"]+)"', p).group(1))))
                xs, ys = nums[0::2], [-v for v in nums[1::2]]        # path y is negated by the transform
                pts.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
        bars = {}
        for p in paths:                                             # vertical error bar, same colour
            m = re.search(r' d="M([\d.]+)-([\d.]+)V-([\d.]+)"', p) if f'stroke="{c}"' in p else None
            if m:
                bars[round(float(m.group(1)), 1)] = abs(float(m.group(2)) - float(m.group(3)))
        for x, y in sorted(pts):
            half = bars.get(round(x, 1))                            # half-length = 2 sigma
            sigma = round(half / 2 * 0.8 / (Y02 - Y1) / 2, 4) if half else ""
            rows.append((f"d{k + 1}", round((x - X0[k]) / MS, 4), round(signal(y), 4), sigma, FIELDS_KHZ[k]))
    if len(rows) != 50:
        sys.exit(f"expected 50 points (5 panels x 10), found {len(rows)}; the SVG layout may have changed")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "t_ms", "signal", "sigma", "h_khz"])
        w.writerows(rows)
    print(f"wrote {len(rows)} points to {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
