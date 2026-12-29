"""Plot fixed wall-normal grids against the checked Lee--Moser reference profiles."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np

import compare_channel as reference
from validation_plots import BLUE, DATA, GRAY, INK, ORANGE, WIDTH, legend, plt, save


def profiles(path, ret):
    with path.open() as f:
        previous = None
        seen = set()
        for name, group in groupby(csv.DictReader(f), key=lambda row: row["case"]):
            rows = list(group)
            if name in seen or any(not np.isfinite(float(v)) for row in rows
                                   for k, v in row.items() if k != "case"):
                raise ValueError(f"Repeated case or nonfinite measurements for {name}")
            seen.add(name)
            y = np.array([float(p["y_delta"]) for p in rows])
            if (abs(y[0]) > 1.e-11 or abs(y[-1]-1.) > 1.e-11 or np.any(np.diff(y) <= 0)
                    or previous is not None and not np.allclose(previous, y, atol=1.e-10, rtol=0)):
                raise ValueError(f"Different wall-normal grids in {path}")
            if any(abs(float(r["y_plus"])-ret*d) > 1.e-7 for d, r in zip(y, rows)):
                raise ValueError(f"Incorrect wall units for {name}")
            previous = y
            nx, nz = int(rows[0]["nx"]), int(rows[0]["nz"])
            if any((int(r["nx"]), int(r["nz"])) != (nx, nz) for r in rows):
                raise ValueError(f"Changing resolution within {name}")
            label = f"{2*nx} × {2*nz}"
            yield label, {k: np.array([float(r[k]) for r in rows])
                          for k in ("y_delta", "y_plus", "u", "-uv", "vrms", "total_xy", "developed_xy")}


def draw(path, dns_dir, nominal):
    ret = reference.RE_TAU[nominal]
    dns = np.asarray(reference.reference(dns_dir, nominal))
    cases = list(profiles(path, ret))
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 135/25.4))
    fig.subplots_adjust(left=.104, right=.972, bottom=.108, top=.835, hspace=.6, wspace=.34)
    for i, (ax, title) in enumerate(zip(axes.flat, ("Mean streamwise velocity", "Near-wall momentum transfer",
                                                   "Wall-normal fluctuations", "Total shear imbalance"))):
        ax.set_title(title, weight="bold", loc="left", pad=8, fontsize=8.5)
        ax.text(-.215, 1.07, "abcd"[i], transform=ax.transAxes, weight="bold", va="baseline", fontsize=10)
        ax.grid(axis="y", lw=.45, color="#dfe5ea")
        ax.set_axisbelow(True)
    a, b, c, d = axes.flat

    def curve(ax, x, y, **style):
        if ax in (b, c):
            # Clip line segments at the zoom boundary, mark only measured planes.
            if not np.all(np.diff(x) > 0) or not (x[0] < 30. < x[-1]):
                raise ValueError("Profile does not cover the near-wall range")
            i = np.searchsorted(x, 30.)
            y = np.append(y[:i], np.interp(30., x, y))
            x = np.append(x[:i], 30.)
            style["markevery"] = slice(0, i)
        ax.plot(x, y, **style)

    styles = [(ORANGE, "s"), (GRAY, "^"), (BLUE, "o")]
    for (label, p), (color, marker) in zip(cases, styles, strict=True):
        for ax, key in [(a, "u"), (b, "-uv"), (c, "vrms"), (d, None)]:
            x = p["y_plus"] if key else p["y_delta"]
            y = p[key] if key else p["total_xy"]-p["developed_xy"]
            curve(ax, x, y, color=color, marker=marker, ms=3., lw=1.05, mew=.35, mec="white", label=label)
    for ax, index in [(a, 1), (b, 5), (c, 3)]:
        curve(ax, dns[:, 0]*ret, dns[:, index], ls=(0, (4, 2)), lw=1.05, color=INK, label="Lee–Moser DNS")
        ax.set_xlabel("Wall distance  y⁺")
    a.set_xscale("function", functions=(np.log1p, np.expm1))
    a.set(xlim=(-.08, ret*1.06), ylabel="U⁺", ylim=(-.7, 24 if nominal==550 else 21))
    a.set_xticks([0, 1, 3, 10, 30, 100, nominal])
    for ax in (b, c):
        ax.set_xlim(-.6, 30)
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    b.set(ylim=(-.03, .9), ylabel="Reynolds shear  −⟨u′v′⟩⁺")
    c.set(ylim=(-.03, .95), ylabel="RMS velocity  v′⁺")
    d.axhline(0., color=INK, ls=(0, (4, 2)), lw=.8, zorder=1)
    d.set(xlim=(-.02, 1.02), xlabel="Wall distance  y/δ", ylabel="τ⁺ − (1 − y/δ)")
    d.margins(y=.12)
    legend(fig, a)
    return fig


def first_layer(path, dns_dir, nominal):
    from validation_plots import pair
    names = {"audit32": "Quadratic", "regular32": "Quadratic + projection",
             "cubic32": "Cubic"}
    with path.open() as f:
        cases = [(key, list(group)) for key, group in groupby(csv.DictReader(f), key=lambda r: r["case"])]
    if [k for k, _ in cases] != list(names):
        raise ValueError("Missing or repeated first-layer comparison")
    dns = np.asarray(reference.reference(dns_dir, nominal))
    ret = reference.RE_TAU[nominal]
    table = dns[dns[:, 0]*ret > 1.e-8]
    if not np.all(np.diff(table[:, 0]) > 0):
        raise ValueError("Nonmonotone DNS coordinates")
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = pair()
    styles = [(ORANGE, "s"), (GRAY, "^"), (BLUE, "o")]
    for (key, rows), (color, marker) in zip(cases, styles, strict=True):
        dx = np.array([float(r["y_plus"]) for r in rows])
        if not (np.all(dx > 0.) and np.allclose(dx/dx[-1], [1/32,1/16,1/8,1/4,1/2,3/4,1])):
            raise ValueError("Incomplete subcell probes")
        if dx[0] < table[0, 0]*ret or dx[-1] > table[-1, 0]*ret:
            raise ValueError("DNS table does not bracket wall probes")
        for ax, column, j, power in zip(axes, ("vrms", "-uv"), (3, 5), (2, 3)):
            value = np.array([float(r[column]) for r in rows])
            dns_ref = np.interp(dx/ret, table[:, 0], table[:, j]/table[:, 0]**power)*(dx/ret)**power
            if not (np.all(value>0) and np.all(dns_ref>0)):
                raise ValueError("Invalid first-layer normalization")
            ax.plot(dx, value/dns_ref, color=color, lw=1.2, marker=marker, ms=4.2,
                    mew=.4, mec="white", label=names[key])
    for ax, title in zip(axes, ["Wall-normal fluctuations", "Reynolds shear"]):
        ax.set_title(title, weight="bold", loc="left", pad=9)
        ax.axhline(1., color=INK, lw=.9, ls=(0, (3, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(.053, 2.22)
        ax.set_xticks([.06, .12, .25, .5, 1., 2.], ["0.06", "0.12", "0.25", "0.5", "1", "2"])
        ax.set_xlabel("Wall distance  y⁺")
        ax.set_ylabel("Simulation / DNS")
    axes[0].set_yscale("log")
    axes[0].set_yticks([.75, 1., 1.5, 2., 3., 4., 6.], ["0.75", "1", "1.5", "2", "3", "4", "6"])
    for ax in axes:
        ax.minorticks_off()
        ax.margins(y=.11)
    legend(fig, axes[0])
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dns", required=True, type=Path)
    parser.add_argument("--nominal", type=int, choices=(180, 550), default=180)
    parser.add_argument("--out", type=Path, default=Path("output/figures"))
    parser.add_argument("--first-layer", action="store_true", help="compare subcell samples at nominal 180")
    parser.add_argument("--audit", action="store_true", help="run the optional external panel-alignment check")
    args = parser.parse_args()
    if args.first_layer:
        if args.nominal != 180:
            parser.error("the first-layer study uses nominal 180")
        args.plot = "resolved-first-layer"
        save(first_layer(DATA/"resolved-samples-180.csv", args.dns, args.nominal), args)
    else:
        args.plot = f"resolved-{args.nominal}"
        table = DATA/f"resolved-profiles-{args.nominal}.csv"
        if not table.is_file():
            parser.error(f"no complete resolution study archived at nominal {args.nominal}")
        save(draw(table, args.dns, args.nominal), args)
