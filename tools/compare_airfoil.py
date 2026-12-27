"""Offline comparison of two periodic NACA 0012 profile histories.

The input wall tangents point from leading to trailing edge on both sides.
No extrapolation to either end is used for pointwise errors.
"""

import argparse
from pathlib import Path

import numpy as np


def load(path):
    a = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    fields = {"t", "x", "y", "dx", "dy", "side", "cp", "cf"}
    if (
        not fields.issubset(a.dtype.names)
        or not len(a)
        or any(not np.isfinite(a[k]).all() for k in a.dtype.names)
    ):
        raise ValueError(f"invalid profile history {path}")
    if ("tip_cp" in a.dtype.names) != ("tip_cf" in a.dtype.names):
        raise ValueError("incomplete corner fit")
    groups = {}
    for t in np.unique(a["t"]):
        v = a[a["t"] == t]
        top, bottom = (v[v["side"] == side] for side in (1, -1))
        if len(top) != len(bottom) or len(top) < 2 or len(v) != 2 * len(top):
            raise ValueError("expected a complete upper and lower wall")
        for q in (top, bottom):
            x = q["x"]
            if not (np.all(np.diff(x) > 0) and x[0] > 0 and x[-1] < 1 and np.all(q["dx"] > 0)):
                raise ValueError("wall data must be ordered from nose to tip")
            if abs(q["dx"].sum() - 1) > 1.0e-10 or abs(q["dy"].sum()) > 1.0e-10:
                raise ValueError("wall integration panels do not close")
        if not np.allclose(top["x"], bottom["x"], rtol=0, atol=1.0e-12):
            raise ValueError("inconsistent stations across the two sides")
        groups[t] = (top, bottom)
    return groups


def crossings(x, f):
    roots = []
    for i in range(len(f) - 1):
        if f[i] * f[i + 1] < 0 or (i > 0 and f[i] == 0 and f[i - 1] * f[i + 1] < 0):
            z = x[i] + (x[i + 1] - x[i]) * f[i] / (f[i] - f[i + 1])
            roots.append(("+-" if f[i + 1] < 0 else "-+") + f"{z:.7f}")
    return ",".join(roots) or "none"


def forces(pair, method, angle):
    # Integral over the full panels. Pressure is -cp times the outward
    # normal. Rotate Cartesian force to the direction of the incident flow.
    cx = cy = 0.0
    for a in pair:
        pressure = a["tip_cp" if method == "tip_cf" else "cp"]
        cx += np.sum(a["side"] * pressure * a["dy"] + a[method] * a["dx"])
        cy += np.sum(-a["side"] * pressure * a["dx"] + a[method] * a["dy"])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * cx + s * cy, -s * cx + c * cy])


def compare(candidate, reference, method, lo=0.0, hi=1.0):
    return _errors(candidate, reference, method, lo, hi)[:3]


def _errors(candidate, reference, method, lo, hi):
    a, b = candidate[0]["x"], reference[0]["x"]
    lo, hi = max(lo, a[0], b[0]), min(hi, a[-1], b[-1])
    if lo >= hi:
        raise ValueError("no common range of stations")
    knots = np.unique(np.clip(np.r_[a, b], lo, hi))

    def curves(pair, key):
        return np.array([np.interp(knots, q["x"], q[key]) for q in pair])

    # Integrate the square of the difference of the two linear
    # interpolants exactly on the union of knots, using dx/c.
    def norm(u):
        l, r = u[..., :-1], u[..., 1:]
        return np.sqrt(np.sum(np.diff(knots) * (l * l + l * r + r * r) / 3.0))

    def relative(u, v):
        den = norm(v)
        return norm(u - v) / den if den > 1e-10 else np.nan

    p = curves(candidate, "tip_cp" if method == "tip_cf" else "cp")
    p0 = curves(reference, "cp")
    jump, target = p[0] - p[1], p0[0] - p0[1]
    root_length = np.sqrt(hi - lo)
    return (
        relative(p, p0),
        relative(curves(candidate, method), curves(reference, "cf")),
        relative(jump, target),
        norm(jump - target) / root_length,
        norm(target) / root_length,
    )


def report(pair, ref, angle):
    a = pair[0]
    lo = max(a["x"][0], ref[0]["x"][0])
    hi = min(a["x"][-1], ref[0]["x"][-1])
    target = forces(ref, "cf", angle)
    print(f"stations x/c=[{lo:.8g},{hi:.8g}] ref_cd={target[0]:.7g} ref_cl={target[1]:.7g}")

    def signs(data, key):
        return " ".join(
            name + "=" + crossings(z["x"], z[key]) for name, z in zip(("upper", "lower"), data)
        )

    print("reference", signs(ref, "cf"))
    for key in ("cf", "balance", "compact", "tip_cf"):
        if key not in a.dtype.names:
            continue
        cp, cf, jump = compare(pair, ref, key)
        cd, cl = forces(pair, key, angle)
        aft = _errors(pair, ref, key, 0.9, 1.0)
        print(
            f"{key} cp_rel={cp:.7g} cf_rel={cf:.7g} jump_rel={jump:.7g} cd={cd:.7g} cl={cl:.7g} "
            f"aft_cp_rel={aft[0]:.7g} aft_cf_rel={aft[1]:.7g} aft_jump_rel={aft[2]:.7g} "
            f"aft_jump_error_rms={aft[3]:.7g} aft_jump_ref_rms={aft[4]:.7g}",
            signs(pair, key),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--angle", type=float, default=6.0)
    parser.add_argument("--time", type=float)
    args = parser.parse_args()
    data, ref = load(args.history), load(args.reference)
    times = [args.time] if args.time is not None else sorted(data.keys() & ref.keys())
    if (
        not times
        or not np.isfinite(args.angle)
        or any(t not in data or t not in ref for t in times)
    ):
        parser.error("need a finite angle and matching times")
    for t in times:
        print(f"t={t:g}")
        report(data[t], ref[t], np.deg2rad(args.angle))
