"""Compare a periodic-hill history with independent x,cp,cf samples.

Coordinates are x/H along the lower wall. Both coefficient sets must
use the same crest pressure and bulk dynamic pressure conventions.
"""
import argparse
from bisect import bisect_right
import csv
from itertools import groupby
import math
from pathlib import Path

METHODS = ("cf", "cf_balance", "cf_compact")


def read_rows(stream, fields):
    for row in csv.DictReader(stream):
        values = {k: float(row[k]) for k in fields}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("non-finite profile data")
        yield values


def check_stations(rows):
    x = [r["x"] for r in rows]
    if len(x) < 2 or not 0 <= x[0] < x[-1] < 9 or any(b <= a for a, b in zip(x, x[1:])):
        raise ValueError("expected increasing stations in [0,9)")
    return x


def final_profile(path):
    fields = ("t", "x", "y", "cp", "slope", "top", "bulk", "open_bulk", "grad", *METHODS)
    last = previous = None
    with path.open() as f:
        for t, rows in groupby(read_rows(f, fields), key=lambda r: r["t"]):
            previous, last = last, list(rows)
            x = check_stations(last)
            if len(x) != 576 or any(abs(v - 9*i/len(x)) > 1.e-10 for i, v in enumerate(x)):
                raise ValueError("incomplete hill period")
            if previous and t <= previous[0]["t"]:
                raise ValueError("non-increasing report times")
            if any(abs(row["bulk"] - 1) > 1.e-7 for row in last):
                raise ValueError("invalid drive constraint")
    if not last:
        raise ValueError("empty hill history")
    return last, previous


def interpolate(rows, x, field, station):
    j = bisect_right(x, station)
    a, b = rows[j-1], rows[j % len(x)]
    s = (station - a["x"]) % 9
    return a[field] + (b[field] - a[field])*s/((b["x"] - a["x"]) % 9)


def crossings(rows, field):
    roots = []
    for i, a in enumerate(rows):
        b = rows[(i+1) % len(rows)]
        l, r = a[field], b[field]
        if l*r < 0 or (l == 0 and rows[i-1][field]*r < 0):
            x = (a["x"] + (b["x"] - a["x"]) % 9*l/(l-r)) % 9
            roots.append(("S" if r < 0 else "R") + f"{x:.6f}")
    return ",".join(roots) or "none"


def errors(actual, reference):
    delta = [a-b for a, b in zip(actual, reference, strict=True)]
    den = math.fsum(b*b for b in reference)
    if not den:
        raise ValueError("zero reference norm")
    return math.sqrt(math.fsum(v*v for v in delta)/den), max(map(abs, delta))


def compare(history, reference):
    rows, prev = final_profile(history)
    with reference.open() as f:
        ref = list(read_rows(f, ("x", "cp", "cf")))
    check_stations(ref)
    x = check_stations(rows)
    a = rows[0]
    info = f"t={a['t']:.8g} bulk={a['bulk']:.10g} open_bulk={a['open_bulk']:.10g} drive={a['grad']:.9g}"
    if prev:
        info += f" previous_t={prev[0]['t']:.8g}"
    print(info)
    print("reference", crossings(ref, "cf"))
    for field in ("cp", *METHODS):
        source = "cp" if field == "cp" else "cf"
        estimates = [interpolate(rows, x, field, r["x"]) for r in ref]
        l2, peak = errors(estimates, [r[source] for r in ref])
        info = f"{field} relative_L2={l2:.8g} max_abs={peak:.8g}"
        if prev:
            change, _ = errors([r[field] for r in prev], [r[field] for r in rows])
            info += f" last_relative_change={change:.8g}"
        if field == "cp":
            # Keep the crest-referenced error above. Separate the uniform
            # offset from the remaining variation to diagnose phase effects.
            delta = [u-r["cp"] for u, r in zip(estimates, ref, strict=True)]
            bias = math.fsum(delta)/len(delta)
            rms = math.sqrt(math.fsum((v-bias)**2 for v in delta)/len(delta))
            info += f" mean_bias={bias:.8g} centered_rms={rms:.8g}"
        else:
            drag = .5*math.fsum(r["cp"]*r["slope"] + r[field] + r["top"] for r in rows)
            drive = a["grad"]*math.fsum(3.036-r["y"] for r in rows)
            info += f" zeros={crossings(rows, field)}"
            if drive:
                info += f" steady_balance={drag/drive-1:.8g}"
        print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    compare(args.history, args.reference)
