"""Compare ArborFlow channel windows with Lee-Moser 2015 at nominal Re_tau=180 or 550.

Download both files from the UT Austin turbulence database.
https://turbulence.oden.utexas.edu/channel2015/content/README_2015_data.html
"""
import argparse
import csv
import hashlib
import math
from bisect import bisect_left
from itertools import groupby
from pathlib import Path

RE_TAU = {180: 182.088, 550: 543.496}
HASHES = {
    180: {
        "mean": "a020248f04de754fa85ec6e22a94e0e57cfcb920fede39147dcb8aee420f2a65",
        "vel_fluc": "b27326b6e8638f741287f32f366b6f583c4ecb887578a36f3e27be36e9efacdf",
    },
    550: {
        "mean": "66ba256da33ac7401013d4c25d91d27bfecba4760c8a7cb43096c58572910e21",
        "vel_fluc": "5f5aa9f476525388897235794b1e8eaac3e67dce868392ee6e01a48d651f2d12",
    },
}
FIELDS = ("u", "urms", "vrms", "wrms", "-uv")


def reference(directory, nominal=180):
    def read(name):
        path = directory / f"LM_Channel_{nominal:04d}_{name}_prof.dat"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != HASHES[nominal][name]:
            raise ValueError(f"Unexpected Lee-Moser reference file {path}")
        return [list(map(float, line.split())) for line in raw.decode().splitlines()
                if line.strip() and not line.startswith("%")]

    data = []
    for m, v in zip(read("mean"), read("vel_fluc"), strict=True):
        if m[0] != v[0]:
            raise ValueError("DNS planes disagree")
        data.append((m[0], m[2], *(math.sqrt(x) for x in v[2:5]), -v[5]))
    # Authors omit the centreline. Use symmetry for the shear stress
    # and the nearest available sample for the even variables.
    data.append((1., *data[-1][1:5], 0.))
    return data


def interpolate(dns, y):
    k = max(1, min(len(dns)-1, bisect_left([a[0] for a in dns], y)))
    a, b = dns[k-1], dns[k]
    w = min(1., max(0., (y-a[0])/(b[0]-a[0])))
    return [(1-w)*lo + w*hi for lo, hi in zip(a[1:], b[1:])]


def windows(path, start, end):
    result = []
    last = 0.
    with path.open() as f:
        for _, group in groupby(csv.DictReader(f), key=lambda r: r["step"]):
            rows = [{k: float(v) for k, v in row.items()} for row in group]
            first = rows[0]
            n = int(first["n"])
            t = first["t_outer"]
            if (t <= last or not all(math.isfinite(x) for row in rows for x in row.values())
                    or first["flux_div"] > 1e-6 or first["sgs"] <= 0
                    or len(rows) != n//2+1 or first["samples"] < 1
                    or any(abs(r["y_delta"]-2*i/n) > 1e-10 or r["t_outer"] != t
                           for i, r in enumerate(rows))):
                raise ValueError(f"Invalid channel data at step {first['step']}")
            if last >= start-1e-10 and t <= end+1e-10:
                result.append((last, t, rows))
            last = t
    if math.isfinite(end) and last < end-1e-10:
        raise ValueError("channel history ends before the requested comparison window")
    if not result:
        raise ValueError("Need at least one complete window in the requested interval")
    return result


def profile(data):
    total = sum(hi-lo for lo, hi, _ in data)
    out = []
    for i, base in enumerate(data[0][2]):
        def avg(key):
            return sum((hi-lo)*rows[i][key] for lo, hi, rows in data)/total
        values = [avg(k) for k in "uvw"]
        rms = [math.sqrt(max(0, avg(k+k)-v*v)) for k, v in zip("uvw", values)]
        out.append((base["y_delta"], values[0], *rms, values[0]*values[1]-avg("uv")))
    return out


def integral(values):
    return (sum(values)-.5*(values[0]+values[-1]))/(len(values)-1)


def stress_profile(data, sol):
    duration = data[-1][1]-data[0][0]
    result = []
    for i, row in enumerate(sol):
        viscous, model = (sum((hi-lo)*rows[i][k] for lo, hi, rows in data)/duration
                          for k in ("viscous_xy", "sgs_xy"))
        result.append((viscous, model, row[5]+viscous+model, 1.-row[0]))
    return result


def compare(path, dns, start, end, output=None, *, nominal=180):
    data = windows(path, start, end)
    ret = RE_TAU[nominal]
    if any(abs(row["y_plus"] - ret*row["y_delta"]) > 1.e-8
           for _, _, rows in data for row in rows):
        raise ValueError(f"history does not match reference Re_tau={ret}")
    sol = profile(data)
    ref = [interpolate(dns, p[0]) for p in sol]
    err = []
    for j, label in enumerate(FIELDS):
        diff = [(s[j+1]-r[j])**2 for s, r in zip(sol, ref)]
        norm = integral([r[j]**2 for r in ref])
        err.append(f"{label}_rel={math.sqrt(integral(diff)/norm):.6g}")
    drag = sum((hi-lo)*rows[0]["load_ratio"] for lo, hi, rows in data)/(data[-1][1]-data[0][0])
    bulk = integral([p[1] for p in sol])
    fluct = max(s[2] for s in sol)
    print(f"{path.name} n={data[0][2][0]['n']:.0f} t_outer={data[0][0]:g}..{data[-1][1]:g} "
          f"windows={len(data)} bulk_plus={bulk:.6g} drag_ratio={drag:.6g} urms_peak={fluct:.6g} "
          + " ".join(err))
    if "whole_fluid_volume" in data[0][2][0]:
        # These are the values at the ends of the windows. They are
        # independent of the more frequently sampled moment averages.
        endpoints = [(t1-t0, rows[0]) for t0,t1,rows in data]
        if any(abs(r["whole_fluid_volume"]-.5)>1e-10 or r["speed_l1"]<=0 or
               r["normal_mean_l1"]<=0 for _,r in endpoints):
            raise ValueError("incomplete channel or undefined velocity norm")
        duration = data[-1][1]-data[0][0]
        div = sum(dt*.25*r["div_l1"]/r["speed_l1"] for dt,r in endpoints)/duration
        jump = sum(dt*r["normal_jump_l1"]/r["normal_mean_l1"] for dt,r in endpoints)/duration
        print(f"{path.name} endpoint_mean_eps_D={div:.6g} endpoint_mean_eps_C={jump:.6g}")
    extra = [()] * len(sol)
    names = []
    if "viscous_xy" in data[0][2][0]:
        names = ["viscous_xy", "sgs_xy", "total_xy", "developed_xy"]
        extra = stress_profile(data, sol)
        # The spatial BDIM traction correction has support up to 2h.
        # The residual also contains transient and DG numerical flux terms.
        def relative(points):
            numerator = integral([(x-y)**2 for _,_,x,y in points])
            return math.sqrt(numerator/integral([y*y for _,_,_,y in points]))
        print(f"{path.name} total_xy_rel={relative(extra):.6g} "
              f"beyond_2h_rel={relative(extra[4:]):.6g} "
              f"wall_viscous_xy={extra[0][0]:.6g} wall_sgs_xy={extra[0][1]:.6g}")
    if output:
        with output.open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["y_delta", "y_plus", *FIELDS, *("dns_"+k for k in FIELDS), *names])
            writer.writerows((s[0], s[0]*ret, *s[1:], *r, *q) for s, r, q in zip(sol, ref, extra))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dns", type=Path, help="directory with the two official profile files")
    parser.add_argument("history", type=Path)
    parser.add_argument("--start", type=float, default=0, help="discard before this t*u_tau/delta")
    parser.add_argument("--end", type=float, default=math.inf)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--nominal", type=int, choices=sorted(RE_TAU), default=180)
    args = parser.parse_args()
    compare(args.history, reference(args.dns, args.nominal), args.start, args.end,
            args.profile, nominal=args.nominal)
