"""Compare stretched DG channel profiles with the original Lee--Moser DNS."""
import argparse
import csv
import math
from bisect import bisect_left
from itertools import groupby
from pathlib import Path

import compare_channel as channel


def check_moments(row):
    bounds = []
    for a in "uvw":
        second = row[a+a]
        diff = second-row[a]**2
        margin = 1.e-11*max(second, row[a]**2, 1.e-24)
        if second < 0. or diff < -margin:
            raise ValueError("Negative variance")
        bounds.append(max(0., diff)+margin)
    if (row["uv"]-row["u"]*row["v"])**2 > bounds[0]*bounds[1]:
        raise ValueError("Invalid covariance")


def read(path, ret):
    """Require complete, fixed-layout windows. A partly written last block fails."""
    history = []
    budget = ("bulk_plus", "load_ratio", "weak_div", "flux_div", "div_rms")
    previous = 0.
    planes = None
    with path.open() as f:
        reader = csv.DictReader(f)
        required = {"step", "t_outer", "samples", "y_delta", "y_plus", "u", "v", "w", "uu", "vv",
                    "ww", "uv", "viscous_xy", "sgs_xy", "u_flux_y", *budget}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing channel history columns")
        for _, group in groupby(reader, key=lambda row: row["step"]):
            try:
                rows = [{k: float(v) for k, v in row.items()} for row in group]
            except TypeError as exc:
                raise ValueError("Incomplete channel history row") from exc
            first = rows[0]
            t = first["t_outer"]
            y = [row["y_delta"] for row in rows]
            if planes is None:
                planes = y
                steps = first["step"]
                samples = first["samples"]
                period = t
            if (len(y) < 5 or len(y) % 2 != 1 or steps < 1 or samples < 1 or samples > steps
                    or not steps.is_integer() or not samples.is_integer() or steps % samples
                    or t <= previous or abs(t-previous-period) > 1.e-9
                    or abs(y[0]) > 1.e-12 or abs(y[-1]-1) > 1.e-12
                    or any(hi <= lo for lo, hi in zip(y, y[1:]))
                    or any(abs(2*y[i]-y[i+1]-y[i-1]) > 1.e-10 for i in range(1, len(y)-1, 2))
                    or len(planes) != len(y) or max(abs(u-v) for u, v in zip(y, planes)) > 1.e-11):
                raise ValueError(f"Invalid layer layout or interval at t={t}")
            if history:
                last_bulk = history[-1][2][0]["bulk_plus"]
                if abs(first["bulk_plus"]-last_bulk-period*(1.-first["load_ratio"])) > 1.e-10:
                    raise ValueError(f"Bulk change disagrees with momentum load at t={t}")
            for row in rows:
                if (not all(math.isfinite(v) for v in row.values())
                        or row["step"] != (len(history)+1)*steps or row["t_outer"] != t
                        or any(row[key] != first[key] for key in budget)
                        or row["samples"] != samples or abs(row["y_plus"]-ret*row["y_delta"]) > 1.e-8
                        or not 0 <= row["flux_div"] <= 1.e-7 or not 0 <= row["weak_div"] <= 1.e-7
                        or row["div_rms"] < 0.):
                    raise ValueError(f"Invalid pressure, time or normalization at t={t}")
                check_moments(row)
            if any(first[k] != 0. for k in ("u", "v", "w", "uu", "vv", "ww", "uv", "sgs_xy", "u_flux_y")):
                raise ValueError("Nonzero velocity or SGS at the plate")
            history.append((previous, t, rows))
            previous = t
    if not history:
        raise ValueError("Empty history")
    return history


def integral(x, f):
    return sum((x[i]-x[i-1])*(f[i]+f[i-1])*.5 for i in range(1, len(x)))


def relative(y, a, b, limit=None):
    # Use the same physical endpoint across different wall-normal grids.
    if limit is not None and limit < y[-1]:
        i = bisect_left(y, limit)
        t = (limit-y[i-1])/(y[i]-y[i-1])
        a = a[:i]+[a[i-1]+t*(a[i]-a[i-1])]
        b = b[:i]+[b[i-1]+t*(b[i]-b[i-1])]
        y = y[:i]+[limit]
    diff = [(p-q)**2 for p, q in zip(a, b, strict=True)]
    return math.sqrt(integral(y, diff)/integral(y, [q*q for q in b]))


def errors(dns, history, start, end, ret, output=None):
    data = [a for a in history if a[0] >= start-1.e-9 and a[1] <= end+1.e-9]
    if not data or abs(data[0][0]-start) > 1.e-9 or abs(data[-1][1]-end) > 1.e-9:
        raise ValueError("Interval must cover whole windows including both requested endpoints")
    sol = channel.profile(data)
    y = [q[0] for q in sol]
    ref = [channel.interpolate(dns, d) for d in y]
    stress = channel.stress_profile(data, sol)

    def average(k, i):
        return sum((b-a)*p[i][k] for a, b, p in data)/(end-start)

    result = dict(start=start, end=end, windows=len(data), bulk=average("bulk_plus", 0),
                  load=average("load_ratio", 0), wall=stress[0][0])
    result["samples"] = int(sum(p[0]["samples"] for _, _, p in data))
    if result["bulk"] == 0.:
        raise ValueError("Friction coefficient undefined at zero mean bulk velocity")
    result["cf"] = 2*result["wall"]/result["bulk"]**2
    result["wall_load_gap"] = result["wall"]-result["load"]
    result["stress_rel"] = relative(y, [v[2] for v in stress], [v[3] for v in stress])
    for j, name in enumerate(channel.FIELDS):
        a, b = [s[j+1] for s in sol], [s[j] for s in ref]
        result[name+"_rel"] = relative(y, a, b)
        result[name+"_inner_rel"] = relative(y, a, b, 30./ret)
    # Independently reconstruct the physical velocity covariance and
    # the transport flux used by the discrete advection operator.
    result["transport_rel"] = relative(y, [-average("u_flux_y", i) for i in range(len(y))],
                                       [s[-1] for s in ref])
    for i in (1, 2):
        result[f"y{i}+"] = y[i]*ret
        result[f"U{i}"] = sol[i][1]
        result[f"U{i}_dns"] = ref[i][0]
        result[f"uv{i}"] = sol[i][-1]
        result[f"uv{i}_dns"] = ref[i][-1]
        result[f"stress{i}"] = stress[i][2]
    result["max_flux_div"] = max(p[0]["flux_div"] for _, _, p in data)
    result["max_weak_div"] = max(p[0]["weak_div"] for _, _, p in data)
    result["div_rms_plus"] = average("div_rms", 0)/ret
    if output:
        with output.open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["y_delta", "y_plus", *channel.FIELDS, *("dns_"+k for k in channel.FIELDS),
                        "viscous_xy", "sgs_xy", "total_xy", "developed_xy", "minus_u_flux_y"])
            for i, (s, r, q) in enumerate(zip(sol, ref, stress, strict=True)):
                w.writerow([s[0], s[0]*ret, *s[1:], *r, *q, -average("u_flux_y", i)])
    return result


def planes(path, history, start, end):
    """Match each Gauss window to its GLL ordinates and conservative load."""
    selected = []
    fractions = (0., 1/32, 1/16, 1/8, 1/4, 3/4)
    expected = "t,bin,y,u,v,w,uu,vv,ww,uv,p,mv,sy,load,fy,area".split(",")
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected:
            raise ValueError("Unexpected plane columns")
        groups = groupby(reader, key=lambda row: row["t"])
        for (a, b, nodal), (_, block) in zip(history, groups, strict=True):
            rows = []
            for i, row in zip(range(-6, len(nodal)), block, strict=True):
                unused = ({"p", "mv", "sy"} if i < 0 else set()) | ({"load", "fy"} if i else set())
                if (None in row or None in row.values()
                        or any(row[k] == "" and k not in unused for k in row)):
                    raise ValueError("Incomplete plane record")
                r = {k: float(v or 0.) for k, v in row.items()}
                y = nodal[i]["y_delta"] if i >= 0 else nodal[2]["y_delta"]*fractions[i+6]
                if (not all(math.isfinite(v) for v in r.values()) or r["bin"] != i
                        or r["t"] != b or abs(r["y"]-y) > 1.e-10 or abs(r["area"]-1.) > 1.e-9
                        or any(r[k] != 0. for k in unused)):
                    raise ValueError(f"Invalid Gauss sample at t={b}, bin={i}")
                check_moments(r)
                if i >= 0 and any(abs(r[k]-nodal[i][k]) > 1.e-9 for k in "uvw"):
                    raise ValueError("GLL and Gauss means disagree")
                if i >= 0 and any(r[k+k] > nodal[i][k+k]+1.e-8 for k in "uvw"):
                    raise ValueError("Invalid Q2 square integral")
                r["y_delta"] = y
                rows.append(r)
            roundoff = 64*math.ulp(1.)*(1.+abs(nodal[0]["bulk_plus"]))/(b-a)
            if (abs(rows[0]["u"]-nodal[0]["viscous_xy"]) > 1.e-9
                    or max(abs(rows[6]["load"]-nodal[0]["load_ratio"]), abs(rows[6]["fy"])) > 1.e-8+roundoff):
                raise ValueError(f"Wall momentum check failed at t={b}")
            rows[6]["load_ratio"] = nodal[0]["load_ratio"]
            if a >= start-1.e-9 and b <= end+1.e-9:
                selected.append((a, b, rows))
    return selected


def plane_errors(data, dns, pressure, ret):
    """Compare independent momentum fluxes and quantify subcell wall behaviour."""
    sol = channel.profile(data)
    coords = [q[0] for q in sol[6:]]
    ref = [channel.interpolate(dns, d) for d in coords]
    out = {"wall_dv_rms": sol[0][3]}
    for j, k in enumerate(channel.FIELDS):
        a, b = [s[j+1] for s in sol[6:]], [s[j] for s in ref]
        out["gauss_"+k+"_rel"] = relative(coords, a, b)
        out["gauss_"+k+"_inner_rel"] = relative(coords, a, b, 30./ret)

    def mean(i, key):
        return math.fsum((b-a)*rows[i][key] for a, b, rows in data)/(data[-1][1]-data[0][0])

    p = [mean(i, "p")-mean(6, "p") for i in range(6, len(sol))]
    p_ref = [channel.interpolate(pressure, d)[0]-pressure[0][1] for d in coords]
    out["p_wall_rel"] = relative(coords, p, p_ref)
    out["normal_balance_max"] = max(abs(v+mean(i, "mv")-mean(i, "sy")+mean(6, "sy"))
                                    for i, v in enumerate(p, start=6))
    out["load_defect_max"] = max(abs(rows[6]["load"]-rows[6]["load_ratio"]) for _, _, rows in data)

    # Secondary interpolation only for the two closest subcell probes.
    # Compare finite near-wall coefficients, preserving the DNS powers.
    scaled = [(d, v/d**2, uv/d**3) for d, _, _, v, _, uv in dns if d*ret > 1.e-8]
    for j in (1, 2):
        d, _, _, v, _, uv = sol[j]
        out[f"probe{j}_y+"] = d*ret
        out[f"probe{j}_v"] = v
        out[f"probe{j}_uv"] = uv
        if scaled[0][0] <= d <= scaled[-1][0]:
            v0, uv0 = channel.interpolate(scaled, d)
            out[f"probe{j}_v_dns"] = v0*d**2
            out[f"probe{j}_uv_dns"] = uv0*d**3
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dns", type=Path, help="directory with the official mean and fluctuation profiles")
    parser.add_argument("history", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float)
    parser.add_argument("--nominal", type=int, choices=(180, 550), default=180)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--planes", type=Path, help="optional file from the solver --planes output")
    args = parser.parse_args()
    ret = channel.RE_TAU[args.nominal]
    data = read(args.history, ret)
    end = data[-1][1] if args.end is None else args.end
    dns = channel.reference(args.dns, args.nominal)
    if args.profile and args.profile.resolve() in [p.resolve() for p in (args.history, args.planes) if p]:
        parser.error("the profile output would overwrite the input")
    result = errors(dns, data, args.start, end, ret, args.profile)
    if args.planes:
        # Already checked the SHA-256 of this file in channel.reference().
        with (args.dns/f"LM_Channel_{args.nominal:04d}_mean_prof.dat").open() as f:
            records = (line.split() for line in f if line.strip() and not line.startswith("%"))
            pressure = [(float(r[0]), float(r[5])) for r in records]
        extra = planes(args.planes, data, args.start, end)
        result.update(plane_errors(extra, dns, pressure, ret))
    print(args.history.name, " ".join(f"{k}={x:.8g}" for k, x in result.items()))
