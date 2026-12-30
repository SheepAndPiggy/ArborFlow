"""Check a DFG 2D-1 cylinder history and its final wall samples."""
import argparse
import csv
import math
from pathlib import Path

# FeatFlow, DFG benchmark 2D-1. See docs/three/sharp-cylinder.md.
REFERENCE = {"cd": 5.57953523384, "cl": 0.010618948146, "dp": 0.11752016697}


def records(path, fields, reynolds=20):
    with path.open() as f:
        header = f.readline()
        if header.startswith("re="):  # stdout includes the run parameters
            if float(header.split()[0][3:]) != reynolds:
                raise ValueError(f"expected Re={reynolds}")
            header = f.readline()
        names = header.rstrip().split(",")
        if len(names) != len(set(names)) or not set(fields) <= set(names):
            raise ValueError(f"missing or duplicated fields in {path}")
        for record in csv.DictReader(f, fieldnames=names):
            if None in record or None in record.values():
                raise ValueError(f"incomplete record in {path}")
            row = {k: float(v) for k, v in record.items()}
            if not all(map(math.isfinite, row.values())):
                raise ValueError(f"nonfinite data in {path}")
            yield row


def read_table(path, fields):
    return list(records(path, fields))


def crossings(wall):
    """Yield signed changes and only interpolate within one continuous trace."""
    for i, a in enumerate(wall):
        b = wall[(i+1) % len(wall)]
        left, right = a["cf_ccw"], b["cf_ccw"]
        if left == 0:
            prev = wall[i-1]["cf_ccw"]
            if not prev or not right:
                raise ValueError("zero shear plateau")
            if prev * right >= 0:
                continue
            left = prev
            fraction = 0.
        elif left * right < 0:
            fraction = left/(left-right)
        else:
            continue
        start = a["theta_deg"]
        end = start+360./len(wall) if fraction else start
        # Each reported value averages its two one-sided limits. If
        # either endpoint is itself a seam, interpolation is ambiguous.
        owners = {r[k] for r in ((a, b) if fraction else (a,)) for k in ("group_before", "group_after")}
        angle = (start+fraction*360./len(wall)) % 360 if len(owners) == 1 else None
        yield start, end, angle, "+-" if left > 0 else "-+"


def read_case(history, profile, end):
    data = read_table(history, ("step", "time", "inflow", "net_flux", "relative_change",
                               "cd", "cl", "cd_reaction", "cl_reaction", "dp",
                               "wake_length", "wake_pockets", "wake_group_change"))
    wall = read_table(profile, ("theta_deg", "x", "y", "p", "cp_outlet", "cf_ccw",
                                "group_before", "group_after"))
    if len(data) < 2 or len(wall) != 720 or not (end > 0 and math.isfinite(end)):
        raise ValueError("expected two or more reports, 720 stations and a positive end time")
    for i, row in enumerate(data, 1):
        if (not row["step"].is_integer() or row["step"] <= 0 or row["step"] != i*data[0]["step"]
                or not math.isclose(row["time"], i*end/len(data), rel_tol=1.e-11)
                or abs(row["inflow"]-.0082) > 1.e-9 or abs(row["net_flux"]) > 1.e-8
                or row["relative_change"] < 0 or row["wake_group_change"] not in (0, 1)
                or not row["wake_pockets"].is_integer() or row["wake_pockets"] < 0
                or (row["wake_length"] != -1 and not 0 <= row["wake_length"] <= .4)
                or (row["wake_length"] == 0) != (row["wake_pockets"] == 0)):
            raise ValueError(f"invalid Re=20 report {i} or incomplete history")
    check_wall(wall, data[-1]["dp"], .02)
    return data, wall


def check_wall(wall, pressure_drop, dynamic_pressure):
    if len(wall) != 720:
        raise ValueError("incomplete wall frame")
    for i, row in enumerate(wall):
        theta = math.pi*i/360
        if (row["theta_deg"] != .5*i or abs(row["x"]-.2-.05*math.cos(theta)) > 1.e-12
                or abs(row["y"]-.2-.05*math.sin(theta)) > 1.e-12
                or abs(row["p"]-dynamic_pressure*row["cp_outlet"]) > 1.e-11
                or any(not row[k].is_integer() or row[k] < 0 for k in ("group_before", "group_after"))):
            raise ValueError(f"invalid cylinder station {i}")
    if abs(wall[360]["p"]-wall[0]["p"]-pressure_drop) > 1.e-11:
        raise ValueError("front/rear pressure mismatch between wall and history")


def compare(history, profile, end, against=None):
    data, wall = read_case(history, profile, end)
    last = data[-1]
    stats = {k: last[k] for k in ("step", "time", "cd", "cl", "dp", "cd_reaction", "cl_reaction",
                                   "relative_change", "wake_length", "wake_pockets", "wake_group_change")}
    stats["max_flux_imbalance"] = max(abs(r["net_flux"]) for r in data)
    for k, ref in REFERENCE.items():
        stats[k+"_rel"] = last[k]/ref-1.
        stats[k+"_last_change"] = last[k]-data[-2][k]
    if against is not None:
        # Both cases must have the same final time, normalization and
        # half-degree stations. Do not interpolate or remove a pressure bias.
        _, other = read_case(*against, end)
        for name, field in (("cp", "cp_outlet"), ("cf", "cf_ccw")):
            delta = [abs(a[field]-b[field]) for a, b in zip(wall, other)]
            stats[name+"_rms_delta"] = math.sqrt(math.fsum(x*x for x in delta)/len(delta))
            stats[name+"_max_delta"] = max(delta)
            stats[name+"_peak_deg"] = wall[delta.index(max(delta))]["theta_deg"]
    return stats, list(crossings(wall))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("wall", type=Path)
    parser.add_argument("--end", type=float, default=10.)
    parser.add_argument("--against", type=Path, nargs=2, metavar=("HISTORY", "WALL"),
                        help="also compare Cp and Cf with another run at the same end time")
    args = parser.parse_args()
    metrics, brackets = compare(args.history, args.wall, args.end, args.against)
    print(" ".join(f"{k}={v:.10g}" for k, v in metrics.items()))
    for lo, hi, root, direction in brackets:
        estimate = "unresolved" if root is None else f"{root:.8g}"
        print(f"cf_sign={direction} bracket_deg=[{lo:g},{hi:g}] estimate_deg={estimate}")
