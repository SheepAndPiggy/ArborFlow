"""DFG 2D-2 phase comparison. All dimensional quantities are in the benchmark units."""
import argparse
import math
import sys
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

from compare_cylinder import check_wall, crossings, records

SIGNALS = ("cd", "cl", "dp", "probe_v")
PHASES = 256


def history(path):
    required = SIGNALS + ("step", "time", "inflow", "net_flux", "cd_reaction", "cl_reaction")
    rows = list(records(path, required, 100))
    for i, row in enumerate(rows, 1):
        if (row["step"] <= 0 or not row["step"].is_integer() or row["step"] != i*rows[0]["step"]
                or not math.isclose(row["time"], i*rows[0]["time"], rel_tol=1.e-10)
                or abs(row["inflow"]-.041) > 1.e-9 or abs(row["net_flux"]) > 1.e-8):
            raise ValueError(f"invalid Re=100 history at report {i}")
    return rows


def reference(archive):
    """FeatFlow 20141124, finest Q2/P1disc files. Local step numbers restart."""
    def table(zip_file, name, columns):
        prefix = "logs/results_cc2d_bench2_referencenew/"
        text = zip_file.read(prefix+name+"_q2_lv6_dt4").decode("ascii")
        rows = [tuple(map(float, s.split())) for s in text.splitlines()
                if s.strip() and not s.startswith("#")]
        if not rows or any(len(row) != columns or not all(map(math.isfinite, row)) for row in rows):
            raise ValueError(f"invalid {name} reference")
        return rows

    with ZipFile(archive) as f:
        forces = table(f, "bdforces", 5)
        points = table(f, "pointvalues", 17)
    if len(forces) != len(points):
        raise ValueError("different lengths of reference signals")
    result = []
    for force, x in zip(forces, points):
        if (force[:2] != x[:2] or force[2] != 2 or x[4:6] != (3, 0)
                or x[9:11] != (3, 0) or x[14:16] != (2, 0)
                or any(abs(x[i]-p) > 2.e-6 for i, p in
                       ((2, .15), (3, .2), (7, .25), (8, .2), (12, .5), (13, .2)))):
            raise ValueError("unexpected FeatFlow probe or sample time")
        result.append(dict(time=force[1], cd=force[3], cl=force[4], dp=x[6]-x[11], probe_v=x[16]))
    return result


def stencil(rows, index):
    i = max(1, min(len(rows)-2, int(index+.5)))
    t = index-i
    return i, t


def quadratic(a, b, c, t):
    return b+.5*t*((c-a)+t*(a-2*b+c))


def interpolate(rows, key, index):
    """Local quadratic at a fractional sample index inside a complete cycle."""
    i, t = stencil(rows, index)
    return quadratic(rows[i-1][key], rows[i][key], rows[i+1][key], t)


def extrema(rows, key):
    for i in range(1, len(rows)-1):
        a, b, c = (rows[j][key] for j in (i-1, i, i+1))
        if a > b <= c or a < b >= c:
            # Assign a two-sample tie to the earlier sample.
            u = i+.5*(a-c)/(a-2*b+c)
            yield u, interpolate(rows, key, u), a > b


def cycles(rows, start):
    if len(rows) < 4:
        raise ValueError("insufficient history")
    t = rows[0]["time"]
    dt = (rows[-1]["time"]-t)/(len(rows)-1)
    if dt <= 0 or any(abs(row["time"]-t-i*dt) > dt*1.e-6 for i, row in enumerate(rows)):
        raise ValueError("nonuniform sampling")
    minima = [i for i, _, low in extrema(rows, "cl") if low and t+dt*i >= start]
    if len(minima) < 2:
        raise ValueError("no complete lift-minimum cycle in the analysis window")
    result = []
    for left, right in zip(minima, minima[1:]):
        if right-left < 4:
            raise ValueError("ambiguous or undersampled lift minima")
        period = dt*(right-left)
        stats = dict(t0=t+dt*left, t1=t+dt*right, period=period, st=.1/period)
        signals = {}
        for key in SIGNALS:
            values = [interpolate(rows, key, index) for index in (left, right)]
            values += [v for index, v, _ in extrema(rows, key) if left < index < right]
            low, high = min(values), max(values)
            stats.update({key+"_min": low, key+"_max": high, key+"_mid": .5*(high+low),
                          key+"_range": high-low})
            signals[key] = [interpolate(rows, key, left+(right-left)*i/PHASES) for i in range(PHASES)]
        result.append((stats, signals))
    return result


def differences(case, other):
    a, b = case[0], other[0]
    delta = {key: a[key]-b[key] for key in a if key not in ("t0", "t1")}
    for key in SIGNALS:
        err = math.fsum((x-y)**2 for x, y in zip(case[1][key], other[1][key]))
        delta[key+"_phase_rms"] = math.sqrt(err/PHASES)
    return delta


def wall_data(path, rows, cycle, samples=None):
    """Validate a complete suffix. Report only resolved, isolated reversals."""
    fields = ("step", "time", "theta_deg", "x", "y", "p", "cp_outlet", "cf_ccw",
              "group_before", "group_after")
    first = None
    stride = rows[0]["step"]
    n = 0
    t0, t1 = cycle["t0"], cycle["t1"]
    # The fitted minimum and the CSV time may denote the same sample
    # after different floating point operations. Keep [t0,t1) half-open.
    tol = 16*sys.float_info.epsilon*max(1., abs(t0), abs(t1))
    angles = [[], []]
    ambiguous = [0, 0]
    frames = 0
    for step, batch in groupby(records(path, fields, 100), key=lambda r: r["step"]):
        if first is None:
            first = int(step/stride)-1
        index = first+n
        if index < 0 or index >= len(rows) or rows[index]["step"] != step:
            raise ValueError("wall series has a missing, extra or reordered frame")
        state = rows[index]
        frame = list(batch)
        check_wall(frame, state["dp"], .5)
        if any(p["time"] != state["time"] for p in frame):
            raise ValueError("wall time mismatch")
        if samples is not None and t0-2*rows[0]["time"] <= state["time"] <= t1+2*rows[0]["time"]:
            samples.append((state["time"], [p["cp_outlet"] for p in frame], [p["cf_ccw"] for p in frame]))
        n += 1
        if not t0-tol <= state["time"] < t1-tol:
            continue
        frames += 1
        roots = [[], []]
        for lo, _, angle, direction in crossings(frame):
            if direction == "+-":
                roots[int(lo >= 180)].append(angle)
        for j, candidates in enumerate(roots):
            if len(candidates) == 1 and candidates[0] is not None:
                angles[j].append(candidates[0])
            else:
                ambiguous[j] += 1
    if first is None or first+n != len(rows) or rows[first]["time"] > t0+tol or not frames:
        raise ValueError("the wall series must cover the last cycle and end at the last report")
    result = dict(frames=frames)
    for j, side in enumerate(("upper", "lower")):
        result[side+"_unresolved"] = ambiguous[j]
        if angles[j]:
            result[side+"_resolved_min_deg"] = min(angles[j])
            result[side+"_resolved_max_deg"] = max(angles[j])
    return result


def phase_wall(samples, cycle, column):
    """Synchronize by lift minimum, with no smoothing between wall stations."""
    if len(samples) < 3:
        raise ValueError("insufficient wall samples for interpolation")
    start = samples[0][0]
    dt = (samples[-1][0]-start)/(len(samples)-1)
    for j in range(PHASES):
        time = cycle["t0"]+cycle["period"]*j/PHASES
        index = (time-start)/dt
        if index < -1.e-9 or index > len(samples)-1+1.e-9:
            raise ValueError("wall comparison would extrapolate in time")
        i, t = stencil(samples, index)
        values = (samples[k][column] for k in (i-1, i, i+1))
        yield [quadratic(a, b, c, t) for a, b, c in zip(*values)]


def wall_differences(samples, cycle, other, other_cycle):
    result = {}
    for column, key in enumerate(("cp", "cf"), 1):
        current = phase_wall(samples, cycle, column)
        target = phase_wall(other, other_cycle, column)
        square = 0.
        peak = (-1., 0, 0)
        for j, (a, b) in enumerate(zip(current, target)):
            delta = [abs(x-y) for x, y in zip(a, b)]
            square += math.fsum(x*x for x in delta)
            largest = max(delta)
            if largest > peak[0]:
                peak = (largest, j, delta.index(largest))
        result[key+"_rms"] = math.sqrt(square/(PHASES*720))
        result[key+"_max"] = peak[0]
        result[key+"_peak_phase"] = peak[1]/PHASES
        result[key+"_peak_deg"] = .5*peak[2]
    return result


def show(label, stats):
    print(label, " ".join(f"{k}={v:.10g}" for k, v in stats.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--reference", type=Path, help="20141124_dfg_bench2_official.zip")
    parser.add_argument("--wall", type=Path, help="multi-frame wall CSV ending at the last report")
    parser.add_argument("--against", type=Path, nargs=2, metavar=("HISTORY", "WALL"),
                        help="compare the last complete cycle at matched phases and wall stations")
    args = parser.parse_args()
    if args.against and not args.wall:
        parser.error("--against requires --wall")
    rows = history(args.history)
    series = cycles(rows, 25.)
    if len(series) < 2:
        raise ValueError("at least two complete cycles after t=25 are needed to check drift")
    print(f"reports={len(rows)} cycles={len(series)} end={rows[-1]['time']:.10g} "
          f"max_flux={max(abs(x['net_flux']) for x in rows):.8g}")
    for stats, _ in series:
        show("cycle", stats)
    show("last_minus_previous", differences(series[-1], series[-2]))
    if args.reference:
        bench = cycles(reference(args.reference), 9.)
        show("reference", bench[-1][0])
        show("last_minus_reference", differences(series[-1], bench[-1]))
    if args.wall:
        samples = [] if args.against else None
        show("shear", wall_data(args.wall, rows, series[-1][0], samples))
        if args.against:
            comparison = history(args.against[0])
            other = cycles(comparison, 25.)
            if len(other) < 2:
                raise ValueError("insufficient cycles in comparison")
            target = []
            wall_data(args.against[1], comparison, other[-1][0], target)
            show("last_minus_other", differences(series[-1], other[-1]))
            show("wall_delta", wall_differences(samples, series[-1][0], target, other[-1][0]))


if __name__ == "__main__":
    main()
