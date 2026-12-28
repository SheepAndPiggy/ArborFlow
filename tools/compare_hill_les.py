"""Compare ArborFlow hill windows with the TMR or Krank et al. references.

The wall history is accompanied by a .profiles file. Column names for
second moments denote products *before* subtracting the means. The LES
reference has a near-wall velocity instead of direct wall-stress data.
"""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def windows(path, size, required):
    a = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=","))
    if (
        len(a) == 0
        or len(a) % size
        or not set(required.split()).issubset(a.dtype.names)
        or any(not np.isfinite(a[name]).all() for name in a.dtype.names)
    ):
        raise ValueError(f"invalid or incomplete windows in {path}")
    a = a.reshape(-1, size)
    time = a["t"][:, 0]
    if (
        time[0] <= 0
        or (a["t"] != time[:, None]).any()
        or not np.allclose(time, np.arange(1, len(time) + 1) * time[0], atol=1e-9, rtol=0)
    ):
        raise ValueError("need full, equal, non-overlapping windows starting at zero")
    for axis in ("x", "y"):
        if not np.array_equal(a[axis], np.broadcast_to(a[axis][0], a.shape)):
            raise ValueError("station layout changed")
    return a


def history(path):
    wall = windows(path, 576, "t x y slope cp cf top grad bulk open_bulk")
    fitted = {"fit_roots", "cf_fit", "fit_source", "fit_middle", "observed_middle", "fit_residual"}
    present = fitted.intersection(wall.dtype.names)
    if present:
        if present != fitted:
            raise ValueError("incomplete wall fit diagnostics")
        status = wall["fit_roots"]
        if (status < -1).any() or (status != np.floor(status)).any():
            raise ValueError("invalid wall fit root counts")
        error = wall["fit_residual"][status == 1]
        if (error < 0).any() or (error > 2e-14).any():
            raise ValueError("unconverged wall fit")
    p = windows(str(path) + ".profiles", 8 * 96, "t x y u v w uu vv ww uv")
    if not np.array_equal(wall["t"][:, 0], p["t"][:, 0]):
        raise ValueError("inconsistent time histories")
    if not np.allclose(wall["x"][0], np.arange(576) * (9.0 / 576), atol=1e-10, rtol=0):
        raise ValueError("unexpected periodic stations")
    if np.max(abs(wall["cp"][:, 0])) > 1e-10:
        raise ValueError("Cp must use the periodic crest pressure as reference")
    p = p.reshape(len(wall), 8, 96)
    x = np.array([0, 1, 2, 3, 4, 5, 6, 8])
    if np.any(p["x"] != x[:, None]) or np.any(np.diff(p["y"], axis=-1) <= 0):
        raise ValueError("unexpected profile stations")
    return wall, p


def central(p):
    # Pool equal-sized windows before subtracting. This retains the
    # covariance due to movement of the recirculation zone.
    u, v, w, uu, vv, ww, uv = (p[k].mean(0) for k in ["u", "v", "w", "uu", "vv", "ww", "uv"])
    moment = np.array([uu - u * u, vv - v * v, ww - w * w])
    if np.min(moment) < -1e-10 or np.max((uv - u * v) ** 2 - moment[0] * moment[1]) > 1e-10:
        raise ValueError("inconsistent velocity moments")
    return np.array([u, v, *moment, uv - u * v])


def dns(path):
    # CF has 800 lower-surface points and CP repeats the periodic end.
    x, cf = np.loadtxt(path / "CF.dat", skiprows=2, max_rows=800).T
    xp, cp = np.loadtxt(path / "CP.dat", skiprows=2, max_rows=800).T
    if not np.array_equal(x, xp):
        raise ValueError("inconsistent pressure and friction stations")
    profiles = {}
    for s in (path / "profiles.dat").read_text().split('ZONE T="X=')[1:]:
        pos, text = s.split('"', 1)
        a = np.fromstring(text, sep=" ").reshape(-1, 8)
        # Published x/H differs from the nominal station by <=0.005.
        i = round(float(pos))
        if abs(float(pos) - i) > 0.00501:
            raise ValueError("unexpected DNS station")
        profiles[i] = a[:, 1], a[:, 2:].T
    if sorted(profiles) != [0, 1, 2, 4, 5, 8]:
        raise ValueError("incomplete DNS profiles")
    return (x, cp - cp[0], cf), profiles


def krank(path):
    """Read the original Re=10595 DNS archive, doi:10.14459/2018mp1415670."""
    stem = "KKW_DNS_Periodic_Hill_Re10595"
    checksum = "b2ebdaa5363fc8808e2b6b136fa4dcb85d899de17047fa60390f662d15711544"
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("expected the original KKW Re=10595 archive")
    with ZipFile(path) as archive:
        def read(name):
            with archive.open(f"{stem}/{stem}_{name}.dat") as source:
                return np.loadtxt(source, comments="%", delimiter=",")

        x, cf, cp = read("cf_cp_bottom").T
        # The solver has no profiles at 0.05, 0.5 or 7. Do not use
        # the first station at x=0.05 as a substitute for x=0.
        profiles = {}
        for number, pos in [(3, 1), (4, 2), (5, 3), (6, 4), (7, 5), (8, 6), (10, 8)]:
            a = read(f"Station{number:02d}")
            profiles[pos] = a[:, 0], a[:, [1, 2, 4, 5, 6, 7]].T
    # Omit the repeated end of the period. Use the crest as pressure datum.
    return (x[:-1], cp[:-1] - cp[0], cf[:-1]), profiles


def les(path):
    def block(name, field, shape):
        with ZipFile(path / name) as archive:
            data = archive.read(field).decode("ascii").split("DT=", 1)[1].split("\n", 1)[1]
        return np.fromstring(data, sep=" ").reshape(shape)

    a = block("les.zip", "hill_LES_avgresults.dat", (14, 128, 196))
    mesh = block("grid.zip", "hill_grid.dat", (2, 129, 197))
    dx, dy = np.diff(mesh[:, 0], axis=1)
    length = np.hypot(dx, dy)
    tx, ty = dx / length, dy / length
    x, y = 0.5 * (mesh[:, 0, 1:] + mesh[:, 0, :-1])
    d = tx * (a[1, 0] - y) - ty * (a[0, 0] - x)
    if np.any(d <= 0):
        raise ValueError("invalid distance of first LES cell")
    cf = (2.0 / 10595) * (tx * a[3, 0] + ty * a[4, 0]) / d
    cp = 2.0 * a[2, 0]
    cp -= np.interp(0, x, cp, period=9.0)
    # x is not constant in each vertical stack of the reference grid.
    # Interpolate each row horizontally before the vertical comparison.
    profiles = {}
    stations = [0, 1, 2, 3, 4, 5, 6, 8]
    fields = np.array(
        [
            [np.interp(stations, xx, q, period=9.0) for xx, q in zip(a[0], a[k])]
            for k in (1, 3, 4, 7, 8, 9, 10)
        ]
    )
    for j, pos in enumerate(stations):
        profiles[pos] = fields[0, :, j], fields[1:, :, j]
    return (x, cp, cf), profiles


def rel(y, ref):
    den = np.linalg.norm(ref)
    return np.linalg.norm(y - ref) / den if den > 0 else np.nan


def profile_errors(p, ref):
    fields = central(p)
    err = np.zeros(6)
    den = np.zeros(6)

    def squares(u):
        left, right = u[:, 1:], u[:, :-1]
        return np.sum((left * left + left * right + right * right) * np.diff(y) / 3, axis=1)

    for k, pos in enumerate(p["x"][0, :, 0]):
        if pos not in ref:
            continue
        a = p["y"][0, k]
        b, vals = ref[pos]
        lo, hi = max(a[0], b[0]), min(a[-1], b[-1])
        if lo >= hi or np.any(np.diff(b) <= 0):
            raise ValueError("incompatible vertical stations")
        y = np.unique(np.clip(np.r_[a, b], lo, hi))
        u = np.array([np.interp(y, a, v) for v in fields[:, k]])
        target = np.array([np.interp(y, b, v) for v in vals])
        err += squares(u - target)
        den += squares(target)
    if not np.all(den > 0):
        raise ValueError("missing reference profiles")
    return np.sqrt(err / den)


def events(x, cf):
    # Include the periodic seam. No smoothing or zero threshold.
    nz = np.flatnonzero(cf)
    roots = []
    for i, j in zip(nz, np.roll(nz, -1)):
        if cf[i] * cf[j] >= 0:
            continue
        if (j - i) % len(x) == 2:
            pos = x[(i + 1) % len(x)]
        elif (j - i) % len(x) > 2:
            raise ValueError("unresolved interval of zero friction")
        else:
            pos = (x[i] - ((x[j] - x[i]) % 9) * cf[i] / (cf[j] - cf[i])) % 9
        roots.append(("S" if cf[i] > 0 else "R", pos))
    return sorted(roots, key=lambda k: k[1])


def report(wall, p, reference):
    (x0, pressure, stress), columns = reference
    x = wall["x"][0]
    cp0 = np.interp(x, x0, pressure, period=9.0)
    cf0 = np.interp(x, x0, stress, period=9.0)
    cp = wall["cp"].mean(0)
    names = ["U", "V", "uu", "vv", "ww", "uv"]
    e = profile_errors(p, columns)
    print("profiles_rel", " ".join(f"{k}={v:.5g}" for k, v in zip(names, e)))
    print(
        f"cp_rel={rel(cp, cp0):.6g} cp_bias={np.mean(cp - cp0):.6g} "
        f"cp_centered_rel={rel(cp - cp.mean(), cp0 - cp0.mean()):.6g} "
        f"max_bulk_error={np.max(abs(wall['bulk'] - 1)):.5g} "
        f"open_bulk={wall['open_bulk'].mean():.6g} mean_drive={wall['grad'].mean():.6g}"
    )
    fields = ["reference", "cf", "cf_balance", "cf_compact"]
    if "fit_roots" in wall.dtype.names:
        valid = wall["fit_roots"] == 1
        print(f"wall_fit_valid={valid.sum()}/{valid.size} multiple={(wall['fit_roots'] > 1).sum()}")
        if valid.all():
            # The independent intermediate height is not used to select a root.
            middle = wall["observed_middle"]
            print(
                f"middle_rel={rel(wall['fit_middle'], middle):.6g} "
                f"max_residual={wall['fit_residual'].max():.6g}"
            )
            fields.append("cf_fit")
        else:
            print("Skipping cf_fit and middle error because some windows have invalid samples.")
    for key in fields:
        if key != "reference" and key not in wall.dtype.names:
            continue
        f = cf0 if key == "reference" else wall[key].mean(0)
        zeros = ",".join(f"{k}{d:.5f}" for k, d in events(x, f))
        print(f"{key} cf_rel={rel(f, cf0):.6g} min={f.min():.6g} max={f.max():.6g} zeros={zeros}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("reference", type=Path, help="TMR directory or original KKW Re=10595 ZIP")
    parser.add_argument("--re", required=True, type=int, choices=(2800, 10595))
    parser.add_argument(
        "--discard", type=float, required=True, help="time in H/Ub, on a window boundary"
    )
    args = parser.parse_args()
    wall, prof = history(args.history)
    if args.reference.is_file():
        if args.re != 10595:
            parser.error("KKW archive comparison requires --re 10595")
        ref = krank(args.reference)
        print("Krank et al. DNS: direct bottom Cf and Cp, velocity at x/H = 1,2,3,4,5,6,8.")
    elif args.re == 10595:
        ref = les(args.reference)
        print("TMR LES: Cp from cell centres. Cf is a first-cell estimate, not measured stress.")
    else:
        ref = dns(args.reference)
        print("TMR DNS: Mach 0.2, compare against incompressible LES with caution.")
    dt = wall["t"][0, 0]
    if not np.isfinite(args.discard) or args.discard < 0 or args.discard >= len(wall) * dt:
        parser.error("discard leaves no complete samples")
    k = round(args.discard / dt)
    if k >= len(wall) or abs(k * dt - args.discard) > 1.0e-9:
        parser.error("discard must end at a window boundary")
    mid = (k + len(wall)) // 2
    groups = [(k, len(wall))]
    if len(wall) - k >= 4:
        groups += [(k, mid), (mid, len(wall))]
    for start, end in groups:
        print(f"T=({dt * start:g},{dt * end:g}] windows={end - start}")
        report(wall[start:end], prof[start:end], ref)
