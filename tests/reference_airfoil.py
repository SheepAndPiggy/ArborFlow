"""Offline verification with OpenFOAM Foundation 13, Re_c=1000.

The fitted C-grid covers [-1.5,2.5] x [-2,2] chord lengths. Its
streamwise and transverse end faces are periodic. Each wake node
and each upstream node on the axis belongs to both halves of the mesh.
Run in an environment with checkMesh and foamRun on PATH.
"""

import argparse
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np


# Closed NACA 0012 section used by the NASA Turbulence Modeling Resource.
# Work in t=sqrt(x) to retain a regular tangent at the nose.
def ordinate(t):
    a, b, c, d, e = 0.298222773, -0.127125232, -0.357907906, 0.291984971, -0.105174606
    f = 0.594689181
    x = t * t
    y = f * (a * t + x * (b + x * (c + x * (d + e * x))))
    dy = f * (a + t * (2 * b + x * (4 * c + x * (6 * d + 8 * e * x))))
    return y, dy


def grid(scale, tip=1.0):
    nr = 32 * scale
    nu = 104 * scale
    nw = 48 * scale
    # Map the nose orthogonally to an evenly spaced inflow plane.
    s = np.linspace(0.0, 1.0, nr + 1)
    lo = s * 0
    hi = lo + 0.28
    for _ in range(60):
        t = 0.5 * (lo + hi)
        y, dy = ordinate(t)
        wall_y = y + (1.5 + t * t) * 2 * t / dy
        lo = np.where(wall_y < 2 * s, t, lo)
        hi = np.where(wall_y < 2 * s, hi, t)
    w = np.linspace(0.0, 1.0, nu + 1)
    # Stretch angles near the join to the normal projection.
    theta0 = 2 * np.arcsin(lo[-1])
    theta = theta0 + (np.pi - 0.065 - theta0) * (w - 0.78 * w * (1 - w) ** 6)
    side = np.sin(0.5 * theta) / np.sin(0.5 * theta[-1])
    side = (side - side[0]) / (side[-1] - side[0]) * (1 - lo[-1]) + lo[-1]
    t = np.r_[lo, side[1:]]
    x = t * t
    y, dy = ordinate(t)
    y[0] = y[-1] = 0.0
    upper = x[nr + 1 :] - (2 - y[nr + 1 :]) * dy[nr + 1 :] / (2 * t[nr + 1 :])
    upper -= (upper[-1] - 1.0) * ((x[nr + 1 :] - x[nr]) / (1 - x[nr])) ** 2
    # Open up the nearly singular outer spacing above the cusp.
    upper -= 0.18 * w[1:] ** 4 * (1 - w[1:])
    outer_x = np.r_[np.full(s.shape, -1.5), upper]
    outer_y = np.r_[2 * s, np.full(upper.shape, 2.0)]
    # Wall-normal grading. Keep the first cell finite at every scale.
    d = (s * (0.009 + s * (0.10 + 0.891 * s)))[:, None]
    X = x + (outer_x - x) * d
    Y = y + (outer_y - y) * d
    # Wake, with the y spacing relaxed back to the periodic inlet.
    u = np.linspace(0.0, 1.0, nw + 1)[1:]
    u = np.expm1(4.9 * u) / np.expm1(4.9)
    g = u * u * (3 - 2 * u)
    X = np.c_[X, 1.0 + 1.5 * u + 0.22 * d * u**0.5 * (1 - u)]
    Y = np.c_[Y, 2 * (d + (s[:, None] - d) * g)]
    if tip < 1:
        # Grade both coordinates near the corner. Map the points
        # on the wing to the analytic section at their new abscissa.
        u = np.minimum(np.hypot(X - 1.0, Y) / 0.06, 1.0)
        r = tip + (1 - tip) * u * u * (3.0 - 2.0 * u)
        q = 1.0 + (X - 1.0) * r
        j = (u < 1.0) & (X < 1.0)
        z = Y * r
        z[j] += ordinate(np.sqrt(q[j]))[0] - r[j] * ordinate(np.sqrt(X[j]))[0]
        Y = np.where(u < 1.0, z, Y)
        X = np.where(u < 1.0, q, X)
    return X, Y


def write_mesh(case, scale, tip):
    X, Y = grid(scale, tip)
    nr, ns = [n - 1 for n in X.shape]
    nt = ns - 48 * scale
    # Shared nodes on the centreline, disjoint paths on the wall.
    pts = []
    ids = {}

    def node(x, y):
        key = (x, y)
        if key not in ids:
            ids[key] = len(pts)
            pts.append((x, y))
        return ids[key]

    conn = []
    for side in (1, -1):
        ind = np.array([node(x, side * y) for x, y in zip(X.ravel(), Y.ravel())]).reshape(X.shape)
        for j in range(nr):
            for i in range(ns):
                a, b, c, d = ind[j, i], ind[j, i + 1], ind[j + 1, i + 1], ind[j + 1, i]
                conn.append((a, b, c, d) if side > 0 else (b, a, d, c))
    # One spanwise layer of hexes, front and back faces are empty.
    N = len(pts)
    internal = []
    edges = {}
    patches = defaultdict(list)
    for k, c in enumerate(conn):
        patches["sides"].append((k, c[::-1]))
        patches["sides"].append((k, tuple(j + N for j in c)))
        for a, b in zip(c, (*c[1:], c[0])):
            if (b, a) in edges:
                owner = edges.pop((b, a))
                internal.append((owner, k, (b, a, a + N, b + N)))
            else:
                assert (a, b) not in edges
                edges[(a, b)] = k
    for (a, b), k in edges.items():
        (x, y), (u, v) = pts[a], pts[b]
        if x == u == -1.5:
            name = "left"
        elif x == u == 2.5:
            name = "right"
        elif abs(y - 2.0) + abs(v - 2.0) < 1e-12:
            name = "top"
        elif abs(y + 2.0) + abs(v + 2.0) < 1e-12:
            name = "bottom"
        elif k < nt:
            name = "upper"
        elif ns * nr <= k < ns * nr + nt:
            name = "lower"
        else:
            raise RuntimeError((k, x, y, u, v))
        patches[name].append((k, (a, b, b + N, a + N)))
    assert len(patches["upper"]) == len(patches["lower"]) == nt
    cells = np.array(conn)
    # For the straight periodic boundaries the adjacent cell widths
    # determine interpolation to x = -1.5, also used for the pressure gauge.
    centers = np.array(pts)[cells].mean(1)

    def centroid(item, d):
        return sum(pts[a % N][d] for a in item[1]) * 0.25

    for name in ("left", "right", "top", "bottom"):
        patches[name].sort(key=lambda e: centroid(e, int(name in ("left", "right"))))
    internal.sort()
    owner = [k for k, _, _ in internal]
    neighbour = [k for _, k, _ in internal]
    faces = [f for _, _, f in internal]
    meta = []
    pairs = dict(left="right", right="left", top="bottom", bottom="top")
    for name in ("upper", "lower", *pairs, "sides"):
        pp = patches[name]
        kind = "empty" if name == "sides" else "wall"
        if name in pairs:
            kind = "cyclic; neighbourPatch " + pairs[name]
        meta.append(f"{name} {{ type {kind}; nFaces {len(pp)}; startFace {len(faces)}; }}")
        for k, f in pp:
            owner.append(k)
            # Cyclic faces begin at corresponding corners and wind oppositely.
            faces.append(f[1:] + f[:1] if name in ("right", "bottom") else f)

    def save(name, kind, items):
        path = case / "constant/polyMesh" / name
        with path.open("w") as f:
            f.write(
                f"FoamFile\n{{\n format ascii;\n class {kind};\n object {name};\n}}\n{len(items)}\n(\n"
            )
            for item in items:
                print(item, file=f)
            print(")", file=f)

    save("points", "vectorField", [f"({x:.16g} {y:.16g} {z})" for z in (0.0, 0.05) for x, y in pts])
    save("faces", "faceList", ["4(" + " ".join(map(str, f)) + ")" for f in faces])
    save("owner", "labelList", owner)
    save("neighbour", "labelList", neighbour)
    save("boundary", "polyBoundaryMesh", meta)
    for name in ("upper", "lower"):
        info = np.array([[k, *pts[a], *pts[b]] for k, (a, b, *_) in patches[name]])
        np.savetxt(case / (name + ".dat"), info)
    left = np.array([k for k, f in patches["left"]])
    right = np.array([k for k, f in patches["right"]])
    d0 = centers[left, 0] + 1.5
    d1 = 2.5 - centers[right, 0]
    np.savetxt(case / "ref.dat", np.c_[left, right, d1 / (d1 + d0)])
    print("cells", len(conn), "wall faces per side", nt, "first thickness", Y[1, nt], flush=True)


def setup(case, scale, dt, angle, tip=1.0):
    end = 2.0
    case.mkdir()
    for name in ("0", "constant", "constant/polyMesh", "system"):
        (case / name).mkdir()
    write_mesh(case, scale, tip)

    def emit(path, text, kind="dictionary"):
        file = case / path
        header = f"FoamFile\n{{\n format ascii;\n class {kind};\n object {file.name};\n}}\n"
        file.write_text(header + text + "\n")

    emit(
        "system/controlDict",
        f"""solver incompressibleFluid;
startFrom startTime; startTime 0; stopAt endTime; endTime {end}; deltaT {dt};
writeControl timeStep; writeInterval {round(0.25 / dt)}; writeFormat ascii; writePrecision 15;
writeCompression off; timeFormat general; timePrecision 10; runTimeModifiable false;""",
    )
    emit(
        "system/fvSchemes",
        """ddtSchemes {default backward;}
gradSchemes {default Gauss linear;}
divSchemes {default none; div(phi,U) bounded Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear;}
laplacianSchemes {default Gauss linear corrected;}
snGradSchemes {default corrected;}
interpolationSchemes {default linear;}
wallDist {method meshWave;}""",
    )
    emit(
        "system/fvSolution",
        """solvers {
p {solver GAMG; smoother GaussSeidel; tolerance 1e-11; relTol 0.05;}
U {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-11; relTol 0.04;}
pFinal { $p; tolerance 1e-8; relTol 0; }
UFinal { $U; tolerance 1e-9; relTol 0; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 200; pRefValue 0; }""",
    )
    emit(
        "system/functions",
        'shear {type wallShearStress; libs ("libfieldFunctionObjects.so"); executeControl writeTime; writeControl writeTime;}',
    )
    emit("constant/physicalProperties", "viscosityModel constant; nu [0 2 -1 0 0 0 0] 0.001;")
    emit("constant/momentumTransport", "simulationType laminar;")
    a = np.deg2rad(angle)
    for name, initial, dims, wall, kind in [
        ("U", f"({np.cos(a):.16g} {np.sin(a):.16g} 0)", "0 1 -1 0 0 0 0", "noSlip", "Vector"),
        ("p", "0", "0 2 -2 0 0 0 0", "zeroGradient", "Scalar"),
    ]:
        emit(
            "0/" + name,
            f"""dimensions [{dims}];
internalField uniform {initial};
boundaryField {{
 lower {{type {wall};}} upper {{type {wall};}}
 left {{type cyclic;}} right {{type cyclic;}} top {{type cyclic;}} bottom {{type cyclic;}} sides {{type empty;}}
}}""",
            "vol" + kind + "Field",
        )
    run(case, "checkMesh")
    if "Mesh OK." not in (case / "log.checkMesh").read_text():
        raise ValueError("mesh rejected")


def run(case, command):
    with (case / ("log." + command)).open("w") as f:
        subprocess.run([command], cwd=case, check=True, stdout=f, stderr=subprocess.STDOUT)


def field(path, group):
    raw = re.split(r"\b" + group + r"\b", path.read_text(), 1)[1]
    m = re.search(r"nonuniform List<\w+>\s+(\d+)\s*\(\s*\n(.+?)\n\)", raw, re.S)
    data = np.fromstring(m.group(2).replace("(", " ").replace(")", " "), sep=" ")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"nonfinite values in {path}")
    return data.reshape(int(m.group(1)), -1).squeeze()


def profile(case, t):
    folder = case / f"{t:g}"
    p = field(folder / "p", "internalField")
    l, r, w = np.loadtxt(case / "ref.dat").T
    # Corresponding y stations are uniformly spaced over the left plane.
    ref = np.mean(w * p[l.astype(int)] + (1.0 - w) * p[r.astype(int)])
    curves = []
    for sign, side in ((1, "upper"), (-1, "lower")):
        k, x1, y1, x2, y2 = np.loadtxt(case / (side + ".dat")).T
        dx = sign * (x2 - x1)
        dy = sign * (y2 - y1)
        ds = np.hypot(dx, dy)
        assert np.all(dx > 0)
        # Fluid-on-wall, both tangents point from nose to tail.
        shear = field(folder / "wallShearStress", side)
        cf = -2.0 * (shear[:, 0] * dx + shear[:, 1] * dy) / ds
        cp = 2.0 * (p[k.astype(int)] - ref)
        curves.append(
            np.c_[
                t * np.ones(len(k)),
                sign * np.ones(len(k)),
                (x1 + x2) * 0.5,
                (y1 + y2) * 0.5,
                cp,
                cf,
                dx,
                dy,
            ]
        )
    return np.concatenate(curves)


def dump(case, tmax=2.0):
    hist = []
    for j in range(1, round(4 * tmax) + 1):
        t = j / 4
        vals = profile(case, t)
        hist.append(vals)
        _, side, x, y, p, s, dx, dy = vals.T
        fx = (side * p * dy + s * dx).sum()
        fy = (-side * p * dx + s * dy).sum()
        print(f"t={t:g} cx={fx:.8g} cy={fy:.8g} min_cp={min(p):.7g} cf=[{min(s):.6g},{max(s):.6g}]")
    np.savetxt(
        case / "profile.csv",
        np.concatenate(hist),
        delimiter=",",
        header="t,side,x,y,cp,cf,dx,dy",
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="new output directory")
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument(
        "--angle", type=float, default=6.0, help="incident velocity angle in degrees"
    )
    parser.add_argument("--half-step", action="store_true")
    parser.add_argument(
        "--tip-scale",
        type=float,
        choices=(1.0, 0.5, 0.25, 0.125),
        default=1.0,
        help="extra radial grading at the tip, with a smaller fixed time step",
    )
    args = parser.parse_args()
    if not np.isfinite(args.angle):
        parser.error("angle must be finite")
    if args.tip_scale == 1.0:
        dt = 0.001 / args.scale
    else:
        # Restrict both Courant and diffusion numbers during the
        # impulsive start as the smallest dimension is reduced.
        spacing = args.tip_scale / args.scale
        dt = 0.0005 * spacing * min(1.0, 8 * spacing)
    if args.half_step:
        dt *= 0.5
    setup(args.case, args.scale, dt, args.angle, args.tip_scale)
    run(args.case, "foamRun")
    dump(args.case)
