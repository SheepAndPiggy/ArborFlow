"""Optional offline reference only. Use OpenFOAM Foundation 13, H=Ub=1.

The production solver and its tests do not use OpenFOAM. This separate
fitted-wall calculation fixes the mass flow with an OpenFOAM constraint.
"""
import argparse
import math
from pathlib import Path
import re
import subprocess

import numpy as np


# Standard periodic-hill coordinates in mm, divided by the crest height.
def height(x):
    pieces = [
        (9, 28, 0, 0.006775070969851, -0.0021245277758),
        (14, 25.07355893131, 0.9754803562315, -0.1016116352781, 0.001889794677828),
        (20, 25.79601052357, 0.8206693007457, -0.09055370274339, 0.001626510569859),
        (30, 40.46435022819, -1.379581654948, 0.01945884504128, -0.000207031893219),
        (40, 17.92461334664, 0.8743920332081, -0.05567361123058, 0.0006277731764683),
        (54, 56.39011190988, -2.010520359035, 0.01644919857549, 0.00002674976141766),
    ]
    s = 28*min(x, 9-x)
    for right, a, b, c, d in pieces:
        if s <= right:
            return max(0., min(1., (a+s*(b+s*(c+s*d)))/28))
    return 0.


def solve(case, scale, patch):
    nx, ny = 96*scale, 40*scale
    dt = {1: .025, 2: .0125, 4: .0025, 6: .001}[scale]
    case.mkdir()
    for name in ("0", "constant", "system"):
        (case/name).mkdir()

    def emit(path, text, kind="dictionary"):
        file = case/path
        header = f"FoamFile\n{{\n    format ascii;\n    class {kind};\n    object {file.name};\n}}\n"
        file.write_text(header+text+"\n")

    def run(command):
        with (case/("log."+command)).open("w") as output:
            subprocess.run([command], cwd=case, check=True, stdout=output, stderr=subprocess.STDOUT)

    emit('system/controlDict',f"""solver incompressibleFluid;
startFrom startTime; startTime 0; stopAt endTime; endTime 144; deltaT {dt};
writeControl timeStep; writeInterval {round(36/dt)}; writeFormat ascii; writePrecision 15;
writeCompression off; timeFormat general; timePrecision 10; runTimeModifiable false;""")
    emit('system/blockMeshDict',"""scale 1;
vertices ((0 0 0)(9 0 0)(9 1 0)(0 1 0)(0 0 .1)(9 0 .1)(9 1 .1)(0 1 .1));
blocks (hex (0 1 2 3 4 5 6 7) (%d %d 1) simpleGrading (1 1 1));
edges ();
boundary
(
 lower {type wall; faces ((0 1 5 4));}
 upper {type wall; faces ((2 3 7 6));}
 left {type cyclic; neighbourPatch right; faces ((0 4 7 3));}
 right {type cyclic; neighbourPatch left; faces ((1 2 6 5));}
 frontAndBack {type empty; faces ((0 3 2 1)(4 5 6 7));}
);
mergePatchPairs ();""" % (nx, ny))
    emit('system/fvSchemes',"""ddtSchemes {default Euler;}
gradSchemes {default Gauss linear;}
divSchemes {default none; div(phi,U) bounded Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear;}
laplacianSchemes {default Gauss linear corrected;}
snGradSchemes {default corrected;}
interpolationSchemes {default linear;}
wallDist {method meshWave;}""")
    emit('system/fvSolution',"""solvers {
p {solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0.04;}
U {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.04;}
pFinal { $p; tolerance 1e-8; relTol 0; }
UFinal { $U; tolerance 1e-10; relTol 0; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }""")
    emit('system/functions','shear {type wallShearStress; libs ("libfieldFunctionObjects.so"); executeControl writeTime; writeControl writeTime;}')
    emit('constant/physicalProperties','viscosityModel constant; nu [0 2 -1 0 0 0 0] 0.01;')
    emit('constant/momentumTransport','simulationType laminar;')
    # Integral of the streamwise velocity over the full periodic domain
    # equals the throat rate times the period in a solenoidal steady flow.
    mean_height = sum(3.036-height(9*i/nx) for i in range(nx))/nx
    speed = 2.036/mean_height
    ctrl = ("patchMeanVelocityForce; patch left; Ubar (1 0 0);" if patch else
            f"meanVelocityForce; Ubar ({speed:.16g} 0 0);")
    emit("system/fvConstraints", f"driver {{type {ctrl} cellZone all; relaxation 0.5; }}")
    for name, initial, dims, wall, kind in [
        ("U", f"({speed} 0 0)", "0 1 -1 0 0 0 0", "noSlip", "Vector"),
        ("p", "0", "0 2 -2 0 0 0 0", "zeroGradient", "Scalar"),
    ]:
        emit("0/"+name, f"""dimensions [{dims}];
internalField uniform {initial};
boundaryField {{
 lower {{type {wall};}} upper {{type {wall};}}
 left {{type cyclic;}} right {{type cyclic;}} frontAndBack {{type empty;}}
}}""", "vol"+kind+"Field")
    run("blockMesh")

    def map_point(m):
        x, eta, z = map(float, m.groups())
        v = (1+math.tanh(1.35*(2*eta-1))/math.tanh(1.35))*.5
        y = height(x)*(1-v)+3.036*v
        return f"({x:.15g} {y:.15g} {z:.15g})"

    points = case/"constant/polyMesh/points"
    new, count = re.subn(r"^\((\S+) (\S+) (\S+)\)$", map_point, points.read_text(), flags=re.M)
    if count != 2*(nx+1)*(ny+1):
        raise ValueError("unexpected blockMesh points")
    points.write_text(new)
    run("checkMesh")
    if "Mesh OK." not in (case/"log.checkMesh").read_text():
        raise ValueError("invalid fitted reference mesh")
    run("foamRun")
    for t in (36, 72, 108, 144):
        export(case, nx, ny, t)


def field(path, group):
    raw = re.split(r"\b"+group+r"\b", path.read_text(), 1)[1]
    m = re.search(r"nonuniform List<\w+>\s+(\d+)\s*\(\s*\n(.+?)\n\)", raw, re.S)
    data = np.fromstring(m.group(2).replace("(", " ").replace(")", " "), sep=" ")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"nonfinite values in {path}")
    return data.reshape(int(m.group(1)), -1).squeeze()


def export(case, nx, ny, t):
    folder = case/str(t)
    if not folder.is_dir():
        # OpenFOAM may raise write precision during long integrations,
        # e.g. write 108.0000000002 instead of the requested time 108.
        matches = []
        for candidate in case.iterdir():
            if not candidate.is_dir():
                continue
            try:
                time = float(candidate.name)
            except ValueError:
                continue
            if math.isclose(time, t, rel_tol=0., abs_tol=1.e-8):
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f"expected one reference time near {t}, found {matches}")
        folder = matches[0]
    # blockMesh uses x-fastest numbering for this single hex block.
    # The bottom pressure has zeroGradient and takes the owner value.
    p = field(folder/"p", "internalField").reshape(ny, nx)[0]
    wall = field(folder/"wallShearStress", "lower").reshape(nx, 3)
    flux = field(folder/"phi", "left").reshape(ny)
    x = np.linspace(0., 9., nx+1)
    y = np.array([height(v) for v in x])
    dy, dx = np.diff(y), 9/nx
    # OpenFOAM reports wall-on-fluid traction. Positive Cf here is the
    # fluid-on-wall force in the increasing-x tangent direction.
    cf = -2*(dx*wall[:, 0]+dy*wall[:, 1])/np.hypot(dx, dy)
    cp = 2*(p-.5*(p[0]+p[-1]))
    samples = np.c_[.5*(x[:-1]+x[1:]), .5*(y[:-1]+y[1:]), cp, cf, p]
    np.savetxt(case/f"{t}.csv", samples, delimiter=",", header="x,y,cp,cf,p", comments="")
    print(f"t={t} crest_bulk={-flux.sum()/.2036:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="new, non-existing result directory")
    parser.add_argument("--scale", type=int, choices=(1, 2, 4, 6), default=2)
    parser.add_argument("--patch", action="store_true", help="control the crest patch instead of the volume")
    args = parser.parse_args()
    solve(args.case, args.scale, args.patch)
