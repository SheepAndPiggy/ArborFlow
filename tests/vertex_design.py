"""Check material shape directions on the bundled wing or bending sheet.

Supply the directory made by the example geometry generator. This test
reads only ASCII coordinates from the VTU. Shape operations and reductions
use the same array backend as the solver interface.
"""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from arborflow import FlowEnv


def check(args, xp, array):
    sheet = args.case == "sheet"
    bending = args.case != "rigid"
    file = args.geometry / ("sheet.vtu" if sheet else "wing.vtu")
    xyz = ET.parse(file).find(".//Points/DataArray").text
    points = array([float(z) for z in xyz.split()]).reshape(-1, 3)
    x, y, z = points.T
    vec = xp.zeros_like(points)
    probes = array([[0.54, 0.608, 0.578], [0.808, 0.528, 0.516]])
    cfg = {
        "roots": 8,
        "level": 4,
        "layers": 2,
        "dt": 0.0004,
        "steps_per_action": 4,
        "pivot": (0.45, 0.5, 0.5),
        "speed": 0.0,
        "heave": 0.005,
        "spin": 0.8,
        "stretch": 0.04,
        "background": 0.25,
        "drive": 0.01,
        "surface": file,
        "smooth_upwind": True,
        "smooth_solid": args.smooth_solid,
        "nu": 0.0000625,
    }
    if bending:
        cfg.update(bend_mode=args.geometry / ("sheet.disp" if sheet else "bend.disp"), bend=0.85)
    if sheet:
        cfg.update(
            pivot=(0.475, 0.49375, 0.5),
            speed=1.2,
            heave=0.013,
            spin=0.83,
            stretch=0.0,
            level=3,
            layers=3,
            membrane=True,
            membrane_moment=True,
            commuting_transfer=True,
            probe_gap=2.5,
        )
        vec[:, 0] = 0.05 * (x - 0.475)
        vec[:, 1] = 0.012 * (x - 0.475)
        sites = array([[i, 0.25, 0.4, s] for i in (0, 1, 7, 19) for s in (1, -1)])
    else:
        # Modify camber and thickness. Let the rigid example change
        # the span as well. The cap-centre vertices move with the wing.
        u, s = (x - 0.35) / 0.4, (z - 0.5) / 0.16
        if args.aligned:
            vec[:, 0] = 0.008 * u * (1 - u) * (1.0 + 0.2 * s)
        else:
            vec[:, 0] = 0.008 * (u - 0.25) * (1.0 + 0.2 * s)
        vec[:, 1] = 0.064 * u * (1 - u) * (1.0 - 0.45 * s * s) + 0.25 * (y - 0.5) * (1 - u)
        if not bending:
            vec[:, 2] = 0.019 * s
        panels = (0, 1, 7, 19, 36, 59, 80, 94, 110, 863, 2027, 3960)
        sites = array([[i, 0.25, 0.4, 1] for i in panels])

    if args.smooth_solid:
        for kind in ({}, {"surface": file, "membrane": True}):
            try:
                with FlowEnv(probes, smooth_solid=True, **kind):
                    raise AssertionError("invalid smooth-solid geometry accepted")
            except ValueError as exc:
                assert "smooth_solid" in str(exc)

    for wrong in (
        {"vertex_offset": vec[:, :2]},
        {"vertex_direction": vec},
        {"vertex_offset": vec[:-1]},
    ):
        try:
            with FlowEnv(probes, **cfg, **wrong):
                raise AssertionError("invalid vertex data accepted")
        except (ValueError, RuntimeError) as exc:
            assert "vertex" in str(exc) or "contiguous" in str(exc)

    def run(p, ad=False):
        offset = p * vec
        direction = 1.0 * vec if ad else None
        with FlowEnv(
            probes, **cfg, directional=ad, vertex_offset=offset, vertex_direction=direction
        ) as env:
            # The environment must own its design after construction.
            offset[...] = 1.0
            if ad:
                direction[...] = -50.0
            signal = [0.023, 0.17] if bending else [0.023]
            action = array(
                [[v, 0.0] for v in signal] if ad and bending else [signal[0], 0.0] if ad else signal
            )

            def status():
                report = env.report()
                assert not report["failures"] and report["finite"]
                return report["leaves"], report["changes"]

            def observe():
                env.reset()
                env.load()
                stats = [status()]
                data = {
                    k: []
                    for k in (
                        "probe",
                        "load",
                        "pressure",
                        "viscous",
                        "moment",
                        "area",
                        "wall_p",
                        "shear",
                        "normal",
                        "point",
                    )
                }

                def primal(v):
                    return v[..., 0] if ad else v

                for _ in range(args.actions):
                    q = env.step(action)
                    load = env.load()
                    total, _ = env.surface_load()
                    material = env.sample_surface(sites)
                    assert float(primal(total)[11]) == float(primal(load)[4]) == 1.0
                    assert (
                        float(primal(q)[:, 4].min()) == float(primal(material)[:, 11:].min()) == 1.0
                    )
                    stats.append(status())
                    outputs = (
                        q[:, :4],
                        load[:3],
                        total[:3],
                        total[3:6],
                        total[6:9],
                        total[9],
                        material[:, 0],
                        material[:, 1:4],
                        material[:, 4:7],
                        material[:, 7:10],
                    )
                    for trace, output in zip(data.values(), outputs, strict=True):
                        trace.append(output)
                return {k: xp.stack(v) for k, v in data.items()}, stats

            data, stats = observe()
            if ad:
                replay, counts = observe()
                assert counts == stats
                assert max(float(abs(data[k] - replay[k]).max()) for k in data) < 1.0e-8
            return data, stats

    p = 0.0 if args.aligned else 0.115
    exact, counts = run(p, True)
    print(args.case, "vertices", len(vec), "initial, final", counts[0], counts[-1])
    for h in args.increments:
        a, low = run(p - h)
        b, high = run(p + h)
        assert low == high == counts, "mesh counts changed under perturbation"
        errors = {}
        for name, trace in exact.items():
            tangent = trace[..., 1]
            fd = (b[name] - a[name]) / (2 * h)
            errors[name] = float(abs(fd - tangent).max() / abs(tangent).max())
        print("h", h, *(f"{key}={err:.5g}" for key, err in errors.items()), flush=True)
        assert all(err < 1.0e-4 for err in errors.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("torch", "cupy"))
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--case", choices=("rigid", "wing", "sheet"), default="wing")
    parser.add_argument("--smooth-solid", action="store_true")
    parser.add_argument("--aligned", action="store_true", help="keep the original leading and trailing edges")
    parser.add_argument("--actions", type=int, default=4)
    parser.add_argument("--increments", type=float, nargs="+", default=[3.0e-6, 1.0e-6])
    args = parser.parse_args()
    if args.case == "sheet" and (args.aligned or args.smooth_solid):
        parser.error("aligned and smooth-solid are for the closed wing")
    if args.actions < 1 or not all(math.isfinite(v) and v > 0 for v in args.increments):
        parser.error("positive action count and finite difference increments required")
    if args.backend == "torch":
        import torch as xp

        def array(data):
            return xp.tensor(data, device="cuda", dtype=xp.float64)

        context = xp.cuda.stream(xp.cuda.Stream())
    else:
        import cupy as xp

        def array(data):
            return xp.asarray(data, dtype=xp.float64)

        context = xp.cuda.Stream(non_blocking=True)
    with context:
        check(args, xp, array)
