"""Fit camber and thickness to synthetic pressure and shear in closed loop.

Generate the 17-section reference wing with examples/wing.py --flexible.
Each trajectory propagates one direction, including the feedback law.
"""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from arborflow import FlowEnv


def tensor(x):
    return torch.tensor(x, device="cuda", dtype=torch.float64)


def design(file):
    points = ET.parse(file).find(".//Points/DataArray")
    x, y, z = tensor([float(a) for a in points.text.split()]).reshape(-1, 3).T
    if len(x) != 17 * 128 + 2:
        raise ValueError("expected the bundled flexible wing, including its cap centres")
    u = (x - 0.35) / 0.4
    modes = x.new_zeros((2, len(x), 3))
    # Unit changes are 1% chord camber at midspan and 10% thickness.
    modes[0, :, 1] = 0.016 * u * (1 - u) * (1 - 0.4 * ((z - 0.5) / 0.16).square())
    modes[1, :, 1] = 0.1 * (y - 0.5)
    edges = u[:65].flip(0)
    if not (
        (edges.diff() > 0).all() & (u[1:64].flip(0) - u[65:128]).abs().lt(1.0e-12).all()
    ).item():
        raise ValueError("unexpected upper and lower panel ordering")
    return modes, 0.5 * (edges[1:] + edges[:-1]), edges.diff()


def rollout(path, geometry, p, direction=None, held=False, level=4, layouts=None, actions=None):
    modes, s, _ = geometry
    # First triangle of each quad, mid-segment, one quarter of a
    # span interval from the lower station. Order from nose to tip.
    strip = 11 if held else 8
    edges = torch.arange(64, device=p.device)
    faces = 2 * (128 * strip + torch.cat((edges.flip(0), edges + 64)))
    one = torch.ones_like(faces, dtype=p.dtype)
    sites = torch.stack((faces, 0.25 * one, 0.25 * one, one), dim=1)
    dual = direction is not None
    ref = tensor([0.0, 0.5 * 0.25**2, 1.0])  # pressure gauge cancels in the difference
    if dual:
        ref = torch.stack((ref, torch.zeros_like(ref)), dim=1)
    bend = tensor([0.17, 0.0])
    values, good = [], []
    sign = -1 if held else 1
    with FlowEnv(
        tensor([[0.54, 0.608, 0.578]]),
        surface=path / "wing.vtu",
        bend_mode=path / "bend.disp",
        bend=0.85,
        directional=dual,
        smooth_upwind=True,
        smooth_solid=True,
        vertex_offset=p[0] * modes[0] + p[1] * modes[1],
        vertex_direction=direction,
        pivot=(0.45, 0.5, 0.5),
        speed=0.0,
        heave=sign * 0.005,
        spin=sign * 0.8,
        stretch=0.04,
        layers=2,
        level=level,
        roots=8,
        background=0.25,
        drive=0.01,
        nu=0.0000625,
        dt=0.0004,
        steps_per_action=4 if layouts is None else 1,
    ) as env:
        q = env.observe()
        if layouts is not None:
            layouts.append(env.leaf_layout())
        if actions is None:
            actions = 8 if held else 6
        for _ in range(actions):
            y = q[0, 1]
            z = torch.tanh((y[0] if dual else y) / 0.04)
            if dual:
                # Include the dependence of the spin command on the shape.
                spin = torch.stack((0.04 * z, (1 - z.square()) * y[1]))
                action = torch.stack((spin, bend))
            else:
                action = torch.stack((0.04 * z, bend[0]))
            good.append((q[0, 4, 0] if dual else q[0, 4]) == 1)
            if layouts is None:
                q = env.step(action)
            else:
                # Same command and duration, recording the tree after
                # every substep, not only at the next observation.
                for _ in range(4):
                    q = env.step(action)
                    layouts.append(env.leaf_layout())
            traces = env.sample_surface(sites)
            top, bottom = (env.section(a, s, ref) for a in traces.chunk(2))
            for row in (top, bottom):
                good.append(((row[:, 2:, 0] if dual else row[:, 2:]) == 1).all())
            values.append(torch.stack((top[:, 0] - bottom[:, 0], top[:, 1], bottom[:, 1]), dim=1))
        info = env.report()
    data = torch.stack(values)
    if not info["finite"] or info["failures"] or info["flux_divergence"] > 1.0e-7:
        raise ArithmeticError(info)
    if not (torch.stack(good).all() & torch.isfinite(data).all()).item():
        raise ArithmeticError("incomplete pressure or shear support")
    return data, (info["leaves"], info["changes"])


def weights(target, dx):
    norm = (dx[:, None] * target.square()).sum((0, 1)).clamp_min(1.0e-24)
    return torch.sqrt(dx[:, None] / norm)


def changed_at(reference, run):
    # A different length already identifies a change. Compare all
    # equal-length lists on device and download one flag per frame.
    same = [
        (a == b).all() if a.shape == b.shape else a.new_zeros((), dtype=torch.bool)
        for a, b in zip(reference, run, strict=True)
    ]
    flags = torch.stack(same).tolist()
    return flags.index(False) if False in flags else len(flags)


def verify(forward, p, slopes, reference):
    for j, e in enumerate(torch.eye(2, device=p.device, dtype=p.dtype)):
        verified = 0
        for h in (1.0e-5, 3.0e-6, 1.0e-6):
            a, b = [], []
            plus, _ = forward(p + h * e, layouts=a)
            minus, _ = forward(p - h * e, layouts=b)
            first = min(changed_at(reference, a), changed_at(reference, b))
            diff = (plus - minus) / (2 * h)
            ad = slopes[..., j]
            error = (ad - diff).abs().amax((0, 1)) / ad.abs().amax((0, 1))
            if first != len(reference):
                print(
                    f"direction={j} h={h:g} grid_change_step={first} cross_event={error.tolist()}"
                )
                continue
            print(f"direction={j} h={h:g} relative_errors={error.tolist()}")
            if not (error < 1.0e-4).all().item():
                raise ArithmeticError("shape trajectory derivative check failed")
            verified += 1
        if verified < 2:
            raise ArithmeticError("need at least two perturbations with identical mesh histories")


def fit(forward, modes, dx, target, check):
    factor = weights(target, dx)

    def cost(field):
        return 0.5 * ((field - target) * factor).square().sum()

    identity = torch.eye(2, device=target.device, dtype=target.dtype)
    scales = tensor([0.0, 1.0, 0.5, 0.25])
    p = target.new_zeros(2)
    for it in range(5):
        if check and it == 0:
            first, second = [], []
            a, grid = forward(p, modes[0], layouts=first)
            b, other = forward(p, modes[1], layouts=second)
            if changed_at(first, second) != len(first):
                raise ArithmeticError("different grids for the same nominal design")
        else:
            a, grid = forward(p, modes[0])
            b, other = forward(p, modes[1])
        val = a[..., 0]
        if grid != other or not torch.allclose(val, b[..., 0], rtol=1.0e-9, atol=1.0e-10):
            raise ArithmeticError("inconsistent primal traces across shape directions")
        slopes = torch.stack((a[..., 1], b[..., 1]), dim=-1)
        if check and it == 0:
            verify(forward, p, slopes, first)

        r = ((val - target) * factor).flatten()
        jac = (slopes * factor[..., None]).reshape(-1, 2)
        normal = jac.T @ jac
        g = jac.T @ r
        # Two-parameter damped Gauss-Newton step without a host-side solve.
        m = normal + 1.0e-4 * normal.trace().clamp_min(1.0e-20) * identity
        d = torch.stack((m[0, 1] * g[1] - m[1, 1] * g[0], m[1, 0] * g[0] - m[0, 0] * g[1]))
        d = d / (m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
        d = d / (torch.linalg.vector_norm(d) / 0.22).clamp_min(1)
        # Re-evaluate the physical trajectory at each trial point. Never
        # accept a step based on a linearization through a discrete event.
        points = (p + scales[:, None] * d).clamp(-0.5, 0.5)
        loss = torch.stack([cost(val)] + [cost(forward(pt)[0]) for pt in points[1:]])
        p = torch.index_select(points, 0, loss.argmin().reshape(1))[0]
        print(
            f"update={it + 1} loss={loss.min().item():.9g} design={p.tolist()} linearization_grid={grid}",
            flush=True,
        )
    return p


def run(path, noise, check, fit_level, validation_level):
    geometry = design(path / "wing.vtu")
    modes, _, dx = geometry

    def forward(p, direction=None, layouts=None):
        return rollout(path, geometry, p, direction, level=fit_level, layouts=layouts)

    truth = tensor([0.32, -0.18])
    clean, _ = forward(truth)
    target = clean
    if noise:
        rng = torch.Generator(device=clean.device).manual_seed(41)
        white = torch.randn(clean.shape, generator=rng, device=clean.device, dtype=clean.dtype)
        rms = (dx[:, None] * clean.square()).sum(1).mean(0).sqrt()
        target = clean + noise * rms * white
    p = fit(forward, modes, dx, target, check)
    print("target", truth.tolist(), "recovered", p.tolist())
    for held in (False, True):
        level = validation_level if held else fit_level
        aim = rollout(path, geometry, truth, held=True, level=level)[0] if held else clean
        for stage, shape in (("initial", torch.zeros_like(p)), ("recovered", p)):
            actual, mesh = rollout(path, geometry, shape, held=held, level=level)
            err = ((actual - aim) * weights(aim, dx)).square().sum((0, 1)).sqrt()
            print(f"held={held} level={level} {stage} grid={mesh} relative_errors={err.tolist()}")
    if check and not noise and (truth - p).abs().max().item() > 1.0e-4:
        raise ArithmeticError("clean inverse problem did not recover the two parameters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="input directory made with examples/wing.py --flexible"
    )
    parser.add_argument(
        "--noise", type=float, default=0.0, help="relative RMS of observation noise"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--level", type=int, choices=(4, 5), default=4)
    parser.add_argument("--validation-level", type=int, choices=(4, 5))
    args = parser.parse_args()
    if not math.isfinite(args.noise) or args.noise < 0:
        parser.error("noise must be finite and nonnegative")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(
            args.path,
            args.noise,
            args.check,
            args.level,
            args.validation_level or args.level,
        )
