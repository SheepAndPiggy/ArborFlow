"""Measure pressure and signed skin friction on the generated NACA 0012.

Use the motion and units of the README finite-wing case. The pressure
reference is a volume probe, not an imposed far-field condition.
"""
import argparse
import csv
from pathlib import Path

import torch
from arborflow import FlowEnv


def measure(folder, output, roots, level, steps):
    def array(data):
        return torch.tensor(data, dtype=torch.float64, device="cuda")

    # pitch3d.py builds 128 perimeter segments on each of 16 span
    # intervals. Choose the first triangle on strip 8 at mid-segment
    # and z=0.505, and order both sides from leading to trailing edge.
    faces = torch.arange(128, dtype=torch.float64, device="cuda")
    index = torch.cat((faces[:64].flip(0), faces[64:]))
    ones = torch.ones_like(index)
    sites = torch.stack((2*(8*128+index), .25*ones, .25*ones, ones), dim=1)
    ref = array([0, .5*.25**2, 0])
    command = array([0])
    with FlowEnv(array([[.12,.5,.5]]), surface=folder/"wing.vtu", roots=roots, level=level,
                 layers=3, pivot=(.45,.5,.5), speed=0., heave=.005, spin=.8, stretch=.04,
                 background=.25, nu=.0000625, dt=.25/steps, steps_per_action=steps//25) as env:
        start = env.sample_surface(sites)
        s = ((start[:,7]-.35)/.4).contiguous()
        if not (torch.all(start[:,11] == 1) and torch.all((start[:,9]-.505).abs() < 1.e-12)
                and torch.all(s[:64].diff() > 0) and torch.all(s[64:].diff() > 0)
                and torch.all(start[:64,5] > 0) and torch.all(start[64:,5] < 0)):
            raise ValueError("expected the original pitch3d.py surface and complete probe support")

        snapshots = []
        for i in range(25):
            obs = env.step(command)
            if i < 19:
                continue
            ref[0], ref[2] = obs[0,3], obs[0,4]
            wall = env.sample_surface(sites)
            coeff = [env.section(wall[j:j+64], s[j:j+64], ref) for j in (0,64)]
            snapshots.append(torch.cat(coeff))

        # Six equally spaced endpoints of five intervals, t=.20 to .25.
        values = torch.stack(snapshots)
        mean = (values[1:-1].sum(0)+.5*(values[0]+values[-1]))/5
        mean[:,2:] = values[:,:,2:].amin(0)
        mean[:,:2] *= mean[:,2:]
        zeros = torch.cat([env.friction_zeros(mean[j:j+64], s[j:j+64]) for j in (0,64)])
        report = env.report()
        if not report["finite"] or report["failures"] or report["flux_divergence"] > 1.e-7:
            raise ArithmeticError(report)
        data = torch.cat((s[:,None], mean, zeros, values[-1,:,:2]), dim=1).cpu().tolist()
        print(report)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["side", "x_c", "cp", "cf", "cp_valid", "cf_valid",
                         "zero_x_c", "slope", "kind", "regular", "last_cp", "last_cf"])
        for i, row in enumerate(data):
            writer.writerow(["upper" if i<64 else "lower", *row])
    print("valid pressure and shear pairs", sum(row[3]*row[4] for row in data),
          "falling/rising crossings", [sum(row[7]==k for row in data) for k in (-1,1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="output of examples/wing.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--roots", type=int, default=8)
    parser.add_argument("--level", type=int, default=5)
    parser.add_argument("--steps", type=int, default=625)
    args = parser.parse_args()
    if args.steps < 625 or args.steps % 625:
        parser.error("steps must be a positive multiple of 625")
    measure(args.folder, args.output, args.roots, args.level, args.steps)
