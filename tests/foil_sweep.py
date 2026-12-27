"""Reproduce the free-edge pressure/flux checks in docs/three/foil.md."""
import argparse
import csv
import math
from pathlib import Path
import subprocess


# Roots, level, chord, orientation, phase, shape, map exponent.
controls = [
    (8, 5, .25, .33, .125, .09, 2),
    (8, 6, .25, .33, .125, .09, 2),
    (8, 6, .125, .33, .125, .09, 2),
    (8, 5, .25, .33, .125, .12, 1.93),
    (8, 6, .25, .33, .125, .12, 1.93),
    (8, 5, .25, 0, .5, .06, 1.90),
    (10, 5, .23, .71, .465, .125, 1.88),
    (8, 6, .1875, -.4, .218, .075, 1.955),
    (8, 6, .15625, .79, .419, .15, 1.97),
    (12, 5, .225, 1.02, .66, .045, 1.995),
    (12, 5, .25, -.58, .02, .11, 2),
]
refinement = [
    (6, 5, .25, -.28, .4, .095, 1.935),
    (12, 6, 1/6, .33, .125, .09, 2),
    (8, 7, .125, .33, .125, .09, 2),
    (12, 6, .25, .33, .125, .09, 2),
    (12, 6, .25, .33, .125, .12, 1.93),
    (10, 6, .175, .47, .76, .08, 1.92),
    (12, 6, .125, 1.25, .23, .06, 1.87),
    (10, 6, .2, .33, .125, .09, 2),
    (16, 5, .25, .33, .125, .09, 2),
]


def run(binary, folder):
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for panels, cases, modes in ((256, controls, range(5)), (512, refinement, (0, 2))):
        for i, config in enumerate(cases):
            for mode in modes:
                profile = folder/f"foil-{panels}-{i:02d}-{mode}.csv"
                cmd = [binary, *map(str, config), str(mode), str(panels), profile]
                row = subprocess.check_output(cmd, text=True).strip()
                values = dict(token.split("=") for token in row.split())
                assert all(math.isfinite(float(v)) for v in values.values())
                assert int(values["bad"]) == 0 and int(values["mode"]) == mode
                results.append(dict(profile=profile.name, roots=config[0], level=config[1], **values))
                print(row, flush=True)
    with (folder/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    guarded = [r for r in results if int(r["mode"]) == 2]
    for before, after in (("jump", "edge"), ("aft", "tail"), ("impulse", "net")):
        target = 1 if after == "net" else 0
        better = sum(abs(float(r[after])-target) < abs(float(r[before])-target) for r in guarded)
        worst = max(abs(float(r[after])-target) for r in guarded)
        print(f"{after} improved={better}/{len(guarded)} worst={worst:.7g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.binary.resolve(), args.output)
