"""Directional derivative and step-size study with the generator's flexible wing."""
import argparse
import csv
from pathlib import Path
import subprocess


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)

    def solve(tag, coefficient, tangent=False):
        path = args.output / f"bend-{tag}.csv"
        cmd = [str(args.executable), "--surface", str(args.wing / "wing.vtu"),
               "--bend-mode", str(args.wing / "bend.disp"),
               "--pivot", ".45", ".5", ".5", "--speed", "0", "--heave", ".005",
               "--spin", ".8", "--stretch", ".04", "--nu", ".0000625", "--background", ".25",
               "--roots", "8", "--level", "5", "--layers", "2", "--dt", ".0004", "--steps", "30",
               "--report-every", "1", "--bend", str(coefficient), "--history", str(path)]
        if args.wall_band:
            cmd.append("--wall-band")
        if args.commuting_transfer:
            cmd.append("--commuting-transfer")
        if tangent:
            cmd += ["--seed", "bend"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 31 and int(rows[-1]["changes"]) > 0
        assert all(int(row["load_valid"]) == 1 for row in rows[1:])
        return rows

    ref = solve("ad", .85, True)
    for h in [1e-4, 3e-5, 1e-5, 3e-6, 1e-6]:
        lo, hi = solve(-h, .85-h), solve(h, .85+h)
        match = all(a[k] == b[k] == c[k] for a, b, c in zip(ref, lo, hi, strict=True)
                    for k in ["step", "leaves", "mortars", "changes"])
        for field in ["energy", "fx", "fy"]:
            ad = [float(a["d_"+field]) for a in ref[1:]]
            fd = [(float(c[field])-float(b[field]))/(2*h) for b, c in zip(lo[1:], hi[1:])]
            norm = (sum((x-y)**2 for x, y in zip(ad, fd))/sum(x*x for x in ad))**.5
            end = abs(fd[-1]/ad[-1]-1)
            mean = abs(sum(fd)/sum(ad)-1)
            print(f"h={h:g} counts={match} field={field} end={end:.8g} mean={mean:.8g} "
                  f"trajectory={norm:.8g}", flush=True)
            # This sweep includes the leading-edge closest-face switch.
            assert match and max(norm, end, mean) < 1e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("wing", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wall-band", action="store_true")
    parser.add_argument("--commuting-transfer", action="store_true")
    main(parser.parse_args())
