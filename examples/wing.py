"""Place the adjacent ArborMesh pitch3d example in the unit periodic box."""
import argparse
import subprocess
import sys
from pathlib import Path
import xml.etree.ElementTree as xml


def place_wing(arbor, output, flexible=False):
    target = output/"reference"
    script = "flexible_wings.py" if flexible else "pitch3d.py"
    cmd = [sys.executable, "-B", str(arbor/"examples"/script), str(target)]
    if flexible:
        cmd.append("--modes")
    subprocess.run(cmd, check=True)
    if flexible:
        lines = (target/"bend.disp").read_text().splitlines()
        with (output/"bend.disp").open("w") as f:
            for row in lines:
                print(*(format(.4*float(x), ".17g") for x in row.split()), file=f)
    data = xml.parse(target/"wing.vtu")
    points = data.find(".//Points/DataArray")
    coords = [float(x) for x in points.text.split()]
    positions = []
    for i in range(0, len(coords), 3):
        x, y, z = coords[i:i+3]
        positions.append((0.35+0.4*x, 0.5+0.4*y, 0.5+0.4*z))
    points.text = "\n"+"\n".join(" ".join(f"{v:.17g}" for v in p) for p in positions)+"\n"
    data.write(output/"wing.vtu", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arbor", type=Path, default=Path(__file__).resolve().parents[2]/"MeshRefineCUDA")
    parser.add_argument("--flexible", action="store_true", help="scale the spanwise bend.disp example")
    args = parser.parse_args()
    place_wing(args.arbor, args.output, args.flexible)
