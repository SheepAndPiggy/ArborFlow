"""Place the adjacent ArborMesh pitch3d example in the unit periodic box."""
import argparse
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as xml


def place_wing(arbor, output):
    spec = importlib.util.spec_from_file_location("pitch3d", arbor/"examples"/"pitch3d.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = output/"reference"
    module.generate(target)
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
    args = parser.parse_args()
    place_wing(args.arbor, args.output)
