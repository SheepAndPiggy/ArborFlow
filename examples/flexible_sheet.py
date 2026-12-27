"""Build an open rectangular mid-surface and a y-only spanwise mode."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


def write_sheet(output, strips):
    if strips < 2:
        raise ValueError("at least two strips are needed to bend the surface")
    src = ET.parse(Path(__file__).with_name("plate.vtu"))
    piece = src.find(".//Piece")
    piece.set("NumberOfPoints", str(2*(strips+1)))
    piece.set("NumberOfCells", str(2*strips))
    points, mode, faces = [], [], []
    for j in range(strips+1):
        q = 2*j/strips - 1
        for x in (.275, .675):
            points.append(f"{x} .49375 {.5+.17*q:.17g}")
            mode.append(f"0 {.025*(1-q*q):.17g} 0")
        if j:
            i = 2*j-2
            faces.extend([(i, i+2, i+1), (i+1, i+2, i+3)])
    piece.find("./Points/DataArray").text = "\n"+"\n".join(points)+"\n"
    cells = {a.attrib["Name"]: a for a in piece.findall("./Cells/DataArray")}
    cells["connectivity"].text = " ".join(str(i) for tri in faces for i in tri)
    cells["offsets"].text = " ".join(str(3*(i+1)) for i in range(len(faces)))
    cells["types"].text = " ".join(["5"]*len(faces))
    output.mkdir(parents=True, exist_ok=True)
    src.write(output/"sheet.vtu", encoding="utf-8")
    (output/"sheet.disp").write_text("\n".join(mode)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strips", type=int, default=12)
    args = parser.parse_args()
    write_sheet(args.output, args.strips)
