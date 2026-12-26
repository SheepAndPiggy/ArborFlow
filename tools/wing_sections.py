"""Extract two positive-side DG traces and the actual moving wall using pvpython."""
import argparse
import csv
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkPlane, vtkTriQuadraticHexahedron
from vtkmodules.vtkFiltersCore import vtkCutter, vtkStripper
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def read(path):
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    if reader.GetErrorCode() or reader.GetOutput().GetNumberOfCells() == 0:
        raise ValueError(f"Could not read {path}")
    return reader.GetOutput()


def outline(wall, axis, xy):
    plane = vtkPlane()
    normal = np.eye(3)[axis]
    plane.SetOrigin(.5, .5, .5)
    plane.SetNormal(*normal)
    cutter = vtkCutter()
    cutter.SetInputData(wall)
    cutter.SetCutFunction(plane)
    strip = vtkStripper()
    strip.SetInputConnection(cutter.GetOutputPort())
    strip.JoinContiguousSegmentsOn()
    strip.Update()
    poly = strip.GetOutput()
    if poly.GetNumberOfLines() != 1:
        raise ValueError(f"Expected one closed section, got {poly.GetNumberOfLines()}")
    ids = vtk_to_numpy(poly.GetLines().GetConnectivityArray())
    curve = vtk_to_numpy(poly.GetPoints().GetData())[ids][:, xy]
    if not np.allclose(curve[0], curve[-1], atol=1.e-9, rtol=0):
        raise ValueError("Open wing section")
    return curve


def extract(field, wall, history, periodic=False):
    with history.open() as f:
        last = list(csv.DictReader(f))[-1]
    n = field.GetNumberOfCells()
    if n != int(last["leaves"]) or not np.all(vtk_to_numpy(field.GetCellTypesArray()) == 29):
        raise ValueError("Expected a native Q2 snapshot matching the CSV")
    grid = vtk_to_numpy(field.GetPoints().GetData())
    conn = vtk_to_numpy(field.GetCells().GetConnectivityArray()).reshape(n,27)
    param = np.array(vtkTriQuadraticHexahedron().GetParametricCoords()).reshape(27,3)
    lo = grid[conn[:,0]]
    h = grid[conn[:,6],0]-lo[:,0]
    velocity = vtk_to_numpy(field.GetPointData().GetArray("velocity"))
    data = {"time": float(last["t"]), "leaves": n}
    for axis, xy, tag in [(2,[0,1],"xy"), (0,[2,1],"zy")]:
        if periodic and tag=="zy":
            continue
        cells = np.flatnonzero(abs(lo[:,axis]-.5) < 1.e-13)
        # Read all nine GLL samples on this trace of each selected leaf.
        face = np.flatnonzero(param[:,axis] == 0)
        order = np.argsort(2*param[face,xy[0]]+6*param[face,xy[1]])
        trace = conn[cells][:, face[order]]
        uv = param[face[order]][:,xy]
        assert np.allclose(grid[trace][:,:,xy], lo[cells][:,None,xy]+h[cells,None,None]*uv)
        assert abs((h[cells]**2).sum()-1) < 1.e-12
        data[tag+"_lo"] = lo[cells][:,xy]
        data[tag+"_h"] = h[cells]
        data[tag+"_u"] = velocity[trace].reshape(-1,3,3,3)
        data[tag+"_wall"] = outline(wall,axis,xy)
        if periodic:
            # The x=0.5 cut is an exact root face in this example.
            base = data["xy_lo"][:,0]
            assert not np.any((base<.5) & (base+h[cells]>.5+1.e-12))
            base[base>=.5] -= 1.
            assert data["xy_wall"][:,0].min()<0<data["xy_wall"][:,0].max()
            curl = vtk_to_numpy(field.GetPointData().GetArray("vorticity"))
            data["xy_curl"] = curl[trace,2].reshape(-1,3,3)
        print(tag, "leaves", len(cells), "range h", h[cells].min(), h[cells].max(),
              "wall points", len(data[tag+"_wall"]))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("wall", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--periodic-midspan",action="store_true")
    args = parser.parse_args()
    np.savez_compressed(args.destination, **extract(read(args.field),read(args.wall),args.history,
                                                  args.periodic_midspan))
