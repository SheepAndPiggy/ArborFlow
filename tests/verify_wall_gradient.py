"""Compare valid wall pressures and their directional derivatives in matching VTUs."""
import argparse
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def read(path):
    r = vtkXMLUnstructuredGridReader()
    r.SetFileName(str(path))
    r.Update()
    assert not r.GetErrorCode()
    return r.GetOutput()


def check(base, lower, upper, h):
    a, b, c = (read(p) for p in (base, lower, upper))
    for grid in (b, c):
        np.testing.assert_array_equal(vtk_to_numpy(a.GetPoints().GetData()),
                                      vtk_to_numpy(grid.GetPoints().GetData()))
        np.testing.assert_array_equal(vtk_to_numpy(a.GetCells().GetConnectivityArray()),
                                      vtk_to_numpy(grid.GetCells().GetConnectivityArray()))
        assert (grid.GetFieldData().GetArray("TimeValue").GetTuple1(0) ==
                a.GetFieldData().GetArray("TimeValue").GetTuple1(0))

    def field(grid, name):
        return vtk_to_numpy(grid.GetPointData().GetArray(name))

    if a.GetPointData().HasArray("bdim_sheet_weight"):
        name = "bdim_sheet_weight"
        weights = field(a, name)
        distance = field(a, "band_distance")
        h_cell = 2*a.GetFieldData().GetArray("bdim_epsilon").GetTuple1(0)
        exterior = (distance > 0) & (distance < h_cell)
        assert np.isfinite(weights).all() and weights.min() >= 1.
        assert (weights[exterior] > 1.).any() and np.all(weights[~exterior] == 1.)
        derivative = field(a, "d_"+name)
        numerical = (field(c, name)-field(b, name))/(2*h)
        relative = np.linalg.norm(derivative-numerical)/np.linalg.norm(numerical)
        print(base.name, name, "max", weights.max(), "derivative relative", relative)
        assert np.isfinite(relative) and relative < 1.e-4

    for name, valid in (("p_wall_estimate", "p_wall_valid"), ("wall_shear", "shear_valid")):
        ok = field(a, valid) == 1
        assert ok.any()
        for grid in (b, c):
            np.testing.assert_array_equal(field(grid, valid) == 1, ok)
        numerical = (field(c, name)[ok]-field(b, name)[ok])/(2*h)
        tangent = field(a, "d_"+name)[ok]
        relative = np.linalg.norm(tangent-numerical)/np.linalg.norm(numerical)
        print(base.name, name, "h", h, "samples", ok.sum(), "relative", relative, flush=True)
        assert np.isfinite(relative) and relative < 1.e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directional", type=Path)
    parser.add_argument("lower", type=Path)
    parser.add_argument("upper", type=Path)
    parser.add_argument("h", type=float)
    args = parser.parse_args()
    assert args.h > 0
    check(args.directional, args.lower, args.upper, args.h)
