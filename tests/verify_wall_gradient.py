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
