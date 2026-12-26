"""Read an exported snapshot in VTK and compare to the solver history."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkTriQuadraticHexahedron
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def audit(path, history):
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    g = reader.GetOutput()
    with history.open() as f:
        last = list(csv.DictReader(f))[-1]
    n = int(last['leaves'])
    assert reader.GetErrorCode() == 0
    assert g.GetNumberOfCells() == n and g.GetNumberOfPoints() == 27*n
    assert np.all(vtk_to_numpy(g.GetCellTypesArray()) == 29)
    cell = vtkTriQuadraticHexahedron()
    param = np.asarray(cell.GetParametricCoords()).reshape((27, 3))
    conn = vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(n, 27)
    level = vtk_to_numpy(g.GetCellData().GetArray('level'))
    assert level.min() < level.max()
    points = vtk_to_numpy(g.GetPoints().GetData())
    lo = points[conn[:, 0]]
    h = points[conn[:, 6], 0] - lo[:, 0]
    assert abs((h**3).sum()-1) < 1e-12
    assert np.allclose(h, float(last['h_max'])*2.**(level.min().astype(int)-level.astype(int)))
    for j in range(27):
        assert np.allclose(points[conn[:, j]], lo+h[:, None]*param[j], atol=1e-13, rtol=1e-13)
    for d in (g.GetPointData(), g.GetCellData()):
        for i in range(d.GetNumberOfArrays()):
            a = vtk_to_numpy(d.GetArray(i))
            assert len(a) == (n if d.GetArrayName(i) in ('level', 'refinement_cut') else 27*n)
            assert np.isfinite(a).all(), d.GetArrayName(i)

    def field(key):
        return vtk_to_numpy(g.GetPointData().GetArray(key))

    # Reintegrate using connectivity, not the file's point order.
    weights = np.prod(np.where(param == 0.5, 4/6, 1/6), axis=1)
    w = (h[:, None]**3)*weights
    u = field('projected')[conn]
    mask = field('mu0')[conn] if g.GetPointData().HasArray('mu0') else 1.
    energy = (w*mask*np.sum(u*u, axis=2)).sum()/2
    assert math.isclose(energy, float(last['energy']), rel_tol=2e-12)
    assert abs((w*field('p_modified')[conn]).sum()) < 1e-9
    for name in ('p_modified', 'd_p_modified'):
        if g.GetPointData().HasArray(name + '_q2'):
            diff = field(name+'_q2')[conn]-field(name)[conn]
            assert np.max(np.abs((weights*diff).sum(axis=1))) < 1e-9
    assert math.isclose(field('nu_sgs').max(), float(last['max_eddy']), abs_tol=1e-12)
    valid = 0
    if g.GetPointData().HasArray('wall_shear'):
        ok = field('shear_valid') != 0
        valid = ok.sum()
        assert valid > 0
        assert np.all(field('wall_shear')[~ok] == 0)
        delta = points[ok]-field('wall_foot')[ok]
        assert np.allclose(np.linalg.norm(delta, axis=1), abs(field('band_distance')[ok]), atol=1e-12)
    print(path.name, "cells", n, "points", 27*n, "levels", level.min(), level.max(),
          "energy", energy, "valid_wall_samples", valid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    audit(args.snapshot, args.history)
