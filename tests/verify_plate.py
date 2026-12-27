"""Independent geometry and spin-tangent check for the documented plate case."""
import argparse
import math
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def read(path):
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    assert not reader.GetErrorCode()
    return reader.GetOutput()


def check(volume, surface):
    data = read(volume)
    wall = read(surface)
    meta = data.GetFieldData()
    t = meta.GetArray("TimeValue").GetTuple1(0)
    eps = meta.GetArray("bdim_epsilon").GetTuple1(0)
    half = meta.GetArray("bdim_sheet_halfwidth").GetTuple1(0)
    floor = meta.GetArray("bdim_solid_mobility").GetTuple1(0)
    assert math.isclose(floor, max(1.e-12, 1.e-4*(2*eps)**3), rel_tol=1.e-14)
    assert math.isclose(half, eps*(1+math.sqrt(3)), rel_tol=1.e-14)
    centre = np.array([.475+.12*t, .49375+.015*np.sin(2*np.pi*t), .5])
    c,s = np.cos(.83*t), np.sin(.83*t)
    rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    ref = np.array([[-.2,0,-.17],[.2,0,-.17],[-.2,0,.17],[.2,0,.17]])
    np.testing.assert_allclose(vtk_to_numpy(wall.GetPoints().GetData()), ref@rotation.T+centre,
                               atol=1.e-13, rtol=0)
    triangles = vtk_to_numpy(wall.GetCells().GetConnectivityArray())
    np.testing.assert_array_equal(triangles,[0,2,1,1,2,3])
    normals = vtk_to_numpy(wall.GetCellData().GetArray("corner_normals")).reshape(-1,3)
    np.testing.assert_allclose(normals, np.tile(rotation[:,1],(6,1)), atol=1e-13, rtol=0)
    if wall.GetPointData().HasArray("d_position"):
        dr = t*np.array([[-s,-c,0],[c,-s,0],[0,0,0]])
        np.testing.assert_allclose(vtk_to_numpy(wall.GetPointData().GetArray("d_position")),
                                   ref@dr.T, atol=1e-13, rtol=0)
        np.testing.assert_allclose(vtk_to_numpy(wall.GetCellData().GetArray("d_area")),0.,atol=1e-15)
        np.testing.assert_allclose(vtk_to_numpy(wall.GetCellData().GetArray("d_normal")),
                                   np.tile(dr[:,1],(2,1)),atol=1e-13,rtol=0)
    p = (vtk_to_numpy(data.GetPoints().GetData())-centre)@rotation
    nearest = np.clip(p,[-.2,0,-.17],[.2,0,.17])
    delta = p-nearest
    r = np.linalg.norm(delta,axis=1)
    distance = r-half
    q = np.clip(distance/eps,-1,1)
    expected = (1+q+np.sin(math.pi*q)/math.pi)/2
    field = data.GetPointData()
    if meta.HasArray("bdim_wall_shift"):
        shift = meta.GetArray("bdim_wall_shift").GetTuple1(0)
        if shift:
            assert math.isclose(half, shift, rel_tol=1e-14)
            valid = vtk_to_numpy(field.GetArray("shear_valid")) == 1
            foot = vtk_to_numpy(field.GetArray("wall_foot"))
            np.testing.assert_allclose(foot[valid], nearest[valid]@rotation.T+centre,
                                       atol=1.e-12, rtol=0.)
    actual = vtk_to_numpy(field.GetArray("mu0"))
    np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=0)
    inside = abs(q)<1
    derivative = np.zeros_like(r)
    dr = t*(delta[inside,0]*p[inside,1]-delta[inside,1]*p[inside,0])/r[inside]
    derivative[inside] = dr*(1+np.cos(math.pi*q[inside]))/(2*eps)
    ad = vtk_to_numpy(field.GetArray("d_mu0"))
    np.testing.assert_allclose(ad, derivative, atol=1.e-9, rtol=0)
    print("plate", volume.name, "time", t, "halfwidth", half, "band_nodes", inside.sum(),
          "mu_error", np.max(abs(actual-expected)), "d_mu_error", np.max(abs(ad-derivative)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path)
    parser.add_argument("surface", type=Path)
    args = parser.parse_args()
    check(args.volume, args.surface)
