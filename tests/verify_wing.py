"""Check the documented flexible wing or sheet against its original nodal data."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def read(path):
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    assert reader.GetErrorCode() == 0
    assert grid.GetNumberOfCells() and np.all(vtk_to_numpy(grid.GetCellTypesArray()) == 5)
    return grid


def check(folder, wall, history, amplitude, speed, sheet=False):
    initial = read(folder/("sheet.vtu" if sheet else "wing.vtu"))
    result = read(wall)
    triangles = vtk_to_numpy(initial.GetCells().GetConnectivityArray()).reshape(-1,3)
    np.testing.assert_array_equal(vtk_to_numpy(result.GetCells().GetConnectivityArray()), triangles.ravel())
    reference = vtk_to_numpy(initial.GetPoints().GetData())
    points = vtk_to_numpy(result.GetPoints().GetData())
    shapes = np.loadtxt(folder/("sheet.disp" if sheet else "bend.disp"))
    assert shapes.shape == points.shape and np.all(shapes[:,[0,2]] == 0)
    with history.open() as f:
        last = list(csv.DictReader(f))[-1]
    t = float(last["t"])
    oscillation = math.sin(2*math.pi*t)
    pivot = np.array([.475,.49375,.5] if sheet else [.45,.5,.5])
    a = 1. if sheet else math.exp(.04*oscillation)
    spin = .83 if sheet else .8
    c, s = math.cos(spin*t), math.sin(spin*t)
    transform = np.array([[c*a,-s/a,0],[s*a,c/a,0],[0,0,1.]])
    local = (reference-pivot)+amplitude*oscillation*shapes
    heave = .013 if sheet else .005
    centre = np.mod(pivot + [speed*t,heave*oscillation,0], 1.)
    expected = local@transform.T+centre
    if result.GetFieldData().HasArray("moment_origin"):
        np.testing.assert_allclose(result.GetFieldData().GetArray("moment_origin").GetTuple(0),
                                   centre,rtol=0.,atol=1.e-13)
    error = abs(expected-points).max()
    assert error < 1.e-12, error
    corner = vtk_to_numpy(result.GetCellData().GetArray("corner_normals")).reshape(-1,3,3)
    p, q, r = points[triangles].transpose(1,0,2)
    normals = np.cross(q-p,r-p)
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    normal_error = abs(corner-normals[:,None,:]).max()
    assert normal_error < 1.e-10, normal_error
    if result.GetPointData().HasArray("d_position"):
        # For the documented bend seed the derivative is the reference
        # mode transformed by the prescribed rotation and stretch.
        dx = oscillation*shapes@transform.T
        np.testing.assert_allclose(vtk_to_numpy(result.GetPointData().GetArray("d_position")),
                                   dx, rtol=1.e-12, atol=1.e-14)
        da, db, dc = dx[triangles].transpose(1,0,2)
        p0, q0, r0 = expected[triangles].transpose(1,0,2)
        darea = ((np.cross(db-da,r0-p0)+np.cross(q0-p0,dc-da))*normals).sum(axis=1)/2
        actual = vtk_to_numpy(result.GetCellData().GetArray("d_area"))
        np.testing.assert_allclose(actual,darea,rtol=1.e-10,atol=1.e-16)
        print("bend area tangent max error",np.max(np.abs(actual-darea)))

    if sheet:
        assert result.GetCellData().HasArray("pressure_jump")
        # A moving mid-surface has two wetted faces. Its geometric area
        # can change, while its displaced volume stays zero.
        area = .5*np.linalg.norm(np.cross(q-p,r-p),axis=1).sum()
        pa,pb,pc = expected[triangles].transpose(1,0,2)
        target = .5*np.linalg.norm(np.cross(pb-pa,pc-pa),axis=1).sum()
        np.testing.assert_allclose(area,target,rtol=1.e-12)
        print(wall.name,"t",t,"vertices",len(points),"triangles",len(triangles),
              "position_max",error,"normal_max",normal_error,"area",area)
        return

    def volume(x, origin):
        u, v, w = (x[triangles]-origin).transpose(1,0,2)
        return (u*np.cross(v,w)).sum()/6
    vol_rel = abs(volume(points,centre)/volume(reference,pivot)-1)
    assert vol_rel < 1.e-12, vol_rel
    print(wall.name,"t",t,"vertices",len(points),"triangles",len(triangles),
          "position_max",error,"normal_max",normal_error,"volume_relative",vol_rel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("wall",type=Path)
    parser.add_argument("history",type=Path)
    parser.add_argument("--bend",type=float,default=.85)
    parser.add_argument("--speed",type=float,default=0.)
    parser.add_argument("--sheet",action="store_true")
    args = parser.parse_args()
    check(args.folder,args.wall,args.history,args.bend,args.speed,args.sheet)
