"""Read an exported snapshot in VTK and compare to the solver history."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkTriQuadraticHexahedron
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def check_inward(field, points, conn, lo, h, eps, ok):
    """Independent brute-force checks on a subset away from cell/node ties."""
    d = field('band_distance')
    inward = field('inward_mu0')
    proposed = (d >= 0) & (d < eps)
    assert np.all(inward[~proposed] == -1.)
    assert np.all((inward[proposed] >= 0) & (inward[proposed] <= 1))
    ids = np.flatnonzero(ok & proposed & (d > eps*1e-5))
    width = np.empty(len(points))
    width[conn] = h[:, None]
    foot, mu = field('wall_foot'), field('mu0')
    checked = 0
    for k in ids[::max(1, len(ids)//64)]:
        normal = (points[k]-foot[k])/d[k]
        p = (foot[k]-(eps+np.sqrt(3)*width[k]/4)*normal) % 1.
        cell = np.flatnonzero(np.all((lo <= p) & (p < lo+h[:, None]), axis=1))
        if len(cell)!=1:
            continue
        c = cell[0]
        local = 4*(p-lo[c])/h[c]
        if np.min(np.abs(local[:, None]-[0,1,3,4])) < 1e-7:
            continue
        j = np.argmin(np.linalg.norm(points[conn[c]]-p, axis=1))
        assert inward[k] == mu[conn[c,j]]
        checked += 1
    print("inward checks", checked, "positive weight", (inward > 0).sum(), "of", proposed.sum())


def audit(path, history):
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    g = reader.GetOutput()
    with history.open() as f:
        last = list(csv.DictReader(f))[-1]
    n = int(last['leaves'])
    metadata = g.GetFieldData()
    if metadata.HasArray('TimeValue'):
        time = metadata.GetArray('TimeValue').GetTuple1(0)
        assert math.isclose(time, float(last['t']), rel_tol=1e-13, abs_tol=1e-15)
        key = vtkStreamingDemandDrivenPipeline.TIME_STEPS()
        assert reader.GetOutputInformation(0).Get(key, 0) == time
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
    if 'whole_fluid_volume' in last:
        # Reconstruct the Q2 derivatives from VTK parameter positions.
        # Tensor indices in the reshaped arrays are (cell, z, y, x).
        order = np.argsort(param @ [2, 6, 18])
        whole = ((field('band_distance')[conn] >= 0).all(axis=1)
                 if g.GetPointData().HasArray('band_distance') else np.ones(n, dtype=bool))
        velocity = field('velocity')[conn[whole][:, order]].reshape(-1, 3, 3, 3, 3)
        d = np.array([[-3., 4., -1.], [-1., 0., 1.], [1., -4., 3.]])
        div = (np.einsum('ij,nzyj->nzyi', d, velocity[...,0])
               + np.einsum('ij,nzjx->nzix', d, velocity[...,1])
               + np.einsum('ij,njyx->niyx', d, velocity[...,2]))
        mass = w[whole][:, order].reshape(-1, 3, 3, 3)
        expected = [float(last[k]) for k in ('whole_fluid_volume', 'speed_l1', 'div_l1')]
        actual = [mass.sum(), (mass*np.linalg.norm(velocity, axis=4)).sum(),
                  (mass*np.abs(div)/h[whole,None,None,None]).sum()]
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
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
        if metadata.HasArray('kinematic_viscosity'):
            nu = metadata.GetArray('kinematic_viscosity').GetTuple1(0)
            eps = metadata.GetArray('bdim_epsilon').GetTuple1(0)
            assert eps > 0 and nu >= 0
            if g.GetPointData().HasArray('inward_mu0'):
                check_inward(field, points, conn, lo, h, eps, ok)
            for key in ('wall_y_plus', 'nodal_spacing_plus'):
                assert bool(g.GetPointData().HasArray(key)) == (nu > 0)
            if nu > 0:
                d = field('band_distance')
                accepted = ok & (d >= 0)
                candidate = (d >= 0) & (d < eps)
                assert not (accepted & ~candidate).any()
                spacing = np.empty(len(points))
                spacing[conn] = h[:, None]/2
                tau = field('wall_shear')[accepted]
                scale = np.sqrt(np.linalg.norm(tau, axis=1))/nu
                for key, length in [('wall_y_plus', d), ('nodal_spacing_plus', spacing)]:
                    a = field(key)
                    assert np.all(a[~accepted] == -1.)
                    np.testing.assert_allclose(a[accepted], length[accepted]*scale, rtol=1e-11, atol=1e-13)
                if accepted.any():
                    q = field('nodal_spacing_plus')[accepted]
                    print("fluid samples", accepted.sum(), "of", candidate.sum(),
                          "spacing_plus median, p95, max", np.percentile(q,[50,95,100]))
    print(path.name, "cells", n, "points", 27*n, "levels", level.min(), level.max(),
          "energy", energy, "valid_wall_samples", valid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    audit(args.snapshot, args.history)
