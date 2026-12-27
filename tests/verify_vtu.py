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


def check_inward(field, points, conn, lo, h, eps, ok, shift):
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
        normal = (points[k]-foot[k])/(d[k]+shift)
        p = (foot[k]+(shift-eps-np.sqrt(3)*width[k]/4)*normal) % 1.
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


def check_pressure(field, points, conn, lo, h, eps, meta, w, mask, differentiated, wall_shift):
    """Recreate selected pressure traces from VTK points and the GLL field."""
    valid = field("p_wall_valid")
    assert np.all((valid == 0) | (valid == 1))
    valid = valid == 1
    pressure = field("p_wall_estimate")
    gradient = field("dp_dn_wall")
    assert np.all(pressure[~valid] == 0) and np.all(gradient[~valid] == 0)
    dh = meta.GetArray("bdim_probe_step").GetTuple1(0)
    gap = meta.GetArray("bdim_probe_gap").GetTuple1(0)
    q2 = field("p_modified_q2")
    volume = np.sum(w*mask)
    ref = np.sum(w*mask*q2[conn])/volume
    np.testing.assert_allclose(meta.GetArray("p_wall_reference").GetTuple1(0), ref,
                               rtol=1.e-11, atol=1.e-12)
    if differentiated:
        dm = field("d_mu0")[conn]
        dp = field("d_p_modified_q2")[conn]
        tangent = np.sum(w*(mask*dp + dm*(q2[conn]-ref)))/volume
        np.testing.assert_allclose(meta.GetArray("d_p_wall_reference").GetTuple1(0), tangent,
                                   rtol=1.e-11, atol=1.e-12)
    resolution = round(1/dh)
    d = field("band_distance")
    ids = np.flatnonzero(valid & (field("shear_valid") == 1) & (d > 1.e-3*eps))
    if not len(ids):
        return
    # A pure-fluid leaf contributes its tensor polynomial only if
    # every one of its nodes is outside the regularized interface.
    x = np.clip(d[conn]/eps-1, 0, 1)
    support = np.prod(x*x*(3-2*x), axis=1)
    corners = np.array([[i%2, (i//2)%2, i//4] for i in range(8)])

    def sample(p):
        base = np.floor(p*resolution-.5).astype(int)
        t = p*resolution-.5-base
        mix = t*t*(3-2*t)
        total, value = 0., 0.
        for offset in corners:
            lattice = base+offset
            shift, index = np.divmod(lattice, resolution)
            centre = (index+.5)*dh
            cells = np.flatnonzero(np.all((lo<=centre) & (centre<lo+h[:,None]), axis=1))
            assert len(cells)==1
            c = cells[0]
            w = np.prod(np.where(offset, mix, 1-mix))*support[c]
            if not w:
                continue
            r = (p-shift-lo[c])/h[c]
            nodes = conn[c]
            coord = np.rint(2*(points[nodes]-lo[c])/h[c]).astype(int)
            basis = np.array([(1-r)*(1-2*r), 4*r*(1-r), r*(2*r-1)])
            value += w*np.dot(q2[nodes], np.prod(basis[coord, np.arange(3)], axis=1))
            total += w
        assert total>1.e-8
        return value/total

    # Independent 4-by-4 cubic polynomial fit. The first row fixes
    # the normal derivative at distance zero in coordinates d/dh.
    dist = (eps+wall_shift)/dh+gap+np.arange(3)
    matrix = np.vstack(([0.,1.,0.,0.], np.vander(dist,4,increasing=True)))
    foot = field("wall_foot")
    worst = 0.
    for i in ids[::max(1, len(ids)//12)]:
        n = (points[i]-foot[i])/(d[i]+wall_shift)
        values = [sample(foot[i]+r*dh*n) for r in dist]
        fitted = np.linalg.solve(matrix, [gradient[i]*dh, *values])[0]-ref
        worst = max(worst, abs(fitted-pressure[i])/(1+abs(fitted)))
    assert worst < 1e-7, worst
    print("valid pressure traces", valid.sum(), "pressure reconstruction sample error", worst)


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
        shift = (metadata.GetArray('bdim_wall_shift').GetTuple1(0)
                 if metadata.HasArray('bdim_wall_shift') else 0.)
        assert np.allclose(np.linalg.norm(delta, axis=1), abs(field('band_distance')[ok]+shift), atol=1e-12)
        if metadata.HasArray('kinematic_viscosity'):
            nu = metadata.GetArray('kinematic_viscosity').GetTuple1(0)
            eps = metadata.GetArray('bdim_epsilon').GetTuple1(0)
            assert eps > 0 and nu >= 0
            if g.GetPointData().HasArray('p_wall_valid'):
                differentiated = g.GetPointData().HasArray('d_p_wall_estimate')
                check_pressure(field, points, conn, lo, h, eps, metadata, w, mask, differentiated, shift)
                if differentiated:
                    assert np.all(field('d_p_wall_estimate')[field('p_wall_valid')==0] == 0)
            if g.GetPointData().HasArray('inward_mu0'):
                check_inward(field, points, conn, lo, h, eps, ok, shift)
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
                for key, length in [('wall_y_plus', d+shift), ('nodal_spacing_plus', spacing)]:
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
