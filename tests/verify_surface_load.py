"""Read surface VTUs and reconstruct geometry, loads and their tangents."""
import argparse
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


def arrays(data):
    return {data.GetArrayName(i):vtk_to_numpy(data.GetArray(i)) for i in range(data.GetNumberOfArrays())}


def check(path, volume=None):
    grid = read(path)
    assert np.all(vtk_to_numpy(grid.GetCellTypesArray())==5)
    points = vtk_to_numpy(grid.GetPoints().GetData())
    ids = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1,3)
    f = arrays(grid.GetCellData())
    info = arrays(grid.GetFieldData())
    for field in [*f.values(), *info.values(), points]:
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(f["source_face_ids"], np.arange(len(ids)))
    close = lambda x,y: np.testing.assert_allclose(x,y,rtol=1.e-11,atol=1.e-12)
    a,b,c = points[ids].transpose(1,0,2)
    cp = np.cross(b-a,c-a)
    area = np.linalg.norm(cp,axis=1)/2
    normal = cp/(2*area[:,None])
    close(f["area"],area)
    close(f["normal"],normal)
    close(f["corner_normals"], np.tile(normal,(1,3)))
    coverage = f["coverage"]
    assert np.all((0<=coverage) & (coverage<=1))
    complete = coverage==1
    close(info["surface_coverage"], np.dot(coverage,area)/sum(area))
    assert bool(info["surface_load_valid"][0]) == complete.all()
    pressure = "pressure_jump" if "pressure_jump" in f else "wall_pressure"
    dual = "d_position" in arrays(grid.GetPointData())
    if volume:
        meta = arrays(read(volume).GetFieldData())
        for name in ["TimeValue","p_wall_reference"]+(["d_p_wall_reference"] if dual else []):
            close(meta[name],info[name])
        assert ("bdim_sheet_halfwidth" in meta) == (pressure=="pressure_jump")
        if "bdim_wall_shift" in info:
            close(meta["bdim_wall_shift"],info["bdim_wall_shift"])
    for name in (pressure,"viscous_traction","facet_moment"):
        assert np.all(f[name][~complete]==0)
    p,visc = f[pressure],f["viscous_traction"]
    def integrate(key, values):
        close(info[key][0],values.sum(axis=0) if complete.all() else np.zeros(3))
    integrate("pressure_force",-.5*p[:,None]*cp)
    integrate("viscous_force",area[:,None]*visc)
    integrate("surface_moment",f["facet_moment"])
    if dual:
        dx = arrays(grid.GetPointData())["d_position"]
        da,db,dc = dx[ids].transpose(1,0,2)
        dcp = np.cross(db-da,c-a)+np.cross(b-a,dc-da)
        darea = (dcp*normal).sum(axis=1)/2
        close(f["d_area"],darea)
        close(f["d_normal"],(dcp/2-normal*darea[:,None])/area[:,None])
        integrate("d_pressure_force",-.5*(p[:,None]*dcp+f["d_"+pressure][:,None]*cp))
        integrate("d_viscous_force",darea[:,None]*visc+area[:,None]*f["d_viscous_traction"])
        integrate("d_surface_moment",f["d_facet_moment"])
    print(path.name,"facets",len(ids),"area",area.sum(),"valid",complete.sum(),
          "pressure force",info["pressure_force"][0],"viscous force",info["viscous_force"][0])
    return {**f,**info,"position":points,**arrays(grid.GetPointData()),"connectivity":ids}


def difference(ref,lo,hi,h):
    for key in ("connectivity","coverage","TimeValue"):
        np.testing.assert_array_equal(ref[key],lo[key])
        np.testing.assert_array_equal(ref[key],hi[key])
    assert ref["surface_load_valid"][0]
    for key in ("position","area","normal","pressure_jump","wall_pressure","viscous_traction",
                "facet_moment","pressure_force","viscous_force","surface_moment"):
        if key not in ref:
            continue
        fd=(hi[key]-lo[key])/(2*h)
        ad=ref["d_"+key]
        scale=np.linalg.norm(fd)
        # Area derivatives can vanish under rigid motion. Check these
        # independently in verify_wing.py and verify_plate.py as well.
        error = np.linalg.norm(fd-ad)
        print(key,"abs",error,"scale",scale,"relative",error/scale if scale else None,flush=True)
        if key=="area":
            assert error<1.e-4*scale+1.e-10
        else:
            assert error<1.e-4*scale


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface",type=Path)
    parser.add_argument("--volume",type=Path)
    parser.add_argument("--fd",nargs=3,metavar=("LOWER","UPPER","STEP"))
    args=parser.parse_args()
    ref=check(args.surface,args.volume)
    if args.fd:
        lo,hi,h=args.fd
        assert float(h)>0
        difference(ref,check(Path(lo)),check(Path(hi)),float(h))
