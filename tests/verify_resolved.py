"""Independent checks for nonuniform profiles, pooled statistics and incomplete windows."""
import csv
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_resolved_channel as report


def reject(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError("accepted invalid channel comparison")


def verify(file):
    y = (0., .125, .25, .625, 1.)
    cases = []
    for i in range(2):
        for d in y:
            u = (i+1)*d
            v = (i-1)*d
            cases.append(dict(step=(i+1)*8, t_outer=(i+1)*.1, samples=4,
                              y_delta=d, y_plus=182.088*d, u=u, v=v, w=d,
                              uu=u*u, vv=v*v, ww=2*d*d, uv=u*v, viscous_xy=1-d, sgs_xy=0.,
                              u_flux_y=.25*d*d, bulk_plus=1., load_ratio=1.,
                              weak_div=1.e-13, flux_div=2.e-13, div_rms=.2))

    def write(rows):
        with file.open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(cases[0]))
            w.writeheader()
            w.writerows(rows)

    write(cases)
    data = report.read(file, 182.088)
    dns = [(d, 1.5*d, .5*d, .5*d, d, -.25*d*d) for d in y]
    values = report.errors(dns, data, 0., .2, 182.088)
    for k in ("u_rel", "urms_rel", "vrms_rel", "wrms_rel", "-uv_rel", "transport_rel"):
        assert values[k] < 1.e-10, (k, values[k])
    assert values["samples"] == 8 and values["wall_load_gap"] == 0.
    assert math.isclose(report.integral(y, y), .5)
    assert math.isclose(report.integral(y, (0, 1, 0, 0, 0)), .125)
    assert math.isclose(report.relative([0., .2, 1.], [1., 1., 3.], [1.]*3, .6), math.sqrt(1./3))
    assert values["-uv_inner_rel"] < 1.e-10
    verify_planes(file.with_suffix(".planes"), data, dns)
    reject(report.errors, dns, data, .01, .2, 182.088)
    reject(report.errors, dns, data, 0., .3, 182.088)
    reject(report.read, file, 543.496)
    for key, value in (("step", 15), ("t_outer", .25), ("uv", 1.e3), ("weak_div", .2),
                       ("v", float("nan")), ("y_plus", 0.), ("load_ratio", .01)):
        write(cases[:-1]+[dict(cases[-1], **{key: value})])
        reject(report.read, file, 182.088)
    write(cases[:-1])
    reject(report.read, file, 182.088)
    write([dict(row, bulk_plus=2.) if row["step"] == 16 else row for row in cases])
    reject(report.read, file, 182.088)
    write([dict(row, y_delta=.07, y_plus=.07*182.088) if row["y_delta"] == .125 else row for row in cases])
    reject(report.read, file, 182.088)
    file.write_text("step,t_outer\n8,0.1\n")
    reject(report.read, file, 182.088)


def verify_planes(file, history, dns):
    records = []
    for a, b, q in history:
        for i in range(-6, len(q)):
            r = q[max(0, i)]
            d = r["y_delta"] if i >= 0 else q[2]["y_delta"]*(0.,1/32,1/16,1/8,1/4,3/4)[i+6]
            fields = {k: r[k] for k in ("u","v","w","uu","vv","ww","uv")}
            if i == -6:
                fields.update(u=1., uu=1.)
            records.append(dict(t=b, bin=i, y=d, **fields, p=2.-d if i>=0 else "",
                                mv=d if i>=0 else "", sy=0. if i>=0 else "",
                                load=1. if i==0 else "", fy=0. if i==0 else "", area=1.))

    def write(rows):
        with file.open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(rows)

    write(records)
    samples = report.planes(file, history, 0., .2)
    pressure = [(d,-d) for d, *_ in dns]
    result = report.plane_errors(samples, dns, pressure, 182.088)
    for k in ("wall_dv_rms", "gauss_-uv_rel", "gauss_vrms_rel", "normal_balance_max",
              "load_defect_max", "p_wall_rel"):
        assert result[k] < 1.e-10, (k, result[k])
    for i, k, value in [(0,"t",0.), (1,"area",.8), (2,"y",.9), (0,"u",0.),
                        (6,"fy",.01), (6,"load",.9), (8,"u",0.), (8,"p",""),
                        (2,"vv",-1.e-13), (3,"uv",1.e-9)]:
        damaged = records.copy()
        damaged[i] = dict(damaged[i], **{k:value})
        write(damaged)
        reject(report.planes, file, history, 0., .2)
    write(records[:-1])
    reject(report.planes, file, history, 0., .2)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        verify(Path(folder)/"sample.csv")
    print("resolved channel profile checks passed")
