"""Summarize an Nsight Systems CUDA capture of bench_3d_flow (one batch)."""
import argparse
import collections
import sqlite3
from pathlib import Path

GROUPS = {
    "momentum": {"stresses", "jumps", "rates", "residual", "predict", "combine"},
    "projection": {"pcg", "gauge", "correct", "rhs", "fluxKernel", "coarseFlux", "remember", "extrapolate", "product"},
    "pressure_setup": {"assemble", "invert", "classify", "resolve", "countAncestors", "prefix",
                       "identify", "connectivity", "meanWeight", "coarsen", "scaling"},
    "boundary": {"geometry", "blend", "coefficients", "supportWeights",
                 "correction", "query", "scan", "donors", "moveVertices", "faceNormals", "pseudonormals"},
    "transfer": {"change", "ranges", "changed", "importGrid", "fineMortars", "remap", "indexPoints"},
}


def summarize(path):
    with sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True) as db:
        kernels = db.execute(
            "select value,count(*),sum(end-start) from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join StringIds s on s.id=k.shortName group by value order by 3 desc").fetchall()
        steps = sum(c for name, c, _ in kernels if name == "tick")
        if not steps:
            raise ValueError("capture does not contain solver time steps")
        grouped = collections.defaultdict(float)
        print(f"capture={path.name} steps={steps}")
        for name, _, ns in kernels:
            group = next((key for key, names in GROUPS.items() if name in names), "mesh_other")
            grouped[group] += ns/steps/1e6
        for name, count, ns in kernels[:16]:
            print(f"{name[:45]:45} calls={count:6d} ms/step={ns/steps/1e6:10.6f}")
        for key in sorted(grouped):
            print(f"{key} ms/step={grouped[key]:.6f}")
        print(f"total active kernel ms/step={sum(grouped.values()):.6f}")
        print("CUDA copies excluding API arguments")
        table = db.execute("select name from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone()
        if table is None:
            print("No CUDA memcpy records")
        else:
            for kind, n, b, peak in db.execute(
                    "select label,count(*),sum(bytes),max(bytes) from CUPTI_ACTIVITY_KIND_MEMCPY m "
                    "join ENUM_CUDA_MEMCPY_OPER e on m.copyKind=e.id group by label"):
                print(f"{kind}: {n} calls, total={b} bytes, max={peak} bytes")
        print("CUDA runtime time (overlaps GPU work, do not sum with kernels)")
        for name, n, ns in db.execute(
                "select value,count(*),sum(end-start) from CUPTI_ACTIVITY_KIND_RUNTIME r "
                "join StringIds s on s.id=r.nameId group by value order by 3 desc limit 10"):
            print(f"{name} {n} calls {ns/steps/1e6:.6f} ms/step")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="+")
    for path in parser.parse_args().capture:
        summarize(path)
