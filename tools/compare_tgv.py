"""Compare unit-box Taylor-Green histories with the Incompact3d Re=1600 DNS.

The DNS is distributed by Xcompact3d with the article
Dairay, Lamballais, Laizet & Vassilicos, JCP 337 (2017), 252-274.
https://doi.org/10.1016/j.jcp.2017.02.035
"""
import argparse
import csv
import math
from bisect import bisect_left
from pathlib import Path


def reference(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            rows.append(tuple(map(float, line.split()[:3])))
    if (len(rows) != 1001 or abs(rows[0][1] - 0.125) > 1e-10
            or abs(rows[-1][0] - 20) > 1e-6):
        raise ValueError("Expected TGV_Re1600.dat with 1001 time samples")
    return rows


def dissipation(rows):
    """Trapezoidal integral of separately measured spatial losses."""
    def integral(key):
        return .5*sum((v["t"]-u["t"])*(v[key]+u[key]) for u,v in zip(rows,rows[1:]))
    total = -integral("rhs_power")
    molecular = integral("molecular")
    sgs = integral("sgs")
    if total <= 0 or molecular < 0 or sgs < 0 or molecular+sgs > total+1e-10:
        raise ValueError("unphysical energy losses")
    detail = ""
    if "budget_valid" in rows[0]:
        if not all(r["budget_valid"] == 1 for r in rows):
            raise ValueError("full budget requires a periodic unmasked case")
        maximum = max(abs(r["budget_error"]) for r in rows)
        keys = ("upwind", "jump", "grad_div", "normal")
        if maximum > 1e-9 or min(r[k] for r in rows for k in keys) < -1e-12:
            raise ValueError("DG energy budget does not close")
        detail = " ".join(f"{k}={integral(k)/total:.6g}" for k in keys)
        detail += f" max_budget_error={maximum:.3g}"
    change = rows[0]["energy"]-rows[-1]["energy"]
    return (f"molecular={molecular/total:.6g} sgs={sgs/total:.6g} "
            f"numerical={(total-molecular-sgs)/total:.6g} "
            f"integral_rel={change/total-1:.6g} {detail}").strip()


def compare(path, dns):
    time = [s[0] for s in dns]
    with path.open() as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows or rows[0]['step'] != 0 or abs(rows[-1]['t_star']-20) > 1e-6:
        raise ValueError(f"{path} does not cover 0 <= t* <= 20")
    if any(not math.isfinite(x) for row in rows for x in row.values()):
        raise ValueError("non-finite history")
    if any(b["t"] <= a["t"] for a,b in zip(rows, rows[1:])):
        raise ValueError("non-increasing sample times")
    energy, rate, ref_e, ref_d = [], [], [], []
    peak = (0, 0)
    for row in rows:
        if row['pcg_failures'] or not row['finite'] or row['flux_div'] > 1e-6:
            raise ValueError(f"invalid trajectory in {path}")
        t = row['t_star']
        k = min(len(dns)-1, max(1, bisect_left(time, t)))
        s = (t-time[k-1])/(time[k]-time[k-1])
        ref_e.append((1-s)*dns[k-1][1]+s*dns[k][1])
        ref_d.append((1-s)*dns[k-1][2]+s*dns[k][2])
        energy.append(row['energy'])
        # With no body, u is in the weak solenoidal space and pressure
        # contributes zero power. t* = 2 pi t on the unit periodic box.
        rate.append(-row['rhs_power']/(2*math.pi))
        peak = max(peak, (rate[-1], t))
    def l2(a, b):
        return math.sqrt(sum((x-y)**2 for x, y in zip(a, b))/sum(x*x for x in b))
    dr, tr = max((d, t) for t, _, d in dns)
    print(f"{path.name} n={int(rows[0]['leaves'])} samples={len(energy)} "
          f"E_rel={l2(energy, ref_e):.6g} E20_rel={energy[-1]/ref_e[-1]-1:.6g} "
          f"diss_rel={l2(rate, ref_d):.6g} peak_rel={peak[0]/dr-1:.6g} "
          f"peak_t={peak[1]:.6g} DNS_peak_t={tr:.6g} "
          f"max_div={max(r['fluid_div'] for r in rows):.6g} "
          f"max_flux_div={max(r['flux_div'] for r in rows):.6g}")

    print(f"{path.name} {dissipation(rows)}")
    if "whole_fluid_volume" in rows[0]:
        if any(abs(r["whole_fluid_volume"]-1) > 1e-10 or r["speed_l1"]<=0 or
               r["normal_mean_l1"]<=0 for r in rows):
            raise ValueError("incomplete domain or undefined velocity norm")
        div = [r["div_l1"]/(2*math.pi*r["speed_l1"]) for r in rows]
        jump = [r["normal_jump_l1"]/r["normal_mean_l1"] for r in rows]
        print(f"{path.name} max_eps_D={max(div):.6g} max_eps_C={max(jump):.6g}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dns', type=Path)
    parser.add_argument('history', type=Path, nargs='+')
    args = parser.parse_args()
    dns = reference(args.dns)
    for history in args.history:
        compare(history, dns)
