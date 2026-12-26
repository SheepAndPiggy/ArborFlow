"""Create the validation figures from raw solver histories, never fitted curves.

Usage after building the solver:
  python3 tools/validation_plots.py tgv --dns /path/to/TGV_Re1600.dat
  python3 tools/validation_plots.py timing
  python3 tools/validation_plots.py channel --dns /path/to/channel180
  python3 tools/validation_plots.py stress --dns /path/to/channel180
  python3 tools/validation_plots.py forces
  python3 tools/validation_plots.py crossing
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
import numpy as np

import compare_channel
import compare_tgv

DATA = Path(__file__).resolve().parents[1] / "docs/three/data"
INK, BLUE, ORANGE, GRAY = "#172938", "#006E81", "#B65116", "#758495"
WIDTH = 180/25.4
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": .7, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "legend.fontsize": 8,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})


def pair():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 78/25.4))
    fig.subplots_adjust(left=.104, right=.976, top=.76, bottom=.197, wspace=.36)
    for i, ax in enumerate(axes):
        ax.text(-.234, 1.07, "ab"[i], transform=ax.transAxes, weight="bold",
                fontsize=10, va="baseline", ha="left")
        ax.grid(axis="y", linewidth=.45, color="#E2E8EC")
        ax.set_axisbelow(True)
    return fig, axes


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52,.995),
               ncol=len(handles), columnspacing=1.8, handlelength=2.5, handletextpad=.55)


def tgv(path):
    fig, (a, b) = pair()
    a.set_title("Kinetic energy", loc="left", pad=9, weight="bold")
    b.set_title("Dissipation rate", loc="left", pad=9, weight="bold")
    for name, color, style in [("tgv-r32-wale.csv", GRAY, (0,(2,1.6))),
                               ("tgv-compact-r64.csv", ORANGE, (0,(4,1.4))),
                               ("tgv-rt-r96.csv", BLUE, "-")]:
        with (DATA / name).open() as f:
            rows = list(csv.DictReader(f))
        time = [float(r["t_star"]) for r in rows]
        assert all(x < y for x, y in zip(time, time[1:])) and time[-1] == 20
        assert all(r["pcg_failures"] == "0" and r["finite"] == "1" for r in rows)
        energy = [float(r["energy"]) for r in rows]
        diss = [-float(r["rhs_power"])/(2*math.pi) for r in rows]
        label = f"{int(rows[0]['leaves']):,} leaves"
        for ax, values in [(a, energy), (b, diss)]:
            ax.plot(time, values, lw=1.4, color=color, ls=style, label=label)
    t, e, d = zip(*compare_tgv.reference(path))
    for ax, y in [(a, e), (b, d)]:
        # All 1,001 DNS samples form the fine reference line.
        ax.plot(t, y, color=INK, lw=.8, ls=(0,(5,3)), label="DNS")
        ax.set_xlim(0,20)
        ax.set_xticks([0,5,10,15,20])
        ax.set_xlabel("Dimensionless time  t*")
    a.set_ylim(0,.132)
    a.set_yticks([0,.03,.06,.09,.12])
    b.set_ylim(0,.0185)
    b.set_yticks([0,.004,.008,.012,.016])
    a.set_ylabel("Mean kinetic energy  E")
    b.set_ylabel("Energy loss  −dE/dt*")
    legend(fig, a)
    return fig


def cases(path, version):
    data = {}
    active = None
    with path.open() as f:
        for line in f:
            if line.startswith(("flow-", "bench_3d_flow ")):
                binary, name, roots, level, tangent, steps, *rest = line.split()
                active = (name, roots, level, tangent, steps) if binary == version else None
            elif line.startswith("rep=") and active:
                r = dict(item.split("=") for item in line.split())
                assert float(r["flux_div"]) < 1e-7
                key = (*active, int(r["leaves"].split("..")[-1]))
                values = data.setdefault(key, [])
                assert int(r["rep"]) == len(values)
                values.append(float(r["device_ms"]))
    assert len(data) == 7 and all(len(v) == 5 for v in data.values())
    return data


def timing():
    fig, ax = plt.subplots(figsize=(WIDTH, 92/25.4))
    fig.subplots_adjust(left=.236, right=.956, top=.86, bottom=.16)
    data = cases(DATA / "flow-ordered.txt", "flow-near-default")
    final = cases(DATA / "flow-ordered.txt", "flow-ordered")
    assert data.keys() == final.keys()
    names = []
    for i, (key, before) in enumerate(data.items()):
        after = final[key]
        name, _, _, tangent, _, leaves = key
        label = {"body": "Moving body", "tgv": "Vortex", "wing": "Wing"}[name]
        if tangent == "1":
            label = "Tangent"
        names.append(f"{label} · {leaves:,}")
        ax.plot([median(before), median(after)], [i,i], color="#AAC2CC", lw=1.5)
        for offsets, color, symbol in [(before, GRAY, "s"), (after, BLUE, "o")]:
            # Mark every timed batch, with small fixed vertical offsets
            # in acquisition order. The filled symbol is the median.
            ax.scatter(offsets, [i+(j-2)*.082 for j in range(5)], s=7, color=color,
                       marker=symbol, alpha=.65, linewidth=0, zorder=3)
            ax.scatter([median(offsets)], [i], s=24, color=color, marker=symbol,
                       edgecolors="white", linewidth=.4, zorder=4)
        speed = 100*(1-median(after)/median(before))
        label = f"{-speed:+.1f}%".replace("-", "−")
        ax.text(64, i, label, va="center", ha="right", color=BLUE, weight="bold", fontsize=7.5)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_ylim(len(names)-.5,-.5)
    ax.set_xlim(0,65)
    ax.set_xticks(range(0,51,10))
    ax.grid(axis="x", color="#E2E8EC", linewidth=.45)
    ax.set_axisbelow(True)
    ax.set_xlabel("GPU time per step (ms)")
    keys = [Line2D([],[], marker=m, color=c, ls="none", label=s, markersize=5)
            for m,c,s in [("s", GRAY, "Earlier build"), ("o", BLUE, "Revised build")]]
    ax.legend(handles=keys, ncol=2, loc="lower right", bbox_to_anchor=(1,1.02))
    ax.set_title("Complete step on RTX 5070 Ti", loc="left", pad=11, weight="bold")
    return fig


def channel(directory):
    fig, (a, b) = pair()
    a.set_title("Mean streamwise velocity", loc="left", weight="bold", pad=9)
    b.set_title("Reynolds shear stress", loc="left", weight="bold", pad=9)
    sources = [("channel64-mean.csv", GRAY, "Earlier model"),
               ("channel64-normal.csv", BLUE, "Normal recovery"),
               ("channel64-profile.csv", ORANGE, "Spalding profile")]
    for name, color, label in sources:
        windows = compare_channel.windows(DATA / name, 4, 8)
        assert abs(windows[0][0]-4)<1e-10 and abs(windows[-1][1]-8)<1e-10
        assert len(windows)==40 and all(rows[0]["n"]==64 and rows[0]["samples"]==20
                                        for _,_,rows in windows)
        profile = compare_channel.profile(windows)
        for ax, j in [(a,1), (b,5)]:
            ax.plot([p[0]*182.088 for p in profile], [p[j] for p in profile],
                    color=color, lw=1.2, marker="o", ms=2.75, mec="white",
                    mew=.25, label=label)
    dns = compare_channel.reference(directory)[:-1]
    for ax, j in [(a,1), (b,5)]:
        ax.plot([p[0]*182.088 for p in dns], [p[j] for p in dns],
                lw=1.1, color=INK, ls="--", label="DNS")
        ax.set_xlim(0,185)
        ax.set_xticks([0,45,90,135,180])
        ax.set_xlabel("Wall distance  y+")
    a.set_ylim(bottom=0)
    a.set_ylabel("Velocity  U+")
    b.set_ylabel("Shear stress in wall units")
    legend(fig, a)
    return fig


def stress(directory):
    fig, (a, b) = pair()
    a.set_title("Near-wall velocity", loc="left", weight="bold", pad=9)
    b.set_title("Total shear imbalance", loc="left", weight="bold", pad=9)
    for name, color, label, marker in [
            ("channel64-close.csv", ORANGE, "Mean traction", "o"),
            ("channel64-mean-gradient.csv", BLUE, "Mean traction and gradient", "s")]:
        windows = compare_channel.windows(DATA / name, 4, 8)
        assert len(windows)==40 and all(r[0]["n"]==64 and r[0]["samples"]==20 for _,_,r in windows)
        sol = compare_channel.profile(windows)
        shear = compare_channel.stress_profile(windows, sol)
        y = [p[0]*182.088 for p in sol]
        for ax, u in [(a,[p[1] for p in sol]), (b,[p[2]-p[3] for p in shear])]:
            end = 9 if ax==a else len(y)
            ax.plot(y[:end], u[:end], lw=1.25, color=color, label=label, marker=marker,
                    ms=4 if ax==a else 3, mec="white", mew=.4)
    dns = compare_channel.reference(directory)
    dns = dns[:1+next(i for i, p in enumerate(dns) if p[0]*182.088 >= 46)]
    a.plot([p[0]*182.088 for p in dns], [p[1] for p in dns], color=INK, ls="--",
           lw=1.05, label="Lee–Moser DNS")
    a.set(xlim=(-.7,46), xticks=[0,10,20,30,40], ylim=(-.25,16), ylabel="Velocity  U+")
    b.axhline(0., color=INK, lw=.8, ls="--", zorder=1)
    b.set(xlim=(-2,185), xticks=[0,45,90,135,180], ylabel="Excess shear in wall units")
    for ax in (a,b):
        ax.set_xlabel("Wall distance  y+")
    legend(fig, a)
    return fig


def forces():
    fig, axes = pair()
    rows = np.genfromtxt(DATA/"force-windows.csv", names=True, delimiter=",")
    rows = rows[rows["sheet"]==0]
    for ax, dim, title in zip(axes, "xy", ("Streamwise force", "Transverse force")):
        ax.set_title(title, loc="left", weight="bold", pad=9)
        for dt in (.0004,.0002):
            data = rows[rows["dt"]==dt]
            ns = np.unique(data["n"])
            balance, surface = [], []
            for n in ns:
                selected = data[data["n"]==n]
                assert np.allclose(selected["time"],np.arange(21,26)/100)
                assert np.all(selected["div"]<1.e-7)
                balance.append(selected["f"+dim].mean())
                surface.append((selected["p"+dim]+selected["v"+dim]).mean())
            for color, values in [(BLUE,balance),(ORANGE,surface)]:
                ax.plot(ns, np.array(values)*1.e3, color=color, lw=1.15, clip_on=True,
                        marker="o" if dt==.0004 else "s", ms=4 if dt==.0004 else 6,
                        mfc=color if dt==.0004 else "none", mew=.85)
        ax.set_xlabel("Finest resolution  1/h")
        ax.set_ylabel(f"Force  F{dim}  × 10³")
        ax.set_xticks(np.unique(rows["n"]))
        ax.margins(x=.07,y=.1)
    lines = [Line2D([],[],color=c, lw=1.3,label=label)
             for c,label in [(BLUE,"Momentum balance"),(ORANGE,"Surface stress")]]
    lines += [Line2D([],[],color=INK, ls="none", marker=marker, ms=5, mfc=fill, label=label)
              for marker,fill,label in [("o",INK,"Δt = 0.0004"),("s","none","Δt = 0.0002")]]
    fig.legend(handles=lines,ncol=4,loc="upper center",bbox_to_anchor=(.51,.995),
               columnspacing=1.4,handlelength=2,handletextpad=.5)
    return fig


def section(data, tag, scale=.25):
    # Sample the full local Q2 velocity polynomial at subcell centres.
    # Neighbouring DG traces never share values, even at identical points.
    lo, h = data[tag+"_lo"], data[tag+"_h"]
    u = data[tag+"_u"]
    outline = data[tag+"_wall"]
    steps = 8
    t = (np.arange(steps)+.5)/steps
    phi = np.stack(((1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)), axis=-1)
    sampled = np.einsum("ia,jb,nabc->nijc", phi, phi, u, optimize=True)
    speed = np.linalg.norm(sampled, axis=-1).reshape(-1)/scale
    square = np.array([[0,0],[1,0],[1,1],[0,1]])
    y,x = np.indices((steps,steps))
    tiles = (np.stack([x,y], axis=2).reshape(-1,1,2)+square)/steps
    coords = (lo[:,None,None,:]+h[:,None,None,None]*tiles).reshape(-1,4,2)
    mesh = lo[:,None,:]+h[:,None,None]*square
    return coords, speed, mesh, outline


def crossing(path):
    with np.load(path) as data:
        coords, speed, mesh, outline = section(data,"xy",1.)
        t = float(data["time"])
        u = data["xy_u"]
        h = data["xy_h"][:,None,None]
        # Check the exported vorticity against the two in-plane strong
        # derivatives before rendering a positive-side DG trace.
        d = np.array([[-3.,4.,-1.],[-1.,0.,1.],[1.,-4.,3.]])
        curl = (np.einsum("jk,nak->naj",d,u[...,1])-np.einsum("ik,nkj->nij",d,u[...,0]))/h
        np.testing.assert_allclose(curl,data["xy_curl"],rtol=1e-10,atol=1e-11)
        steps = round(math.sqrt(len(coords)/len(mesh)))
        x = (np.arange(steps)+.5)/steps
        phi = np.stack(((1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)),axis=1)
        vort = np.einsum("ia,jb,nab->nij",phi,phi,curl).ravel()
    fig, axes = plt.subplots(1,2,figsize=(WIDTH,106/25.4))
    fig.subplots_adjust(left=.085,right=.98,top=.89,bottom=.235,wspace=.21)
    vmax = math.ceil(max(abs(vort))/50)*50
    for i,(ax,values,cmap,norm,title) in enumerate(zip(
            axes,[speed,vort],["viridis","RdBu_r"],
            [mpl.colors.Normalize(0,math.ceil(max(speed)*2)/2),
             mpl.colors.AsinhNorm(linear_width=4,vmin=-vmax,vmax=vmax)],
            ["Speed and leaf edges","Spanwise vorticity"])):
        colors = PolyCollection(coords,array=values,cmap=cmap,norm=norm,
                                edgecolors="none",rasterized=True,antialiased=False)
        ax.add_collection(colors)
        if not i:
            ax.add_collection(PolyCollection(mesh,facecolors="none",edgecolors="white",
                                             linewidth=.28,alpha=.4,rasterized=True))
        ax.axvline(0,color=INK if i else "white",lw=.8,ls=(0,(4,3)),alpha=.8)
        ax.fill(*outline.T,facecolor="#F8F7EE",edgecolor=INK,lw=.9,zorder=4)
        ax.set(xlim=(-.5,.5),ylim=(0,1),aspect="equal",xlabel="Periodic x",ylabel="y" if not i else "")
        ax.set_title(title,loc="left",pad=9,weight="bold")
        ax.set_title(f"t = {t:.2f}",loc="right",fontsize=8,pad=9)
        ax.text(-.16,1.05,"ab"[i],transform=ax.transAxes,fontsize=10,weight="bold")
        bounds = ax.get_position()
        bar = fig.add_axes([bounds.x0,.107,bounds.width,.030],label=f"<colorbar>{i}")
        fig.colorbar(colors,cax=bar,orientation="horizontal",
                     ticks=[-vmax,-50,-5,0,5,50,vmax] if i else None,
                     format=mpl.ticker.StrMethodFormatter("{x:g}") if i else None)
    return fig


def wing(path):
    with np.load(path) as data:
        panels = [section(data, tag) for tag in ("xy","zy")]
        time = float(data["time"])
    # The solid is hidden by the actual surface. Restrict colour limits
    # to the visible aperture outside the closed contour on each cut.
    limits = [(.15,.95),(.10,.90)]
    maximum = 0
    for (points, values, _, outline), (lo, hi) in zip(panels, limits):
        c = points.mean(axis=1)
        visible = (c[:,0]>=lo)&(c[:,0]<=hi)&(c[:,1]>=.32)&(c[:,1]<=.68)
        visible &= ~mpl.path.Path(outline).contains_points(c)
        maximum = max(maximum, values[visible].max())
    norm = mpl.colors.Normalize(vmin=0, vmax=math.ceil(maximum*4)/4)
    fig, axes = plt.subplots(2,1,figsize=(WIDTH,170/25.4))
    fig.subplots_adjust(left=.087, right=.85, top=.945, bottom=.079, hspace=.36)
    labels = [("Mid-span section", "z", "x"), ("Spanwise section", "x", "z")]
    for i, (ax, (points, speed, cells, wall), bounds, names) in enumerate(zip(axes,panels,limits,labels)):
        title, cut, horizontal = names
        colors = PolyCollection(points, array=speed, cmap="viridis", norm=norm,
                                edgecolors="none", rasterized=True, antialiased=False)
        ax.add_collection(colors)
        ax.add_collection(PolyCollection(cells, facecolors="none", edgecolors="white",
                                         linewidth=.26, alpha=.38, rasterized=True))
        ax.fill(wall[:,0],wall[:,1], facecolor="#F5F6F3", edgecolor=INK, linewidth=.8, zorder=4)
        ax.set(xlim=bounds,ylim=(.32,.68),aspect="equal",xlabel=horizontal,ylabel="y")
        ax.set_yticks([.35,.40,.45,.50,.55,.60,.65])
        ax.set_title(f"{title}   ·   {cut} = 0.50", loc="left", weight="bold", pad=8)
        ax.set_title(f"t = {time:.3f}", loc="right", fontsize=8, pad=8)
        ax.text(-.094,1.052,"ab"[i],transform=ax.transAxes,weight="bold",fontsize=10,
                ha="left",va="bottom")
    bar = fig.add_axes([.882,.301,.014,.412], label="<colorbar>")
    fig.colorbar(colors, cax=bar, label="Speed / reference speed")
    return fig


def save(fig, args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if args.audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        qa = out/"qa"
        qa.mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(fig, json_out=qa/(args.plot+".alignment.json"),
                                           overlay_svg=qa/(args.plot+".alignment.svg"),
                                           tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(out/f"{args.plot}.pdf", facecolor="white")
    fig.savefig(out/f"{args.plot}.svg", facecolor="white")
    fig.savefig(out/f"{args.plot}.png", dpi=300, facecolor="white")
    fig.savefig(out/f"{args.plot}.tiff", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plot", choices=["tgv","timing","channel","stress","wing","forces","crossing"])
    parser.add_argument("--out", type=Path, default=Path("output/figures"))
    parser.add_argument("--dns", type=Path)
    parser.add_argument("--sections", type=Path)
    parser.add_argument("--audit", action="store_true", help="run optional external panel-alignment checks")
    args = parser.parse_args()
    if args.plot in ("tgv","channel","stress") and args.dns is None:
        parser.error("provide --dns for a DNS comparison")
    if args.plot == "wing":
        save(wing(args.sections or DATA / "wing-planes.npz"), args)
    elif args.plot == "forces":
        save(forces(), args)
    elif args.plot == "crossing":
        save(crossing(args.sections or DATA / "crossing-plane.npz"), args)
    elif args.plot == "timing":
        save(timing(), args)
    else:
        draw = {"tgv":tgv, "channel":channel, "stress":stress}[args.plot]
        save(draw(args.dns), args)
