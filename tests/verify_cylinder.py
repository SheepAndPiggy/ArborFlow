"""Offline checks for the cylinder report, including a DG sign jump."""
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_cylinder as report
import compare_cycle as periodic


class Table(str):
    def open(self):
        return io.StringIO(self)


def reject(history, profile):
    try:
        report.compare(Table(history), Table(profile), 10.)
    except ValueError:
        return
    raise AssertionError("accepted an invalid DFG observation")


def check_cycles():
    period = .32
    lines = ["re=100", "step,time,inflow,net_flux,cd,cl,dp,probe_v,cd_reaction,cl_reaction"]
    for i in range(1, 1351):
        time = i*.02
        angle = 2.*math.pi*time/period
        lines.append(f"{2*i},{time},.041,0,{3.+.1*math.cos(2*angle)},{-math.cos(angle)},"
                     f"2,{math.sin(angle)},3,0")
    text = "\n".join(lines)+"\n"
    rows = periodic.history(Table(text))
    series = periodic.cycles(rows, 25.)
    stats = series[-1][0]
    assert math.isclose(stats["period"], period) and math.isclose(stats["st"], .1/period)
    assert math.isclose(stats["cl_range"], 2.) and math.isclose(stats["cd_mid"], 3.)
    assert max(map(abs, periodic.differences(series[-1], series[-2]).values())) < 1.e-11
    stations = []
    for i in range(720):
        angle = i*math.pi/360
        x, y = math.cos(angle), math.sin(angle)
        g = int(i > 100)
        stations.append(f"{.5*i},{.2+.05*x},{.2+.05*y},{-x},{-2*x},{math.cos(2*angle-.01)},{g},{g}")
    header = "step,time,theta_deg,x,y,p,cp_outlet,cf_ccw,group_before,group_after\n"
    frames = ["".join(f"{r['step']},{r['time']},{s}\n" for s in stations) for r in rows[-36:]]
    wall = Table(header+"".join(frames))
    samples = []
    result = periodic.wall_data(wall, rows, stats, samples)
    assert result["frames"] == 16 and result["upper_unresolved"] == result["lower_unresolved"] == 0
    assert abs(result["upper_resolved_max_deg"]-45.-.005*180/math.pi) < 1.e-5
    # Each run has a different clock, period and sampling frequency.
    # After synchronization only two prescribed station offsets remain.
    def series_at(start, duration, count, offset):
        data = []
        for j in range(count+1):
            phase = j/count
            p = [phase**2]*720
            tau = [1.-2.*phase]*720
            p[127] += offset
            tau[719] -= 2.*offset
            data.append((start+phase*duration, p, tau))
        return data, dict(t0=start, period=duration)

    delta = periodic.wall_differences(*series_at(2., .3, 18, .5), *series_at(5., .31, 21, 0.))
    assert math.isclose(delta["cp_rms"], .5/math.sqrt(720))
    assert math.isclose(delta["cf_rms"], 1./math.sqrt(720))
    assert delta["cp_peak_deg"] == 63.5 and delta["cf_peak_deg"] == 359.5
    assert periodic.wall_differences(samples, stats, samples, stats)["cp_max"] == 0.
    try:
        periodic.wall_differences(samples, stats, samples[5:], stats)
    except ValueError:
        pass
    else:
        raise AssertionError("extrapolated missing wall samples")
    for invalid in (header+"".join(frames[:-1]), header+"".join(frames[30:]),
                    header+"".join(frames[:2]+frames[3:]), wall.rsplit("\n", 2)[0]):
        try:
            periodic.wall_data(Table(invalid), rows, stats)
        except ValueError:
            continue
        raise AssertionError("accepted an incomplete wall series")
    for invalid in (text.replace("re=100", "re=20"), text.replace(".041,0", ".041,1"),
                    "\n".join(lines[:21]+lines[22:])):
        try:
            periodic.history(Table(invalid))
        except ValueError:
            continue
        raise AssertionError("accepted an invalid periodic history")
    try:
        periodic.cycles(rows, 26.95)
    except ValueError:
        return
    raise AssertionError("accepted a partial cycle")


def verify():
    history = ("re=20 groups=5\n"
               "step,time,inflow,net_flux,relative_change,cd,cl,cd_reaction,cl_reaction,"
               "dp,wake_length,wake_pockets,wake_group_change\n"
               "500,5,.0082,0,.03,5.4,.01,5.41,.012,.03,.081,1,0\n"
               "1000,10,.0082,0,.01,5.5,.02,5.51,.022,.04,.085,1,0\n")
    profile = "theta_deg,x,y,p,cp_outlet,cf_ccw,group_before,group_after\n"
    for i in range(720):
        theta = i*math.pi/360
        x, y = math.cos(theta), math.sin(theta)
        # A continuous reversal between 359.5 and 360 degrees, and a
        # jump between 179.5 and 180 degrees.
        g = int(360 <= i < 550)
        profile += f"{.5*i},{.2+.05*x},{.2+.05*y},{-.02*x},{-x},{1 if i<360 else -1},{g},{g}\n"
    other = profile.replace(",1,0,0\n", ",3,0,0\n")
    stats, zeros = report.compare(Table(history), Table(profile), 10., (Table(history), Table(other)))
    assert zeros == [(179.5, 180., None, "+-"), (359.5, 360., 359.75, "-+")]
    assert math.isclose(stats["cd_last_change"], .1)
    assert stats["dp_rel"] == .04/report.REFERENCE["dp"]-1
    assert stats["cp_max_delta"] == 0. and stats["cf_max_delta"] == 2.
    assert math.isclose(stats["cf_rms_delta"], math.sqrt(2.))
    reject(history.replace("re=20", "re=100"), profile)
    reject(history.replace("1000,10", "1000,9"), profile)
    reject(history.replace(".04,.085", ".03,.085"), profile)
    reject(history.replace(".085,1", ".085,0"), profile)
    reject(history.replace(".0082,0", ".0082,1"), profile)
    reject(history, profile.rsplit("\n", 2)[0])
    reject(history, profile.replace("179.5,", "179.4,"))
    reject(history, profile.replace("179.5,", "nan,"))
    check_cycles()
    if len(sys.argv) == 2:
        bench = periodic.cycles(periodic.reference(Path(sys.argv[1])), 9.)
        stats = bench[-1][0]
        assert len(bench) == 2
        assert abs(stats["period"]-.33130) < 1.e-5
        assert 3.22 < stats["cd_max"] < 3.23 and -1.03 < stats["cl_min"] < -1.01
        assert 2.50 < stats["dp_max"] < 2.51 and .98 < stats["probe_v_max"] < 1.
        periodic.show("reference", stats)
    print("cylinder report, seam and cycle checks passed")


if __name__ == "__main__":
    verify()
