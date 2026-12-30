"""Offline checks for the cylinder report, including a DG sign jump."""
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_cylinder as report


class Table(str):
    def open(self):
        return io.StringIO(self)


def reject(history, profile):
    try:
        report.compare(Table(history), Table(profile), 10.)
    except ValueError:
        return
    raise AssertionError("accepted an invalid DFG observation")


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
    print("cylinder report and seam checks passed")


if __name__ == "__main__":
    verify()
