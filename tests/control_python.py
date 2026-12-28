"""Optional device-interoperability test. Invoke with torch or cupy."""
import sys
from pathlib import Path

from arborflow import FlowEnv


def surface_result(env, directional):
    total, faces = env.surface_load()
    tail = (12, 2) if directional else (12,)
    assert total.shape == tail and faces.shape[1:] == tail
    t = total[:,0] if directional else total
    q = faces[:,:,0] if directional else faces
    assert float(t[11]) == float(t[10]) == float(q[:,11].min()) == 1.
    area = q[:,7:8]
    assert abs(float(area.sum()-t[9])) < 1.e-12
    for i, field in enumerate((-q[:,0:1]*area*q[:,4:7], area*q[:,1:4], q[:,8:11])):
        assert float(abs(field.sum(0)-t[3*i:3*i+3]).max()) < 1.e-11
    return total, faces


def check_surface(backend, result, low, high, h):
    total, faces = result
    assert float(abs(total[10:,1]).max()) == float(abs(faces[:,11,1]).max()) == 0.
    errors = []
    for a, b, c in zip(result, low, high):
        fd = (c-b)/(2*h)
        for columns in ((slice(0,3),slice(3,6),slice(6,9)) if a.ndim==2
                        else (slice(0,1),slice(1,4),slice(4,7),slice(8,11))):
            expected = fd[...,columns]
            actual = a[...,columns,1]
            error = float(abs(expected-actual).max()/abs(expected).max())
            assert error < 1e-4, error
            errors.append(error)
    print(backend, "surface", len(faces), "pressure/viscous/moment and facet derivative errors", errors)


def section_fixture(env, array):
    # Quadratic material line in the x,z plane. The moving tangent
    # rotates against a nonzero transverse traction. A magnitude loses
    # both the crossing and its derivative.
    stations = [.02, .14, .26, .51, .63, .71, .84, .95]
    rows = []
    for s in stations:
        w, dw = .6*s, .2*s
        norm = (1+w*w)**.5
        u = (s-.37)/norm
        du = -.12/norm-u*w*dw/norm**2
        shear = [[u-w/norm, du-dw/norm**3], [0,0], [w*u+1/norm, w*du+dw*u-w*dw/norm**3]]
        rows.append([[.21,.02], *shear, [0,0], [1,0], [0,0], [s,0], [0,0], [.3*s*s,.1*s*s],
                     [.33,-.16], [1,0], [1,0]])
    ref = array([[.1,.4], [2,.01], [1,0]])
    x = array(stations)
    c = env.section(array(rows), x, ref)
    assert c.shape == (8,4,2) and float(c[:,2:,0].min()) == 1.
    assert float(abs(c[:,0]-array([.22,(-.54-.22*.01)/2])).max()) < 1.e-13
    assert float(abs(c[1:-1,1,0]-(x[1:-1]-.37)/2).max()) < 1.e-13
    assert float(abs(c[1:-1,1,1]+.06+(x[1:-1]-.37)*.0025).max()) < 1.e-13
    z = env.friction_zeros(c,x)
    assert float(abs(z[2,0]-array([.37,.12])).max()) < 1.e-13
    assert abs(float(z[2,1,0])-.5) < 1.e-13 and float(z[2,2:,0].min()) == 1.
    # A lost exterior stencil leaves a hole. Never bracket across it.
    c[2,3,0] = 0
    assert float(abs(env.friction_zeros(c,x)[:,2]).max()) == 0.
    c[:,3,0] = 1
    c[:,1,0] = array([1, 0, -1, 1, 0, 0, -1, -1])
    z = env.friction_zeros(c,x)
    assert float(abs(z[:,2,0]-array([0,-1,1,0,0,0,0,0])).max()) == 0.
    assert float(z[1,3,0]) == 0. and float(z[2,3,0]) == 1.
    assert float(abs(z[1,:,1]).max()) == 0.
    ref[2,0] = 0
    invalid = env.section(array(rows),x,ref)
    assert float(abs(invalid[:,0]).max()) == float(invalid[:,2,0].max()) == 0.
    assert float(invalid[:,3,0].min()) == 1.
    ref[1,0] = 0
    assert float(abs(env.section(array(rows),x,ref)).max()) == 0.


def check_material(backend, result, lo, hi, h):
    raw = result[:, :, 0]
    assert float(raw[:, 11:].min()) == 1.
    assert float(abs(result[:, 11:, 1]).max()) == 0.
    assert float(abs((raw[:, 1:4]*raw[:, 4:7]).sum(1)).max()) < 1.e-11
    assert float(abs(raw[:, 10]-raw[0, 10]).max()) == 0.
    assert float(lo[:, 11:].min()) == float(hi[:, 11:].min()) == 1.
    fd = (hi-lo)/(2*h)
    errors = []
    for a, b in ((0, 1), (1, 4), (4, 7), (7, 10)):
        error = float(abs(fd[:, a:b]-result[:, a:b, 1]).max()/abs(fd[:, a:b]).max())
        assert error < 1.e-4, error
        errors.append(error)
    print(backend, "material pressure, shear, normal and position derivative errors", errors)


def flexible(backend, array, folder, sheet=False):
    # Deliberately vary both actuation channels and their joint direction.
    xyz = array([[.54,.608,.578],[.808,.528,.516]])
    settings = dict(roots=8, level=4, dt=.0004, steps_per_action=4, pivot=(.45,.5,.5),
                    speed=0., heave=.005, spin=.8, stretch=.04, background=.25, drive=.01,
                    surface=folder/"wing.vtu", bend_mode=folder/"bend.disp", bend=.85)
    controls = [(.02, .35, .5, 1.), (-.12, .16, -.3, .7), (.07, -.37, .2, -.9),
                (.03, -.49, .1, -.6)]

    if sheet:
        settings.update(surface=folder/"sheet.vtu", bend_mode=folder/"sheet.disp", stretch=0.,
                        level=3, layers=3, pivot=(.475,.49375,.5), speed=1.2, heave=.013, spin=.83,
                        membrane=True, membrane_moment=True, commuting_transfer=True, smooth_upwind=True,
                        probe_gap=2.5)
        sites = array([[i, .25, .4, side] for i in (0, 1, 7, 19) for side in (1, -1)])
    else:
        sites = array([[i, .25, .4, 1] for i in (0, 1, 7, 19, 36, 59)])

    def rollout(env, delta=None):
        env.reset()
        env.load()
        for a, b, da, db in controls:
            q = [[a, da], [b, db]] if delta is None else [a+delta*da, b+delta*db]
            obs = env.step(array(q))
        wall = surface_result(env, delta is None)
        load = env.load()
        status = env.report()
        assert not status["failures"] and status["finite"] and status["changes"] > 0
        return obs, load, status, wall, env.sample_surface(sites)

    with FlowEnv(xyz, directional=True, **settings) as env:
        obs, force, state, surface, material = rollout(env)
        assert float(obs[:,4,0].min()) == float(force[4,0]) == 1
        assert abs(float(force[3,0])-.0064) < 1e-14
        repeat, duplicate, _, other, _ = rollout(env)
        assert float(abs(obs-repeat).max()) < 1e-9
        assert float(abs(force-duplicate).max()) < 1e-9
        assert float(abs(surface[0]-other[0]).max()) < 1e-9
    with FlowEnv(xyz, **settings) as env:
        h = 1e-5
        lo, low, x, left, s1 = rollout(env, -h)
        hi, high, y, right, s2 = rollout(env, h)
        check_material(backend, material, s1, s2, h)
        check_surface(backend,surface,left,right,h)
        assert all(x[k] == y[k] == state[k] for k in ("leaves", "changes"))
        fd = (hi[:, :3]-lo[:, :3])/(2*h)
        fl = (high[:3]-low[:3])/(2*h)
        vel_err = float(abs(fd-obs[:,:3,1]).max()/abs(fd).max())
        force_err = float(abs(fl-force[:3,1]).max()/abs(fl).max())
        print(backend, "flexible sheet" if sheet else "flexible wing", state, "probe_relative", vel_err, "load_relative", force_err)
        assert max(vel_err,force_err) < 1e-4
    with FlowEnv(xyz, wake_tol=.02, adapt_every=4, periodic_surface=True, **settings) as env:
        fixed = env.report()
        out, f, adapted, _, _ = rollout(env, 0.)
        assert adapted["leaves"] > fixed["leaves"]
        assert float(f[4]) == float(out[:,4].min()) == 1
        print(backend, "adaptive sheet" if sheet else "adaptive wing", fixed["leaves"], adapted["leaves"])


def membrane(backend, array, shift, moment=False, band=False, commute=False):
    settings = dict(surface=Path(__file__).resolve().parents[1]/"examples"/"plate.vtu",
                    membrane=True, membrane_shift=shift, membrane_moment=moment,
                    commuting_transfer=commute, wall_band=band, probe_gap=1. if band else 2.5, layers=2 if band else 3,
                    pivot=(.475,.49375,.5),
                    speed=.4, heave=.015, spin=.83, dt=.0006, nu=.0000625,
                    background=.25, steps_per_action=10)
    xyz = array([[.535,.67,.52],[.72,.64,.57]])
    sites = array([[i, .2, .3, side] for i in (0, 1) for side in (1, -1)])

    station = [.05,.25,.45,.58,.7,.9]
    line = array([[0,.35,s,1] if s<=.65 else [1,1-s,s-.65,1] for s in station])
    x = array(station)

    def sample(env, delta=None):
        env.reset()
        env.load()
        for a, da in ((.1,.4),(-.14,.7),(.2,-.5),(.12,.6)):
            signal = [a,da] if delta is None else [a+delta*da]
            out = env.step(array(signal))
        wall = surface_result(env, delta is None)
        load = env.load()
        info = env.report()
        assert info["finite"] and not info["failures"] and info["changes"]>0
        # Reference pressure from the same-step volume probe. Carry
        # the direction through the reference dynamic pressure as well.
        ref = array([[0.,0.],[.03125,.05],[1.,0.]]) if delta is None else array([0.,.03125+.05*delta,1.])
        ref[0] = out[0,3]
        ref[2] = out[0,4]
        section = env.section(env.sample_surface(line), x, ref)
        return out, load, info, wall, env.sample_surface(sites), section
    with FlowEnv(xyz, directional=True, **settings) as env:
        state, load, info, wall, material, c = sample(env)
        assert float(c[:,2:,0].min()) == 1.
        if shift:
            section_fixture(env, array)
        assert float(abs(material[0, 4:7]+material[1, 4:7]).max()) < 1e-13
        assert float(abs(material[0, 7:10]-material[1, 7:10]).max()) < 1e-13
        assert abs(float(material[0, 0, 0]-material[1, 0, 0])) > 1.e-6
        assert float(state[:,4,0].min()) == float(load[4,0]) == 1.
    with FlowEnv(xyz, **settings) as env:
        h = 1e-5
        lo, low, a, left, s1, c1 = sample(env, -h)
        hi, high, b, right, s2, c2 = sample(env, h)
        dc = (c2-c1)/(2*h)
        errors = [float(abs(dc[:,i]-c[:,i,1]).max()/abs(dc[:,i]).max()) for i in (0,1)]
        print(backend, "section Cp and signed Cf derivative errors", errors)
        assert max(errors) < 1.e-4
        check_material(backend, material, s1, s2, h)
        check_surface(backend,wall,left,right,h)
        assert all(info[k]==a[k]==b[k] for k in ("leaves","changes"))
        fd = (hi[:,:3]-lo[:,:3])/(2*h)
        ld = (high[:3]-low[:3])/(2*h)
        dv = float(abs(fd-state[:,:3,1]).max()/abs(fd).max())
        df = float(abs(ld-load[:3,1]).max()/abs(ld).max())
        print(backend, "membrane", "shift", shift, "moment", moment, "band", band, "commuting", commute,
              info, "probe_relative", dv, "load_relative", df, flush=True)
        assert dv < 1e-4 and df < 1e-4
    with FlowEnv(xyz, **dict(settings,steps_per_action=1)) as env:
        initial = env.sample_surface(sites)
        assert float(abs(env.section(env.sample_surface(line), x, array([0.,1.,1.]))).max()) == 0.
        assert float(initial[:, 11].min()) == 1. and float(initial[:, 12].max()) == 0.
        assert float(abs(initial[0, 7:10]-array([.395, .49375, .398])).max()) < 1e-12
        assert float(abs(env.sample_surface(array([[2.,.2,.3,1.]]))).max()) == 0.
        command = array([.03])
        env.step(command)
        total, faces = env.surface_load()
        assert float(total[11]) == float(faces[:,11].max()) == 0.
        invalid = env.sample_surface(sites)
        assert float(abs(invalid).max()) == 0.
        env.step(command)
        fresh, _ = surface_result(env,False)
        assert float(env.sample_surface(sites)[:, 11:].min()) == 1.
        assert float(abs(invalid).max()) == 0.
        assert float(fresh[11]) == 1. and float(total[11]) == 0.

    # A pressure-difference sensor drives the next spin increment. The
    # arithmetic is linear in the observation, so it also transports
    # the tangent with no special handling in either array library.
    def feedback(env, command):
        env.reset()
        env.load()
        valid = array([1.])
        for _ in range(4):
            env.step(command)
            total, faces = env.surface_load()
            valid *= total[11].reshape(-1)[:1]
            command = (.08*(faces[1,0]-faces[0,0])).reshape(-1)
        out = env.load()
        assert float(valid[0]) == 1 and float(out[4].reshape(-1)[0]) == 1.
        return out

    short = dict(settings,steps_per_action=4)
    with FlowEnv(xyz, directional=True, **short) as env:
        ref = feedback(env, array([.03,1.]))
    with FlowEnv(xyz, **short) as env:
        h = 1e-5
        low = feedback(env, array([.03-h]))
        high = feedback(env, array([.03+h]))
        fd = (high[:3]-low[:3])/(2*h)
        error = float(abs(fd-ref[:3,1]).max()/abs(fd).max())
        print(backend, "wall feedback force derivative relative", error, flush=True)
        assert error < 1e-4


def run(backend):
    if backend == "torch":
        import torch
        stream = torch.cuda.Stream()
        context = torch.cuda.stream(stream)

        def array(data):
            return torch.tensor(data, device="cuda", dtype=torch.float64)
    else:
        import cupy
        context = stream = cupy.cuda.Stream(non_blocking=True)

        def array(data):
            return cupy.asarray(data, dtype=cupy.float64)

    with context:
        membrane(backend, array, False)
        membrane(backend, array, True)
        membrane(backend, array, False, True)
        if "--wall-band" in sys.argv[2:]:
            membrane(backend, array, False, True, True)
        if "--commuting-transfer" in sys.argv[2:]:
            membrane(backend, array, shift=True, moment=True,
                     band="--wall-band" in sys.argv[2:], commute=True)
        if len(sys.argv)>2 and not sys.argv[2].startswith("--"):
            flexible(backend, array, Path(sys.argv[2]))
        if "--flexible-sheet" in sys.argv[2:]:
            flexible(backend, array, Path(sys.argv[sys.argv.index("--flexible-sheet")+1]), sheet=True)
        xyz = array([[.65, .52, .505], [.38, .5, .5], [2, .25, .25]])
        settings = dict(roots=6, dt=.001, steps_per_action=4, pivot=(.381,.506,.494), stretch=.13)
        with FlowEnv(xyz, directional=True, **settings) as env:
            initial = env.observe()
            layout = env.leaf_layout()
            assert layout.dtype == (torch.int64 if backend == "torch" else cupy.int64)
            assert layout.shape == (env.report()["leaves"], 2)
            assert (layout[1:, 0] > layout[:-1, 0]).all()
            assert ((layout[:, 1] >= 1) & (layout[:, 1] <= 3)).all()
            try:
                env.surface_load()
                raise AssertionError("analytic geometry has no original facets")
            except ValueError:
                pass
            assert initial.shape == (3, 5, 2)
            assert float(env.load()[4, 0]) == 0
            try:
                env.step(array([1.0]))
                raise AssertionError("incorrect action size accepted")
            except ValueError:
                pass
            act = array([.36, 1.])
            for _ in range(4):
                out = env.step(act)
            retained = out.clone() if backend == "torch" else out.copy()
            data = env.report()
            force = env.load()
            assert force.shape == (5, 2) and float(force[4, 0]) == 1
            assert float(force[3, 0]) == .016 and float(abs(env.load()-force).max()) == 0
            assert data["step"] == 16 and data["finite"] and not data["failures"]
            changed = env.leaf_layout()
            assert layout.shape != changed.shape or (changed != layout).any()
            obs0 = env.reset()
            assert (env.leaf_layout() == layout).all()
            assert float(env.load()[4, 0]) == 0
            assert env.report()["step"] == 0
            assert float(abs(initial-obs0).max()) < 1e-10
            assert float(abs(out-retained).max()) == 0
        assert float(out[0, 4, 0]) == 1
        assert float(out[1:, 4, 0].sum()) == 0
        assert float(out[0, 4, 1]) == 0
        with FlowEnv(xyz, **settings) as env:
            assert (env.leaf_layout() == layout).all()
            def trajectory(delta):
                env.reset()
                env.load()
                for _ in range(4):
                    final = env.step(array([.36+delta]))
                return final, env.load()
            h = 1e-5
            (lo, f_lo), (hi, f_hi) = trajectory(-h), trajectory(h)
            f_fd = (f_hi[:3]-f_lo[:3])/(2*h)
            f_err = float(abs(force[:3, 1]-f_fd).max()/abs(f_fd).max())
            assert f_err < 1e-4
            fd = (hi-lo)/(2*h)
            exact = float(out[0, 1, 1])
            err = abs(float(fd[0, 1])/exact-1)
            assert err < 1e-4
            # Exercise device-only feedback, including allocation reuse.
            obs = env.reset()
            for _ in range(5):
                action = (-.3*obs[0, 1:2]).reshape(1)
                obs = env.step(action)
            closed = env.report()
            assert closed["step"] == 20 and not closed["failures"] and closed["finite"]
            stream.synchronize()
            print(backend, "closed_loop", closed, "probe_y_derivative", exact, "relative", err,
                  "load_relative", f_err)
    try:
        env.observe()
        raise AssertionError("closed environment accepted")
    except RuntimeError:
        pass


if __name__ == "__main__":
    run(sys.argv[1])
