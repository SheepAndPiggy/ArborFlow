"""Optional device-interoperability test. Invoke with torch or cupy."""
import sys
from pathlib import Path

from diffibm import FlowEnv


def wing(backend, array, folder):
    # Deliberately vary both actuation channels and their joint direction.
    xyz = array([[.54,.608,.578],[.808,.528,.516]])
    settings = dict(roots=8, level=4, dt=.0004, steps_per_action=4, pivot=(.45,.5,.5),
                    speed=0., heave=.005, spin=.8, stretch=.04, background=.25, drive=.01,
                    surface=folder/"wing.vtu", bend_mode=folder/"bend.disp", bend=.85)
    controls = [(.02, .35, .5, 1.), (-.12, .16, -.3, .7), (.07, -.37, .2, -.9),
                (.03, -.49, .1, -.6)]

    def rollout(env, delta=None):
        env.reset()
        env.load()
        for a, b, da, db in controls:
            q = [[a, da], [b, db]] if delta is None else [a+delta*da, b+delta*db]
            obs = env.step(array(q))
        load = env.load()
        status = env.report()
        assert not status["failures"] and status["finite"] and status["changes"] > 0
        return obs, load, status

    with FlowEnv(xyz, directional=True, **settings) as env:
        obs, force, state = rollout(env)
        assert float(obs[:,4,0].min()) == float(force[4,0]) == 1
        assert abs(float(force[3,0])-.0064) < 1e-14
        repeat, duplicate, _ = rollout(env)
        assert float(abs(obs-repeat).max()) < 1e-9
        assert float(abs(force-duplicate).max()) < 1e-9
    with FlowEnv(xyz, **settings) as env:
        h = 1e-5
        lo, low, x = rollout(env, -h)
        hi, high, y = rollout(env, h)
        assert all(x[k] == y[k] == state[k] for k in ("leaves", "changes"))
        fd = (hi[:, :3]-lo[:, :3])/(2*h)
        fl = (high[:3]-low[:3])/(2*h)
        vel_err = float(abs(fd-obs[:,:3,1]).max()/abs(fd).max())
        force_err = float(abs(fl-force[:3,1]).max()/abs(fl).max())
        print(backend, "flexible", state, "probe_relative", vel_err, "load_relative", force_err)
        assert max(vel_err,force_err) < 1e-4
    with FlowEnv(xyz, wake_tol=.02, adapt_every=4, **settings) as env:
        fixed = env.report()
        out, f, adapted = rollout(env, 0.)
        assert adapted["leaves"] > fixed["leaves"]
        assert float(f[4]) == float(out[:,4].min()) == 1
        print(backend, "adaptive wing", fixed["leaves"], adapted["leaves"])


def membrane(backend, array):
    settings = dict(surface=Path(__file__).resolve().parents[1]/"examples"/"plate.vtu",
                    membrane=True, probe_gap=2.5, layers=3, pivot=(.475,.49375,.5),
                    speed=.4, heave=.015, spin=.83, dt=.0006, nu=.0000625,
                    background=.25, steps_per_action=10)
    xyz = array([[.535,.67,.52],[.72,.64,.57]])
    def sample(env, delta=None):
        env.reset()
        env.load()
        for a, da in ((.1,.4),(-.14,.7),(.2,-.5),(.12,.6)):
            signal = [a,da] if delta is None else [a+delta*da]
            out = env.step(array(signal))
        load = env.load()
        info = env.report()
        assert info["finite"] and not info["failures"] and info["changes"]>0
        return out, load, info
    with FlowEnv(xyz, directional=True, **settings) as env:
        state, load, info = sample(env)
        assert float(state[:,4,0].min()) == float(load[4,0]) == 1.
    with FlowEnv(xyz, **settings) as env:
        h = 1e-5
        lo, low, a = sample(env, -h)
        hi, high, b = sample(env, h)
        assert all(info[k]==a[k]==b[k] for k in ("leaves","changes"))
        fd = (hi[:,:3]-lo[:,:3])/(2*h)
        ld = (high[:3]-low[:3])/(2*h)
        dv = float(abs(fd-state[:,:3,1]).max()/abs(fd).max())
        df = float(abs(ld-load[:3,1]).max()/abs(ld).max())
        print(backend, "membrane", info, "probe_relative", dv, "load_relative", df, flush=True)
        assert dv < 1e-4 and df < 1e-4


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
        membrane(backend, array)
        if len(sys.argv)>2:
            wing(backend, array, Path(sys.argv[2]))
        xyz = array([[.65, .52, .505], [.38, .5, .5], [2, .25, .25]])
        settings = dict(roots=6, dt=.001, steps_per_action=4, pivot=(.381,.506,.494), stretch=.13)
        with FlowEnv(xyz, directional=True, **settings) as env:
            initial = env.observe()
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
            obs0 = env.reset()
            assert float(env.load()[4, 0]) == 0
            assert env.report()["step"] == 0
            assert float(abs(initial-obs0).max()) < 1e-10
            assert float(abs(out-retained).max()) == 0
        assert float(out[0, 4, 0]) == 1
        assert float(out[1:, 4, 0].sum()) == 0
        assert float(out[0, 4, 1]) == 0
        with FlowEnv(xyz, **settings) as env:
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
