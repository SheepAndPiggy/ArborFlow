"""Optional device-interoperability test. Invoke with torch or cupy."""
import sys

from diffibm import FlowEnv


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
