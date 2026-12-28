"""Learn feedback from one GPU probe by REINFORCE or a trajectory JVP.

The objective penalizes transverse probe velocity and action effort.
Requires CUDA PyTorch and python/arborflow.py.
"""
import argparse
from contextlib import ExitStack

import torch
from arborflow import FlowEnv


def episode(env, gain, noise=None):
    y = env.reset()
    scores, rewards, valid, readings = [], [], [], []
    for k in range(10):
        # Sample a pre-squash Gaussian. Only the log probability of this
        # sampled variable is differentiated in REINFORCE.
        mean = gain * (y[0, 1:2] / 0.02)
        z = mean.detach()
        if noise is not None:
            z = z + 0.25 * noise[k]
            scores.append(-0.5*((z-mean)/0.25)**2)
        action = 2.0 * torch.tanh(z)
        y = env.step(action)
        readings.append(y[0, 1])
        valid.append(y[0, 4])
        rewards.append(-(y[0, 1]/0.02)**2 - 0.01*(action[0]/2)**2)
    # One health check per episode. No host sensor reads inside the rollout.
    status = env.report()
    if not status["finite"] or status["failures"] or not torch.stack(valid).all().item():
        raise RuntimeError(f"Invalid rollout: {status}")
    rewards = torch.stack(rewards)
    returns = rewards.flip(0).cumsum(0).flip(0)
    rms = torch.stack(readings).square().mean().sqrt()
    return returns, rms, torch.cat(scores) if scores else None


@torch.no_grad()
def trajectory_jvp(env, gain):
    """Seed the scalar gain. Both the feedback and CFD supply derivatives."""
    obs = env.reset()
    valid, rewards, derivatives = [], [], []
    for _ in range(10):
        v, dv = (obs[0, 1]/.02).unbind()
        a = torch.tanh(gain[0]*v)
        da = (1-a*a)*(v+gain[0]*dv)
        obs = env.step(2*torch.stack((a, da)))
        v, dv = (obs[0, 1]/.02).unbind()
        valid.append(obs[0, 4, 0])
        rewards.append(-v*v-.01*a*a)
        derivatives.append(-2*v*dv-.02*a*da)
    status = env.report()
    if not status["finite"] or status["failures"] or not torch.stack(valid).all().item():
        raise RuntimeError(f"Invalid directional rollout {status}")
    return torch.stack(rewards).sum(), torch.stack(derivatives).sum()


def verify_gradient(stage, env, dual, gain):
    h = 1.e-5
    result, derivative = trajectory_jvp(dual, gain)
    fd = (episode(env, gain+h)[0][0]-episode(env, gain-h)[0][0])/(2*h)
    error = (derivative-fd).abs()/fd.abs().clamp_min(1.e-8)
    if not torch.isfinite(error).item() or error.item() >= 1e-4:
        raise RuntimeError(f"Closed-loop return derivative mismatch {error.item()}")
    print(f"{stage}_return={result.item():.8f} derivative={derivative.item():.8f} "
          f"fd={fd.item():.8f} relative={error.item():.4g}", flush=True)


def main(updates, seed, method):
    torch.manual_seed(seed)
    pos = torch.tensor([[.625, .5, .5]], device="cuda", dtype=torch.float64)
    gain = torch.zeros(1, device="cuda", dtype=torch.float64, requires_grad=True)
    zero = torch.zeros_like(gain)
    opt = torch.optim.Adam([gain], lr=0.15, capturable=True)
    with ExitStack() as stack:
        def environment(heave, speed, directional=False):
            env = FlowEnv(pos, roots=6, level=3, dt=.0015, steps_per_action=5,
                          pivot=(.381, .5, .5), speed=speed, spin=0.,
                          heave=heave, stretch=.025, directional=directional)
            return stack.enter_context(env)

        train = [environment(h, .15) for h in (.022, -.022)]
        if method == "jvp":
            dual = [environment(h, .15, True) for h in (.022, -.022)]
            verify_gradient("initial", train[0], dual[0], zero)
        else:
            baseline = [episode(env, zero)[0] for env in train]
        for update in range(updates):
            opt.zero_grad(set_to_none=True)
            if method == "jvp":
                values, grads = zip(*(trajectory_jvp(env, gain) for env in dual))
                gain.grad = -torch.stack(grads).mean().reshape_as(gain)
            else:
                scores, values = [], []
                for env, control in zip(train, baseline):
                    noise = torch.randn(10, device="cuda", dtype=torch.float64)
                    for perturbation in (noise, -noise):
                        returns, _, logp = episode(env, gain, perturbation)
                        scores.append(-((returns-control)*logp).mean())
                        values.append(returns[0])
                torch.stack(scores).mean().backward()
            opt.step()
            print(f"update={update+1} gain={gain.item():.8f} "
                  f"return_before_update={torch.stack(values).mean().item():.8f}", flush=True)

        if method == "jvp":
            verify_gradient("final", train[0], dual[0], gain.detach())

        # The different speeds and heave amplitudes below are not used
        # during training or for selection of policy weights.
        held_out = [environment(h, .19) for h in (.015, -.015)]
        for name, group in (("train", train), ("held_out", held_out)):
            for env in group:
                ref, rms0, _ = episode(env, zero)
                result, rms1, _ = episode(env, gain)
                print(f"{name} baseline={ref[0].item():.8f} policy={result[0].item():.8f} "
                      f"rms0={rms0.item():.8f} rms1={rms1.item():.8f} "
                      f"changes={env.report()['changes']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--method", choices=["reinforce","jvp"], default="reinforce")
    args = parser.parse_args()
    main(args.updates, args.seed, args.method)
