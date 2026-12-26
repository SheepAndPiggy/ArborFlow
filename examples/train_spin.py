"""Short on-policy CUDA example, learn feedback from one fixed fluid probe.

This tests the CFD/control loop. Its objective is transverse probe velocity
and action effort, not drag. Requires CUDA PyTorch and python/diffibm.py.
"""
import argparse
from contextlib import ExitStack

import torch
from diffibm import FlowEnv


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


def main(updates, seed):
    torch.manual_seed(seed)
    pos = torch.tensor([[.625, .5, .5]], device="cuda", dtype=torch.float64)
    gain = torch.zeros(1, device="cuda", dtype=torch.float64, requires_grad=True)
    zero = torch.zeros_like(gain)
    opt = torch.optim.Adam([gain], lr=0.15)
    with ExitStack() as stack:
        def environment(heave, speed):
            env = FlowEnv(pos, roots=6, level=3, dt=.0015, steps_per_action=5,
                          pivot=(.381, .5, .5), speed=speed, spin=0.,
                          heave=heave, stretch=.025)
            return stack.enter_context(env)

        train = [environment(h, .15) for h in (.022, -.022)]
        baseline = [episode(env, zero)[0] for env in train]
        for update in range(updates):
            scores, values = [], []
            for env, control in zip(train, baseline):
                noise = torch.randn(10, device="cuda", dtype=torch.float64)
                for perturbation in (noise, -noise):
                    returns, _, logp = episode(env, gain, perturbation)
                    scores.append(-((returns-control)*logp).mean())
                    values.append(returns[0])
            opt.zero_grad(set_to_none=True)
            torch.stack(scores).mean().backward()
            opt.step()
            print(f"update={update+1} gain={gain.item():.8f} sampled_return={torch.stack(values).mean().item():.8f}",
                  flush=True)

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
    args = parser.parse_args()
    main(args.updates, args.seed)
