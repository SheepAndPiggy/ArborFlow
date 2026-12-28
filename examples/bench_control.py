"""Time the 50-step feedback example, including reset, policy and health checks."""
import math
import statistics
import time

import torch
from arborflow import FlowEnv
from train_spin import episode, trajectory_jvp


@torch.no_grad()
def measure(interval, directional):
    xyz = torch.tensor([[.625, .5, .5]], device="cuda", dtype=torch.float64)
    gain = xyz.new_tensor([1.])
    rollout = trajectory_jvp if directional else episode
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    elapsed, gpu = [], []
    with FlowEnv(xyz, roots=6, level=3, dt=.0015, steps_per_action=5,
                 pivot=(.381, .5, .5), speed=.15, spin=0., heave=.022, stretch=.025,
                 adapt_every=interval, directional=directional) as env:
        for rep in range(-1, 5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            start.record()
            result, aux, *_ = rollout(env, gain)
            end.record()
            end.synchronize()
            ms = 1000*(time.perf_counter()-t)
            reward = result.flatten()[0].item()
            second = aux.item()
            if not math.isfinite(reward+second):
                raise RuntimeError("Non-finite feedback result")
            if rep == -1:
                reference = reward, second
                continue
            if any(abs(a-b)>1e-10*(1+abs(b)) for a,b in zip((reward, second), reference)):
                raise RuntimeError("Feedback is not repeatable after reset")
            gpu.append(start.elapsed_time(end))
            elapsed.append(ms)
            print(f"interval={interval} jvp={int(directional)} rep={rep} "
                  f"gpu_ms={gpu[-1]:.5f} wall_ms={ms:.5f}", flush=True)
        state = env.report()
    if state["step"] != 50 or not state["changes"] or state["flux_divergence"]>1e-7:
        raise RuntimeError(f"Invalid dynamic benchmark: {state}")
    wall = statistics.median(elapsed)
    quantity = "d_return" if directional else "rms"
    print(f"median interval={interval} jvp={int(directional)} leaves={state['leaves']} "
          f"changes={state['changes']} steps={state['step']} return={reward:.11f} "
          f"{quantity}={second:.11f} gpu_ms={statistics.median(gpu):.5f} "
          f"wall_ms={wall:.5f} actions_per_s={10000/wall:.3f}", flush=True)
    return reward


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), "torch", torch.__version__, "CUDA", torch.version.cuda)
    with torch.cuda.stream(torch.cuda.Stream()):
        for interval in (1, 5):
            base = measure(interval, False)
            tangent = measure(interval, True)
            if abs(base-tangent)>1e-9:
                raise RuntimeError("Directional and primal returns differ")
