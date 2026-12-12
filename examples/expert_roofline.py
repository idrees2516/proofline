"""Compare a cold BF16 expert across measured GPU profiles, without a GPU.

Run from the checkout with python -m examples.expert_roofline
The default H, I, M and sustained rates come from the single-expert audit in
https://github.com/EfficientMoE/MoE-Infinity/issues/307#issuecomment-6730700148
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from proofline.devices import GPU, GPU_PRESETS, Cost, bound_by, score


def expert_cost(rows: int, hidden: int, intermediate: int) -> Cost:
    """Three GEMMs, compulsory BF16 weight, input and output traffic only."""
    if min(rows, hidden, intermediate) <= 0:
        raise ValueError("rows, hidden and intermediate must be positive")
    weights = 3 * hidden * intermediate
    return Cost("BF16 expert", W=2 * rows * weights, Q=2 * weights + 4 * rows * hidden, S=0)


def estimate(cost: Cost, gpu: GPU) -> dict[str, float | str]:
    peak = gpu.peak_flops(cost.dtype)
    return {
        "ridge": peak / gpu.BW,
        "compute_us": 1e6 * cost.W / peak,
        "transfer_us": 1e6 * cost.Q / gpu.BW,
        "floor_us": 1e6 * score(cost, gpu),
        "binding": bound_by(cost, gpu),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[144, 192, 800])
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate", type=int, default=2304)
    args = parser.parse_args()
    if min(*args.rows, args.hidden, args.intermediate) <= 0:
        parser.error("all dimensions must be positive")
    base = GPU_PRESETS["rtx_pro_6000"]
    devices = [
        replace(base, name="Max-Q", F=269e12, BW=1641e9),
        replace(base, name="Server", F=335.5e12, BW=1530.5e9),
    ]
    print("Estimated single-expert BF16 times (us). Excludes routing, launches and intermediates.")
    print("      M  profile    FLOP/B     ridge   compute  transfer     floor  binding")
    for m in args.rows:
        cost = expert_cost(m, args.hidden, args.intermediate)
        for gpu in devices:
            row = estimate(cost, gpu)
            print(
                f"{m:7d}  {gpu.name:<7} {cost.W / cost.Q:8.2f}  {row['ridge']:8.2f}  "
                f"{row['compute_us']:8.2f}  {row['transfer_us']:8.2f}  "
                f"{row['floor_us']:8.2f}  {row['binding']}"
            )


if __name__ == "__main__":
    main()
