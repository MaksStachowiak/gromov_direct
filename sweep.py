import argparse
import os
from pathlib import Path

import torch

from config import ARMS, ModelConfig, TrainConfig
from runs import RUNS
from train import train_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--op", default="add")
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.device is None:
        args.device = ("mps" if torch.backends.mps.is_available()
                       else ("cuda" if torch.cuda.is_available() else "cpu"))

    run = RUNS[args.run]
    arms_to_run = args.arms or list(run.arms)
    seeds_to_run = args.seeds or list(run.seeds)

    out_dir = os.path.join("results", run.name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    mcfg = ModelConfig()
    tcfg_kwargs = {"op": args.op}
    if args.n_epochs is not None:
        tcfg_kwargs["n_epochs"] = args.n_epochs
    tcfg = TrainConfig(**tcfg_kwargs)

    print(f"run={run.name}  device={args.device}  arms={arms_to_run}  seeds={seeds_to_run}")
    print(f"  => out_dir={out_dir}")

    jobs = [(a, s) for a in arms_to_run for s in seeds_to_run]
    total = len(jobs)
    for i, (arm_name, seed) in enumerate(jobs, 1):
        result_npz = os.path.join(out_dir, f"{arm_name}_seed{seed}.npz")
        if os.path.exists(result_npz) and not args.force:
            print(f"[{i}/{total}] SKIP  {arm_name} seed={seed}")
            continue
        if arm_name not in ARMS:
            print(f"[{i}/{total}] MISS  {arm_name} not in ARMS")
            continue
        print(f"[{i}/{total}] RUN   {arm_name} seed={seed}")
        train_one(ARMS[arm_name], seed, mcfg, tcfg, device=args.device, out_dir=out_dir)


if __name__ == "__main__":
    main()
