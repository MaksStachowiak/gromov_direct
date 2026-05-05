import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from config import PRIMITIVES
from runs import RUNS


COLORS = {
    "relu":     "tab:blue",
    "relu2":    "tab:orange",
    "sin":      "tab:green",
    "cos":      "tab:olive",
    "bilinear": "tab:red",
    "glu":      "tab:purple",
}


def load_run(run_name: str) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    base = os.path.join("results", run_name)
    for path in sorted(glob.glob(os.path.join(base, "*_seed*.npz"))):
        stem = os.path.basename(path).rsplit(".", 1)[0]
        arm_name, _, seed_part = stem.rpartition("_seed")
        try:
            seed = int(seed_part)
        except ValueError:
            continue
        data = dict(np.load(path, allow_pickle=True))
        data["_seed"] = seed
        data["_path"] = path
        out.setdefault(arm_name, []).append(data)
    for arm_name in out:
        out[arm_name].sort(key=lambda d: d["_seed"])
    return out


def _save(fig, path, logx=False, logy=False):
    for ax in fig.axes:
        if logx:
            ax.set_xscale("symlog", linthresh=1)
        if logy:
            ax.set_yscale("log")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_grid(arm_data, out_dir):
    arms = list(arm_data.keys())
    if not arms:
        return
    n = len(arms)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows), squeeze=False)
    for idx, arm in enumerate(arms):
        ax = axes[idx // cols][idx % cols]
        for run in arm_data[arm]:
            ax.plot(run["epoch"], run["train_acc"], color="tab:blue", alpha=0.6, lw=1.0)
            ax.plot(run["epoch"], run["test_acc"], color="tab:orange", alpha=0.6, lw=1.0)
        ax.axhline(0.95, color="gray", ls=":", lw=0.5)
        ax.set_title(arm, fontsize=10)
        ax.set_xlabel("epoch")
        ax.set_ylabel("acc")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_ylim(-0.02, 1.02)
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].set_visible(False)
    fig.suptitle("train (blue) / test (orange) accuracy", y=1.01)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "accuracy_grid.png"))


def plot_accuracy_compare(arm_data, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for arm, runs in arm_data.items():
        if not runs:
            continue
        epochs = runs[0]["epoch"]
        mat = [r["test_acc"] for r in runs if len(r["epoch"]) == len(epochs)]
        if not mat:
            continue
        m = np.stack(mat, axis=0)
        ax.plot(epochs, m.mean(axis=0), label=arm, lw=1.5)
    ax.axhline(0.95, color="gray", ls=":", lw=0.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (mean over seeds)")
    ax.set_title("test accuracy across arms")
    ax.legend(fontsize=8, loc="best")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xscale("symlog", linthresh=1)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "accuracy_compare.png"))


def plot_loss_curves(arm_data, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for arm, runs in arm_data.items():
        if not runs:
            continue
        ep = runs[0]["epoch"]
        tr = np.stack([r["train_loss"] for r in runs if len(r["epoch"]) == len(ep)], axis=0)
        te = np.stack([r["test_loss"] for r in runs if len(r["epoch"]) == len(ep)], axis=0)
        axes[0].plot(ep, tr.mean(0), label=arm, lw=1.3)
        axes[1].plot(ep, te.mean(0), label=arm, lw=1.3)
    for ax, title in zip(axes, ("train loss", "test loss")):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yscale("log")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "loss_curves.png"))


def plot_per_arm_layer_traces(arm_data, out_dir, key_prefix, title_label, subdir):
    sub = os.path.join(out_dir, subdir)
    Path(sub).mkdir(exist_ok=True)
    for arm_name, runs in arm_data.items():
        if not runs:
            continue
        r0 = runs[0]
        layer_keys = [k for k in r0.keys() if k.startswith(f"{key_prefix}_L")]
        if not layer_keys:
            continue
        n_layers = max(int(k.split("_")[1][1:]) + 1 for k in layer_keys)
        fig, axes = plt.subplots(1, n_layers, figsize=(6 * n_layers, 5), squeeze=False)
        for li in range(n_layers):
            ax = axes[0][li]
            ep = r0["epoch"]
            for p in PRIMITIVES:
                key = f"{key_prefix}_L{li}_{p}"
                if key not in r0:
                    continue
                stacks = [r[key] for r in runs if key in r and len(r["epoch"]) == len(ep)]
                if not stacks:
                    continue
                m = np.stack(stacks, axis=0)
                if m.max() <= 1e-8:
                    continue
                ax.plot(ep, m.mean(0), color=COLORS[p], label=p, lw=1.2)
            ax.set_yscale("log")
            ax.set_xscale("symlog", linthresh=1)
            ax.set_title(f"{arm_name} L{li}: {title_label}")
            ax.set_xlabel("epoch")
            ax.legend(fontsize=8)
        fig.tight_layout()
        _save(fig, os.path.join(sub, f"{arm_name}.png"))


def plot_preact_sin_cos(arm_data, out_dir):
    sub = os.path.join(out_dir, "preact_sin_cos")
    Path(sub).mkdir(exist_ok=True)
    for arm_name, runs in arm_data.items():
        if not runs:
            continue
        r0 = runs[0]
        has_trig = any(k.startswith("pre_L") and ("_sin_" in k or "_cos_" in k) for k in r0.keys())
        if not has_trig:
            continue
        n_layers = max(int(k.split("_")[1][1:]) + 1
                       for k in r0.keys() if k.startswith("pre_L"))
        fig, axes = plt.subplots(n_layers, 2, figsize=(12, 4 * n_layers), squeeze=False)
        ep = r0["epoch"]
        for li in range(n_layers):
            ax_mean = axes[li][0]
            ax_std = axes[li][1]
            for p in ("sin", "cos"):
                abs_key = f"pre_L{li}_{p}_absmean"
                std_key = f"pre_L{li}_{p}_std"
                if abs_key not in r0:
                    continue
                abs_stack = [r[abs_key] for r in runs
                             if abs_key in r and len(r["epoch"]) == len(ep)]
                std_stack = [r[std_key] for r in runs
                             if std_key in r and len(r["epoch"]) == len(ep)]
                if not abs_stack:
                    continue
                a = np.stack(abs_stack, axis=0).mean(0)
                s = np.stack(std_stack, axis=0).mean(0)
                if a.max() <= 1e-8:
                    continue
                ax_mean.plot(ep, a, color=COLORS[p], label=p, lw=1.2)
                ax_std.plot(ep, s, color=COLORS[p], label=p, lw=1.2)
            ax_mean.set_title(f"{arm_name} L{li}: |pre-activation| mean")
            ax_std.set_title(f"{arm_name} L{li}: pre-activation std")
            for a in (ax_mean, ax_std):
                a.set_xlabel("epoch")
                a.set_xscale("symlog", linthresh=1)
                a.set_yscale("log")
                a.legend(fontsize=8)
        fig.tight_layout()
        _save(fig, os.path.join(sub, f"{arm_name}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()

    run = RUNS[args.run]
    arm_data = load_run(run.name)
    if not arm_data:
        print(f"No results found for run {run.name} in results/{run.name}/")
        return

    out_dir = os.path.join("plots", run.name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loaded {sum(len(v) for v in arm_data.values())} runs across {len(arm_data)} arms")
    print(f"Writing plots to {out_dir}/")

    plot_accuracy_grid(arm_data, out_dir)
    plot_accuracy_compare(arm_data, out_dir)
    plot_loss_curves(arm_data, out_dir)
    plot_per_arm_layer_traces(arm_data, out_dir, "mag", "mean|activation|", "magnitudes_per_arm")
    plot_per_arm_layer_traces(arm_data, out_dir, "ctr", "||contrib to residual||", "contribs_per_arm")
    plot_preact_sin_cos(arm_data, out_dir)


if __name__ == "__main__":
    main()
