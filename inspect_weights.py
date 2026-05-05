import argparse
import os
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import ARMS, ModelConfig
from model import HybridTransformer


def load_model_for_arm(arm_name, ckpt_path, mcfg):
    arm = ARMS[arm_name]
    model = HybridTransformer(mcfg, arm)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    return model


def summarize_state_dict(state):
    print(f"{'parameter':<45} {'shape':<20} {'norm':>10}")
    print("-" * 80)
    for k, v in state.items():
        print(f"{k:<45} {str(tuple(v.shape)):<20} {v.float().norm().item():>10.4f}")


def preact_vs_input(model, which, layer_idx, out_path, mcfg):
    """Sweep input a (b=0 fixed), plot pre-activation traces and FFTs of top sin/cos neurons.

    If neurons learned Fourier features, traces should be sinusoidal in a and FFTs
    should show clean frequency peaks.
    """
    assert which in ("sin", "cos")
    P = mcfg.P
    a = torch.arange(P)
    b = torch.zeros_like(a)
    eq = torch.full_like(a, P)
    x = torch.stack([a, b, eq], dim=1)

    with torch.no_grad():
        pos = torch.arange(x.shape[1])
        h = model.W_E(x) + model.W_pos(pos)[None, :, :]
        for li in range(layer_idx):
            h = model.blocks[li](h)
        block = model.blocks[layer_idx]
        h_mlp_input = h + block.attn(h)
        W = getattr(block.mlp, f"W_{which}")
        if W is None:
            print(f"Layer {layer_idx} has no {which} neurons.")
            return
        pre = W(h_mlp_input[:, -1, :]).numpy()

    activity = pre.max(axis=0) - pre.min(axis=0)
    n_show = min(12, pre.shape[1])
    order = np.argsort(-activity)[:n_show]

    fig, axes = plt.subplots(n_show, 2, figsize=(14, 1.6 * n_show))
    if n_show == 1:
        axes = np.array([axes])
    for i, idx in enumerate(order):
        axes[i][0].plot(np.arange(P), pre[:, idx], lw=1.0)
        axes[i][0].set_ylabel(f"n={idx}", fontsize=8)
        if i == 0:
            axes[i][0].set_title(f"pre-{which} vs a (b=0)", fontsize=9)

        fft_mag = np.abs(np.fft.rfft(pre[:, idx]))
        axes[i][1].stem(np.arange(fft_mag.shape[0]), fft_mag, basefmt=" ")
        if i == 0:
            axes[i][1].set_title("FFT (freq bins)", fontsize=9)

    axes[-1][0].set_xlabel("a")
    axes[-1][1].set_xlabel("frequency bin")
    fig.suptitle(f"{which} neurons, layer {layer_idx}: pre-activation as f(a)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def bilinear_pair_analysis(model, layer_idx, out_path):
    """Per-neuron norms and a/b cosine alignment for bilinear pairs."""
    block = model.blocks[layer_idx]
    mlp = block.mlp
    if mlp.W_bil_a is None:
        print(f"Layer {layer_idx} has no bilinear neurons.")
        return
    Wa = mlp.W_bil_a.weight.detach()
    Wb = mlp.W_bil_b.weight.detach()
    na = Wa.norm(dim=1).numpy()
    nb = Wb.norm(dim=1).numpy()
    cos_sim = torch.nn.functional.cosine_similarity(Wa, Wb, dim=1).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(na, bins=30, alpha=0.6, label="W_bil_a")
    axes[0].hist(nb, bins=30, alpha=0.6, label="W_bil_b")
    axes[0].set_xlabel("row norm"); axes[0].legend()
    axes[0].set_title("bilinear row norms")

    axes[1].scatter(na, nb, s=8, alpha=0.5)
    m = max(na.max(), nb.max())
    axes[1].plot([0, m], [0, m], ls=":", color="k")
    axes[1].set_xlabel("||W_bil_a||"); axes[1].set_ylabel("||W_bil_b||")
    axes[1].set_title("per-neuron a vs b norms")

    axes[2].hist(cos_sim, bins=30)
    axes[2].set_xlabel("cos(row_a, row_b)")
    axes[2].set_title("bilinear a/b alignment")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    mcfg = ModelConfig()
    if args.ckpt:
        ckpt_path = args.ckpt
    else:
        base = os.path.join("results", args.run) if args.run else "results"
        ckpt_path = os.path.join(base, f"{args.arm}_seed{args.seed}.pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return
    print(f"Loading {ckpt_path}")

    model = load_model_for_arm(args.arm, ckpt_path, mcfg)
    out_dir = args.out_dir or os.path.join(
        "plots", args.run or "solo", f"inspect_{args.arm}_s{args.seed}"
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print("\n=== state_dict summary ===")
    summarize_state_dict(model.state_dict())

    for li, block in enumerate(model.blocks):
        mlp = block.mlp
        if mlp.W_sin is not None:
            preact_vs_input(model, "sin", li,
                            os.path.join(out_dir, f"preact_sin_L{li}.png"), mcfg)
        if mlp.W_cos is not None:
            preact_vs_input(model, "cos", li,
                            os.path.join(out_dir, f"preact_cos_L{li}.png"), mcfg)
        if mlp.W_bil_a is not None:
            bilinear_pair_analysis(model, li,
                                   os.path.join(out_dir, f"bilinear_pairs_L{li}.png"))

    print(f"\nWrote plots to {out_dir}/")


if __name__ == "__main__":
    main()
