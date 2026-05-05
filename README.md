# gromov_direct

Gromov's [Grokking Modular Arithmetic](https://arxiv.org/abs/2301.02679) shows
analytically that a 2-layer MLP solving `(a + b) mod P` learns to compute features of
the form `cos(ω · (a + b))`, via the product-to-sum identity:

    cos(ω·(a+b)) = cos(ωa)·cos(ωb) − sin(ωa)·sin(ωb)

That the net's computation has an analytical form is a super surprising and cool finding. I love the regular wavy pattern in the paper:

![alt text](image-1.png)

The algorithm decomposes cleanly into:

  - layer 1:  sin(ωa), cos(ωa), sin(ωb), cos(ωb)   — Fourier feature extraction
  - layer 2:  bilinear products, subtract           — product-to-sum
  - output:   linear readout                        — angle to one-hot

I test whether hardwiring those primitives at the matching layers
(sin + cos in layer 1, bilinear in layer 2) gives faster / smaller / more
interpretable grokking than a generic 2-layer ReLU² MLP.

Built on the `grokking_mvp` setup (Nanda's modular addition, P=113, no LayerNorm,
fp64 cross-entropy, automatic regression dumping). Adds: 2- and 3-layer transformer
with per-layer primitive choice, cos primitive, named runs.

## Status

WIP. Smoke runs grok in ~2k epochs (Nanda's setup takes ~40k; smaller embedding init helps a lot). The 1-layer pattern of "ramp up to ~80% test acc then a slow grind to 0.95" has flipped here into a continuous climb with intermittent regression spikes (test acc 0.94 → 0.56 → recover within ~100 epochs). Currently debugging:

- Sin/cos have no bias term. Not sure how to initialize them to not just hardcode the answer for the net.
- Per-class init rescaling collapses cos(small input) to 1. How do I initialize cos so that it's an oscillator and not just flat?
- Nanda's fp64 cross-entropy fix didn't help regression spikes, so it's not the gradient < 1e-8 float underflow story. Seems like this setup just loves to oscillate.

Look in `results/<run>/` and `plots/<run>/`. It's a mess lol.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy matplotlib
```

## Running

```bash
python sweep.py --run smoke
python sweep.py --run main_2L
python sweep.py --run main_3L
python sweep.py --run width_sweep

python analyze.py --run main_2L

python inspect_weights.py --run main_2L --arm gromov_pure_2L --seed 0
python diff_regression.py --dir results/main_2L/gromov_pure_2L_seed0_regressions
```