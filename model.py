import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ArmConfig, LayerConfig, ModelConfig, PRIMITIVES


class Attention(nn.Module):
    def __init__(self, mcfg: ModelConfig):
        super().__init__()
        self.mcfg = mcfg
        d = mcfg.d_model
        self.W_Q = nn.Linear(d, d, bias=False)
        self.W_K = nn.Linear(d, d, bias=False)
        self.W_V = nn.Linear(d, d, bias=False)
        self.W_O = nn.Linear(d, d, bias=False)

    def forward(self, h):
        B, T, D = h.shape
        n_h, d_h = self.mcfg.n_heads, self.mcfg.d_head
        q = self.W_Q(h).view(B, T, n_h, d_h).transpose(1, 2)
        k = self.W_K(h).view(B, T, n_h, d_h).transpose(1, 2)
        v = self.W_V(h).view(B, T, n_h, d_h).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_h)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.W_O(out)


class HybridMLP(nn.Module):
    """MLP whose hidden layer is a concatenation of configurable primitive classes."""

    def __init__(self, layer: LayerConfig, d_model: int):
        super().__init__()
        self.layer = layer

        self.W_relu = nn.Linear(d_model, layer.n_relu, bias=False) if layer.n_relu else None
        self.W_relu2 = nn.Linear(d_model, layer.n_relu2, bias=False) if layer.n_relu2 else None
        self.W_sin = nn.Linear(d_model, layer.n_sin, bias=False) if layer.n_sin else None
        self.W_cos = nn.Linear(d_model, layer.n_cos, bias=False) if layer.n_cos else None
        self.W_bil_a = nn.Linear(d_model, layer.n_bilinear, bias=False) if layer.n_bilinear else None
        self.W_bil_b = nn.Linear(d_model, layer.n_bilinear, bias=False) if layer.n_bilinear else None
        self.W_glu_val = nn.Linear(d_model, layer.n_glu, bias=False) if layer.n_glu else None
        self.W_glu_gate = nn.Linear(d_model, layer.n_glu, bias=False) if layer.n_glu else None

        total = layer.total_width()
        self.W_down = nn.Linear(total, d_model, bias=False) if total > 0 else None

        self._last_mags: Dict[str, float] = {}
        self._last_preact_stats: Dict[str, Dict[str, float]] = {}
        self._last_contribs: Dict[str, float] = {}

    def forward(self, h):
        parts: List[torch.Tensor] = []
        mags: Dict[str, float] = {}
        preact: Dict[str, Dict[str, float]] = {}

        def _stats(pre):
            with torch.no_grad():
                return {
                    "mean": pre.mean().item(),
                    "std": pre.std().item(),
                    "min": pre.min().item(),
                    "max": pre.max().item(),
                    "absmean": pre.abs().mean().item(),
                }

        if self.W_relu is not None:
            pre = self.W_relu(h)
            x = F.relu(pre)
            parts.append(x)
            mags["relu"] = x.detach().abs().mean().item()
            preact["relu"] = _stats(pre.detach())

        if self.W_relu2 is not None:
            pre = self.W_relu2(h)
            x = F.relu(pre) ** 2
            parts.append(x)
            mags["relu2"] = x.detach().abs().mean().item()
            preact["relu2"] = _stats(pre.detach())

        if self.W_sin is not None:
            pre = self.W_sin(h)
            x = torch.sin(pre)
            parts.append(x)
            mags["sin"] = x.detach().abs().mean().item()
            preact["sin"] = _stats(pre.detach())

        if self.W_cos is not None:
            pre = self.W_cos(h)
            x = torch.cos(pre)
            parts.append(x)
            mags["cos"] = x.detach().abs().mean().item()
            preact["cos"] = _stats(pre.detach())

        if self.W_bil_a is not None:
            pre_a = self.W_bil_a(h)
            pre_b = self.W_bil_b(h)
            x = pre_a * pre_b
            parts.append(x)
            mags["bilinear"] = x.detach().abs().mean().item()
            preact["bilinear"] = _stats(pre_a.detach())

        if self.W_glu_val is not None:
            pre_val = self.W_glu_val(h)
            pre_gate = self.W_glu_gate(h)
            x = pre_val * torch.sigmoid(pre_gate)
            parts.append(x)
            mags["glu"] = x.detach().abs().mean().item()
            preact["glu"] = _stats(pre_val.detach())

        self._last_mags = mags
        self._last_preact_stats = preact

        if not parts:
            return torch.zeros_like(h)

        cat = torch.cat(parts, dim=-1)
        out = self.W_down(cat)

        # Per-class contribution to residual stream
        contribs: Dict[str, float] = {}
        with torch.no_grad():
            offset = 0
            counts = self.layer.counts()
            for name in PRIMITIVES:
                n = counts[name]
                if n == 0:
                    continue
                slice_x = cat[..., offset:offset + n]
                slice_W = self.W_down.weight[:, offset:offset + n]
                contribs[name] = torch.matmul(slice_x, slice_W.T).norm().item()
                offset += n
        self._last_contribs = contribs
        return out

    def match_output_scale(self, h_sample, target):
        """Rescale per-class weights so each primitive class has mean|act| ~ target at init.

        Bilinear and relu2 use sqrt scaling because output is W^2-ish.
        Linear scaling for everything else.
        """
        with torch.no_grad():
            _ = self.forward(h_sample)
        before = dict(self._last_mags)

        with torch.no_grad():
            counts = self.layer.counts()
            scalings = {}
            for name in PRIMITIVES:
                if counts[name] == 0 or name not in before:
                    continue
                current = before[name]
                if current <= 1e-12:
                    continue
                if name in ("bilinear", "relu2"):
                    scale = (target / current) ** 0.5
                else:
                    scale = target / current
                scalings[name] = scale

            pairs = (
                ("relu", [self.W_relu]),
                ("relu2", [self.W_relu2]),
                ("sin", [self.W_sin]),
                ("cos", [self.W_cos]),
                ("bilinear", [self.W_bil_a, self.W_bil_b]),
                ("glu", [self.W_glu_val, self.W_glu_gate]),
            )
            for name, layers in pairs:
                if name in scalings:
                    for L in layers:
                        if L is not None:
                            L.weight.mul_(scalings[name])

        with torch.no_grad():
            _ = self.forward(h_sample)
        after = dict(self._last_mags)
        return {"before": before, "after": after}


class Block(nn.Module):
    def __init__(self, layer: LayerConfig, mcfg: ModelConfig):
        super().__init__()
        self.attn = Attention(mcfg)
        self.mlp = HybridMLP(layer, mcfg.d_model)

    def forward(self, h):
        h = h + self.attn(h)
        h = h + self.mlp(h)
        return h


class HybridTransformer(nn.Module):
    def __init__(self, mcfg: ModelConfig, arm: ArmConfig):
        super().__init__()
        self.mcfg = mcfg
        self.arm = arm
        self.W_E = nn.Embedding(mcfg.vocab_size, mcfg.d_model)
        self.W_pos = nn.Embedding(mcfg.seq_len, mcfg.d_model)
        self.blocks = nn.ModuleList([Block(layer, mcfg) for layer in arm.layers])
        self.W_U = nn.Linear(mcfg.d_model, mcfg.P, bias=False)

        nn.init.normal_(self.W_E.weight, std=mcfg.embed_init_std)
        nn.init.normal_(self.W_pos.weight, std=mcfg.embed_init_std)

    def forward(self, x):
        pos = torch.arange(x.shape[1], device=x.device)
        h = self.W_E(x) + self.W_pos(pos)[None, :, :]
        for block in self.blocks:
            h = block(h)
        return self.W_U(h[:, -1, :])

    def run_init_rescale(self, x_sample):
        if not self.mcfg.match_output_scale:
            return []
        pos = torch.arange(x_sample.shape[1], device=x_sample.device)
        h = self.W_E(x_sample) + self.W_pos(pos)[None, :, :]
        results = []
        with torch.no_grad():
            for block in self.blocks:
                h_input = h + block.attn(h)
                results.append(block.mlp.match_output_scale(h_input, self.mcfg.target_output_scale))
                h = h_input + block.mlp(h_input)
        return results


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
