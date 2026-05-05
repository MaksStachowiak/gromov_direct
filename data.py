import torch
from torch import Tensor
from typing import Tuple


def make_data(
    P: int,
    op: str = "add",
    train_frac: float = 0.3,
    data_seed: int = 0,
    device: str = "cpu",
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    a = torch.arange(P).unsqueeze(1).expand(P, P).reshape(-1)
    b = torch.arange(P).unsqueeze(0).expand(P, P).reshape(-1)
    if op == "add":
        y = (a + b) % P
    elif op == "sub":
        y = (a - b) % P
    elif op == "mul":
        y = (a * b) % P
    else:
        raise ValueError(f"unknown op {op!r}")

    eq = torch.full_like(a, P)
    x = torch.stack([a, b, eq], dim=1)

    g = torch.Generator().manual_seed(data_seed)
    perm = torch.randperm(x.shape[0], generator=g)
    n_tr = int(train_frac * x.shape[0])
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    return (x[tr_idx].to(device), y[tr_idx].to(device),
            x[te_idx].to(device), y[te_idx].to(device))
