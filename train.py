import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from config import ArmConfig, ModelConfig, TrainConfig, PRIMITIVES
from data import make_data
from model import HybridTransformer, count_params


def _loss_and_acc(logits, y, fp64):
    if fp64:
        loss = F.cross_entropy(logits.cpu().double(), y.cpu())
    else:
        loss = F.cross_entropy(logits, y)
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == y).float().mean().item()
    return loss, acc


def train_one(arm: ArmConfig, seed: int, mcfg: ModelConfig, tcfg: TrainConfig,
              device: str = "cpu", out_dir: str = "results") -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_x, tr_y, te_x, te_y = make_data(
        P=mcfg.P, op=tcfg.op, train_frac=tcfg.train_frac,
        data_seed=tcfg.data_seed, device=device,
    )
    model = HybridTransformer(mcfg, arm).to(device)
    n_params = count_params(model)
    rescale_log = model.run_init_rescale(tr_x) if mcfg.match_output_scale else []

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, weight_decay=tcfg.wd,
        betas=(tcfg.beta1, tcfg.beta2),
    )

    log_keys = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "w_norm"]
    for li in range(arm.n_layers()):
        for p in PRIMITIVES:
            log_keys.append(f"mag_L{li}_{p}")
            log_keys.append(f"ctr_L{li}_{p}")
            for stat in ("mean", "std", "min", "max", "absmean"):
                log_keys.append(f"pre_L{li}_{p}_{stat}")
    log: Dict[str, List[float]] = {k: [] for k in log_keys}

    arm_base = os.path.join(out_dir, f"{arm.name}_seed{seed}")
    snapshot_dir = arm_base + "_snapshots"
    regression_dir = arm_base + "_regressions"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(snapshot_dir).mkdir(exist_ok=True)

    best_te_acc = 0.0
    last_state = None
    regression_armed = True
    regression_count = 0
    stop_at_epoch: int = -1

    def snapshot(epoch: int):
        nonlocal best_te_acc, last_state, regression_armed, regression_count, stop_at_epoch

        model.eval()
        with torch.no_grad():
            tr_logits = model(tr_x)
            te_logits = model(te_x)
            tr_loss, tr_acc = _loss_and_acc(tr_logits, tr_y, tcfg.fp64_loss)
            te_loss, te_acc = _loss_and_acc(te_logits, te_y, tcfg.fp64_loss)
            w_norm = sum((p.detach() ** 2).sum().item() for p in model.parameters()) ** 0.5
            _ = model(tr_x)  # repopulate _last_* for stats

        log["epoch"].append(epoch)
        log["train_loss"].append(float(tr_loss.item()) if hasattr(tr_loss, "item") else float(tr_loss))
        log["train_acc"].append(float(tr_acc))
        log["test_loss"].append(float(te_loss.item()) if hasattr(te_loss, "item") else float(te_loss))
        log["test_acc"].append(float(te_acc))
        log["w_norm"].append(float(w_norm))

        for li, block in enumerate(model.blocks):
            mags = block.mlp._last_mags
            ctrs = block.mlp._last_contribs
            preacts = block.mlp._last_preact_stats
            for p in PRIMITIVES:
                log[f"mag_L{li}_{p}"].append(mags.get(p, 0.0))
                log[f"ctr_L{li}_{p}"].append(ctrs.get(p, 0.0))
                stats = preacts.get(p, {})
                for stat in ("mean", "std", "min", "max", "absmean"):
                    log[f"pre_L{li}_{p}_{stat}"].append(stats.get(stat, 0.0))

        cur_te = te_acc
        cur_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}

        if cur_te > best_te_acc:
            best_te_acc = cur_te
            last_state = cur_state
            regression_armed = True

        if (regression_armed and last_state is not None
                and best_te_acc >= tcfg.regression_acc_floor
                and cur_te < best_te_acc * tcfg.regression_drop_ratio
                and regression_count < tcfg.max_regression_dumps):
            regression_count += 1
            regression_armed = False
            Path(regression_dir).mkdir(exist_ok=True)
            torch.save(last_state, os.path.join(
                regression_dir, f"{regression_count:02d}_good_acc{best_te_acc:.3f}.pt"))
            torch.save(cur_state, os.path.join(
                regression_dir, f"{regression_count:02d}_bad_acc{cur_te:.3f}_ep{epoch}.pt"))
            print(f"[{arm.name} s{seed}] REGRESSION #{regression_count}: "
                  f"{best_te_acc:.3f} -> {cur_te:.3f} @ ep{epoch}")

        if stop_at_epoch < 0 and te_acc >= tcfg.early_stop_target:
            stop_at_epoch = epoch + tcfg.early_stop_extra
            print(f"[{arm.name} s{seed}] test_acc >= {tcfg.early_stop_target} at ep={epoch}; "
                  f"will stop at ep={stop_at_epoch}")

        model.train()

    print(f"[{arm.name} seed={seed}] n_params={n_params}")
    for li, d in enumerate(rescale_log):
        before_s = "  ".join(f"{k}={v:.4f}" for k, v in d["before"].items())
        after_s = "  ".join(f"{k}={v:.4f}" for k, v in d["after"].items())
        print(f"  L{li} rescale before: {before_s}")
        print(f"  L{li} rescale after:  {after_s}")

    snapshot(0)
    torch.save(model.state_dict(), os.path.join(snapshot_dir, "ep_00000.pt"))

    t0 = time.time()
    model.train()

    for epoch in range(1, tcfg.n_epochs + 1):
        optimizer.zero_grad()
        logits = model(tr_x)
        loss, _ = _loss_and_acc(logits, tr_y, tcfg.fp64_loss)
        loss.backward()
        optimizer.step()

        do_log = (epoch <= tcfg.log_dense_until) or (epoch % tcfg.log_sparse_every == 0)
        if do_log:
            snapshot(epoch)
            do_print = (epoch <= 100 and epoch % 10 == 0) or (epoch % 100 == 0)
            if do_print:
                print(f"[{arm.name} s{seed}] ep={epoch:6d}  "
                      f"tr_acc={log['train_acc'][-1]:.3f}  te_acc={log['test_acc'][-1]:.3f}  "
                      f"tr_loss={log['train_loss'][-1]:.4f}  te_loss={log['test_loss'][-1]:.4f}  "
                      f"t={time.time() - t0:.1f}s")

        if epoch % tcfg.weight_snapshot_every == 0:
            torch.save(model.state_dict(), os.path.join(snapshot_dir, f"ep_{epoch:05d}.pt"))

        if stop_at_epoch > 0 and epoch >= stop_at_epoch:
            print(f"[{arm.name} s{seed}] early-stop at ep={epoch}")
            break

    torch.save(model.state_dict(), os.path.join(out_dir, f"{arm.name}_seed{seed}.pt"))

    out_path = os.path.join(out_dir, f"{arm.name}_seed{seed}.npz")
    meta = {
        "arm_name": arm.name, "seed": seed, "n_params": n_params,
        "n_layers": arm.n_layers(), "op": tcfg.op,
        "wd": tcfg.wd, "lr": tcfg.lr, "P": mcfg.P,
    }
    np.savez(
        out_path,
        **{k: np.asarray(v) for k, v in log.items()},
        **{f"meta_{k}": np.asarray(v) for k, v in meta.items()},
    )  # type: ignore[arg-type]
    print(f"[{arm.name} s{seed}] saved -> {out_path}  (wall: {time.time() - t0:.1f}s)")
    return log


if __name__ == "__main__":
    import argparse
    from config import ARMS

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_dir", default="results/solo")
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--op", default="add")
    args = ap.parse_args()

    if args.device is None:
        args.device = ("mps" if torch.backends.mps.is_available()
                       else ("cuda" if torch.cuda.is_available() else "cpu"))

    arm = ARMS[args.arm]
    mcfg = ModelConfig()
    tcfg = TrainConfig(op=args.op, n_epochs=args.n_epochs or TrainConfig().n_epochs)
    train_one(arm, args.seed, mcfg, tcfg, device=args.device, out_dir=args.out_dir)
