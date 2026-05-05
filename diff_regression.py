import argparse
import os
import sys
from typing import Dict

import torch


def diff_pair(good_path, bad_path):
    good = torch.load(good_path, map_location="cpu")
    bad = torch.load(bad_path, map_location="cpu")

    print(f"\n=== {os.path.basename(good_path)} -> {os.path.basename(bad_path)} ===")
    header = f"{'layer':<45} {'good_norm':>10} {'bad_norm':>10} {'diff_norm':>10} {'rel_diff':>10} {'ratio':>8}"
    print(header)
    print("-" * len(header))
    total_good_sq = total_bad_sq = total_diff_sq = 0.0
    for key in good:
        g = good[key].float()
        b = bad[key].float()
        gn = g.norm().item()
        bn = b.norm().item()
        dn = (g - b).norm().item()
        rel = dn / max(gn, 1e-12)
        ratio = bn / max(gn, 1e-12)
        total_good_sq += gn ** 2
        total_bad_sq += bn ** 2
        total_diff_sq += dn ** 2
        if dn > 0.01 * gn or dn > 0.1:
            print(f"{key:<45} {gn:>10.4f} {bn:>10.4f} {dn:>10.4f} {rel:>10.4f} {ratio:>8.3f}")
    print(f"{'TOTAL':<45} {total_good_sq**0.5:>10.4f} {total_bad_sq**0.5:>10.4f} {total_diff_sq**0.5:>10.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    if not os.path.isdir(args.dir):
        print(f"Not a directory: {args.dir}")
        sys.exit(1)

    pairs: Dict[int, Dict[str, str]] = {}
    for f in sorted(os.listdir(args.dir)):
        parts = f.split("_", 2)
        if len(parts) < 2:
            continue
        try:
            n = int(parts[0])
        except ValueError:
            continue
        kind = "good" if "good" in parts[1] else "bad"
        pairs.setdefault(n, {})[kind] = os.path.join(args.dir, f)

    for n in sorted(pairs):
        if "good" in pairs[n] and "bad" in pairs[n]:
            diff_pair(pairs[n]["good"], pairs[n]["bad"])


if __name__ == "__main__":
    main()
