from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class RunConfig:
    name: str
    arms: Tuple[str, ...] = field(default_factory=tuple)
    seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)
    description: str = ""


RUNS: Dict[str, RunConfig] = {
    "main_2L": RunConfig(
        name="main_2L",
        arms=(
            "gromov_pure_2L",
            "gromov_plus_relu2_2L",
            "relu_2L",
            "relu2_2L",
            "bilinear_2L",
            "mix_bilinear_sin_2L",
        ),
        seeds=(0, 1, 2, 3, 4),
        description="2-layer comparison: Gromov-predicted stack vs generic baselines.",
    ),
    "main_3L": RunConfig(
        name="main_3L",
        arms=("gromov_pure_3L", "relu_3L", "relu2_3L"),
        seeds=(0, 1, 2, 3, 4),
        description="Does a free third layer help?",
    ),
    "width_sweep": RunConfig(
        name="width_sweep",
        arms=(
            "gromov_pure_2L_w256", "gromov_pure_2L_w128", "gromov_pure_2L_w64",
            "gromov_pure_2L_w32",  "gromov_pure_2L_w16",
            "relu2_2L_w256", "relu2_2L_w128", "relu2_2L_w64",
            "relu2_2L_w32",  "relu2_2L_w16",
        ),
        seeds=(0, 1, 2, 3, 4),
        description="Minimum viable width per arm.",
    ),
    "smoke": RunConfig(
        name="smoke",
        arms=("gromov_pure_2L", "relu2_2L"),
        seeds=(0,),
    ),
}
