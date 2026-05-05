from dataclasses import dataclass, field
from typing import Dict, Tuple


PRIMITIVES = ("relu", "relu2", "sin", "cos", "bilinear", "glu")


@dataclass(frozen=True)
class LayerConfig:
    n_relu: int = 0
    n_relu2: int = 0
    n_sin: int = 0
    n_cos: int = 0
    n_bilinear: int = 0
    n_glu: int = 0

    def total_width(self) -> int:
        return (self.n_relu + self.n_relu2 + self.n_sin + self.n_cos
                + self.n_bilinear + self.n_glu)

    def counts(self) -> Dict[str, int]:
        return {
            "relu": self.n_relu, "relu2": self.n_relu2,
            "sin": self.n_sin, "cos": self.n_cos,
            "bilinear": self.n_bilinear, "glu": self.n_glu,
        }


@dataclass(frozen=True)
class ArmConfig:
    name: str
    layers: Tuple[LayerConfig, ...] = field(default_factory=tuple)

    def n_layers(self) -> int:
        return len(self.layers)


@dataclass(frozen=True)
class ModelConfig:
    P: int = 113
    vocab_size: int = 114
    seq_len: int = 3
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    embed_init_std: float = 0.02
    match_output_scale: bool = True
    target_output_scale: float = 0.01


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    wd: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.98
    n_epochs: int = 20000
    train_frac: float = 0.3
    data_seed: int = 0
    early_stop_target: float = 0.95
    early_stop_extra: int = 500
    log_dense_until: int = 500
    log_sparse_every: int = 10
    weight_snapshot_every: int = 1000
    regression_acc_floor: float = 0.3
    regression_drop_ratio: float = 0.7
    max_regression_dumps: int = 20
    fp64_loss: bool = True
    op: str = "add"


def _l(**kwargs) -> LayerConfig:
    return LayerConfig(**kwargs)


ARMS: Dict[str, ArmConfig] = {
    # 2-layer
    "gromov_pure_2L": ArmConfig(
        "gromov_pure_2L",
        layers=(_l(n_sin=128, n_cos=128), _l(n_bilinear=128)),
    ),
    "gromov_plus_relu2_2L": ArmConfig(
        "gromov_plus_relu2_2L",
        layers=(_l(n_sin=85, n_cos=85, n_relu2=86),
                _l(n_bilinear=85, n_relu2=86)),
    ),
    "relu_2L": ArmConfig(
        "relu_2L",
        layers=(_l(n_relu=256), _l(n_relu=256)),
    ),
    "relu2_2L": ArmConfig(
        "relu2_2L",
        layers=(_l(n_relu2=256), _l(n_relu2=256)),
    ),
    "bilinear_2L": ArmConfig(
        "bilinear_2L",
        layers=(_l(n_bilinear=128), _l(n_bilinear=128)),
    ),
    "mix_bilinear_sin_2L": ArmConfig(
        "mix_bilinear_sin_2L",
        layers=(_l(n_bilinear=85, n_sin=86), _l(n_bilinear=85, n_sin=86)),
    ),

    # 3-layer
    "gromov_pure_3L": ArmConfig(
        "gromov_pure_3L",
        layers=(_l(n_sin=128, n_cos=128), _l(n_bilinear=128), _l(n_relu2=256)),
    ),
    "relu_3L": ArmConfig(
        "relu_3L",
        layers=(_l(n_relu=256), _l(n_relu=256), _l(n_relu=256)),
    ),
    "relu2_3L": ArmConfig(
        "relu2_3L",
        layers=(_l(n_relu2=256), _l(n_relu2=256), _l(n_relu2=256)),
    ),

    # gromov_pure width sweep
    "gromov_pure_2L_w256": ArmConfig(
        "gromov_pure_2L_w256",
        layers=(_l(n_sin=128, n_cos=128), _l(n_bilinear=128)),
    ),
    "gromov_pure_2L_w128": ArmConfig(
        "gromov_pure_2L_w128",
        layers=(_l(n_sin=64, n_cos=64), _l(n_bilinear=64)),
    ),
    "gromov_pure_2L_w64": ArmConfig(
        "gromov_pure_2L_w64",
        layers=(_l(n_sin=32, n_cos=32), _l(n_bilinear=32)),
    ),
    "gromov_pure_2L_w32": ArmConfig(
        "gromov_pure_2L_w32",
        layers=(_l(n_sin=16, n_cos=16), _l(n_bilinear=16)),
    ),
    "gromov_pure_2L_w16": ArmConfig(
        "gromov_pure_2L_w16",
        layers=(_l(n_sin=8, n_cos=8), _l(n_bilinear=8)),
    ),

    # relu2 matching width sweep
    "relu2_2L_w256": ArmConfig(
        "relu2_2L_w256",
        layers=(_l(n_relu2=256), _l(n_relu2=256)),
    ),
    "relu2_2L_w128": ArmConfig(
        "relu2_2L_w128",
        layers=(_l(n_relu2=128), _l(n_relu2=128)),
    ),
    "relu2_2L_w64": ArmConfig(
        "relu2_2L_w64",
        layers=(_l(n_relu2=64), _l(n_relu2=64)),
    ),
    "relu2_2L_w32": ArmConfig(
        "relu2_2L_w32",
        layers=(_l(n_relu2=32), _l(n_relu2=32)),
    ),
    "relu2_2L_w16": ArmConfig(
        "relu2_2L_w16",
        layers=(_l(n_relu2=16), _l(n_relu2=16)),
    ),
}
