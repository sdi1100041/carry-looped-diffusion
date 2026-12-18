import torch
from torch import Tensor

from parcae_lm.models.config import AnyConfig


class BaseMLP(torch.nn.Module):
    def __init__(self, config: AnyConfig, layer_id: int = 0, in_features: int = 0) -> None:
        super().__init__()
        self.config = config
        in_features = config.n_embd if in_features == 0 else in_features
        self.fc = config.Linear(
            in_features, config.intermediate_size, bias=config.bias, init_method=config.init.fn("in_proj", layer_id)
        )
        self.proj = config.Linear(
            config.intermediate_size, config.n_embd, bias=config.bias, init_method=config.init.fn("out_proj", layer_id)
        )
        self.nonlin = config.Nonlin()
        self.config = config

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.nonlin(self.fc(x)))


class GatedMLP(torch.nn.Module):
    def __init__(self, config: AnyConfig, layer_id: int, in_features: int = 0) -> None:
        super().__init__()
        self.config = config
        in_features = config.n_embd if in_features == 0 else in_features
        self.fc = config.Linear(
            in_features, config.intermediate_size * 2, bias=config.bias, init_method=config.init.fn("glu", layer_id)
        )
        self.proj = config.Linear(
            config.intermediate_size, config.n_embd, bias=config.bias, init_method=config.init.fn("out_proj", layer_id)
        )
        self.nonlin = config.Nonlin()

    def forward(self, x: Tensor) -> Tensor:
        x_fc_1, x_fc_2 = self.fc(x).chunk(2, dim=-1)
        x = self.nonlin(x_fc_1) * x_fc_2
        return self.proj(x)


class LLaMAMLP(torch.nn.Module):
    """SwiGLU with SEPARATE gate and up matrices (Llama/SmolLM layout, litgpt naming):

        proj(nonlin(fc_1(x)) * fc_2(x))    fc_1 = gate, fc_2 = up, proj = down

    Computes exactly what GatedMLP computes with fc.weight = cat([fc_1.weight,
    fc_2.weight]) -- same function, same parameter count. It exists for the
    optimizer: Muon orthogonalises each matrix as a whole and scales its LR by
    sqrt(max(1, rows/cols)), so GatedMLP's fused [2*I, d] fc is orthogonalised
    JOINTLY with LR scale sqrt(2I/d) (2.31 at 2560/960), whereas fc_1/fc_2 are two
    [I, d] matrices orthogonalised independently at sqrt(I/d) (1.63) -- the standard
    Llama-under-Muon layout. Both land in one (I, d) Muon bucket.

    Init: fc_1/fc_2 use "in_proj" and proj uses "out_proj", i.e. exactly BaseMLP's
    fc/proj treatment (scaled-zero: std sqrt(2/(5d)) orthogonal, and proj = 0).
    `proj` keeps the name every other MLP here uses for the down projection.
    """

    def __init__(self, config: AnyConfig, layer_id: int, in_features: int = 0) -> None:
        super().__init__()
        self.config = config
        in_features = config.n_embd if in_features == 0 else in_features
        self.fc_1 = config.Linear(
            in_features, config.intermediate_size, bias=config.bias, init_method=config.init.fn("in_proj", layer_id)
        )
        self.fc_2 = config.Linear(
            in_features, config.intermediate_size, bias=config.bias, init_method=config.init.fn("in_proj", layer_id)
        )
        self.proj = config.Linear(
            config.intermediate_size, config.n_embd, bias=config.bias, init_method=config.init.fn("out_proj", layer_id)
        )
        self.nonlin = config.Nonlin()

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.nonlin(self.fc_1(x)) * self.fc_2(x))