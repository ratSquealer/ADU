"""Low-rank adapters for selected transformer projections."""
from __future__ import annotations

import math
import re
from typing import Sequence

import torch
import torch.nn as nn


class LowRankLinear(nn.Module):
    """Wrap an existing linear layer with a trainable low-rank residual."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / max(1, int(rank))
        self.dropout = nn.Dropout(float(dropout))
        self.down = nn.Linear(base.in_features, int(rank), bias=False, dtype=torch.float32)
        self.up = nn.Linear(int(rank), base.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.up(self.down(self.dropout(x.to(torch.float32)))) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype, device=base_out.device)


def _parent_module(model: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def attach_lora(
    model: nn.Module,
    layers: Sequence[int],
    modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> list[str]:
    """Attach low-rank adapters to selected transformer projections.

    The default regex matches names such as `model.layers.12.self_attn.q_proj`.
    Adjust it if the target architecture uses different module names.
    """
    layer_set = {int(layer) for layer in layers}
    module_set = set(modules)
    inserted: list[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        match = re.search(r"layers\.(\d+)\..*\.(q_proj|k_proj|v_proj|o_proj)$", name)
        if not match:
            continue
        layer = int(match.group(1))
        short_name = match.group(2)
        if layer not in layer_set or short_name not in module_set:
            continue
        parent, attr = _parent_module(model, name)
        setattr(parent, attr, LowRankLinear(module, rank=rank, alpha=alpha, dropout=dropout))
        inserted.append(name)
    if not inserted:
        raise RuntimeError("No matching linear projections were found for adapter insertion.")
    return inserted


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, LowRankLinear):
            params.extend([module.down.weight, module.up.weight])
    return params


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LowRankLinear):
            state[f"{name}.down.weight"] = module.down.weight.detach().cpu()
            state[f"{name}.up.weight"] = module.up.weight.detach().cpu()
    return state


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    for name, module in model.named_modules():
        if isinstance(module, LowRankLinear):
            module.down.weight.data.copy_(state[f"{name}.down.weight"].to(module.down.weight.device))
            module.up.weight.data.copy_(state[f"{name}.up.weight"].to(module.up.weight.device))


def smoke() -> None:
    layer = nn.Linear(8, 4, bias=False)
    wrapped = LowRankLinear(layer, rank=2, alpha=4)
    y = wrapped(torch.randn(3, 8))
    assert y.shape == (3, 4)
    assert sum(p.numel() for p in [wrapped.down.weight, wrapped.up.weight]) == 24
    print("lowrank smoke ok")


if __name__ == "__main__":
    smoke()
