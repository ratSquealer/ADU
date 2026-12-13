"""Attention masks and pathway loss for ADU."""
from __future__ import annotations

import torch


def preplan_mask(attention_mask: torch.Tensor, tail_fraction: float = 0.25) -> torch.Tensor:
    """Select late prompt positions as a proxy for preplanning."""
    out = torch.zeros_like(attention_mask, dtype=torch.float32)
    for row in range(attention_mask.shape[0]):
        active = torch.where(attention_mask[row].bool())[0]
        if active.numel() == 0:
            continue
        k = max(1, int(active.numel() * tail_fraction))
        out[row, active[-k:]] = 1.0
    return out


def lexical_anchor_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor, fraction: float = 0.20) -> torch.Tensor:
    """Use positions with high token IDs as proxy anchors."""
    values = input_ids.float().masked_fill(~attention_mask.bool(), float("-inf"))
    out = torch.zeros_like(attention_mask, dtype=torch.float32)
    for row in range(input_ids.shape[0]):
        active = torch.where(attention_mask[row].bool())[0]
        if active.numel() == 0:
            continue
        k = max(1, int(active.numel() * fraction))
        idx = torch.topk(values[row], k=min(k, active.numel())).indices
        out[row, idx] = 1.0
    return out


def pathway_mass_loss(attentions, preplan: torch.Tensor, anchors: torch.Tensor, layers: list[int]) -> torch.Tensor:
    """Average attention mass from selected preplan positions to anchor positions."""
    losses = []
    for layer in layers:
        attn = attentions[int(layer)].float().mean(dim=1)
        mass = (attn * preplan[:, :, None] * anchors[:, None, :]).sum(dim=(1, 2))
        denom = (preplan.sum(dim=1) * anchors.sum(dim=1)).clamp_min(1.0)
        losses.append((mass / denom).mean())
    if not losses:
        return torch.zeros((), device=preplan.device)
    return torch.stack(losses).mean()
