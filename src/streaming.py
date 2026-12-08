"""Chunk attention and chunk-boundary-masked symmetric convolution."""
import torch
import torch.nn.functional as F
from torch import nn


def attention_mask(T: int, chunk: int, left: int, device=None) -> torch.Tensor:
    if chunk == 0:
        return torch.ones(T, T, dtype=torch.bool, device=device)
    t = torch.arange(T, device=device)
    start = (t // chunk) * chunk
    return (t[None, :] >= start[:, None] - left) & (t[None, :] < start[:, None] + chunk)


def depthwise_conv(x: torch.Tensor, conv: nn.Conv1d, chunk: int) -> torch.Tensor:
    k = conv.kernel_size[0]
    if chunk == 0:
        return F.conv1d(x, conv.weight, conv.bias, padding=k // 2, groups=conv.groups)
    # Each kernel tap is masked independently: keep symmetric lookahead inside
    # a chunk, but replace the future beyond its boundary by zero.
    T, radius = x.size(-1), k // 2
    padded = F.pad(x, (radius, radius))
    t = torch.arange(T, device=x.device)
    end = (t // chunk + 1) * chunk
    y = torch.zeros_like(x)
    for j in range(k):
        allowed = t + j - radius < end
        y = y + padded[..., j:j + T] * allowed * conv.weight[:, 0, j][None, :, None]
    if conv.bias is not None:
        y = y + conv.bias[None, :, None]
    return y
