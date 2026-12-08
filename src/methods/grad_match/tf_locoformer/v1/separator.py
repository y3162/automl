# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
# SPDX-License-Identifier: Apache-2.0
# Adapted from audio-db's port of merlresearch/tf-locoformer standalone
# tflocoformer_separator.py at 7a615460d347ff7334a13dbb831d16280da72cdc (v1.1.0).

"""DNS variant of the TF-Locoformer complex spectral network."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


class TFLocoformerSeparator(nn.Module):
    """Predict one enhanced complex spectrum from the mono mixture spectrum."""

    def __init__(
        self,
        *,
        n_layers: int = 6,
        emb_dim: int = 128,
        norm_type: str = "rmsgroupnorm",
        num_groups: int = 4,
        tf_order: str = "ft",
        n_heads: int = 4,
        flash_attention: bool = False,
        attention_dim: int = 128,
        pos_enc: str = "rope",
        ffn_type: str | Sequence[str] = ("swiglu_conv1d", "swiglu_conv1d"),
        ffn_hidden_dim: int | Sequence[int] = (384, 384),
        conv1d_kernel: int = 4,
        conv1d_shift: int = 1,
        dropout: float = 0.0,
        eps: float = 1e-5,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        for name, size in (
            ("n_layers", n_layers), ("emb_dim", emb_dim), ("num_groups", num_groups),
            ("n_heads", n_heads), ("attention_dim", attention_dim),
            ("conv1d_kernel", conv1d_kernel), ("conv1d_shift", conv1d_shift),
        ):
            if type(size) is not int or size < 1:
                raise ValueError(f"{name} must be a positive integer")
        if conv1d_shift > conv1d_kernel:
            raise ValueError("conv1d_shift must be at most conv1d_kernel")
        if attention_dim % n_heads:
            raise ValueError("attention_dim must be divisible by n_heads")
        if tf_order not in ("ft", "tf"):
            raise ValueError("tf_order must be ft or tf")
        if pos_enc not in ("rope", "nope"):
            raise ValueError("pos_enc must be rope or nope")
        if not isinstance(flash_attention, bool):
            raise ValueError("flash_attention must be a boolean")
        if not isinstance(checkpoint_blocks, bool):
            raise ValueError("checkpoint_blocks must be a boolean")
        dropout, eps = float(dropout), float(eps)
        if not 0 <= dropout < 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("dropout must be in [0, 1) and eps must be positive and finite")

        ffn_types = (ffn_type,) if isinstance(ffn_type, str) else tuple(ffn_type)
        hidden_dims = (ffn_hidden_dim,) if isinstance(ffn_hidden_dim, int) else tuple(ffn_hidden_dim)
        if len(ffn_types) not in (1, 2) or any(kind != "swiglu_conv1d" for kind in ffn_types):
            raise ValueError("ffn_type must specify one or two swiglu_conv1d stages")
        if len(hidden_dims) != len(ffn_types) or any(type(dim) is not int or dim < 1 for dim in hidden_dims):
            raise ValueError("ffn_hidden_dim must specify a positive integer for each feed-forward stage")

        if norm_type == "rmsgroupnorm":
            if emb_dim % num_groups:
                raise ValueError("emb_dim must be divisible by num_groups for RMSGroupNorm")
            make_norm = partial(RMSGroupNorm, num_groups, emb_dim, eps=eps)
        elif norm_type == "layernorm":
            make_norm = partial(nn.LayerNorm, emb_dim, eps=eps)
        else:
            raise ValueError("norm_type must be rmsgroupnorm or layernorm")

        self.conv = nn.Sequential(nn.Conv2d(2, emb_dim, 3, padding=1), nn.GroupNorm(1, emb_dim, eps=eps))
        freq_rope = time_rope = None
        if pos_enc == "rope":
            head_dim = attention_dim // n_heads
            freq_rope = _RotaryEmbedding(head_dim)
            time_rope = _RotaryEmbedding(head_dim)
        self.blocks = nn.ModuleList(
            _TimeFrequencyBlock(
                tf_order, freq_rope, time_rope,
                emb_dim=emb_dim, make_norm=make_norm, attention_dim=attention_dim, n_heads=n_heads,
                flash_attention=flash_attention, hidden_dims=hidden_dims, conv1d_kernel=conv1d_kernel,
                conv1d_shift=conv1d_shift, dropout=dropout,
            )
            for _ in range(n_layers)
        )
        self.deconv = nn.ConvTranspose2d(emb_dim, 2, 3, padding=1)
        self.checkpoint_blocks = checkpoint_blocks

    def forward(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Accept complex ``(batch, frames, frequency)`` and add a source axis."""
        if spectrum.ndim != 3 or not spectrum.is_complex():
            raise ValueError("spectrum must be complex with shape (batch, frames, frequency)")
        channels = torch.stack((spectrum.real, spectrum.imag), dim=1)
        with torch.autocast(spectrum.device.type, enabled=False):
            channels = self.conv(channels)
        recompute = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            channels = checkpoint(block, channels, use_reentrant=False) if recompute else block(channels)
        with torch.autocast(spectrum.device.type, enabled=False):
            channels = self.deconv(channels)
            real, imag = channels.unbind(dim=1)
            return torch.complex(real, imag).unsqueeze(1)


class _TimeFrequencyBlock(nn.Module):
    def __init__(self, order, freq_rope, time_rope, **axis_settings):
        super().__init__()
        self.order = order
        self.freq_path = _AxisBlock(rope=freq_rope, **axis_settings)
        self.frame_path = _AxisBlock(rope=time_rope, **axis_settings)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Convolution emits (batch, channels, frames, frequency). Each axis block
        # expects channels last and operates along the preceding dimension.
        if self.order == "ft":
            along_freq = self.freq_path(features.movedim(1, -1))
            along_time = self.frame_path(along_freq.transpose(1, 2))
            return along_time.transpose(1, -1)
        along_time = self.frame_path(features.transpose(1, -1))
        along_freq = self.freq_path(along_time.transpose(1, 2))
        return along_freq.movedim(-1, 1)


class _AxisBlock(nn.Module):
    def __init__(
        self, *, rope, emb_dim, make_norm, attention_dim, n_heads, flash_attention,
        hidden_dims, conv1d_kernel, conv1d_shift, dropout,
    ):
        super().__init__()
        # Keep the published state names and parameter order. Index 0 follows
        # attention and index 1 precedes it in the two-FFN Macaron block.
        self.ffn_norm = nn.ModuleList(make_norm() for _ in hidden_dims)
        self.ffn = nn.ModuleList(
            SwiGLUConvDeconv1d(emb_dim, hidden, conv1d_kernel, conv1d_shift, dropout)
            for hidden in reversed(hidden_dims)
        )
        self.attn_norm = make_norm()
        self.attn = _SelfAttention(emb_dim, attention_dim, n_heads, rope, dropout, flash_attention)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, groups, length, channels = features.shape
        if len(self.ffn) == 2:
            # The published model uses an unscaled Macaron residual.
            features = self.ffn[1](self.ffn_norm[1](features)) + features
        normalized = self.attn_norm(features).reshape(batch * groups, length, channels)
        features = self.attn(normalized).reshape(batch, groups, length, channels) + features
        return self.ffn[0](self.ffn_norm[0](features)) + features


class _SelfAttention(nn.Module):
    def __init__(self, emb_dim, attention_dim, n_heads, rope, dropout, flash_attention):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.flash_attention = flash_attention
        self.rope = rope
        self.qkv = nn.Linear(emb_dim, attention_dim * 3, bias=False)
        self.aggregate_heads = nn.Sequential(nn.Linear(attention_dim, emb_dim, bias=False), nn.Dropout(dropout))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, length, _ = features.shape
        projected = self.qkv(features).reshape(batch, length, 3, self.n_heads, -1)
        query, key, value = projected.movedim(-2, 1).unbind(dim=-2)
        if self.rope is not None:
            query, key = self.rope(query, key)
        # Resolve backend enums on use so the configured CPU model can be sent to workers.
        backends = [SDPBackend.FLASH_ATTENTION] if self.flash_attention else [
            SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH,
        ]
        backends.append(SDPBackend.CUDNN_ATTENTION)
        with sdpa_kernel(backends):
            attended = F.scaled_dot_product_attention(
                query, key, value, dropout_p=self.dropout if self.training else 0.0,
            )
        return self.aggregate_heads(attended.transpose(1, 2).reshape(batch, length, -1))


class _RotaryEmbedding(nn.Module):
    """Standard RoPE used for both axes, with the published frequency state."""

    def __init__(self, dim: int):
        super().__init__()
        freqs = 1.0 / (10000.0 ** (torch.arange(0, 2 * (dim // 2), 2).float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def forward(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(query.device.type, enabled=False):
            positions = torch.arange(query.size(-2), dtype=query.dtype, device=query.device).to(self.freqs.dtype)
            angles = torch.outer(positions, self.freqs).repeat_interleave(2, dim=-1)
            cosine, sine = angles.cos(), angles.sin()
            return self._rotate(query, cosine, sine), self._rotate(key, cosine, sine)

    @staticmethod
    def _rotate(tensor: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
        width = cosine.size(-1)
        head = tensor[..., :width]
        even, odd = head.unflatten(-1, (width // 2, 2)).unbind(dim=-1)
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
        return torch.cat((head * cosine + rotated * sine, tensor[..., width:]), dim=-1).to(tensor.dtype)


class SwiGLUConvDeconv1d(nn.Module):
    def __init__(self, dim, hidden, kernel, stride, dropout):
        super().__init__()
        self.conv1d = nn.Conv1d(dim, hidden * 2, kernel, stride=stride)
        self.deconv1d = nn.ConvTranspose1d(hidden, dim, kernel, stride=stride)
        self.dropout = nn.Dropout(dropout)
        self.kernel = kernel
        self.stride = stride

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, groups, length, channels = features.shape
        inputs = features.contiguous().view(batch * groups, length, channels).transpose(1, 2)
        # Whole convolution windows must cover the original sequence after the
        # transposed convolution. Remove the padding from the projected result.
        left = self.kernel - self.stride
        right = left + (self.kernel - length - 2 * left) % self.stride
        values, gate = self.conv1d(F.pad(inputs, (left, right))).chunk(2, dim=1)
        projected = self.deconv1d(self.dropout(values * F.silu(gate))).transpose(1, 2)
        return self.dropout(projected[:, left:left + length]).reshape(batch, groups, length, channels)


class RMSGroupNorm(nn.Module):
    def __init__(self, groups, dim, *, eps):
        super().__init__()
        self.groups = groups
        self.width = dim // groups
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        with torch.autocast(features.device.type, enabled=False):
            grouped = features.unflatten(-1, (self.groups, self.width))
            rms = grouped.norm(2, dim=-1, keepdim=True) * self.width ** -0.5
            return (grouped / (rms + self.eps)).flatten(-2) * self.gamma
