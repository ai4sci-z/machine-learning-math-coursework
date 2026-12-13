"""A small, assignment-shaped decoder-only Transformer.

Architecture follows ``hw6.pdf`` exactly: tied token/output embeddings,
two Pre-Norm RMSNorm blocks, causal multi-head self-attention, GELU FFNs,
and optional standard adjacent-pair RoPE.  No projection uses a bias.

Run ``python model.py`` for a short CPU smoke check.  Training, data loading,
optimizer and schedule live in separate modules.
"""

from __future__ import annotations

from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F


AttentionRequest: TypeAlias = tuple[int, int]


class RMSNorm(nn.Module):
    """RMS normalization with a learned multiplicative scale and no bias."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Accumulate the square mean in FP32 for stable mixed-precision use.
        x_float = x.float()
        inv_rms = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * inv_rms * self.weight.float()).to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    """Explicit Q/K/V projections and causal scaled dot-product attention."""

    def __init__(self, dim: int, heads: int, use_rope: bool) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"model dimension {dim} must be divisible by {heads} heads")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.use_rope = use_rope

        # Keep these separate and bias-free so the assignment's Q/K/V/O
        # projections and parameter counts are transparent in the source.
        self.W_Q = nn.Linear(dim, dim, bias=False)
        self.W_K = nn.Linear(dim, dim, bias=False)
        self.W_V = nn.Linear(dim, dim, bias=False)
        self.W_O = nn.Linear(dim, dim, bias=False)

        if use_rope:
            # Standard RoPE frequencies: theta_i = 10000^(-2i / head_dim).
            # This is a fixed buffer, not a trainable parameter.
            pair_index = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
            inv_freq = 1.0 / (10000.0 ** (pair_index / self.head_dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
        else:
            self.register_buffer("inv_freq", torch.empty(0), persistent=False)

    def _apply_rope(self, x: Tensor) -> Tensor:
        """Rotate adjacent even/odd feature pairs at each sequence position."""
        seq_len = x.shape[-2]
        positions = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(positions, self.inv_freq)  # [T, head_dim // 2]
        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        # Work in FP32 for the trigonometric rotation, then restore input dtype.
        x_float = x.float()
        even = x_float[..., 0::2]
        odd = x_float[..., 1::2]
        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(x.dtype)

    def forward(
        self,
        x: Tensor,
        *,
        return_head: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        batch, seq_len, _ = x.shape

        def split_heads(projection: nn.Linear) -> Tensor:
            # [B,T,D] -> [B,H,T,d_h]
            return projection(x).view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.W_Q)
        k = split_heads(self.W_K)
        v = split_heads(self.W_V)

        if self.use_rope:
            q = self._apply_rope(q)
            k = self._apply_rope(k)

        # The MPS path uses the direct PyTorch formulation for compatibility.
        # A requested attention map also uses this path so the returned values
        # are precisely the probabilities used to form the attention output.
        use_manual = x.device.type == "mps" or return_head is not None
        attention_weights: Tensor | None = None
        if use_manual:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            future_mask = torch.ones(
                (seq_len, seq_len), dtype=torch.bool, device=x.device
            ).triu(diagonal=1)
            scores = scores.masked_fill(future_mask, float("-inf"))
            probabilities = F.softmax(scores, dim=-1, dtype=torch.float32)
            attended = torch.matmul(probabilities.to(dtype=v.dtype), v)
            if return_head is not None:
                attention_weights = probabilities[:, return_head, :, :]
        else:
            # SDPA applies the same 1/sqrt(d_h) scaling and causal mask.
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=0.0,
                is_causal=True,
            )

        # [B,H,T,d_h] -> [B,T,D]
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, self.dim)
        return self.W_O(attended), attention_weights


class TransformerBlock(nn.Module):
    """Pre-Norm attention and GELU feed-forward residual block."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, use_rope: bool) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attention = CausalSelfAttention(dim, heads, use_rope)
        self.ffn_norm = RMSNorm(dim)
        self.ffn_in = nn.Linear(dim, ffn_dim, bias=False)
        self.ffn_out = nn.Linear(ffn_dim, dim, bias=False)

    def forward(
        self,
        x: Tensor,
        *,
        return_head: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        attention_output, attention_weights = self.attention(
            self.attn_norm(x), return_head=return_head
        )
        x = x + attention_output
        x = x + self.ffn_out(F.gelu(self.ffn_in(self.ffn_norm(x))))
        return x, attention_weights


class TinyLM(nn.Module):
    """Assignment 6 language model with fixed, specification-matched sizes."""

    vocab_size = 8192
    model_dim = 256
    num_layers = 2
    num_heads = 4
    ffn_dim = 1024
    max_seq_len = 256
    rms_eps = 1e-6
    init_std = 0.02

    def __init__(self, use_rope: bool = True) -> None:
        super().__init__()
        self.use_rope = use_rope
        self.token_embedding = nn.Embedding(self.vocab_size, self.model_dim)
        self.blocks = nn.ModuleList(
            TransformerBlock(
                self.model_dim, self.num_heads, self.ffn_dim, use_rope=use_rope
            )
            for _ in range(self.num_layers)
        )
        self.final_norm = RMSNorm(self.model_dim, eps=self.rms_eps)

        # No separate lm_head module: F.linear below reuses token_embedding.weight.
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize all trainable matrix weights from N(0, 0.02^2)."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention: AttentionRequest | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return logits, optionally paired with one layer/head's attention map.

        Args:
            input_ids: Long tensor shaped ``[B,T]`` with IDs in ``[0,8191]``.
            attention: Optional ``(layer, head)`` indices, both zero-based.
                When requested, return ``(logits, weights)`` where weights has
                shape ``[B,T,T]`` and contains the causal softmax probabilities
                from that exact layer and head.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape [B,T], got {tuple(input_ids.shape)}")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"input_ids must be an integer tensor, got {input_ids.dtype}")
        batch, seq_len = input_ids.shape
        if not 1 <= seq_len <= self.max_seq_len:
            raise ValueError(f"sequence length must be in [1,{self.max_seq_len}], got {seq_len}")
        if input_ids.numel() and (
            int(input_ids.min()) < 0 or int(input_ids.max()) >= self.vocab_size
        ):
            raise ValueError(f"token IDs must be in [0,{self.vocab_size - 1}]")

        requested_layer: int | None = None
        requested_head: int | None = None
        if attention is not None:
            if (
                not isinstance(attention, tuple)
                or len(attention) != 2
                or any(not isinstance(index, int) for index in attention)
            ):
                raise TypeError("attention must be a tuple (layer_index, head_index)")
            requested_layer, requested_head = attention
            if not 0 <= requested_layer < self.num_layers:
                raise ValueError(f"layer index must be in [0,{self.num_layers - 1}]")
            if not 0 <= requested_head < self.num_heads:
                raise ValueError(f"head index must be in [0,{self.num_heads - 1}]")

        x = self.token_embedding(input_ids.long())
        selected_weights: Tensor | None = None
        for layer_index, block in enumerate(self.blocks):
            head = requested_head if layer_index == requested_layer else None
            x, weights = block(x, return_head=head)
            if weights is not None:
                selected_weights = weights

        # Weight tying: W_unembed is exactly the input embedding matrix.
        logits = F.linear(self.final_norm(x), self.token_embedding.weight)
        if attention is not None:
            assert selected_weights is not None
            return logits, selected_weights
        return logits

    def parameter_counts(self) -> dict[str, int]:
        """Count trainable parameters, counting the tied output matrix once."""
        attention_per_layer = sum(
            parameter.numel()
            for parameter in self.blocks[0].attention.parameters()
            if parameter.requires_grad
        )
        ffn_per_layer = sum(
            parameter.numel()
            for parameter in (self.blocks[0].ffn_in, self.blocks[0].ffn_out)
            for parameter in parameter.parameters()
            if parameter.requires_grad
        )
        pre_norm_per_layer = sum(
            parameter.numel()
            for parameter in (self.blocks[0].attn_norm, self.blocks[0].ffn_norm)
            for parameter in parameter.parameters()
            if parameter.requires_grad
        )
        counts = {
            "token_embedding": self.token_embedding.weight.numel(),
            "attention_per_layer": attention_per_layer,
            "attention_all_layers": attention_per_layer * self.num_layers,
            "ffn_per_layer": ffn_per_layer,
            "ffn_all_layers": ffn_per_layer * self.num_layers,
            "pre_norms_per_layer": pre_norm_per_layer,
            "pre_norms_all_layers": pre_norm_per_layer * self.num_layers,
            "final_norm": sum(parameter.numel() for parameter in self.final_norm.parameters()),
            "tied_output_projection_additional": 0,
            "total_trainable": sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad),
        }
        return {name: int(count) for name, count in counts.items()}


def _smoke_check() -> None:
    """Small self-check for output shapes, tied weights, and causal behavior."""
    torch.manual_seed(7)
    model = TinyLM(use_rope=True).eval()
    tokens = torch.randint(0, model.vocab_size, (2, 8))
    with torch.no_grad():
        logits = model(tokens)
        logits_with_attention, weights = model(tokens, attention=(0, 1))
        changed_future = tokens.clone()
        changed_future[:, -1] = (changed_future[:, -1] + 1) % model.vocab_size
        changed_logits = model(changed_future)

    assert logits.shape == (2, 8, model.vocab_size)
    assert torch.allclose(logits, logits_with_attention, atol=1e-5, rtol=1e-5)
    assert weights.shape == (2, 8, 8)
    assert torch.isfinite(logits).all() and torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-6)
    assert torch.count_nonzero(torch.triu(weights, diagonal=1)) == 0
    assert torch.allclose(logits[:, :-1], changed_logits[:, :-1], atol=1e-6, rtol=1e-6)

    counts = model.parameter_counts()
    assert counts["total_trainable"] == 3_671_296
    assert sum(parameter.numel() for parameter in model.parameters()) == counts["total_trainable"]
    print("model.py smoke check passed")
    print("parameter counts:", counts)


if __name__ == "__main__":
    _smoke_check()
