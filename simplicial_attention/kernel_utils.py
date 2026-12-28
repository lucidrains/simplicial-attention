from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from simplicial_attention.simplicial_attention import (
    apply_rotation,
    default,
    divisible_by,
    exists,
    resolve_window_bounds
)

# constants

ROT_NONE   = 0
ROT_PLANAR = 1
ROT_SO3    = 2

# helpers

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def round_up_multiple(val: int, mult: int) -> int:
    return ceil_div(val, mult) * mult

def next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()

@lru_cache(maxsize = 8)
def dummy_f32(device: torch.device) -> Tensor:
    return torch.empty(1, dtype = torch.float32, device = device)

def unpack_qkv_shape(q: Tensor, k1: Tensor, head_first_dim: bool) -> tuple[int, int, int, int, int]:
    if head_first_dim:
        batch, heads, seq_len, dim = q.shape
        kv_heads = k1.shape[1]
    else:
        batch, seq_len, heads, dim = q.shape
        kv_heads = k1.shape[2]

    return batch, heads, kv_heads, seq_len, dim

def extract_bhn_strides(t: Tensor, head_first_dim: bool) -> tuple[int, int, int]:
    if head_first_dim:
        return t.stride(0), t.stride(1), t.stride(2)

    return t.stride(0), t.stride(2), t.stride(1)

def rotary_requires_grad(rotary_emb) -> bool:
    if not exists(rotary_emb):
        return False

    if isinstance(rotary_emb, tuple):
        return any(t.requires_grad for t in rotary_emb)

    return rotary_emb.requires_grad

# rotary & kernel input preparation

def prepare_rotary_buffers(
    rotary_emb: Tensor | tuple[Tensor, Tensor] | None,
    batch: int,
    seq_len: int,
    dim: int,
    device: torch.device
) -> tuple[int, Tensor, Tensor, tuple[int, int, int]]:
    dummy = dummy_f32(device)
    p = dim // 3

    if not exists(rotary_emb) or p == 0:
        return ROT_NONE, dummy, dummy, (0, 0, 0)

    if isinstance(rotary_emb, tuple):
        assert len(rotary_emb) == 2
        cos_t, sin_t = (x.to(device = device, dtype = torch.float32).contiguous() for x in rotary_emb)
        assert cos_t.shape == sin_t.shape

        if cos_t.ndim == 1:
            assert cos_t.shape == (p,)
            strides = (0, 0, 1)
        elif cos_t.ndim == 2:
            assert cos_t.shape[0] >= seq_len and cos_t.shape[1] == p
            strides = (0, cos_t.stride(0), 1)
        elif cos_t.ndim == 3:
            assert cos_t.shape[0] in (1, batch) and cos_t.shape[1] >= seq_len and cos_t.shape[2] == p
            sb = 0 if cos_t.shape[0] == 1 else cos_t.stride(0)
            strides = (sb, cos_t.stride(1), 1)
        else:
            raise ValueError(f'unsupported planar rotary shape {tuple(cos_t.shape)}')

        return ROT_PLANAR, cos_t, sin_t, strides

    rot_t = rotary_emb.to(device = device, dtype = torch.float32).contiguous()
    assert rot_t.ndim >= 2 and rot_t.shape[-2:] == (3, 3)

    if rot_t.ndim == 2:
        strides = (0, 0, 0)
    elif rot_t.ndim == 3:
        assert rot_t.shape[0] == p
        strides = (0, 0, 9)
    elif rot_t.ndim == 4:
        assert rot_t.shape[0] >= seq_len and rot_t.shape[1] in (1, p)
        sp = 0 if rot_t.shape[1] == 1 else 9
        strides = (0, rot_t.stride(0), sp)
    elif rot_t.ndim == 5:
        assert rot_t.shape[0] in (1, batch) and rot_t.shape[1] >= seq_len and rot_t.shape[2] in (1, p)
        sb = 0 if rot_t.shape[0] == 1 else rot_t.stride(0)
        sp = 0 if rot_t.shape[2] == 1 else 9
        strides = (sb, rot_t.stride(1), sp)
    else:
        raise ValueError(f'unsupported SO(3) rotary shape {tuple(rot_t.shape)}')

    return ROT_SO3, rot_t, dummy, strides

def prepare_simplicial_inputs(
    q: Tensor,
    keys: tuple[Tensor, Tensor],
    values: tuple[Tensor, Tensor],
    *,
    w1: int | tuple[int, int] | None,
    w2: int | tuple[int, int] | None,
    causal: bool,
    rotary_emb: Tensor | tuple[Tensor, Tensor] | None,
    scale: float | None,
    k2_bias: float,
    v2_bias: float,
    head_first_dim: bool,
    max_dim: int | None = None
):
    assert len(keys) == len(values) == 2
    k1, k2 = keys
    v1, v2 = values

    assert all(t.dtype == q.dtype for t in (k1, k2, v1, v2)), 'all inputs must share the same dtype'
    assert all(t.ndim == 4 for t in (q, k1, k2, v1, v2))

    batch, heads, kv_heads, seq_len, dim = unpack_qkv_shape(q, k1, head_first_dim)
    expected_kv = (batch, kv_heads, seq_len, dim) if head_first_dim else (batch, seq_len, kv_heads, dim)

    assert all(t.shape == expected_kv for t in (k1, k2, v1, v2))
    assert divisible_by(heads, kv_heads)
    assert dim > 0 and (not exists(max_dim) or dim <= max_dim)

    scale = default(scale, dim ** -0.5)
    w1_bounds = resolve_window_bounds(w1, seq_len, causal)
    w2_bounds = resolve_window_bounds(w2, seq_len, causal)

    # pre-rotate outside kernel when rotary parameters require gradients

    if exists(rotary_emb) and torch.is_grad_enabled() and rotary_requires_grad(rotary_emb):
        if k2_bias != 0.:
            k2 = k2 + k2_bias
            k2_bias = 0.

        q  = apply_rotation(q,  rotary_emb, head_first_dim = head_first_dim)
        k1 = apply_rotation(k1, rotary_emb, head_first_dim = head_first_dim)
        k2 = apply_rotation(k2, rotary_emb, head_first_dim = head_first_dim)
        rotary_emb = None

    rot_mode, rot_a, rot_b, rot_strides = prepare_rotary_buffers(rotary_emb, batch, seq_len, dim, q.device)

    return (
        q, k1, k2, v1, v2,
        rot_a, rot_b, rot_mode, rot_strides,
        w1_bounds, w2_bounds,
        float(scale), float(k2_bias), float(v2_bias)
    )
