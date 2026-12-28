from __future__ import annotations

import torch
from torch import nn, cat, stack, tensor, Tensor
from torch.nn import Module
import torch.nn.functional as F

from einops import einsum, rearrange, pack, unpack
from opt_einsum import contract

# functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def join(arr, delimiter = ', '):
    return delimiter.join(arr)

def resolve_window_bounds(
    w: int | tuple[int, int] | None,
    seq_len: int,
    causal: bool
) -> tuple[int, int]:
    # inclusive (left, right) offsets: i - left <= k <= i + right

    if not exists(w):
        return (seq_len, 0) if causal else (seq_len, seq_len)

    if isinstance(w, tuple):
        left, right = w
        assert left >= 0 and right >= 0
        return (left, 0 if causal else right)

    assert w > 0, f'window size must be positive, got {w}'
    return (w - 1, 0) if causal else (w // 2, (w - 1) // 2)

# determinant-based SO(3) rotary embeddings

def rodrigues_rotation(
    axis: Tensor,   # (..., p, 3)
    angles: Tensor  # (..., p)
) -> Tensor:        # (..., p, 3, 3)
    # row-vector SO(3) rotation: x @ R rotates by +phi about unit axis u

    u = F.normalize(axis.float(), dim = -1)
    phi = angles.float()

    c = phi.cos()
    s = phi.sin()
    t = 1. - c

    ux, uy, uz = u.unbind(dim = -1)

    mat = stack((
        c + t * ux * ux,      t * ux * uy + s * uz, t * ux * uz - s * uy,
        t * uy * ux - s * uz, c + t * uy * uy,      t * uy * uz + s * ux,
        t * uz * ux + s * uy, t * uz * uy - s * ux, c + t * uz * uz
    ), dim = -1)

    return rearrange(mat, '... (i j) -> ... i j', i = 3)

def apply_rotation(
    t: Tensor,
    rot: Tensor | tuple[Tensor, Tensor],
    *,
    head_first_dim = True,
    inverse = False
) -> Tensor:
    dim = (t.shape[-1] // 3) * 3

    if dim == 0:
        return t

    t_rot, t_rest = t[..., :dim], t[..., dim:]
    swap_nh = (not head_first_dim) and t.ndim == 4

    if swap_nh:
        t_rot = rearrange(t_rot, 'b n h d -> b h n d')

    t_rot = rearrange(t_rot, '... (p r) -> ... p r', r = 3)

    if isinstance(rot, tuple):
        cos_t, sin_t = (x.to(device = t.device, dtype = t.dtype) for x in rot)

        if inverse:
            sin_t = -sin_t

        if t_rot.ndim == 5 and cos_t.ndim == 3:
            cos_t = rearrange(cos_t, 'b n p -> b 1 n p')
            sin_t = rearrange(sin_t, 'b n p -> b 1 n p')

        x0, x1, x2 = t_rot.unbind(dim = -1)
        t_rot = stack((
            x0 * cos_t - x1 * sin_t,
            x0 * sin_t + x1 * cos_t,
            x2
        ), dim = -1)
    else:
        rot_t = rot.to(device = t.device, dtype = t.dtype)

        if inverse:
            rot_t = rot_t.transpose(-1, -2)

        if t_rot.ndim == 5 and rot_t.ndim == 5:
            rot_t = rearrange(rot_t, 'b n p i j -> b 1 n p i j')

        t_rot = (t_rot[..., None, :] @ rot_t).squeeze(-2)

    t_rot = rearrange(t_rot, '... p r -> ... (p r)')

    if swap_nh:
        t_rot = rearrange(t_rot, 'b h n d -> b n h d')

    if t_rest.shape[-1] == 0:
        return t_rot

    return cat((t_rot, t_rest), dim = -1)

class DeterminantRotaryEmbedding(Module):
    # 1-parameter SO(3) subgroup per 3D chunk
    # returns (cos, sin) for canonical z-axis or (..., p, 3, 3) matrices for general axes

    def __init__(
        self,
        dim: int,
        theta = 10000.,
        axes: Tensor | None = None,
        random_axes = False,
        learned_freq = False,
        learned_axes = False,
        return_matrices = False
    ):
        super().__init__()
        p = dim // 3

        self.dim = dim
        self.num_chunks = p
        self.return_matrices = return_matrices or exists(axes) or random_axes or learned_axes

        inv_freq = 1. / (theta ** (torch.arange(p, dtype = torch.float32) / max(p, 1)))

        if learned_freq:
            self.inv_freq = nn.Parameter(inv_freq)
        else:
            self.register_buffer('inv_freq', inv_freq, persistent = False)

        if not self.return_matrices:
            self.axes = None
            return

        if exists(axes):
            axes_t = axes.float()

            if axes_t.ndim == 1:
                assert axes_t.shape == (3,)
                axes_t = axes_t[None, :].expand(p, 3).clone()

            assert axes_t.shape == (p, 3)
            axes_t = F.normalize(axes_t, dim = -1)
        elif random_axes or learned_axes:
            axes_t = F.normalize(torch.randn(p, 3), dim = -1)
        else:
            axes_t = torch.zeros(p, 3)
            if p > 0:
                axes_t[:, 2] = 1.

        if learned_axes:
            self.axes = nn.Parameter(axes_t)
        else:
            self.register_buffer('axes', axes_t, persistent = True)

    def forward(
        self,
        seq_len_or_pos: int | Tensor,
        *,
        device: torch.device | None = None
    ) -> Tensor | tuple[Tensor, Tensor]:
        if isinstance(seq_len_or_pos, int):
            dev = default(device, self.inv_freq.device)
            pos = torch.arange(seq_len_or_pos, device = dev, dtype = torch.float32)
        else:
            dev = default(device, seq_len_or_pos.device)
            pos = seq_len_or_pos.to(device = dev, dtype = torch.float32)

        inv_freq = self.inv_freq.to(device = pos.device)
        angles = pos[..., None] * inv_freq

        if self.return_matrices:
            axes = self.axes.to(device = angles.device)
            return rodrigues_rotation(axes, angles)

        return angles.cos(), angles.sin()

# signed determinant

def signed_determinant(q, k1, k2):
    device = q.device
    dim = (q.shape[-1] // 3) * 3

    if dim == 0:
        return einsum(q, k1, k2, 'b h ... i d, b h j d, b h k d -> b h ... i j k')

    q, q_rest = q[..., :dim], q[..., dim:]
    k1, k1_rest = k1[..., :dim], k1[..., dim:]
    k2, k2_rest = k2[..., :dim], k2[..., dim:]

    # following eq 8.
    # they use this in place of dot product for similarity in attention
    # for rotating in positions and keeping invariance
    # i don't know if all this effort really adds anything, but it is a fun exercise

    k1 = rearrange(k1, '... (d r) -> ... d r', r = 3)
    k2 = rearrange(k2, '... (d r) -> ... d r', r = 3)

    index1 = tensor([2, 0, 1], device = device)
    index2 = tensor([1, 2, 0], device = device)

    lq, rq = q, q
    lk1 = torch.index_select(k1, dim = -1, index = index2)
    rk1 = torch.index_select(k1, dim = -1, index = index1)
    lk2 = torch.index_select(k2, dim = -1, index = index1)
    rk2 = torch.index_select(k2, dim = -1, index = index2)

    lk1, rk1, lk2, rk2 = tuple(rearrange(t, '... d r -> ... (d r)') for t in (lk1, rk1, lk2, rk2))

    if q_rest.numel() > 0:
        lq = cat((lq, q_rest), dim = -1)
        lk1 = cat((lk1, k1_rest), dim = -1)
        lk2 = cat((lk2, k2_rest), dim = -1)

    lhs = einsum(lq, lk1, lk2, 'b h ... i d, b h j d, b h k d -> b h ... i j k')
    rhs = einsum(rq, rk1, rk2, 'b h ... i d, b h j d, b h k d -> b h ... i j k')

    return lhs - rhs

# 2-simplicial attention

def naive_two_simplicial_attend(
    q: Tensor,                  # b h i d (or b i h d if head_first_dim = False)
    k: tuple[Tensor, Tensor],   # (b h j d,  b h k d)
    v: tuple[Tensor, Tensor],   # (b h j dv, b h k dv)
    causal = False,
    use_signed_determinant = False,
    w1: int | tuple[int, int] | None = None,
    w2: int | tuple[int, int] | None = None,
    rotary_emb: Tensor | tuple[Tensor, Tensor] | None = None,
    scale: float | None = None,
    k2_bias = 0.,
    v2_bias = 0.,
    head_first_dim = True
):
    assert len(k) == len(v) == 2

    k1, k2 = k
    v1, v2 = v

    if not head_first_dim:
        q, k1, k2, v1, v2 = tuple(rearrange(t, 'b n h d -> b h n d') for t in (q, k1, k2, v1, v2))

    if k2_bias != 0.:
        k2 = k2 + k2_bias

    if v2_bias != 0.:
        v2 = v2 + v2_bias

    if exists(rotary_emb):
        q  = apply_rotation(q,  rotary_emb, head_first_dim = True)
        k1 = apply_rotation(k1, rotary_emb, head_first_dim = True)
        k2 = apply_rotation(k2, rotary_emb, head_first_dim = True)

    heads, seq_len, dim, kv_heads, device = *q.shape[1:], k1.shape[1], q.device

    assert divisible_by(heads, kv_heads)

    # handle gqa

    groups = heads // kv_heads
    q = rearrange(q, 'b (h g) i d -> b h g i d', g = groups)

    # similarity

    scale = default(scale, dim ** -0.5)
    q = q * scale

    if use_signed_determinant:
        sim = signed_determinant(q, k1, k2)
    else:
        sim = contract('... g i d, ... j d, ... k d -> ... g i j k', q, k1, k2)

    # maybe causal or sliding window mask

    if causal or exists(w1) or exists(w2):
        n_q, n_k1, n_k2 = sim.shape[-3:]
        assert n_q == n_k1 == n_k2

        w1_left, w1_right = resolve_window_bounds(w1, n_q, causal)
        w2_left, w2_right = resolve_window_bounds(w2, n_q, causal)

        pos = torch.arange(n_q, device = device)
        diff = pos[:, None] - pos[None, :]

        valid1 = (diff >= -w1_right) & (diff <= w1_left)
        valid2 = (diff >= -w2_right) & (diff <= w2_left)

        valid_mask = valid1[:, :, None] & valid2[:, None, :]
        sim = sim.masked_fill(~valid_mask, -torch.finfo(sim.dtype).max)

    # attention

    packed_sim, packed_shape = pack((sim,), 'b h g i *')

    packed_attn = packed_sim.softmax(dim = -1)

    attn, = unpack(packed_attn, packed_shape, 'b h g i *')

    # aggregate

    out = contract('... g i j k, ... j d, ... k d -> ... g i d', attn, v1, v2)

    out = rearrange(out, 'b h g i d -> b (h g) i d')

    if not head_first_dim:
        out = rearrange(out, 'b h n d -> b n h d')

    return out

# n-th order attention, for good measure

def nth_order_attend(
    q: Tensor,                  # b h i d
    keys: tuple[Tensor, ...],   # tuple[b h jkl... d]
    values: tuple[Tensor, ...], # tuple[b h jkl... dv]
    causal = False
):  # b h i dv

    assert len(keys) == len(values)
    n = len(keys)

    heads, seq_len, dim, kv_heads, device = *q.shape[1:], keys[0].shape[1], q.device

    assert divisible_by(heads, kv_heads)

    # handle gqa

    groups = heads // kv_heads
    q = rearrange(q, 'b (h g) i d -> b h g i d', g = groups)

    scale = q.shape[-1] ** -0.5

    q = q * scale

    # construct equations

    start_index = ord('j')

    ord_indices = list(range(start_index, start_index + n))

    similarity_lfs_eq = join([f'... {chr(i)} d' for i in ord_indices], ', ')

    similarity_rhs_eq = join([chr(i) for i in ord_indices], ' ')

    similarity_ein_equation = f'... g i d, {similarity_lfs_eq} -> ... g i {similarity_rhs_eq}'

    aggregate_ein_equation = f'... g i {similarity_rhs_eq}, {similarity_lfs_eq} -> ... g i d'

    # nth order attention

    sim = contract(similarity_ein_equation, q, *keys)

    # maybe causal

    if causal:
        seq_len = sim.shape[-1]
        one_mask = torch.ones((seq_len, seq_len), device = device, dtype = torch.bool).triu(1)

        causal_mask = one_mask

        for _ in range(n - 1):
            one_mask = one_mask[..., None, :]
            causal_mask = causal_mask[..., :, None] | one_mask

        sim = sim.masked_fill(causal_mask, -torch.finfo(sim.dtype).max)

    # attention

    packed_sim, packed_shape = pack((sim,), 'b h g i *')

    packed_attn = packed_sim.softmax(dim = -1)

    attn, = unpack(packed_attn, packed_shape, 'b h g i *')

    # aggregate out

    out = contract(aggregate_ein_equation, attn, *values)

    return rearrange(out, 'b h g ... -> b (h g) ...')
