import math
import pytest
param = pytest.mark.parametrize

import torch
from torch import tensor

from simplicial_attention import (
    DeterminantRotaryEmbedding,
    MPSSlidingWindowTwoSimplicialMHA,
    TwoSimplicialTransformer,
    apply_rotation,
    is_mps_simplicial_available,
    mps_sliding_two_simplicial_attn,
    naive_two_simplicial_attend,
    rodrigues_rotation
)

pytestmark = pytest.mark.skipif(
    not is_mps_simplicial_available(),
    reason = 'MPS with torch.mps.compile_shader not available'
)

DTYPE_TOLS = {
    torch.float32:  2e-4,
    torch.float16:  2e-2,
    torch.bfloat16: 1.5e-1
}

def make_qkv(batch, seq_len, heads, kv_heads, dim, *, dtype = torch.float32, head_first_dim = False, scale = 0.5):
    q_shape = (batch, heads, seq_len, dim)    if head_first_dim else (batch, seq_len, heads, dim)
    k_shape = (batch, kv_heads, seq_len, dim) if head_first_dim else (batch, seq_len, kv_heads, dim)
    return tuple(
        (torch.randn(*shape, device = 'mps', dtype = dtype) * scale).requires_grad_(True)
        for shape in (q_shape, k_shape, k_shape, k_shape, k_shape)
    )

def clone_refs(*tensors, device = 'cpu'):
    return tuple(t.detach().to(device = device, dtype = torch.float32).clone().requires_grad_(True) for t in tensors)

def to_cpu_rot(rot):
    if rot is None:
        return None
    if isinstance(rot, tuple):
        return tuple(t.detach().cpu() for t in rot)
    return rot.detach().cpu()

def assert_close_all(actuals, expecteds, atol):
    for a, b in zip(actuals, expecteds):
        assert torch.isfinite(a).all()
        af, bf = a.detach().cpu().float(), b.detach().cpu().float()
        assert torch.allclose(af, bf, atol = atol), f'max diff {(af - bf).abs().max().item():.6f} > {atol}'

def make_rotary(kind, dim, seq_len, device = 'mps'):
    p = dim // 3

    if kind == 'planar':
        return DeterminantRotaryEmbedding(dim).to(device)(seq_len)

    if kind == 'planar_batched':
        pos = torch.arange(seq_len, device = device, dtype = torch.float32)[None, :]
        pos = pos + tensor([[0.], [17.]], device = device)
        return DeterminantRotaryEmbedding(dim).to(device)(pos)

    if kind == 'so3_rodrigues':
        return DeterminantRotaryEmbedding(dim, random_axes = True).to(device)(seq_len)

    if kind == 'so3_batched':
        pos = torch.arange(seq_len, device = device, dtype = torch.float32)[None, :]
        pos = pos + tensor([[3.], [11.]], device = device)
        return DeterminantRotaryEmbedding(dim, random_axes = True).to(device)(pos)

    if kind == 'so3_global':
        return rodrigues_rotation(torch.randn(3, device = device), torch.randn((), device = device))

    return rodrigues_rotation(torch.randn(p, 3, device = device), torch.randn(p, device = device))

def check_against_naive(q, k1, k2, v1, v2, *, atol, head_first_dim = False, **kwargs):
    qr, k1r, k2r, v1r, v2r = clone_refs(q, k1, k2, v1, v2)
    go = torch.randn_like(q) * 0.5

    out = mps_sliding_two_simplicial_attn(
        q, (k1, k2), (v1, v2),
        head_first_dim = head_first_dim,
        **kwargs
    )
    out.backward(go)

    ref_kwargs = dict(kwargs)
    if 'rotary_emb' in ref_kwargs:
        ref_kwargs['rotary_emb'] = to_cpu_rot(ref_kwargs['rotary_emb'])

    ref = naive_two_simplicial_attend(
        qr, (k1r, k2r), (v1r, v2r),
        head_first_dim = head_first_dim,
        **ref_kwargs
    )
    ref.backward(go.detach().cpu().float())
    torch.mps.synchronize()

    assert_close_all(
        (out, q.grad, k1.grad, k2.grad, v1.grad, v2.grad),
        (ref, qr.grad, k1r.grad, k2r.grad, v1r.grad, v2r.grad),
        atol
    )

# core forward / backward parity

@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('use_det', (False, True))
@param('causal', (True, False))
def test_mps_fwd_bwd_core(dtype, use_det, causal):
    torch.manual_seed(0)

    check_against_naive(
        *make_qkv(2, 29, 4, 2, 64, dtype = dtype),
        w1 = 20,
        w2 = 12,
        causal = causal,
        use_signed_determinant = use_det,
        atol = DTYPE_TOLS[dtype]
    )

@param('rot_kind,dtype,causal', (
    ('planar',         torch.float32, True),
    ('planar',         torch.float32, False),
    ('planar',         torch.float16, True),
    ('planar_batched', torch.float32, True),
    ('so3_rodrigues',  torch.float32, True),
    ('so3_rodrigues',  torch.float32, False),
    ('so3_rodrigues',  torch.float16, True),
    ('so3_batched',    torch.float32, True),
    ('so3_global',     torch.float32, True),
    ('so3_per_chunk',  torch.float32, True)
))
def test_mps_determinant_rotary(rot_kind, dtype, causal):
    torch.manual_seed(1)

    q, k1, k2, v1, v2 = make_qkv(2, 27, 4, 2, 64, dtype = dtype)

    check_against_naive(
        q, k1, k2, v1, v2,
        w1 = 18,
        w2 = 10,
        causal = causal,
        use_signed_determinant = True,
        rotary_emb = make_rotary(rot_kind, 64, 27),
        atol = DTYPE_TOLS[dtype]
    )

# mathematical invariants & theorem 1 (match3)

def test_mps_so3_invariance_and_planar_equivalence():
    torch.manual_seed(2)

    q, k1, k2, v1, v2 = make_qkv(1, 20, 4, 2, 63)
    qd, k1d, k2d, v1d, v2d = (t.detach() for t in (q, k1, k2, v1, v2))

    R = rodrigues_rotation(torch.randn(3, device = 'mps'), torch.randn((), device = 'mps'))
    rq, rk1, rk2 = (apply_rotation(t, R, head_first_dim = False) for t in (qd, k1d, k2d))

    common = dict(w1 = 12, w2 = 8)
    std_a = mps_sliding_two_simplicial_attn(qd, (k1d, k2d), (v1d, v2d), use_signed_determinant = False, **common)
    std_b = mps_sliding_two_simplicial_attn(rq, (rk1, rk2), (v1d, v2d), use_signed_determinant = False, **common)
    det_a = mps_sliding_two_simplicial_attn(qd, (k1d, k2d), (v1d, v2d), use_signed_determinant = True, **common)
    det_b = mps_sliding_two_simplicial_attn(rq, (rk1, rk2), (v1d, v2d), use_signed_determinant = True, **common)
    det_c = mps_sliding_two_simplicial_attn(qd, (k1d, k2d), (v1d, v2d), use_signed_determinant = True, rotary_emb = R, **common)
    torch.mps.synchronize()

    assert not torch.allclose(std_a, std_b, atol = 1e-3)
    assert torch.allclose(det_a, det_b, atol = 1e-5)
    assert torch.allclose(det_a, det_c, atol = 1e-5)

    # planar (cos, sin) matches z-axis SO(3) matrices in forward and backward

    q2, k12, k22, v12, v22 = clone_refs(q, k1, k2, v1, v2, device = 'mps')
    go = torch.randn_like(q) * 0.5

    rot_p = DeterminantRotaryEmbedding(63).to('mps')(20)
    rot_z = DeterminantRotaryEmbedding(63, axes = tensor([0., 0., 1.])).to('mps')(20)

    out_p = mps_sliding_two_simplicial_attn(q,  (k1,  k2),  (v1,  v2),  use_signed_determinant = True, rotary_emb = rot_p, **common)
    out_z = mps_sliding_two_simplicial_attn(q2, (k12, k22), (v12, v22), use_signed_determinant = True, rotary_emb = rot_z, **common)
    out_p.backward(go)
    out_z.backward(go)
    torch.mps.synchronize()

    assert_close_all(
        (out_p, q.grad, k1.grad, k2.grad, v1.grad, v2.grad),
        (out_z, q2.grad, k12.grad, k22.grad, v12.grad, v22.grad),
        2e-5
    )

@param('random_axes', (False, True))
def test_mps_relative_shift_invariance(random_axes):
    torch.manual_seed(3)

    q, k1, k2, v1, v2 = make_qkv(1, 21, 4, 2, 64)
    q2, k12, k22, v12, v22 = clone_refs(q, k1, k2, v1, v2, device = 'mps')
    go = torch.randn_like(q) * 0.5

    rope = DeterminantRotaryEmbedding(64, random_axes = random_axes).to('mps')
    pos = torch.arange(21, device = 'mps', dtype = torch.float32)
    common = dict(w1 = 14, w2 = 10, use_signed_determinant = True)

    out_a = mps_sliding_two_simplicial_attn(q,  (k1,  k2),  (v1,  v2),  rotary_emb = rope(pos), **common)
    out_b = mps_sliding_two_simplicial_attn(q2, (k12, k22), (v12, v22), rotary_emb = rope(pos + 137.5), **common)
    out_a.backward(go)
    out_b.backward(go)

    out_norot = mps_sliding_two_simplicial_attn(
        q.detach(), (k1.detach(), k2.detach()), (v1.detach(), v2.detach()), **common
    )
    torch.mps.synchronize()

    assert_close_all(
        (out_a, q.grad, k1.grad, k2.grad, v1.grad, v2.grad),
        (out_b, q2.grad, k12.grad, k22.grad, v12.grad, v22.grad),
        5e-5
    )
    assert not torch.allclose(out_a.detach(), out_norot, atol = 1e-3)

def test_mps_theorem1_match3():
    M, xs, c = 13, [1, 2, 10, 5], 50.0
    q, k1, k2, v1, v2 = (torch.zeros(1, len(xs) + 1, 1, 7, device = 'mps') for _ in range(5))
    k1[0, 0, 0, 6] = k2[0, 0, 0, 6] = 1.0

    for idx, x in enumerate(xs, start = 1):
        ct, st = math.cos(2. * math.pi * x / M), math.sin(2. * math.pi * x / M)
        q[0, idx, 0]  = tensor([c * ct, c * st, 0., -c * st, c * ct, 0., c])
        k1[0, idx, 0] = tensor([st, ct, 0., -st, -ct, 0., 0.])
        k2[0, idx, 0] = tensor([0., 0., ct, 0., 0., -st, 0.])
        v1[0, idx, 0] = v2[0, idx, 0] = 1.0

    out = mps_sliding_two_simplicial_attn(
        q, (k1, k2), (v1, v2),
        w1 = None,
        w2 = None,
        causal = False,
        use_signed_determinant = True,
        scale = 1.0
    )
    torch.mps.synchronize()

    for idx, xi in enumerate(xs, start = 1):
        beta = sum(1 for xj in xs for xk in xs if (xi + xj + xk) % M == 0)
        assert abs(out[0, idx, 0, 0].item() - beta / (beta + 1.0)) < 2e-2

# edge dims, windows, layouts, unaligned, learnable rotary, e2e

@param('dim', (2, 7, 63, 128, 256))
def test_mps_arbitrary_head_dims(dim):
    torch.manual_seed(5 + dim)
    dtype = torch.float16 if dim >= 128 else torch.float32

    check_against_naive(
        *make_qkv(1, 19, 2, 1, dim, dtype = dtype),
        w1 = 12,
        w2 = 8,
        causal = True,
        use_signed_determinant = True,
        rotary_emb = DeterminantRotaryEmbedding(dim, random_axes = True).to('mps')(19),
        atol = DTYPE_TOLS[dtype]
    )

@param('seq_len,w1,w2,causal', (
    (1,  1,       1,      True),
    (7,  None,    None,   True),
    (45, 40,      36,     True),
    (25, (10, 4), (3, 7), False)
))
def test_mps_edge_seq_and_windows(seq_len, w1, w2, causal):
    torch.manual_seed(11)

    check_against_naive(
        *make_qkv(2, seq_len, 4, 2, 64),
        w1 = w1,
        w2 = w2,
        causal = causal,
        use_signed_determinant = True,
        rotary_emb = DeterminantRotaryEmbedding(64).to('mps')(seq_len),
        k2_bias = 0.25,
        v2_bias = -0.15,
        atol = 2e-4
    )

def test_mps_layouts_unaligned_empty_and_learnable_rotary():
    torch.manual_seed(12)

    check_against_naive(
        *make_qkv(2, 19, 4, 2, 64, head_first_dim = True),
        w1 = 14,
        w2 = 8,
        causal = True,
        use_signed_determinant = True,
        rotary_emb = DeterminantRotaryEmbedding(64).to('mps')(19),
        head_first_dim = True,
        atol = 2e-4
    )

    # unaligned fp16 slice

    qu = (torch.randn(1 * 16 * 2 * 64 + 1, device = 'mps', dtype = torch.float16) * 0.5)[1:].view(1, 16, 2, 64)
    ku = torch.randn(1, 16, 2, 64, device = 'mps', dtype = torch.float16) * 0.5
    vu = torch.randn(1, 16, 2, 64, device = 'mps', dtype = torch.float16) * 0.5

    ou = mps_sliding_two_simplicial_attn(qu, (ku, ku), (vu, vu), w1 = 8, w2 = 8, use_signed_determinant = True)
    ru = naive_two_simplicial_attend(
        qu.cpu().float(),
        (ku.cpu().float(), ku.cpu().float()),
        (vu.cpu().float(), vu.cpu().float()),
        w1 = 8,
        w2 = 8,
        causal = True,
        use_signed_determinant = True,
        head_first_dim = False
    )
    torch.mps.synchronize()
    assert torch.allclose(ou.cpu().float(), ru, atol = 2e-2)

    # empty sequence

    qe = torch.empty(1, 0, 2, 64, device = 'mps', requires_grad = True)
    oe = mps_sliding_two_simplicial_attn(qe, (qe, qe), (qe, qe), w1 = 8, w2 = 8, use_signed_determinant = True)
    assert oe.shape == qe.shape

    # learnable rotary frequencies & axes + partial requires_grad

    q, k1, k2, v1, v2 = make_qkv(1, 17, 4, 2, 64)
    qr, k1r, k2r, v1r, v2r = clone_refs(q, k1, k2, v1, v2)
    go = torch.randn_like(q) * 0.5

    rope_m = DeterminantRotaryEmbedding(64, learned_freq = True, learned_axes = True).to('mps')
    rope_r = DeterminantRotaryEmbedding(64, learned_freq = True, learned_axes = True)
    rope_r.load_state_dict({k: v.cpu() for k, v in rope_m.state_dict().items()})

    out = mps_sliding_two_simplicial_attn(
        q, (k1, k2), (v1, v2),
        w1 = 12,
        w2 = 8,
        use_signed_determinant = True,
        rotary_emb = rope_m(17)
    )
    out.backward(go)

    ref = naive_two_simplicial_attend(
        qr, (k1r, k2r), (v1r, v2r),
        w1 = 12,
        w2 = 8,
        causal = True,
        use_signed_determinant = True,
        rotary_emb = rope_r(17),
        head_first_dim = False
    )
    ref.backward(go.cpu().float())
    torch.mps.synchronize()

    assert_close_all(
        (out, q.grad, k1.grad, k2.grad, v1.grad, v2.grad, rope_m.inv_freq.grad, rope_m.axes.grad),
        (ref, qr.grad, k1r.grad, k2r.grad, v1r.grad, v2r.grad, rope_r.inv_freq.grad, rope_r.axes.grad),
        3e-4
    )

    q_only = q.detach().clone().requires_grad_(True)
    out_q = mps_sliding_two_simplicial_attn(
        q_only, (k1.detach(), k2.detach()), (v1.detach(), v2.detach()),
        w1 = 12,
        w2 = 8,
        use_signed_determinant = True
    )
    out_q.backward(go)
    torch.mps.synchronize()
    assert torch.isfinite(q_only.grad).all()

@param('use_det_rotary,random_axes', ((False, False), (True, False), (True, True)))
def test_mps_mha_and_transformer_e2e(use_det_rotary, random_axes):
    torch.manual_seed(14)

    mha = MPSSlidingWindowTwoSimplicialMHA(
        dim = 128,
        dim_head = 64,
        heads = 4,
        key_value_heads = 2,
        w1 = 20,
        w2 = 12,
        use_determinant_rotary = use_det_rotary,
        rotary_random_axes = random_axes
    ).to('mps')

    x = torch.randn(2, 24, 128, device = 'mps', requires_grad = True)
    y = mha(x)
    y.sum().backward()
    torch.mps.synchronize()

    assert y.shape == x.shape
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()

    model = TwoSimplicialTransformer(
        dim = 128,
        depth = 2,
        heads = 4,
        key_value_heads = 2,
        dim_head = 64,
        two_simplicial_attn_every = 2,
        two_simplicial_attn_kwargs = dict(
            w1 = 20,
            w2 = 12,
            qk_rmsnorm = True,
            use_determinant_rotary = use_det_rotary,
            rotary_random_axes = random_axes
        )
    ).to('mps')

    xt = torch.randn(2, 24, 128, device = 'mps', requires_grad = True)
    yt = model(xt)
    yt.mean().backward()
    torch.mps.synchronize()

    assert yt.shape == xt.shape and torch.isfinite(yt).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
