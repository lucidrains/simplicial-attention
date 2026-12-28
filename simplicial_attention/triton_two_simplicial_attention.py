import inspect
from typing import Optional, Tuple, Union

import torch
from torch import Tensor
from torch.autograd import Function

from simplicial_attention.kernel_utils import (
    ROT_NONE,
    ceil_div,
    extract_bhn_strides,
    next_power_of_2,
    prepare_simplicial_inputs,
    unpack_qkv_shape
)
from simplicial_attention.simplicial_mha import SlidingWindowTwoSimplicialMHA as _SlidingWindowTwoSimplicialMHA

# fused triton 2-simplicial attention with single-GEMM signed determinant and SO(3) rotary

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None

    TRITON_AVAILABLE = False

# helpers

def is_triton_simplicial_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()

def can_use_triton_simplicial(q: Tensor, k1: Tensor, k2: Tensor, v1: Tensor, v2: Tensor) -> bool:
    return (
        is_triton_simplicial_available()
        and all(t.is_cuda and t.dtype == q.dtype and t.ndim == 4 for t in (q, k1, k2, v1, v2))
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q.shape[-1] > 0
    )

def ensure_last_dim_contiguous(t: Tensor) -> Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()

def strides_bsh(t: Tensor, head_first_dim: bool) -> Tuple[int, int, int]:
    sb, sh, sn = extract_bhn_strides(t, head_first_dim)
    return sb, sn, sh

def select_triton_blocks(dim: int, dtype: torch.dtype, use_3ch: bool, is_bwd: bool = False) -> Tuple[int, int, int, int]:
    if dtype == torch.float32 and (use_3ch or is_bwd):
        return (16, 16, 4, 1)

    if dim <= 64:
        return (32, 32, 4, 1) if (use_3ch or is_bwd) else (64, 32, 4, 1)

    if dim <= 128:
        return (16, 16, 4, 1) if use_3ch else (32, 32, 4, 1)

    return (16, 16, 4, 1)

# kernels

if TRITON_AVAILABLE:

    NEG_INF = tl.constexpr(float("-inf"))
    LOG2E = tl.constexpr(1.4426950408889634)

    _FLOAT_ARGS = frozenset((
        'sm_scale', 'k2_bias', 'v2_bias',
        'own_k_bias', 'oth_k_bias', 'own_v_bias', 'oth_v_bias', 'kp_sign'
    ))

    def _triton_jit(fn):
        # skip divisibility_16 / equal_to_1 specialization on scalar dims, windows, and strides
        no_spec = tuple(
            name for name, p in inspect.signature(fn).parameters.items()
            if p.annotation is inspect._empty
            and not name.endswith('_ptr')
            and name not in _FLOAT_ARGS
        )
        return triton.jit(do_not_specialize = no_spec)(fn)

    @triton.jit
    def _make_3ch_indices(p_chunks, d_rest, P_PAD: tl.constexpr):
        offs_p = tl.arange(0, P_PAD)
        mask_det = offs_p < p_chunks
        mask_c0 = offs_p < (p_chunks + d_rest)
        offs_c0 = tl.where(mask_det, offs_p * 3, p_chunks * 3 + (offs_p - p_chunks))
        return offs_p, offs_c0, offs_p * 3 + 1, offs_p * 3 + 2, mask_c0, mask_det

    @triton.jit
    def _rot_dot3(
        x0, x1, x2,
        rot_ptr, rot_offs,
        i0: tl.constexpr, i1: tl.constexpr, i2: tl.constexpr,
        mask
    ):
        r0 = tl.load(rot_ptr + rot_offs + i0, mask = mask, other = 0.0).to(tl.float32)
        r1 = tl.load(rot_ptr + rot_offs + i1, mask = mask, other = 0.0).to(tl.float32)
        r2 = tl.load(rot_ptr + rot_offs + i2, mask = mask, other = 0.0).to(tl.float32)
        return x0 * r0 + x1 * r1 + x2 * r2

    @triton.jit
    def _apply_rot_3ch(
        x0, x1, x2,
        rot_a, rot_b, rot_offs, mask_rot,
        ROT_MODE: tl.constexpr, INVERSE: tl.constexpr
    ):
        if ROT_MODE == 1:
            cv = tl.load(rot_a + rot_offs, mask = mask_rot, other = 1.0).to(tl.float32)
            sv = tl.load(rot_b + rot_offs, mask = mask_rot, other = 0.0).to(tl.float32)

            y0 = (x0 * cv + x1 * sv) if INVERSE else (x0 * cv - x1 * sv)
            y1 = (-x0 * sv + x1 * cv) if INVERSE else (x0 * sv + x1 * cv)
            return tl.where(mask_rot, y0, x0), tl.where(mask_rot, y1, 0.0), tl.where(mask_rot, x2, 0.0)

        if ROT_MODE == 2:
            if INVERSE:
                y0 = _rot_dot3(x0, x1, x2, rot_a, rot_offs, 0, 1, 2, mask_rot)
                y1 = _rot_dot3(x0, x1, x2, rot_a, rot_offs, 3, 4, 5, mask_rot)
                y2 = _rot_dot3(x0, x1, x2, rot_a, rot_offs, 6, 7, 8, mask_rot)
            else:
                y0 = _rot_dot3(x0, x1, x2, rot_a, rot_offs, 0, 3, 6, mask_rot)
                y1 = _rot_dot3(x0, x1, x2, rot_a, rot_offs, 1, 4, 7, mask_rot)
                y2 = _rot_dot3(x0, x1, x2, rot_a, rot_offs, 2, 5, 8, mask_rot)

            return tl.where(mask_rot, y0, x0), tl.where(mask_rot, y1, 0.0), tl.where(mask_rot, y2, 0.0)

        return x0, x1, x2

    @triton.jit
    def _load_tile_3ch(
        base, stride_s, rows, mask_r,
        offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
        bias, rot_a, rot_b, rot_sn, rot_sp,
        ROT_MODE: tl.constexpr
    ):
        m0 = mask_r[:, None] & mask_c0[None, :]
        m12 = mask_r[:, None] & mask_det[None, :]
        ptrs = base + rows[:, None] * stride_s

        x0 = tl.load(ptrs + offs_c0[None, :], mask = m0,  other = 0.0).to(tl.float32)
        x1 = tl.load(ptrs + offs_c1[None, :], mask = m12, other = 0.0).to(tl.float32)
        x2 = tl.load(ptrs + offs_c2[None, :], mask = m12, other = 0.0).to(tl.float32)

        x0 = tl.where(m0,  x0 + bias, 0.0)
        x1 = tl.where(m12, x1 + bias, 0.0)
        x2 = tl.where(m12, x2 + bias, 0.0)

        if ROT_MODE != 0:
            rot_offs = rows[:, None] * rot_sn + offs_p[None, :] * rot_sp
            x0, x1, x2 = _apply_rot_3ch(x0, x1, x2, rot_a, rot_b, rot_offs, m12, ROT_MODE, False)

        return x0, x1, x2

    @triton.jit
    def _load_vec_3ch(
        base, stride_s, row_idx,
        offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
        bias, rot_a, rot_b, rot_sn, rot_sp,
        ROT_MODE: tl.constexpr
    ):
        row = base + row_idx * stride_s

        x0 = tl.where(mask_c0,  tl.load(row + offs_c0, mask = mask_c0,  other = 0.0).to(tl.float32) + bias, 0.0)
        x1 = tl.where(mask_det, tl.load(row + offs_c1, mask = mask_det, other = 0.0).to(tl.float32) + bias, 0.0)
        x2 = tl.where(mask_det, tl.load(row + offs_c2, mask = mask_det, other = 0.0).to(tl.float32) + bias, 0.0)

        if ROT_MODE != 0:
            rot_offs = row_idx * rot_sn + offs_p * rot_sp
            x0, x1, x2 = _apply_rot_3ch(x0, x1, x2, rot_a, rot_b, rot_offs, mask_det, ROT_MODE, False)

        return x0[None, :], x1[None, :], x2[None, :]

    @triton.jit
    def _combine_3ch(a0, a1, a2, b0, b1, b2, mask_det_2d, cross_sign, USE_DET: tl.constexpr):
        if USE_DET:
            u0 = tl.where(mask_det_2d, cross_sign * (a1 * b2 - a2 * b1), a0 * b0)
            u1 = cross_sign * (a2 * b0 - a0 * b2)
            u2 = cross_sign * (a0 * b1 - a1 * b0)
            return u0, u1, u2

        return a0 * b0, a1 * b1, a2 * b2

    @triton.jit
    def _dot_3ch_t(a0, a1, a2, b0, b1, b2):
        dt = a0.dtype
        return (
            tl.dot(a0, tl.trans(b0.to(dt)), out_dtype = tl.float32, input_precision = "ieee")
            + tl.dot(a1, tl.trans(b1.to(dt)), out_dtype = tl.float32, input_precision = "ieee")
            + tl.dot(a2, tl.trans(b2.to(dt)), out_dtype = tl.float32, input_precision = "ieee")
        )

    @triton.jit
    def _store_tile_3ch_unrot(
        dst, stride_s, g0, g1, g2, scale, rows, mask_r,
        offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
        rot_a, rot_b, rot_sn, rot_sp,
        ROT_MODE: tl.constexpr
    ):
        g0 = g0 * scale
        g1 = g1 * scale
        g2 = g2 * scale

        m0 = mask_r[:, None] & mask_c0[None, :]
        m12 = mask_r[:, None] & mask_det[None, :]

        if ROT_MODE != 0:
            rot_offs = rows[:, None] * rot_sn + offs_p[None, :] * rot_sp
            g0, g1, g2 = _apply_rot_3ch(g0, g1, g2, rot_a, rot_b, rot_offs, m12, ROT_MODE, True)

        out_dt = dst.dtype.element_ty
        ptrs = dst + rows[:, None] * stride_s

        tl.store(ptrs + offs_c0[None, :], g0.to(out_dt), mask = m0)
        tl.store(ptrs + offs_c1[None, :], g1.to(out_dt), mask = m12)
        tl.store(ptrs + offs_c2[None, :], g2.to(out_dt), mask = m12)

    # forward

    @_triton_jit
    def two_simplicial_attn_fwd_kernel(
        Q_ptr, K1_ptr, K2_ptr, V1_ptr, V2_ptr, O_ptr, M_ptr, RotA_ptr, RotB_ptr,
        seq_len, num_heads, kv_heads, head_dim, p_chunks, d_rest,
        w1_l, w1_r, w2_l, w2_r,
        q_sb, q_sn, q_sh,
        k1_sb, k1_sn, k1_sh,
        k2_sb, k2_sn, k2_sh,
        v1_sb, v1_sn, v1_sh,
        v2_sb, v2_sn, v2_sh,
        o_sb, o_sn, o_sh,
        rot_sb, rot_sn, rot_sp,
        sm_scale, k2_bias, v2_bias,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        BLOCK_D: tl.constexpr,
        P_PAD: tl.constexpr,
        USE_DET: tl.constexpr,
        ROT_MODE: tl.constexpr
    ):
        gemm_dt = Q_ptr.dtype.element_ty

        q_start = tl.program_id(0) * BLOCK_Q
        bhq = tl.program_id(1)
        b = bhq // num_heads
        hq = bhq % num_heads
        hkv = hq // (num_heads // kv_heads)

        Q_base  = Q_ptr  + b * q_sb  + hq  * q_sh
        K1_base = K1_ptr + b * k1_sb + hkv * k1_sh
        K2_base = K2_ptr + b * k2_sb + hkv * k2_sh
        V1_base = V1_ptr + b * v1_sb + hkv * v1_sh
        V2_base = V2_ptr + b * v2_sb + hkv * v2_sh
        O_base  = O_ptr  + b * o_sb  + hq  * o_sh
        M_base  = M_ptr  + bhq * seq_len

        RotA_b = RotA_ptr + b * rot_sb
        RotB_b = RotB_ptr + b * rot_sb

        q_offs = q_start + tl.arange(0, BLOCK_Q)
        q_mask = q_offs < seq_len
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        q_mask_sd = q_mask[:, None] & mask_d[None, :]

        # queries

        if USE_DET or ROT_MODE != 0:
            offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det = _make_3ch_indices(p_chunks, d_rest, P_PAD)
            q0, q1, q2 = _load_tile_3ch(
                Q_base, q_sn, q_offs, q_mask,
                offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                0.0, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
            )
        else:
            q_tile = tl.load(Q_base + q_offs[:, None] * q_sn + offs_d[None, :], mask = q_mask_sd, other = 0.0).to(tl.float32)

        # online softmax state

        m_i = tl.full((BLOCK_Q,), NEG_INF, dtype = tl.float32)
        l_i = tl.zeros((BLOCK_Q,), dtype = tl.float32)
        acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype = tl.float32)

        scale_log2 = sm_scale * LOG2E
        q_end = tl.minimum(seq_len, q_start + BLOCK_Q)
        kv1_lo = tl.maximum(0, q_start - w1_l)
        kv1_hi = tl.minimum(seq_len, (q_end - 1) + w1_r + 1)

        for kv1_idx in range(kv1_lo, kv1_hi):
            q_act_lo = tl.maximum(q_start, kv1_idx - w1_r)
            q_act_hi = tl.minimum(q_end - 1, kv1_idx + w1_l)

            if USE_DET or ROT_MODE != 0:
                k1_0, k1_1, k1_2 = _load_vec_3ch(
                    K1_base, k1_sn, kv1_idx,
                    offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                    0.0, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
                )
                u0, u1, u2 = _combine_3ch(q0, q1, q2, k1_0, k1_1, k1_2, mask_det[None, :], 1.0, USE_DET)
                u0, u1, u2 = u0.to(gemm_dt), u1.to(gemm_dt), u2.to(gemm_dt)
            else:
                k1_vec = tl.load(K1_base + kv1_idx * k1_sn + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
                qk1 = (q_tile * k1_vec[None, :]).to(gemm_dt)

            v1_vec = tl.load(V1_base + kv1_idx * v1_sn + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
            kv1_ok = q_mask & (kv1_idx >= q_offs - w1_l) & (kv1_idx <= q_offs + w1_r)

            kv2_lo = tl.maximum(0, q_act_lo - w2_l)
            kv2_hi = tl.minimum(seq_len, q_act_hi + w2_r + 1)

            for kv2_start in range(kv2_lo, kv2_hi, BLOCK_KV):
                kv2_offs = kv2_start + tl.arange(0, BLOCK_KV)
                kv2_mask = kv2_offs < seq_len
                kv2_mask_sd = kv2_mask[:, None] & mask_d[None, :]

                if USE_DET or ROT_MODE != 0:
                    k2_0, k2_1, k2_2 = _load_tile_3ch(
                        K2_base, k2_sn, kv2_offs, kv2_mask,
                        offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                        k2_bias, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
                    )
                    qk = _dot_3ch_t(u0, u1, u2, k2_0, k2_1, k2_2)
                else:
                    k2_raw = tl.load(K2_base + kv2_offs[:, None] * k2_sn + offs_d[None, :], mask = kv2_mask_sd, other = 0.0).to(tl.float32)
                    k2_tile = tl.where(kv2_mask_sd, k2_raw + k2_bias, 0.0)
                    qk = tl.dot(qk1, tl.trans(k2_tile.to(gemm_dt)), out_dtype = tl.float32, input_precision = "ieee")

                # online softmax merge

                kv2_ok = kv2_mask[None, :] & (kv2_offs[None, :] >= q_offs[:, None] - w2_l) & (kv2_offs[None, :] <= q_offs[:, None] + w2_r)
                valid = kv1_ok[:, None] & kv2_ok
                qk = tl.where(valid, qk * scale_log2, NEG_INF)

                m_ij = tl.maximum(m_i, tl.max(qk, axis = 1))
                m_safe = tl.where(m_ij == NEG_INF, 0.0, m_ij)
                p = tl.where(valid, tl.exp2(tl.where(valid, qk - m_safe[:, None], NEG_INF)), 0.0)
                alpha = tl.where(m_i == NEG_INF, 0.0, tl.exp2(tl.where(m_i == NEG_INF, NEG_INF, m_i - m_safe)))

                l_i = l_i * alpha + tl.sum(p, axis = 1)
                acc = acc * alpha[:, None]

                v2_raw = tl.load(V2_base + kv2_offs[:, None] * v2_sn + offs_d[None, :], mask = kv2_mask_sd, other = 0.0).to(tl.float32)
                v2_tile = tl.where(kv2_mask_sd, v2_raw + v2_bias, 0.0)
                v12 = (v1_vec[None, :] * v2_tile).to(gemm_dt)

                acc += tl.dot(p.to(gemm_dt), v12, out_dtype = tl.float32, input_precision = "ieee")
                m_i = m_ij

        # store output and logsumexp

        inv_l = tl.where(l_i > 0.0, 1.0 / tl.where(l_i > 0.0, l_i, 1.0), 0.0)
        out = tl.where(q_mask_sd, acc * inv_l[:, None], 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log2(tl.where(l_i > 0.0, l_i, 1.0)), NEG_INF)

        tl.store(O_base + q_offs[:, None] * o_sn + offs_d[None, :], out.to(O_ptr.dtype.element_ty), mask = q_mask_sd)
        tl.store(M_base + q_offs, lse, mask = q_mask)

    # backward delta

    @_triton_jit
    def backward_preprocess_do_o_dot(
        O_ptr, DO_ptr, D_ptr,
        o_sb, o_sn, o_sh,
        do_sb, do_sn, do_sh,
        num_heads, seq_len, head_dim,
        BLOCK: tl.constexpr,
        BLOCK_D: tl.constexpr
    ):
        bhq = tl.program_id(1)
        b = bhq // num_heads
        h = bhq % num_heads

        offs_m = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_len
        mask = mask_m[:, None] & (offs_d[None, :] < head_dim)

        o  = tl.load(O_ptr  + b * o_sb  + h * o_sh  + offs_m[:, None] * o_sn  + offs_d[None, :], mask = mask, other = 0.0).to(tl.float32)
        do = tl.load(DO_ptr + b * do_sb + h * do_sh + offs_m[:, None] * do_sn + offs_d[None, :], mask = mask, other = 0.0).to(tl.float32)

        tl.store(D_ptr + bhq * seq_len + offs_m, tl.sum(o * do, axis = 1), mask = mask_m)

    # backward dq

    @_triton_jit
    def two_simplicial_attn_bwd_dq_kernel(
        Q_ptr, K1_ptr, K2_ptr, V1_ptr, V2_ptr, DO_ptr, M_ptr, D_ptr, DQ_ptr, RotA_ptr, RotB_ptr,
        seq_len, num_heads, kv_heads, head_dim, p_chunks, d_rest,
        w1_l, w1_r, w2_l, w2_r,
        q_sb, q_sn, q_sh,
        k1_sb, k1_sn, k1_sh,
        k2_sb, k2_sn, k2_sh,
        v1_sb, v1_sn, v1_sh,
        v2_sb, v2_sn, v2_sh,
        do_sb, do_sn, do_sh,
        dq_sb, dq_sn, dq_sh,
        rot_sb, rot_sn, rot_sp,
        sm_scale, k2_bias, v2_bias,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        BLOCK_D: tl.constexpr,
        P_PAD: tl.constexpr,
        USE_DET: tl.constexpr,
        ROT_MODE: tl.constexpr
    ):
        gemm_dt = Q_ptr.dtype.element_ty

        q_start = tl.program_id(0) * BLOCK_Q
        bhq = tl.program_id(1)
        b = bhq // num_heads
        hq = bhq % num_heads
        hkv = hq // (num_heads // kv_heads)

        Q_base  = Q_ptr  + b * q_sb  + hq  * q_sh
        K1_base = K1_ptr + b * k1_sb + hkv * k1_sh
        K2_base = K2_ptr + b * k2_sb + hkv * k2_sh
        V1_base = V1_ptr + b * v1_sb + hkv * v1_sh
        V2_base = V2_ptr + b * v2_sb + hkv * v2_sh
        DO_base = DO_ptr + b * do_sb + hq  * do_sh
        DQ_base = DQ_ptr + b * dq_sb + hq  * dq_sh

        RotA_b = RotA_ptr + b * rot_sb
        RotB_b = RotB_ptr + b * rot_sb

        q_offs = q_start + tl.arange(0, BLOCK_Q)
        q_mask = q_offs < seq_len
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        q_mask_sd = q_mask[:, None] & mask_d[None, :]

        do_tile = tl.load(DO_base + q_offs[:, None] * do_sn + offs_d[None, :], mask = q_mask_sd, other = 0.0).to(tl.float32)
        m_vec = tl.load(M_ptr + bhq * seq_len + q_offs, mask = q_mask, other = 0.0).to(tl.float32)
        d_vec = tl.load(D_ptr + bhq * seq_len + q_offs, mask = q_mask, other = 0.0).to(tl.float32)

        if USE_DET or ROT_MODE != 0:
            offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det = _make_3ch_indices(p_chunks, d_rest, P_PAD)
            q0, q1, q2 = _load_tile_3ch(
                Q_base, q_sn, q_offs, q_mask,
                offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                0.0, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
            )
            dq0 = tl.zeros((BLOCK_Q, P_PAD), dtype = tl.float32)
            dq1 = tl.zeros((BLOCK_Q, P_PAD), dtype = tl.float32)
            dq2 = tl.zeros((BLOCK_Q, P_PAD), dtype = tl.float32)
        else:
            q_tile = tl.load(Q_base + q_offs[:, None] * q_sn + offs_d[None, :], mask = q_mask_sd, other = 0.0).to(tl.float32)
            dq = tl.zeros((BLOCK_Q, BLOCK_D), dtype = tl.float32)

        scale_log2 = sm_scale * LOG2E
        q_end = tl.minimum(seq_len, q_start + BLOCK_Q)
        kv1_lo = tl.maximum(0, q_start - w1_l)
        kv1_hi = tl.minimum(seq_len, (q_end - 1) + w1_r + 1)

        for kv1_idx in range(kv1_lo, kv1_hi):
            q_act_lo = tl.maximum(q_start, kv1_idx - w1_r)
            q_act_hi = tl.minimum(q_end - 1, kv1_idx + w1_l)

            if USE_DET or ROT_MODE != 0:
                k1_0, k1_1, k1_2 = _load_vec_3ch(
                    K1_base, k1_sn, kv1_idx,
                    offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                    0.0, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
                )
                u0, u1, u2 = _combine_3ch(q0, q1, q2, k1_0, k1_1, k1_2, mask_det[None, :], 1.0, USE_DET)
                u0, u1, u2 = u0.to(gemm_dt), u1.to(gemm_dt), u2.to(gemm_dt)
            else:
                k1_vec = tl.load(K1_base + kv1_idx * k1_sn + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
                qk1 = (q_tile * k1_vec[None, :]).to(gemm_dt)

            v1_vec = tl.load(V1_base + kv1_idx * v1_sn + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
            do_v1 = (do_tile * v1_vec[None, :]).to(gemm_dt)
            kv1_ok = q_mask & (kv1_idx >= q_offs - w1_l) & (kv1_idx <= q_offs + w1_r)

            kv2_lo = tl.maximum(0, q_act_lo - w2_l)
            kv2_hi = tl.minimum(seq_len, q_act_hi + w2_r + 1)

            for kv2_start in range(kv2_lo, kv2_hi, BLOCK_KV):
                kv2_offs = kv2_start + tl.arange(0, BLOCK_KV)
                kv2_mask = kv2_offs < seq_len
                kv2_mask_sd = kv2_mask[:, None] & mask_d[None, :]

                if USE_DET or ROT_MODE != 0:
                    k2_0, k2_1, k2_2 = _load_tile_3ch(
                        K2_base, k2_sn, kv2_offs, kv2_mask,
                        offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                        k2_bias, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
                    )
                    qk = _dot_3ch_t(u0, u1, u2, k2_0, k2_1, k2_2)
                else:
                    k2_raw = tl.load(K2_base + kv2_offs[:, None] * k2_sn + offs_d[None, :], mask = kv2_mask_sd, other = 0.0).to(tl.float32)
                    k2_tile = tl.where(kv2_mask_sd, k2_raw + k2_bias, 0.0)
                    qk = tl.dot(qk1, tl.trans(k2_tile.to(gemm_dt)), out_dtype = tl.float32, input_precision = "ieee")

                v2_raw = tl.load(V2_base + kv2_offs[:, None] * v2_sn + offs_d[None, :], mask = kv2_mask_sd, other = 0.0).to(tl.float32)
                v2_tile = tl.where(kv2_mask_sd, v2_raw + v2_bias, 0.0)
                dp = tl.dot(do_v1, tl.trans(v2_tile.to(gemm_dt)), out_dtype = tl.float32, input_precision = "ieee")

                kv2_ok = kv2_mask[None, :] & (kv2_offs[None, :] >= q_offs[:, None] - w2_l) & (kv2_offs[None, :] <= q_offs[:, None] + w2_r)
                valid = kv1_ok[:, None] & kv2_ok

                p = tl.where(valid, tl.exp2(tl.where(valid, qk * scale_log2 - m_vec[:, None], NEG_INF)), 0.0)
                ds = tl.where(valid, p * (dp - d_vec[:, None]), 0.0).to(gemm_dt)

                if USE_DET or ROT_MODE != 0:
                    # k1 x k2 = -(k2 x k1)
                    w0, w1, w2 = _combine_3ch(k2_0, k2_1, k2_2, k1_0, k1_1, k1_2, mask_det[None, :], -1.0, USE_DET)
                    dq0 += tl.dot(ds, w0.to(gemm_dt), out_dtype = tl.float32, input_precision = "ieee")
                    dq1 += tl.dot(ds, w1.to(gemm_dt), out_dtype = tl.float32, input_precision = "ieee")
                    dq2 += tl.dot(ds, w2.to(gemm_dt), out_dtype = tl.float32, input_precision = "ieee")
                else:
                    k1k2 = (k1_vec[None, :] * k2_tile).to(gemm_dt)
                    dq += tl.dot(ds, k1k2, out_dtype = tl.float32, input_precision = "ieee")

        if USE_DET or ROT_MODE != 0:
            _store_tile_3ch_unrot(
                DQ_base, dq_sn, dq0, dq1, dq2, sm_scale, q_offs, q_mask,
                offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
            )
        else:
            tl.store(DQ_base + q_offs[:, None] * dq_sn + offs_d[None, :], (dq * sm_scale).to(DQ_ptr.dtype.element_ty), mask = q_mask_sd)

    # backward dkv (dk1/dv1 with kp_sign = +1, dk2/dv2 with kp_sign = -1)

    @_triton_jit
    def two_simplicial_attn_bwd_dkv_kernel(
        Q_ptr, K_own_ptr, K_oth_ptr, V_own_ptr, V_oth_ptr, DO_ptr, M_ptr, D_ptr,
        DK_own_ptr, DV_own_ptr, RotA_ptr, RotB_ptr,
        seq_len, num_heads, kv_heads, head_dim, p_chunks, d_rest,
        w_own_l, w_own_r, w_oth_l, w_oth_r,
        q_sb, q_sn, q_sh,
        ko_sb, ko_sn, ko_sh,
        kt_sb, kt_sn, kt_sh,
        vo_sb, vo_sn, vo_sh,
        vt_sb, vt_sn, vt_sh,
        do_sb, do_sn, do_sh,
        dko_sb, dko_sn, dko_sh,
        dvo_sb, dvo_sn, dvo_sh,
        rot_sb, rot_sn, rot_sp,
        sm_scale, own_k_bias, oth_k_bias, own_v_bias, oth_v_bias, kp_sign,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        BLOCK_D: tl.constexpr,
        P_PAD: tl.constexpr,
        USE_DET: tl.constexpr,
        ROT_MODE: tl.constexpr
    ):
        gemm_dt = Q_ptr.dtype.element_ty

        kv_start = tl.program_id(0) * BLOCK_KV
        bhkv = tl.program_id(1)
        b = bhkv // kv_heads
        hkv = bhkv % kv_heads
        group_size = num_heads // kv_heads

        K_own_b  = K_own_ptr  + b * ko_sb  + hkv * ko_sh
        K_oth_b  = K_oth_ptr  + b * kt_sb  + hkv * kt_sh
        V_own_b  = V_own_ptr  + b * vo_sb  + hkv * vo_sh
        V_oth_b  = V_oth_ptr  + b * vt_sb  + hkv * vt_sh
        DK_own_b = DK_own_ptr + b * dko_sb + hkv * dko_sh
        DV_own_b = DV_own_ptr + b * dvo_sb + hkv * dvo_sh

        RotA_b = RotA_ptr + b * rot_sb
        RotB_b = RotB_ptr + b * rot_sb

        kv_offs = kv_start + tl.arange(0, BLOCK_KV)
        kv_mask = kv_offs < seq_len
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        kv_mask_sd = kv_mask[:, None] & mask_d[None, :]

        v_own_raw = tl.load(V_own_b + kv_offs[:, None] * vo_sn + offs_d[None, :], mask = kv_mask_sd, other = 0.0).to(tl.float32)
        v_own_tile = tl.where(kv_mask_sd, v_own_raw + own_v_bias, 0.0)
        dv = tl.zeros((BLOCK_KV, BLOCK_D), dtype = tl.float32)

        if USE_DET or ROT_MODE != 0:
            offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det = _make_3ch_indices(p_chunks, d_rest, P_PAD)
            ko0, ko1, ko2 = _load_tile_3ch(
                K_own_b, ko_sn, kv_offs, kv_mask,
                offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                own_k_bias, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
            )
            dk0 = tl.zeros((BLOCK_KV, P_PAD), dtype = tl.float32)
            dk1 = tl.zeros((BLOCK_KV, P_PAD), dtype = tl.float32)
            dk2 = tl.zeros((BLOCK_KV, P_PAD), dtype = tl.float32)
        else:
            k_own_raw = tl.load(K_own_b + kv_offs[:, None] * ko_sn + offs_d[None, :], mask = kv_mask_sd, other = 0.0).to(tl.float32)
            k_own_tile = tl.where(kv_mask_sd, k_own_raw + own_k_bias, 0.0)
            dk = tl.zeros((BLOCK_KV, BLOCK_D), dtype = tl.float32)

        scale_log2 = sm_scale * LOG2E
        kv_end = tl.minimum(seq_len, kv_start + BLOCK_KV)
        k_oth_lo = tl.maximum(0, kv_start - w_own_r - w_oth_l)
        k_oth_hi = tl.minimum(seq_len, (kv_end - 1) + w_own_l + w_oth_r + 1)

        for k_oth_idx in range(k_oth_lo, k_oth_hi):
            q_lo = tl.maximum(0, tl.maximum(kv_start - w_own_r, k_oth_idx - w_oth_r))
            q_hi = tl.minimum(seq_len, tl.minimum((kv_end - 1) + w_own_l, k_oth_idx + w_oth_l) + 1)

            if USE_DET or ROT_MODE != 0:
                kt0, kt1, kt2 = _load_vec_3ch(
                    K_oth_b, kt_sn, k_oth_idx,
                    offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                    oth_k_bias, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
                )
                kp0, kp1, kp2 = _combine_3ch(ko0, ko1, ko2, kt0, kt1, kt2, mask_det[None, :], kp_sign, USE_DET)
                kp0, kp1, kp2 = kp0.to(gemm_dt), kp1.to(gemm_dt), kp2.to(gemm_dt)
            else:
                k_oth_raw = tl.load(K_oth_b + k_oth_idx * kt_sn + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
                k_oth_vec = tl.where(mask_d, k_oth_raw + oth_k_bias, 0.0)
                k_prod = (k_own_tile * k_oth_vec[None, :]).to(gemm_dt)

            v_oth_raw = tl.load(V_oth_b + k_oth_idx * vt_sn + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
            v_oth_vec = tl.where(mask_d, v_oth_raw + oth_v_bias, 0.0)
            v_prod = (v_own_tile * v_oth_vec[None, :]).to(gemm_dt)

            for g in range(0, group_size):
                hq = hkv * group_size + g
                bhq = b * num_heads + hq

                Q_base  = Q_ptr  + b * q_sb  + hq * q_sh
                DO_base = DO_ptr + b * do_sb + hq * do_sh

                for q_start in range(q_lo, q_hi, BLOCK_Q):
                    q_offs = q_start + tl.arange(0, BLOCK_Q)
                    q_mask = q_offs < seq_len
                    q_mask_sd = q_mask[:, None] & mask_d[None, :]

                    m_vec = tl.load(M_ptr + bhq * seq_len + q_offs, mask = q_mask, other = 0.0).to(tl.float32)
                    d_vec = tl.load(D_ptr + bhq * seq_len + q_offs, mask = q_mask, other = 0.0).to(tl.float32)
                    do_tile = tl.load(DO_base + q_offs[:, None] * do_sn + offs_d[None, :], mask = q_mask_sd, other = 0.0).to(tl.float32)

                    if USE_DET or ROT_MODE != 0:
                        q0, q1, q2 = _load_tile_3ch(
                            Q_base, q_sn, q_offs, q_mask,
                            offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                            0.0, RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
                        )
                        sT = _dot_3ch_t(kp0, kp1, kp2, q0, q1, q2)
                    else:
                        q_tile = tl.load(Q_base + q_offs[:, None] * q_sn + offs_d[None, :], mask = q_mask_sd, other = 0.0).to(tl.float32)
                        sT = tl.dot(k_prod, tl.trans(q_tile.to(gemm_dt)), out_dtype = tl.float32, input_precision = "ieee")

                    dpT = tl.dot(v_prod, tl.trans(do_tile.to(gemm_dt)), out_dtype = tl.float32, input_precision = "ieee")

                    own_ok = kv_mask[:, None] & (kv_offs[:, None] >= q_offs[None, :] - w_own_l) & (kv_offs[:, None] <= q_offs[None, :] + w_own_r)
                    oth_ok = q_mask[None, :] & (k_oth_idx >= q_offs[None, :] - w_oth_l) & (k_oth_idx <= q_offs[None, :] + w_oth_r)
                    valid = own_ok & oth_ok

                    pT = tl.where(valid, tl.exp2(tl.where(valid, sT * scale_log2 - m_vec[None, :], NEG_INF)), 0.0)
                    dsT = tl.where(valid, pT * (dpT - d_vec[None, :]), 0.0).to(gemm_dt)

                    do_v_oth = (do_tile * v_oth_vec[None, :]).to(gemm_dt)
                    dv += tl.dot(pT.to(gemm_dt), do_v_oth, out_dtype = tl.float32, input_precision = "ieee")

                    if USE_DET or ROT_MODE != 0:
                        # dk1 uses k2 x q = -(q x k2); dk2 uses q x k1
                        qm0, qm1, qm2 = _combine_3ch(q0, q1, q2, kt0, kt1, kt2, mask_det[None, :], -kp_sign, USE_DET)
                        dk0 += tl.dot(dsT, qm0.to(gemm_dt), out_dtype = tl.float32, input_precision = "ieee")
                        dk1 += tl.dot(dsT, qm1.to(gemm_dt), out_dtype = tl.float32, input_precision = "ieee")
                        dk2 += tl.dot(dsT, qm2.to(gemm_dt), out_dtype = tl.float32, input_precision = "ieee")
                    else:
                        q_k_oth = (q_tile * k_oth_vec[None, :]).to(gemm_dt)
                        dk += tl.dot(dsT, q_k_oth, out_dtype = tl.float32, input_precision = "ieee")

        # store dv and dk

        tl.store(DV_own_b + kv_offs[:, None] * dvo_sn + offs_d[None, :], dv.to(DV_own_ptr.dtype.element_ty), mask = kv_mask_sd)

        if USE_DET or ROT_MODE != 0:
            _store_tile_3ch_unrot(
                DK_own_b, dko_sn, dk0, dk1, dk2, sm_scale, kv_offs, kv_mask,
                offs_p, offs_c0, offs_c1, offs_c2, mask_c0, mask_det,
                RotA_b, RotB_b, rot_sn, rot_sp, ROT_MODE
            )
        else:
            tl.store(DK_own_b + kv_offs[:, None] * dko_sn + offs_d[None, :], (dk * sm_scale).to(DK_own_ptr.dtype.element_ty), mask = kv_mask_sd)

# autograd

class SlidingTwoSimplicialAttention(Function):
    @staticmethod
    def forward(
        ctx,
        q, k1, k2, v1, v2,
        rot_a, rot_b, rot_mode, rot_strides,
        w1_bounds, w2_bounds,
        scale, use_determinant, k2_bias, v2_bias, head_first_dim
    ):
        assert TRITON_AVAILABLE, 'triton is required'

        q, k1, k2, v1, v2 = tuple(ensure_last_dim_contiguous(t) for t in (q, k1, k2, v1, v2))
        batch, heads, kv_heads, seq_len, dim = unpack_qkv_shape(q, k1, head_first_dim)

        out = torch.empty_like(q)
        m = torch.empty((batch, heads, seq_len), device = q.device, dtype = torch.float32)

        if seq_len == 0:
            ctx.save_for_backward(q, k1, k2, v1, v2, out, m, rot_a, rot_b)
            ctx.meta = (rot_mode, rot_strides, w1_bounds, w2_bounds, scale, use_determinant, k2_bias, v2_bias, head_first_dim)
            return out

        p_chunks, d_rest = dim // 3, dim % 3
        block_d = max(next_power_of_2(dim), 16)
        p_pad = max(next_power_of_2(p_chunks + d_rest), 16)
        use_3ch = use_determinant or rot_mode != ROT_NONE
        block_q, block_kv, num_warps, num_stages = select_triton_blocks(dim, q.dtype, use_3ch)

        grid = (ceil_div(seq_len, block_q), batch * heads)

        two_simplicial_attn_fwd_kernel[grid](
            q, k1, k2, v1, v2, out, m, rot_a, rot_b,
            seq_len, heads, kv_heads, dim, p_chunks, d_rest,
            *w1_bounds, *w2_bounds,
            *strides_bsh(q, head_first_dim),
            *strides_bsh(k1, head_first_dim),
            *strides_bsh(k2, head_first_dim),
            *strides_bsh(v1, head_first_dim),
            *strides_bsh(v2, head_first_dim),
            *strides_bsh(out, head_first_dim),
            *rot_strides,
            scale, k2_bias, v2_bias,
            BLOCK_Q = block_q,
            BLOCK_KV = block_kv,
            BLOCK_D = block_d,
            P_PAD = p_pad,
            USE_DET = use_determinant,
            ROT_MODE = rot_mode,
            num_warps = num_warps,
            num_stages = num_stages
        )

        ctx.save_for_backward(q, k1, k2, v1, v2, out, m, rot_a, rot_b)
        ctx.meta = (rot_mode, rot_strides, w1_bounds, w2_bounds, scale, use_determinant, k2_bias, v2_bias, head_first_dim)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k1, k2, v1, v2, out, m, rot_a, rot_b = ctx.saved_tensors
        rot_mode, rot_strides, w1_bounds, w2_bounds, scale, use_determinant, k2_bias, v2_bias, head_first_dim = ctx.meta
        need_q, need_k1, need_k2, need_v1, need_v2 = ctx.needs_input_grad[:5]

        batch, heads, kv_heads, seq_len, dim = unpack_qkv_shape(q, k1, head_first_dim)

        if seq_len == 0 or not any((need_q, need_k1, need_k2, need_v1, need_v2)):
            grads = tuple(torch.empty_like(t) if n else None for t, n in zip((q, k1, k2, v1, v2), (need_q, need_k1, need_k2, need_v1, need_v2)))
            return (*grads, *((None,) * 11))

        dout = ensure_last_dim_contiguous(dout.to(q.dtype))

        p_chunks, d_rest = dim // 3, dim % 3
        block_d = max(next_power_of_2(dim), 16)
        p_pad = max(next_power_of_2(p_chunks + d_rest), 16)
        use_3ch = use_determinant or rot_mode != ROT_NONE
        block_q, block_kv, num_warps, num_stages = select_triton_blocks(dim, q.dtype, use_3ch, is_bwd = True)

        q_st, k1_st, k2_st, v1_st, v2_st, o_st, do_st = (strides_bsh(t, head_first_dim) for t in (q, k1, k2, v1, v2, out, dout))

        kernel_kw = dict(
            BLOCK_Q = block_q,
            BLOCK_KV = block_kv,
            BLOCK_D = block_d,
            P_PAD = p_pad,
            USE_DET = use_determinant,
            ROT_MODE = rot_mode,
            num_warps = num_warps,
            num_stages = num_stages
        )

        # delta preprocess

        delta = torch.empty_like(m)
        backward_preprocess_do_o_dot[(ceil_div(seq_len, 64), batch * heads)](
            out, dout, delta,
            *o_st, *do_st,
            heads, seq_len, dim,
            BLOCK = 64,
            BLOCK_D = block_d
        )

        dq = dk1 = dk2 = dv1 = dv2 = None

        # dq

        if need_q:
            dq = torch.empty_like(q)
            two_simplicial_attn_bwd_dq_kernel[(ceil_div(seq_len, block_q), batch * heads)](
                q, k1, k2, v1, v2, dout, m, delta, dq, rot_a, rot_b,
                seq_len, heads, kv_heads, dim, p_chunks, d_rest,
                *w1_bounds, *w2_bounds,
                *q_st, *k1_st, *k2_st, *v1_st, *v2_st, *do_st, *strides_bsh(dq, head_first_dim),
                *rot_strides,
                scale, k2_bias, v2_bias,
                **kernel_kw
            )

        # dk / dv

        kv_grid = (ceil_div(seq_len, block_kv), batch * kv_heads)

        def run_dkv(k_own, k_oth, v_own, v_oth, ko_st, kt_st, vo_st, vt_st, win, is_kv2, need_k, need_v):
            dk_buf = torch.empty_like(k_own)
            dv_buf = torch.empty_like(v_own)

            two_simplicial_attn_bwd_dkv_kernel[kv_grid](
                q, k_own, k_oth, v_own, v_oth, dout, m, delta, dk_buf, dv_buf, rot_a, rot_b,
                seq_len, heads, kv_heads, dim, p_chunks, d_rest,
                *win,
                *q_st, *ko_st, *kt_st, *vo_st, *vt_st, *do_st,
                *strides_bsh(dk_buf, head_first_dim),
                *strides_bsh(dv_buf, head_first_dim),
                *rot_strides,
                scale,
                k2_bias if is_kv2 else 0.0,
                0.0 if is_kv2 else k2_bias,
                v2_bias if is_kv2 else 0.0,
                0.0 if is_kv2 else v2_bias,
                -1.0 if is_kv2 else 1.0,
                **kernel_kw
            )

            return (dk_buf if need_k else None), (dv_buf if need_v else None)

        if need_k1 or need_v1:
            dk1, dv1 = run_dkv(k1, k2, v1, v2, k1_st, k2_st, v1_st, v2_st, (*w1_bounds, *w2_bounds), False, need_k1, need_v1)

        if need_k2 or need_v2:
            dk2, dv2 = run_dkv(k2, k1, v2, v1, k2_st, k1_st, v2_st, v1_st, (*w2_bounds, *w1_bounds), True, need_k2, need_v2)

        return dq, dk1, dk2, dv1, dv2, *((None,) * 11)

# public api

def sliding_two_simplicial_attn(
    q: Tensor,
    keys: Tuple[Tensor, Tensor],
    values: Tuple[Tensor, Tensor],
    w1: Optional[Union[int, Tuple[int, int]]] = 512,
    w2: Optional[Union[int, Tuple[int, int]]] = 32,
    causal: bool = True,
    use_signed_determinant: bool = False,
    rotary_emb: Optional[Union[Tensor, Tuple[Tensor, Tensor]]] = None,
    scale: Optional[float] = None,
    k2_bias: float = 0.,
    v2_bias: float = 0.,
    head_first_dim: bool = False,
    pad_to_multiple_of: Optional[int] = None
) -> Tensor:
    assert TRITON_AVAILABLE, 'triton is required for CUDA sliding_two_simplicial_attn'
    assert all(t.is_cuda for t in (q, *keys, *values)), 'all inputs must be on CUDA device'
    assert q.dtype in (torch.float16, torch.bfloat16, torch.float32), f'unsupported dtype {q.dtype}'

    (
        q, k1, k2, v1, v2,
        rot_a, rot_b, rot_mode, rot_strides,
        w1_bounds, w2_bounds,
        scale, k2_bias, v2_bias
    ) = prepare_simplicial_inputs(
        q, keys, values,
        w1 = w1,
        w2 = w2,
        causal = causal,
        rotary_emb = rotary_emb,
        scale = scale,
        k2_bias = k2_bias,
        v2_bias = v2_bias,
        head_first_dim = head_first_dim
    )

    return SlidingTwoSimplicialAttention.apply(
        q, k1, k2, v1, v2,
        rot_a, rot_b, rot_mode, rot_strides,
        w1_bounds, w2_bounds,
        scale, bool(use_signed_determinant), k2_bias, v2_bias, bool(head_first_dim)
    )

class SlidingWindowTwoSimplicialMHA(_SlidingWindowTwoSimplicialMHA):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, attend_fn = sliding_two_simplicial_attn, **kwargs)
