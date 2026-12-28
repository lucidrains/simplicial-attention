from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import threading

import torch
from torch import Tensor
from torch.autograd import Function

from simplicial_attention.kernel_utils import (
    ROT_NONE,
    ceil_div,
    extract_bhn_strides,
    prepare_simplicial_inputs,
    round_up_multiple,
    unpack_qkv_shape
)
from simplicial_attention.simplicial_attention import divisible_by, exists
from simplicial_attention.simplicial_mha import SlidingWindowTwoSimplicialMHA

# native apple silicon (metal / mps) 2-simplicial attention with single-GEMM signed determinant and SO(3) rotary

# constants

DTYPE_TO_MSL = {
    torch.float16:  ('half', 2),
    torch.bfloat16: ('bfloat', 2),
    torch.float32:  ('float', 4),
}

MAX_DIM = 256
MAX_SRAM_BYTES = 16384

_COMPILE_LOCK = threading.Lock()
_MPS_BF16_MMA_SUPPORTED: bool | None = None

# helpers

def msl_bool(flag: bool) -> str:
    return 'true' if flag else 'false'

def strides_u4(t: Tensor, head_first_dim: bool) -> tuple[int, int, int, int]:
    return (*extract_bhn_strides(t, head_first_dim), 0)

def is_mps_simplicial_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def _supports_mps_bfloat16_mma() -> bool:
    global _MPS_BF16_MMA_SUPPORTED

    if exists(_MPS_BF16_MMA_SUPPORTED):
        return _MPS_BF16_MMA_SUPPORTED

    with _COMPILE_LOCK:
        if exists(_MPS_BF16_MMA_SUPPORTED):
            return _MPS_BF16_MMA_SUPPORTED

        try:
            torch.mps.compile_shader(
                '#include <metal_stdlib>\n'
                '#include <metal_simdgroup_matrix>\n'
                'using namespace metal;\n'
                'kernel void _bf16_probe(device bfloat* p [[buffer(0)]]) {\n'
                '    simdgroup_matrix<bfloat, 8, 8> a = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.0f));\n'
                '    simdgroup_matrix<float, 8, 8> c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n'
                '    simdgroup_multiply_accumulate(c, a, a, c);\n'
                '    if (c.thread_elements()[0] < -1.0f) p[0] = bfloat(0.0f);\n'
                '}\n'
            )
            _MPS_BF16_MMA_SUPPORTED = True
        except Exception:
            _MPS_BF16_MMA_SUPPORTED = False

    return _MPS_BF16_MMA_SUPPORTED

def is_supported_mps_dtype(dtype: torch.dtype) -> bool:
    return dtype in DTYPE_TO_MSL and (dtype != torch.bfloat16 or _supports_mps_bfloat16_mma())

def can_use_mps_simplicial(q: Tensor, k1: Tensor, k2: Tensor, v1: Tensor, v2: Tensor) -> bool:
    return (
        is_mps_simplicial_available()
        and all(t.device.type == 'mps' and t.dtype == q.dtype and t.ndim == 4 for t in (q, k1, k2, v1, v2))
        and is_supported_mps_dtype(q.dtype)
        and 0 < q.shape[-1] <= MAX_DIM
    )

def ensure_aligned(t: Tensor) -> Tensor:
    vec_align = 4 if divisible_by(t.shape[-1], 8) else 1

    if (
        t.stride(-1) == 1
        and divisible_by(t.data_ptr(), 16)
        and (vec_align == 1 or all(divisible_by(s, vec_align) for s in t.stride()[:-1]))
    ):
        return t

    t = t.contiguous()
    return t if divisible_by(t.data_ptr(), 16) else t.clone()

# compile specs & tile selection

@dataclass(frozen = True)
class TileSpec:
    num_simds: int
    block_inner: int
    alias_sram: bool

    @property
    def threads(self) -> int:
        return self.num_simds * 32

    @property
    def block_outer(self) -> int:
        return self.num_simds * 8

@dataclass(frozen = True)
class SimplicialMPSSpec:
    dtype: torch.dtype
    dim: int
    use_determinant: bool

@dataclass(frozen = True)
class SimplicialMPSKernels:
    lib: object
    fwd: TileSpec
    dq: TileSpec
    dkv: TileSpec

def select_simplicial_tiles(dim_pad: int, elem_bytes: int) -> tuple[TileSpec, TileSpec, TileSpec]:
    assert dim_pad <= MAX_DIM, f'head_dim <= {MAX_DIM} required, got {dim_pad}'

    bank_pad = 8 if elem_bytes == 2 else 4
    row_bytes = (dim_pad + bank_pad) * elem_bytes
    vec_bytes = 2 * dim_pad * 4

    def make_tile(nsg: int, bi: int, extra: int = 0) -> TileSpec:
        sep = (nsg * 8 + 2 * bi) * row_bytes + nsg * 8 * (bi + 4) * elem_bytes + vec_bytes + extra
        return TileSpec(nsg, bi, sep > MAX_SRAM_BYTES)

    if dim_pad <= 64:
        cfg = ((4, 16), (4, 16), (4, 16)) if elem_bytes == 2 else ((4, 16), (2, 16), (2, 16))
    elif dim_pad <= 128:
        cfg = ((4, 16), (2, 16), (2, 16)) if elem_bytes == 2 else ((2, 8), (2, 8), (2, 8))
    else:
        cfg = ((2, 8), (2, 8), (2, 8)) if elem_bytes == 2 else ((1, 8), (1, 8), (1, 8))

    (fn, fbi), (qn, qbi), (kn, kbi) = cfg
    return make_tile(fn, fbi), make_tile(qn, qbi), make_tile(kn, kbi, 2 * kbi * 4)

def tile_defs_msl(prefix: str, tile: TileSpec) -> str:
    return (
        f'constant constexpr uint {prefix}_NSG = {tile.num_simds}, {prefix}_TG = {tile.threads}, '
        f'{prefix}_BO = {tile.block_outer}, {prefix}_BI = {tile.block_inner}, '
        f'{prefix}_BT = {tile.block_inner // 8}, {prefix}_SS = {tile.block_inner + 4};\n'
        f'constant constexpr bool {prefix}_ALIAS = {msl_bool(tile.alias_sram)};'
    )

# O(N * D) Metal SO(3) rotary shader (applied once outside the O(N * w1 * w2) attention loops)

@lru_cache(maxsize = 16)
def compile_rotary_mps_kernels(dtype: torch.dtype, rot_mode: int):
    msl_type, _ = DTYPE_TO_MSL[dtype]

    src = f"""
#include <metal_stdlib>
using namespace metal;

typedef {msl_type} T;
constant constexpr uint ROT_MODE = {rot_mode}u;

template <bool INVERSE>
inline void rot3_apply(
    float x0, float x1, float x2,
    device const float* rot_a, device const float* rot_b, ulong off,
    thread float& y0, thread float& y1, thread float& y2
) {{
    if (ROT_MODE == 1u) {{
        float cv = rot_a[off];
        float sv = rot_b[off];
        y0 = INVERSE ? fma( x0, cv, x1 * sv) : fma(x0, cv, -x1 * sv);
        y1 = INVERSE ? fma(-x0, sv, x1 * cv) : fma(x0, sv,  x1 * cv);
        y2 = x2;
    }} else {{
        device const float* R = rot_a + off;
        y0 = INVERSE ? fma(x0, R[0], fma(x1, R[1], x2 * R[2])) : fma(x0, R[0], fma(x1, R[3], x2 * R[6]));
        y1 = INVERSE ? fma(x0, R[3], fma(x1, R[4], x2 * R[5])) : fma(x0, R[1], fma(x1, R[4], x2 * R[7]));
        y2 = INVERSE ? fma(x0, R[6], fma(x1, R[7], x2 * R[8])) : fma(x0, R[2], fma(x1, R[5], x2 * R[8]));
    }}
}}

template <bool INVERSE>
inline void rot_impl(
    device const T* src, device T* dst,
    device const float* RotA, device const float* RotB,
    ulong4 dims, ulong4 st_src, ulong4 st_dst, ulong4 st_rot, float4 fcfg,
    uint3 tg, uint lane
) {{
    const uint N = (uint)dims.x;
    const uint D = (uint)dims.z;
    const uint P_CHUNKS = D / 3u;
    const uint D_DET = P_CHUNKS * 3u;

    const uint row = tg.x;
    const uint head = tg.y;
    const uint batch = tg.z;
    if (row >= N) return;

    const float bias = fcfg.x;
    device const T* s_row = src + (ulong)batch * st_src.x + (ulong)head * st_src.y + (ulong)row * st_src.z;
    device T*       d_row = dst + (ulong)batch * st_dst.x + (ulong)head * st_dst.y + (ulong)row * st_dst.z;
    const ulong rot_base = (ulong)batch * st_rot.x + (ulong)row * st_rot.y;

    for (uint l = lane; l < P_CHUNKS; l += 32u) {{
        uint c0 = l * 3u;
        float y0, y1, y2;
        rot3_apply<INVERSE>(
            float(s_row[c0]) + bias,
            float(s_row[c0 + 1u]) + bias,
            float(s_row[c0 + 2u]) + bias,
            RotA, RotB, rot_base + (ulong)l * st_rot.z,
            y0, y1, y2
        );
        d_row[c0]      = T(y0);
        d_row[c0 + 1u] = T(y1);
        d_row[c0 + 2u] = T(y2);
    }}

    for (uint c = D_DET + lane; c < D; c += 32u) {{
        d_row[c] = T(float(s_row[c]) + bias);
    }}
}}

kernel void rot_fwd(
    device const T* src [[buffer(0)]], device T* dst [[buffer(1)]],
    device const float* RotA [[buffer(2)]], device const float* RotB [[buffer(3)]],
    constant ulong4& dims [[buffer(4)]], constant ulong4& st_src [[buffer(5)]],
    constant ulong4& st_dst [[buffer(6)]], constant ulong4& st_rot [[buffer(7)]],
    constant float4& fcfg [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    rot_impl<false>(src, dst, RotA, RotB, dims, st_src, st_dst, st_rot, fcfg, tg, lane);
}}

kernel void rot_inv(
    device const T* src [[buffer(0)]], device T* dst [[buffer(1)]],
    device const float* RotA [[buffer(2)]], device const float* RotB [[buffer(3)]],
    constant ulong4& dims [[buffer(4)]], constant ulong4& st_src [[buffer(5)]],
    constant ulong4& st_dst [[buffer(6)]], constant ulong4& st_rot [[buffer(7)]],
    constant float4& fcfg [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    rot_impl<true>(src, dst, RotA, RotB, dims, st_src, st_dst, st_rot, fcfg, tg, lane);
}}
"""
    with _COMPILE_LOCK:
        return torch.mps.compile_shader(src)

def _launch_metal_rot(
    t: Tensor,
    rot_a: Tensor,
    rot_b: Tensor,
    rot_mode: int,
    rot_strides: tuple[int, int, int],
    head_first_dim: bool,
    *,
    inverse = False,
    bias = 0.,
    in_place = False
) -> Tensor:
    t = ensure_aligned(t)
    batch, heads, seq_len, dim = t.shape if head_first_dim else (t.shape[0], t.shape[2], t.shape[1], t.shape[3])

    if seq_len == 0 or rot_mode == ROT_NONE or dim < 3:
        return t if (bias == 0. or in_place) else (t + bias)

    dst = t if in_place else torch.empty_like(t)
    lib = compile_rotary_mps_kernels(t.dtype, rot_mode)
    fn = lib.rot_inv if inverse else lib.rot_fwd

    fn(
        t, dst, rot_a, rot_b,
        (seq_len, heads, dim, 0),
        strides_u4(t, head_first_dim),
        strides_u4(dst, head_first_dim),
        (*rot_strides, 0),
        (float(bias), 0.0, 0.0, 0.0),
        threads = (seq_len * 32, heads, batch),
        group_size = (32, 1, 1)
    )

    return dst

# core Metal 2-simplicial attention shader

def build_simplicial_metal_source(
    spec: SimplicialMPSSpec,
    dim_pad: int,
    fwd_tile: TileSpec,
    dq_tile: TileSpec,
    dkv_tile: TileSpec
) -> str:
    msl_type, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    d_stride = dim_pad + (8 if elem_bytes == 2 else 4)
    p_chunks = spec.dim // 3
    can_vec4 = (spec.dim == dim_pad) and divisible_by(dim_pad, 4)

    tile_defs = '\n'.join((
        tile_defs_msl('FWD', fwd_tile),
        tile_defs_msl('DQ',  dq_tile),
        tile_defs_msl('DKV', dkv_tile)
    ))

    return f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SYNC()    threadgroup_barrier(mem_flags::mem_threadgroup)
#define SG_SYNC() simdgroup_barrier(mem_flags::mem_threadgroup)

constant float LOG2E_F = 1.4426950408889634f;
typedef {msl_type} T;

constant constexpr uint D = {spec.dim}u, D_PAD = {dim_pad}u, D_STRIDE = {d_stride}u, DK = {dim_pad // 8}u;
constant constexpr uint P_CHUNKS = {p_chunks}u, D_DET = {p_chunks * 3}u;
constant constexpr bool CAN_VEC4 = {msl_bool(can_vec4)};
constant constexpr bool USE_DET  = {msl_bool(spec.use_determinant)};

{tile_defs}

// simdgroup_matrix 8x8 lane coordinates & reductions

inline uint2 sg_lane_coord(uint lane) {{
    uint row = (lane / 16u) * 4u + (lane % 8u) / 2u;
    uint col = ((lane / 8u) % 2u) * 4u + (lane % 2u) * 2u;
    return uint2(row, col);
}}

inline float sg_row_max(float v) {{
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}}

inline float sg_row_sum(float v) {{
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}}

inline void zero_acc(thread simdgroup_matrix<float, 8, 8> acc[DK]) {{
    #pragma unroll
    for (uint dk = 0; dk < DK; ++dk) {{
        acc[dk] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
}}

inline void load_sg_frags(threadgroup T* smem, uint row, thread simdgroup_matrix<T, 8, 8> frags[DK]) {{
    #pragma unroll
    for (uint dk = 0; dk < DK; ++dk) {{
        simdgroup_load(frags[dk], smem + row * D_STRIDE + dk * 8u, D_STRIDE);
    }}
}}

template <bool REV>
inline void cross3(
    float a0, float a1, float a2,
    float b0, float b1, float b2,
    thread float& o0, thread float& o1, thread float& o2
) {{
    if (REV) {{
        o0 = fma(b1, a2, -b2 * a1);
        o1 = fma(b2, a0, -b0 * a2);
        o2 = fma(b0, a1, -b1 * a0);
    }} else {{
        o0 = fma(a1, b2, -a2 * b1);
        o1 = fma(a2, b0, -a0 * b2);
        o2 = fma(a0, b1, -a1 * b0);
    }}
}}

// cooperative tile loads & combinations

template <uint TG>
inline void load_vec_f32(device const T* src, ulong stride, uint gr, threadgroup float* dst, float bias, uint tid) {{
    device const T* row = src + (ulong)gr * stride;
    for (uint c = tid; c < D_PAD; c += TG) {{
        dst[c] = (c < D) ? (float(row[c]) + bias) : 0.0f;
    }}
}}

template <uint ROWS, uint TG, bool MUL_VEC>
inline void load_tile(
    device const T* src, ulong stride, threadgroup const float* vec_b,
    threadgroup T* dst, uint base_row, uint max_rows, float bias, uint tid
) {{
    if (CAN_VEC4) {{
        constexpr uint VPR = D_PAD / 4u;
        const vec<T, 4> zero4 = vec<T, 4>(T(0.0f));
        const float4 bias4 = float4(bias);
        const bool has_bias = (bias != 0.0f);
        const bool full = (base_row + ROWS <= max_rows);

        for (uint idx = tid; idx < ROWS * VPR; idx += TG) {{
            uint r = idx / VPR;
            uint c = (idx - r * VPR) * 4u;
            uint gr = base_row + r;

            if (full || gr < max_rows) {{
                vec<T, 4> raw = *(device const vec<T, 4>*)(src + (ulong)gr * stride + c);
                if (has_bias || MUL_VEC) {{
                    float4 vf = float4(raw);
                    if (has_bias) vf += bias4;
                    if (MUL_VEC) vf *= *(threadgroup const float4*)(vec_b + c);
                    *(threadgroup vec<T, 4>*)(dst + r * D_STRIDE + c) = vec<T, 4>(vf);
                }} else {{
                    *(threadgroup vec<T, 4>*)(dst + r * D_STRIDE + c) = raw;
                }}
            }} else {{
                *(threadgroup vec<T, 4>*)(dst + r * D_STRIDE + c) = zero4;
            }}
        }}
    }} else {{
        for (uint idx = tid; idx < ROWS * D_PAD; idx += TG) {{
            uint r = idx / D_PAD;
            uint c = idx - r * D_PAD;
            uint gr = base_row + r;

            if (gr < max_rows && c < D) {{
                float v = float(src[(ulong)gr * stride + c]) + bias;
                if (MUL_VEC) v *= vec_b[c];
                dst[r * D_STRIDE + c] = T(v);
            }} else {{
                dst[r * D_STRIDE + c] = T(0.0f);
            }}
        }}
    }}
}}

template <uint ROWS, uint TG, bool USE_DET_OP, bool REV>
inline void combine_smem_with_vec(
    threadgroup const T* src_tile, threadgroup const float* vec_b, threadgroup T* dst, uint tid
) {{
    if (USE_DET_OP && P_CHUNKS > 0u) {{
        constexpr uint TPR = TG / ROWS;
        const uint r = tid / TPR;
        const uint sub = tid & (TPR - 1u);

        threadgroup const T* s_row = src_tile + r * D_STRIDE;
        threadgroup T*       d_row = dst      + r * D_STRIDE;

        for (uint l = sub; l < P_CHUNKS; l += TPR) {{
            uint c0 = l * 3u;
            float o0, o1, o2;
            cross3<REV>(
                float(s_row[c0]), float(s_row[c0 + 1u]), float(s_row[c0 + 2u]),
                vec_b[c0], vec_b[c0 + 1u], vec_b[c0 + 2u],
                o0, o1, o2
            );
            d_row[c0]      = T(o0);
            d_row[c0 + 1u] = T(o1);
            d_row[c0 + 2u] = T(o2);
        }}

        for (uint c = D_DET + sub; c < D_PAD; c += TPR) {{
            d_row[c] = (c < D) ? T(float(s_row[c]) * vec_b[c]) : T(0.0f);
        }}
    }} else if (CAN_VEC4) {{
        constexpr uint VPR = D_PAD / 4u;
        for (uint idx = tid; idx < ROWS * VPR; idx += TG) {{
            uint r = idx / VPR;
            uint c = (idx - r * VPR) * 4u;
            uint off = r * D_STRIDE + c;
            float4 af = float4(*(threadgroup const vec<T, 4>*)(src_tile + off));
            *(threadgroup vec<T, 4>*)(dst + off) = vec<T, 4>(af * *(threadgroup const float4*)(vec_b + c));
        }}
    }} else {{
        for (uint idx = tid; idx < ROWS * D_PAD; idx += TG) {{
            uint r = idx / D_PAD;
            uint c = idx - r * D_PAD;
            uint off = r * D_STRIDE + c;
            dst[off] = (c < D) ? T(float(src_tile[off]) * vec_b[c]) : T(0.0f);
        }}
    }}
}}

template <uint ROWS, uint TG, bool REV>
inline void load_tile_combine(
    device const T* src, ulong stride, threadgroup const float* vec_b,
    threadgroup T* dst, uint base_row, uint max_rows, float bias, uint tid
) {{
    if (USE_DET && P_CHUNKS > 0u) {{
        constexpr uint TPR = TG / ROWS;
        const uint r = tid / TPR;
        const uint sub = tid & (TPR - 1u);
        const uint gr = base_row + r;

        threadgroup T* d_row = dst + r * D_STRIDE;

        if (gr >= max_rows) {{
            for (uint c = sub; c < D_PAD; c += TPR) d_row[c] = T(0.0f);
            return;
        }}

        device const T* s_row = src + (ulong)gr * stride;

        for (uint l = sub; l < P_CHUNKS; l += TPR) {{
            uint c0 = l * 3u;
            float o0, o1, o2;
            cross3<REV>(
                float(s_row[c0]) + bias, float(s_row[c0 + 1u]) + bias, float(s_row[c0 + 2u]) + bias,
                vec_b[c0], vec_b[c0 + 1u], vec_b[c0 + 2u],
                o0, o1, o2
            );
            d_row[c0]      = T(o0);
            d_row[c0 + 1u] = T(o1);
            d_row[c0 + 2u] = T(o2);
        }}

        for (uint c = D_DET + sub; c < D_PAD; c += TPR) {{
            d_row[c] = (c < D) ? T((float(s_row[c]) + bias) * vec_b[c]) : T(0.0f);
        }}
    }} else {{
        load_tile<ROWS, TG, true>(src, stride, vec_b, dst, base_row, max_rows, bias, tid);
    }}
}}

template <uint BO, uint BI, uint TG, bool USE_DET_OP, bool REV, bool DUAL>
inline void stage_combined_frags(
    threadgroup const T* smem_src, threadgroup const float* vec_b,
    threadgroup T* scratch_a, threadgroup T* scratch_b,
    thread simdgroup_matrix<T, 8, 8> frags[DK], uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;

    if (DUAL && BO == 2u * BI) {{
        combine_smem_with_vec<BI, TG, USE_DET_OP, REV>(smem_src, vec_b, scratch_a, tid);
        combine_smem_with_vec<BI, TG, USE_DET_OP, REV>(smem_src + BI * D_STRIDE, vec_b, scratch_b, tid);
        SYNC();
        load_sg_frags((sg_row < BI) ? scratch_a : scratch_b, (sg_row < BI) ? sg_row : (sg_row - BI), frags);
        SYNC();
        return;
    }}

    for (uint off = 0u; off < BO; off += BI) {{
        combine_smem_with_vec<BI, TG, USE_DET_OP, REV>(smem_src + off * D_STRIDE, vec_b, scratch_a, tid);
        SYNC();
        if (sg_row >= off && sg_row < off + BI) load_sg_frags(scratch_a, sg_row - off, frags);
        SYNC();
    }}
}}

template <uint BO, uint BI, uint TG, bool DUAL>
inline void stage_global_mul_frags(
    device const T* src, ulong stride, threadgroup const float* vec_b,
    threadgroup T* scratch_a, threadgroup T* scratch_b,
    thread simdgroup_matrix<T, 8, 8> frags[DK], uint base_row, uint max_rows, float bias, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;

    if (DUAL && BO == 2u * BI) {{
        load_tile<BI, TG, true>(src, stride, vec_b, scratch_a, base_row, max_rows, bias, tid);
        load_tile<BI, TG, true>(src, stride, vec_b, scratch_b, base_row + BI, max_rows, bias, tid);
        SYNC();
        load_sg_frags((sg_row < BI) ? scratch_a : scratch_b, (sg_row < BI) ? sg_row : (sg_row - BI), frags);
        SYNC();
        return;
    }}

    for (uint off = 0u; off < BO; off += BI) {{
        load_tile<BI, TG, true>(src, stride, vec_b, scratch_a, base_row + off, max_rows, bias, tid);
        SYNC();
        if (sg_row >= off && sg_row < off + BI) load_sg_frags(scratch_a, sg_row - off, frags);
        SYNC();
    }}
}}

// simdgroup MMA helpers

template <uint TILES_OUT>
inline void mma_nt(
    thread const simdgroup_matrix<T, 8, 8> a[DK],
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> out[TILES_OUT]
) {{
    #pragma unroll
    for (uint t = 0; t < TILES_OUT; ++t) {{
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < DK; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * D_STRIDE + dk * 8u, D_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a[dk], b_frag, acc);
        }}
        out[t] = acc;
    }}
}}

template <uint TILES_IN, uint SS>
inline void mma_nn_acc(
    threadgroup T* p_smem,
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> acc[DK]
) {{
    SG_SYNC();
    #pragma unroll
    for (uint t = 0; t < TILES_IN; ++t) {{
        simdgroup_matrix<T, 8, 8> p_frag;
        simdgroup_load(p_frag, p_smem + t * 8u, SS);
        #pragma unroll
        for (uint dk = 0; dk < DK; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * D_STRIDE + dk * 8u, D_STRIDE);
            simdgroup_multiply_accumulate(acc[dk], p_frag, b_frag, acc[dk]);
        }}
    }}
    SG_SYNC();
}}

inline void store_sg_tile(
    thread const simdgroup_matrix<float, 8, 8> acc[DK],
    device T* dst, ulong dst_stride, uint row_base, uint max_rows, uint2 coord, float post_scale
) {{
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device T* row_dst = dst + (ulong)global_row * dst_stride;
    #pragma unroll
    for (uint dk = 0; dk < DK; ++dk) {{
        uint col = dk * 8u + coord.y;
        if (col < D)      row_dst[col]      = T(acc[dk].thread_elements()[0] * post_scale);
        if (col + 1u < D) row_dst[col + 1u] = T(acc[dk].thread_elements()[1] * post_scale);
    }}
}}

// forward

kernel void simplicial_fwd(
    device const T* Q [[buffer(0)]], device const T* K1 [[buffer(1)]], device const T* K2 [[buffer(2)]],
    device const T* V1 [[buffer(3)]], device const T* V2 [[buffer(4)]], device T* O [[buffer(5)]],
    device float* M [[buffer(6)]], constant ulong4& dims [[buffer(7)]], constant long4& win [[buffer(8)]],
    constant ulong4& st_q [[buffer(9)]], constant ulong4& st_k1 [[buffer(10)]], constant ulong4& st_k2 [[buffer(11)]],
    constant ulong4& st_v1 [[buffer(12)]], constant ulong4& st_v2 [[buffer(13)]], constant ulong4& st_o [[buffer(14)]],
    constant float4& fcfg [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N = (uint)dims.x, H_q = (uint)dims.y, H_kv = (uint)dims.z;
    const int w1_l = (int)win.x, w1_r = (int)win.y, w2_l = (int)win.z, w2_r = (int)win.w;
    const float scale_log2 = fcfg.x * LOG2E_F;
    const float k2_bias = fcfg.y;
    const float v2_bias = fcfg.z;

    const uint num_q_blocks = (N + FWD_BO - 1u) / FWD_BO;
    const uint q_block = (w1_r == 0 && w2_r == 0) ? (num_q_blocks - 1u - tg.x) : tg.x;
    const uint q_start = q_block * FWD_BO;
    if (q_start >= N) return;
    const uint q_end = min(q_start + FWD_BO, N);

    const uint head_q = tg.y;
    const uint batch = tg.z;
    const uint head_kv = head_q / (H_q / H_kv);

    device const T* Q_ptr  = Q  + (ulong)batch * st_q.x  + (ulong)head_q  * st_q.y;
    device const T* K1_ptr = K1 + (ulong)batch * st_k1.x + (ulong)head_kv * st_k1.y;
    device const T* K2_ptr = K2 + (ulong)batch * st_k2.x + (ulong)head_kv * st_k2.y;
    device const T* V1_ptr = V1 + (ulong)batch * st_v1.x + (ulong)head_kv * st_v1.y;
    device const T* V2_ptr = V2 + (ulong)batch * st_v2.x + (ulong)head_kv * st_v2.y;
    device T*       O_ptr  = O  + (ulong)batch * st_o.x  + (ulong)head_q  * st_o.y;
    device float*   M_ptr  = M  + ((ulong)batch * H_q + head_q) * N;

    alignas(16) threadgroup T smem_q[FWD_BO * D_STRIDE];
    alignas(16) threadgroup T smem_a[FWD_BI * D_STRIDE];
    alignas(16) threadgroup T smem_b[FWD_ALIAS ? 1 : FWD_BI * D_STRIDE];
    threadgroup T* smem_v = FWD_ALIAS ? smem_a : smem_b;
    threadgroup T smem_p[FWD_NSG * 8u * FWD_SS];
    alignas(16) threadgroup float smem_k1[D_PAD];
    alignas(16) threadgroup float smem_v1[D_PAD];

    load_tile<FWD_BO, FWD_TG, false>(Q_ptr, st_q.z, smem_k1, smem_q, q_start, N, 0.0f, tid);
    SYNC();

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    threadgroup T* p_sg = smem_p + sg * 8u * FWD_SS;
    threadgroup T* p_row = p_sg + coord.x * FWD_SS + coord.y;

    float run_max = -INFINITY;
    float run_sum = 0.0f;
    simdgroup_matrix<float, 8, 8> o_frag[DK];
    zero_acc(o_frag);

    const int kv1_lo = max(0, (int)q_start - w1_l);
    const int kv1_hi = min((int)N, (int)(q_end - 1u) + w1_r + 1);

    for (int kv1_idx = kv1_lo; kv1_idx < kv1_hi; ++kv1_idx) {{
        const int q_act_lo = max((int)q_start, kv1_idx - w1_r);
        const int q_act_hi = min((int)(q_end - 1u), kv1_idx + w1_l);
        if (q_act_lo > q_act_hi) continue;

        const int kv2_lo = max(0, q_act_lo - w2_l);
        const int kv2_hi = min((int)N, q_act_hi + w2_r + 1);
        if (kv2_lo >= kv2_hi) continue;

        load_vec_f32<FWD_TG>(K1_ptr, st_k1.z, (uint)kv1_idx, smem_k1, 0.0f, tid);
        load_vec_f32<FWD_TG>(V1_ptr, st_v1.z, (uint)kv1_idx, smem_v1, 0.0f, tid);
        SYNC();

        simdgroup_matrix<T, 8, 8> qk1_frag[DK];
        stage_combined_frags<FWD_BO, FWD_BI, FWD_TG, USE_DET, false, !FWD_ALIAS>(
            smem_q, smem_k1, smem_a, smem_b, qk1_frag, sg, tid
        );

        const bool kv1_ok = (q_row < N) && (kv1_idx >= (int)q_row - w1_l) && (kv1_idx <= (int)q_row + w1_r);

        for (int kv2_start = kv2_lo; kv2_start < kv2_hi; kv2_start += (int)FWD_BI) {{
            load_tile<FWD_BI, FWD_TG, false>(K2_ptr, st_k2.z, smem_k1, smem_a, (uint)kv2_start, N, k2_bias, tid);
            if (!FWD_ALIAS) {{
                load_tile<FWD_BI, FWD_TG, true>(V2_ptr, st_v2.z, smem_v1, smem_v, (uint)kv2_start, N, v2_bias, tid);
            }}
            SYNC();

            simdgroup_matrix<float, 8, 8> s_frag[FWD_BT];
            mma_nt<FWD_BT>(qk1_frag, smem_a, s_frag);

            if (FWD_ALIAS) {{
                SYNC();
                load_tile<FWD_BI, FWD_TG, true>(V2_ptr, st_v2.z, smem_v1, smem_v, (uint)kv2_start, N, v2_bias, tid);
            }}

            float tile_scores[FWD_BT * 2u];
            float local_max = -INFINITY;

            #pragma unroll
            for (uint t = 0u; t < FWD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {{
                    int gk2 = kv2_start + (int)(t * 8u + coord.y + e);
                    bool valid = kv1_ok && (gk2 < (int)N) && (gk2 >= (int)q_row - w2_l) && (gk2 <= (int)q_row + w2_r);
                    float sc = valid ? (s_frag[t].thread_elements()[e] * scale_log2) : -INFINITY;
                    local_max = max(local_max, sc);
                    tile_scores[t * 2u + e] = sc;
                }}
            }}

            local_max = sg_row_max(local_max);

            if (local_max > -INFINITY) {{
                const float m_new = max(run_max, local_max);
                const float alpha = (run_max == -INFINITY) ? 0.0f : exp2(run_max - m_new);

                if (alpha != 1.0f) {{
                    #pragma unroll
                    for (uint dk = 0u; dk < DK; ++dk) {{
                        o_frag[dk].thread_elements()[0] *= alpha;
                        o_frag[dk].thread_elements()[1] *= alpha;
                    }}
                    run_sum *= alpha;
                }}

                float local_sum = 0.0f;
                #pragma unroll
                for (uint t = 0u; t < FWD_BT; ++t) {{
                    float p0 = (tile_scores[t * 2u]      > -INFINITY) ? exp2(tile_scores[t * 2u]      - m_new) : 0.0f;
                    float p1 = (tile_scores[t * 2u + 1u] > -INFINITY) ? exp2(tile_scores[t * 2u + 1u] - m_new) : 0.0f;
                    local_sum += p0 + p1;
                    p_row[t * 8u]      = T(p0);
                    p_row[t * 8u + 1u] = T(p1);
                }}

                run_sum += sg_row_sum(local_sum);
                run_max = m_new;
            }} else {{
                #pragma unroll
                for (uint t = 0u; t < FWD_BT; ++t) {{
                    p_row[t * 8u]      = T(0.0f);
                    p_row[t * 8u + 1u] = T(0.0f);
                }}
            }}

            if (FWD_ALIAS) SYNC();
            mma_nn_acc<FWD_BT, FWD_SS>(p_sg, smem_v, o_frag);
            SYNC();
        }}
    }}

    const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
    store_sg_tile(o_frag, O_ptr, st_o.z, q_start + sg * 8u, N, coord, inv_sum);

    if (coord.y == 0u && q_row < N) {{
        M_ptr[q_row] = (run_sum > 0.0f) ? (run_max + log2(run_sum)) : -INFINITY;
    }}
}}

// backward delta

kernel void simplicial_bwd_delta(
    device const T* O [[buffer(0)]], device const T* dO [[buffer(1)]], device float* D_out [[buffer(2)]],
    constant ulong4& dims [[buffer(3)]], constant ulong4& st_o [[buffer(4)]], constant ulong4& st_do [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N = (uint)dims.x, H_q = (uint)dims.y;
    const uint row = tg.x, head = tg.y, batch = tg.z;
    if (row >= N) return;

    device const T* o_row  = O  + (ulong)batch * st_o.x  + (ulong)head * st_o.y  + (ulong)row * st_o.z;
    device const T* do_row = dO + (ulong)batch * st_do.x + (ulong)head * st_do.y + (ulong)row * st_do.z;

    float acc = 0.0f;
    for (uint c = lane; c < D; c += 32u) {{
        acc = fma(float(o_row[c]), float(do_row[c]), acc);
    }}
    acc = simd_sum(acc);

    if (lane == 0u) {{
        D_out[((ulong)batch * H_q + head) * N + row] = acc;
    }}
}}

// backward dq

kernel void simplicial_bwd_dq(
    device const T* Q [[buffer(0)]], device const T* K1 [[buffer(1)]], device const T* K2 [[buffer(2)]],
    device const T* V1 [[buffer(3)]], device const T* V2 [[buffer(4)]], device const T* dO [[buffer(5)]],
    device const float* M [[buffer(6)]], device const float* D_in [[buffer(7)]], device T* dQ [[buffer(8)]],
    constant ulong4& dims [[buffer(9)]], constant long4& win [[buffer(10)]],
    constant ulong4& st_q [[buffer(11)]], constant ulong4& st_k1 [[buffer(12)]], constant ulong4& st_k2 [[buffer(13)]],
    constant ulong4& st_v1 [[buffer(14)]], constant ulong4& st_v2 [[buffer(15)]], constant ulong4& st_do [[buffer(16)]],
    constant ulong4& st_dq [[buffer(17)]], constant float4& fcfg [[buffer(18)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N = (uint)dims.x, H_q = (uint)dims.y, H_kv = (uint)dims.z;
    const int w1_l = (int)win.x, w1_r = (int)win.y, w2_l = (int)win.z, w2_r = (int)win.w;
    const float scale = fcfg.x;
    const float scale_log2 = scale * LOG2E_F;
    const float k2_bias = fcfg.y;
    const float v2_bias = fcfg.z;

    const uint num_q_blocks = (N + DQ_BO - 1u) / DQ_BO;
    const uint q_block = (w1_r == 0 && w2_r == 0) ? (num_q_blocks - 1u - tg.x) : tg.x;
    const uint q_start = q_block * DQ_BO;
    if (q_start >= N) return;
    const uint q_end = min(q_start + DQ_BO, N);

    const uint head_q = tg.y;
    const uint batch = tg.z;
    const uint head_kv = head_q / (H_q / H_kv);

    device const T* Q_ptr  = Q  + (ulong)batch * st_q.x  + (ulong)head_q  * st_q.y;
    device const T* K1_ptr = K1 + (ulong)batch * st_k1.x + (ulong)head_kv * st_k1.y;
    device const T* K2_ptr = K2 + (ulong)batch * st_k2.x + (ulong)head_kv * st_k2.y;
    device const T* V1_ptr = V1 + (ulong)batch * st_v1.x + (ulong)head_kv * st_v1.y;
    device const T* V2_ptr = V2 + (ulong)batch * st_v2.x + (ulong)head_kv * st_v2.y;
    device const T* dO_ptr = dO + (ulong)batch * st_do.x + (ulong)head_q  * st_do.y;
    device T*       dQ_ptr = dQ + (ulong)batch * st_dq.x + (ulong)head_q  * st_dq.y;
    const ulong bhq_off = ((ulong)batch * H_q + head_q) * N;

    alignas(16) threadgroup T smem_q[DQ_BO * D_STRIDE];
    alignas(16) threadgroup T smem_a[DQ_BI * D_STRIDE];
    alignas(16) threadgroup T smem_b[DQ_ALIAS ? 1 : DQ_BI * D_STRIDE];
    threadgroup T smem_p[DQ_NSG * 8u * DQ_SS];
    alignas(16) threadgroup float smem_k1[D_PAD];
    alignas(16) threadgroup float smem_v1[D_PAD];

    load_tile<DQ_BO, DQ_TG, false>(Q_ptr, st_q.z, smem_k1, smem_q, q_start, N, 0.0f, tid);
    SYNC();

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const float m_row = (q_row < N) ? M[bhq_off + q_row]    : -INFINITY;
    const float d_row = (q_row < N) ? D_in[bhq_off + q_row] : 0.0f;

    threadgroup T* p_sg = smem_p + sg * 8u * DQ_SS;
    threadgroup T* p_row = p_sg + coord.x * DQ_SS + coord.y;

    simdgroup_matrix<float, 8, 8> dq_acc[DK];
    zero_acc(dq_acc);

    const int kv1_lo = max(0, (int)q_start - w1_l);
    const int kv1_hi = min((int)N, (int)(q_end - 1u) + w1_r + 1);

    for (int kv1_idx = kv1_lo; kv1_idx < kv1_hi; ++kv1_idx) {{
        const int q_act_lo = max((int)q_start, kv1_idx - w1_r);
        const int q_act_hi = min((int)(q_end - 1u), kv1_idx + w1_l);
        if (q_act_lo > q_act_hi) continue;

        const int kv2_lo = max(0, q_act_lo - w2_l);
        const int kv2_hi = min((int)N, q_act_hi + w2_r + 1);
        if (kv2_lo >= kv2_hi) continue;

        load_vec_f32<DQ_TG>(K1_ptr, st_k1.z, (uint)kv1_idx, smem_k1, 0.0f, tid);
        load_vec_f32<DQ_TG>(V1_ptr, st_v1.z, (uint)kv1_idx, smem_v1, 0.0f, tid);
        SYNC();

        simdgroup_matrix<T, 8, 8> qk1_frag[DK], dov1_frag[DK];
        stage_combined_frags<DQ_BO, DQ_BI, DQ_TG, USE_DET, false, !DQ_ALIAS>(
            smem_q, smem_k1, smem_a, smem_b, qk1_frag, sg, tid
        );
        stage_global_mul_frags<DQ_BO, DQ_BI, DQ_TG, !DQ_ALIAS>(
            dO_ptr, st_do.z, smem_v1, smem_a, smem_b, dov1_frag, q_start, N, 0.0f, sg, tid
        );

        const bool kv1_ok = (q_row < N) && (kv1_idx >= (int)q_row - w1_l) && (kv1_idx <= (int)q_row + w1_r);

        for (int kv2_start = kv2_lo; kv2_start < kv2_hi; kv2_start += (int)DQ_BI) {{
            load_tile<DQ_BI, DQ_TG, false>(K2_ptr, st_k2.z, smem_k1, smem_a, (uint)kv2_start, N, k2_bias, tid);
            if (!DQ_ALIAS) {{
                load_tile<DQ_BI, DQ_TG, false>(V2_ptr, st_v2.z, smem_v1, smem_b, (uint)kv2_start, N, v2_bias, tid);
            }}
            SYNC();

            simdgroup_matrix<float, 8, 8> s_frag[DQ_BT], dp_frag[DQ_BT];
            mma_nt<DQ_BT>(qk1_frag, smem_a, s_frag);

            if (DQ_ALIAS) {{
                SYNC();
                load_tile<DQ_BI, DQ_TG, false>(V2_ptr, st_v2.z, smem_v1, smem_a, (uint)kv2_start, N, v2_bias, tid);
                SYNC();
                mma_nt<DQ_BT>(dov1_frag, smem_a, dp_frag);
            }} else {{
                mma_nt<DQ_BT>(dov1_frag, smem_b, dp_frag);
            }}

            #pragma unroll
            for (uint t = 0u; t < DQ_BT; ++t) {{
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {{
                    int gk2 = kv2_start + (int)(t * 8u + coord.y + e);
                    bool valid = kv1_ok && (gk2 < (int)N) && (gk2 >= (int)q_row - w2_l) && (gk2 <= (int)q_row + w2_r);
                    float p = valid ? exp2(s_frag[t].thread_elements()[e] * scale_log2 - m_row) : 0.0f;
                    float ds = valid ? (p * (dp_frag[t].thread_elements()[e] - d_row)) : 0.0f;
                    p_row[t * 8u + e] = T(ds);
                }}
            }}

            SYNC();
            if (DQ_ALIAS) {{
                load_tile_combine<DQ_BI, DQ_TG, true>(K2_ptr, st_k2.z, smem_k1, smem_a, (uint)kv2_start, N, k2_bias, tid);
            }} else {{
                combine_smem_with_vec<DQ_BI, DQ_TG, USE_DET, true>(smem_a, smem_k1, smem_a, tid);
            }}
            SYNC();

            mma_nn_acc<DQ_BT, DQ_SS>(p_sg, smem_a, dq_acc);
            SYNC();
        }}
    }}

    store_sg_tile(dq_acc, dQ_ptr, st_dq.z, q_start + sg * 8u, N, coord, scale);
}}

// backward dkv1 / dkv2

template <bool IS_KV2>
inline void simplicial_bwd_dkv_impl(
    device const T* Q, device const T* K_own, device const T* K_oth,
    device const T* V_own, device const T* V_oth, device const T* dO,
    device const float* M, device const float* D_in, device T* dK_own, device T* dV_own,
    threadgroup T* smem_k_own, threadgroup T* smem_a, threadgroup T* smem_b, threadgroup T* smem_p,
    threadgroup float* smem_k_oth, threadgroup float* smem_v_oth, threadgroup float* smem_m, threadgroup float* smem_d,
    ulong4 dims, long4 win, ulong4 st_q, ulong4 st_ko, ulong4 st_kt, ulong4 st_vo, ulong4 st_vt,
    ulong4 st_do, ulong4 st_dko, ulong4 st_dvo, float4 fcfg,
    uint3 tg, uint tid, uint sg, uint lane
) {{
    const uint N = (uint)dims.x, H_q = (uint)dims.y, H_kv = (uint)dims.z;
    const uint group_size = H_q / H_kv;
    const int w_own_l = (int)win.x, w_own_r = (int)win.y, w_oth_l = (int)win.z, w_oth_r = (int)win.w;
    const float scale = fcfg.x;
    const float scale_log2 = scale * LOG2E_F;
    const float own_kb = IS_KV2 ? fcfg.y : 0.0f;
    const float oth_kb = IS_KV2 ? 0.0f : fcfg.y;
    const float own_vb = IS_KV2 ? fcfg.z : 0.0f;
    const float oth_vb = IS_KV2 ? 0.0f : fcfg.z;

    const uint kv_start = tg.x * DKV_BO;
    if (kv_start >= N) return;
    const uint kv_end = min(kv_start + DKV_BO, N);
    const uint head_kv = tg.y;
    const uint batch = tg.z;

    device const T* K_own_ptr = K_own  + (ulong)batch * st_ko.x  + (ulong)head_kv * st_ko.y;
    device const T* K_oth_ptr = K_oth  + (ulong)batch * st_kt.x  + (ulong)head_kv * st_kt.y;
    device const T* V_own_ptr = V_own  + (ulong)batch * st_vo.x  + (ulong)head_kv * st_vo.y;
    device const T* V_oth_ptr = V_oth  + (ulong)batch * st_vt.x  + (ulong)head_kv * st_vt.y;
    device T*       dK_ptr    = dK_own + (ulong)batch * st_dko.x + (ulong)head_kv * st_dko.y;
    device T*       dV_ptr    = dV_own + (ulong)batch * st_dvo.x + (ulong)head_kv * st_dvo.y;

    load_tile<DKV_BO, DKV_TG, false>(K_own_ptr, st_ko.z, smem_k_oth, smem_k_own, kv_start, N, own_kb, tid);
    SYNC();

    const uint2 coord = sg_lane_coord(lane);
    const uint kv_row = kv_start + sg * 8u + coord.x;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    simdgroup_matrix<float, 8, 8> dk_acc[DK], dv_acc[DK];
    zero_acc(dk_acc);
    zero_acc(dv_acc);

    const int k_oth_lo = max(0, (int)kv_start - w_own_r - w_oth_l);
    const int k_oth_hi = min((int)N, (int)(kv_end - 1u) + w_own_l + w_oth_r + 1);

    for (int k_oth_idx = k_oth_lo; k_oth_idx < k_oth_hi; ++k_oth_idx) {{
        const int q_lo = max(0, max((int)kv_start - w_own_r, k_oth_idx - w_oth_r));
        const int q_hi = min((int)N, min((int)(kv_end - 1u) + w_own_l, k_oth_idx + w_oth_l) + 1);
        if (q_lo >= q_hi) continue;

        load_vec_f32<DKV_TG>(K_oth_ptr, st_kt.z, (uint)k_oth_idx, smem_k_oth, oth_kb, tid);
        load_vec_f32<DKV_TG>(V_oth_ptr, st_vt.z, (uint)k_oth_idx, smem_v_oth, oth_vb, tid);
        SYNC();

        simdgroup_matrix<T, 8, 8> k_prod_frag[DK], v_prod_frag[DK];
        stage_combined_frags<DKV_BO, DKV_BI, DKV_TG, USE_DET, IS_KV2, !DKV_ALIAS>(
            smem_k_own, smem_k_oth, smem_a, smem_b, k_prod_frag, sg, tid
        );
        stage_global_mul_frags<DKV_BO, DKV_BI, DKV_TG, !DKV_ALIAS>(
            V_own_ptr, st_vo.z, smem_v_oth, smem_a, smem_b, v_prod_frag, kv_start, N, own_vb, sg, tid
        );

        for (uint g = 0u; g < group_size; ++g) {{
            const uint head_q = head_kv * group_size + g;
            device const T* Q_ptr  = Q  + (ulong)batch * st_q.x  + (ulong)head_q * st_q.y;
            device const T* dO_ptr = dO + (ulong)batch * st_do.x + (ulong)head_q * st_do.y;
            const ulong bhq_off = ((ulong)batch * H_q + head_q) * N;

            for (int q_start = q_lo; q_start < q_hi; q_start += (int)DKV_BI) {{
                if (tid < DKV_BI) {{
                    int gq = q_start + (int)tid;
                    smem_m[tid] = (gq < (int)N) ? M[bhq_off + (uint)gq]    : -INFINITY;
                    smem_d[tid] = (gq < (int)N) ? D_in[bhq_off + (uint)gq] : 0.0f;
                }}

                load_tile<DKV_BI, DKV_TG, false>(Q_ptr, st_q.z, smem_k_oth, smem_a, (uint)q_start, N, 0.0f, tid);
                if (!DKV_ALIAS) {{
                    load_tile<DKV_BI, DKV_TG, false>(dO_ptr, st_do.z, smem_v_oth, smem_b, (uint)q_start, N, 0.0f, tid);
                }}
                SYNC();

                simdgroup_matrix<float, 8, 8> sT_frag[DKV_BT], dpT_frag[DKV_BT];
                mma_nt<DKV_BT>(k_prod_frag, smem_a, sT_frag);

                if (DKV_ALIAS) {{
                    SYNC();
                    load_tile<DKV_BI, DKV_TG, false>(dO_ptr, st_do.z, smem_v_oth, smem_a, (uint)q_start, N, 0.0f, tid);
                    SYNC();
                    mma_nt<DKV_BT>(v_prod_frag, smem_a, dpT_frag);
                }} else {{
                    mma_nt<DKV_BT>(v_prod_frag, smem_b, dpT_frag);
                }}

                float ds_vals[DKV_BT * 2u];
                #pragma unroll
                for (uint t = 0u; t < DKV_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0u; e < 2u; ++e) {{
                        uint col = t * 8u + coord.y + e;
                        int gq = q_start + (int)col;
                        bool valid = (kv_row < N) && (gq < (int)N)
                            && ((int)kv_row >= gq - w_own_l) && ((int)kv_row <= gq + w_own_r)
                            && (k_oth_idx >= gq - w_oth_l) && (k_oth_idx <= gq + w_oth_r);
                        float pv = valid ? exp2(sT_frag[t].thread_elements()[e] * scale_log2 - smem_m[col]) : 0.0f;
                        p_row[t * 8u + e] = T(pv);
                        ds_vals[t * 2u + e] = valid ? (pv * (dpT_frag[t].thread_elements()[e] - smem_d[col])) : 0.0f;
                    }}
                }}

                SYNC();
                threadgroup T* v_smem = DKV_ALIAS ? smem_a : smem_b;
                combine_smem_with_vec<DKV_BI, DKV_TG, false, false>(v_smem, smem_v_oth, v_smem, tid);
                if (!DKV_ALIAS) {{
                    combine_smem_with_vec<DKV_BI, DKV_TG, USE_DET, !IS_KV2>(smem_a, smem_k_oth, smem_a, tid);
                }}
                SYNC();

                mma_nn_acc<DKV_BT, DKV_SS>(p_sg, v_smem, dv_acc);

                if (DKV_ALIAS) {{
                    SYNC();
                    load_tile_combine<DKV_BI, DKV_TG, !IS_KV2>(Q_ptr, st_q.z, smem_k_oth, smem_a, (uint)q_start, N, 0.0f, tid);
                }}

                #pragma unroll
                for (uint t = 0u; t < DKV_BT; ++t) {{
                    p_row[t * 8u]      = T(ds_vals[t * 2u]);
                    p_row[t * 8u + 1u] = T(ds_vals[t * 2u + 1u]);
                }}
                if (DKV_ALIAS) SYNC();

                mma_nn_acc<DKV_BT, DKV_SS>(p_sg, smem_a, dk_acc);
                SYNC();
            }}
        }}
    }}

    store_sg_tile(dv_acc, dV_ptr, st_dvo.z, kv_start + sg * 8u, N, coord, 1.0f);
    store_sg_tile(dk_acc, dK_ptr, st_dko.z, kv_start + sg * 8u, N, coord, scale);
}}

#define DKV_KERNEL_BODY(IS_KV2_FLAG) \\
    alignas(16) threadgroup T smem_k_own[DKV_BO * D_STRIDE]; \\
    alignas(16) threadgroup T smem_a[DKV_BI * D_STRIDE]; \\
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : DKV_BI * D_STRIDE]; \\
    threadgroup T smem_p[DKV_NSG * 8u * DKV_SS]; \\
    alignas(16) threadgroup float smem_k_oth[D_PAD]; \\
    alignas(16) threadgroup float smem_v_oth[D_PAD]; \\
    threadgroup float smem_m[DKV_BI], smem_d[DKV_BI]; \\
    simplicial_bwd_dkv_impl<IS_KV2_FLAG>( \\
        Q, K_own, K_oth, V_own, V_oth, dO, M, D_in, dK, dV, \\
        smem_k_own, smem_a, smem_b, smem_p, smem_k_oth, smem_v_oth, smem_m, smem_d, \\
        dims, win, st_q, st_ko, st_kt, st_vo, st_vt, st_do, st_dk, st_dv, fcfg, tg, tid, sg, lane)

kernel void simplicial_bwd_dkv1(
    device const T* Q [[buffer(0)]], device const T* K_own [[buffer(1)]], device const T* K_oth [[buffer(2)]],
    device const T* V_own [[buffer(3)]], device const T* V_oth [[buffer(4)]], device const T* dO [[buffer(5)]],
    device const float* M [[buffer(6)]], device const float* D_in [[buffer(7)]],
    device T* dK [[buffer(8)]], device T* dV [[buffer(9)]],
    constant ulong4& dims [[buffer(10)]], constant long4& win [[buffer(11)]],
    constant ulong4& st_q [[buffer(12)]], constant ulong4& st_ko [[buffer(13)]], constant ulong4& st_kt [[buffer(14)]],
    constant ulong4& st_vo [[buffer(15)]], constant ulong4& st_vt [[buffer(16)]], constant ulong4& st_do [[buffer(17)]],
    constant ulong4& st_dk [[buffer(18)]], constant ulong4& st_dv [[buffer(19)]], constant float4& fcfg [[buffer(20)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    DKV_KERNEL_BODY(false);
}}

kernel void simplicial_bwd_dkv2(
    device const T* Q [[buffer(0)]], device const T* K_own [[buffer(1)]], device const T* K_oth [[buffer(2)]],
    device const T* V_own [[buffer(3)]], device const T* V_oth [[buffer(4)]], device const T* dO [[buffer(5)]],
    device const float* M [[buffer(6)]], device const float* D_in [[buffer(7)]],
    device T* dK [[buffer(8)]], device T* dV [[buffer(9)]],
    constant ulong4& dims [[buffer(10)]], constant long4& win [[buffer(11)]],
    constant ulong4& st_q [[buffer(12)]], constant ulong4& st_ko [[buffer(13)]], constant ulong4& st_kt [[buffer(14)]],
    constant ulong4& st_vo [[buffer(15)]], constant ulong4& st_vt [[buffer(16)]], constant ulong4& st_do [[buffer(17)]],
    constant ulong4& st_dk [[buffer(18)]], constant ulong4& st_dv [[buffer(19)]], constant float4& fcfg [[buffer(20)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    DKV_KERNEL_BODY(true);
}}
"""

@lru_cache(maxsize = 32)
def compile_simplicial_mps_kernels(spec: SimplicialMPSSpec) -> SimplicialMPSKernels:
    assert is_mps_simplicial_available(), 'MPS with torch.mps.compile_shader is required'
    assert is_supported_mps_dtype(spec.dtype), f'unsupported MPS dtype {spec.dtype}'

    _, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_pad = round_up_multiple(spec.dim, 8)
    fwd, dq, dkv = select_simplicial_tiles(dim_pad, elem_bytes)
    src = build_simplicial_metal_source(spec, dim_pad, fwd, dq, dkv)

    with _COMPILE_LOCK:
        lib = torch.mps.compile_shader(src)

    return SimplicialMPSKernels(lib = lib, fwd = fwd, dq = dq, dkv = dkv)

# autograd

class _MPSSlidingTwoSimplicialAttention(Function):
    @staticmethod
    def forward(
        ctx,
        q, k1, k2, v1, v2,
        rot_a, rot_b, rot_mode, rot_strides,
        w1_bounds, w2_bounds,
        scale, use_determinant, k2_bias, v2_bias, head_first_dim
    ):
        q, k1, k2, v1, v2 = tuple(ensure_aligned(t) for t in (q, k1, k2, v1, v2))
        batch, heads, kv_heads, seq_len, dim = unpack_qkv_shape(q, k1, head_first_dim)

        out = torch.empty_like(q)
        m = torch.empty((batch, heads, seq_len), dtype = torch.float32, device = q.device)

        if seq_len == 0:
            ctx.save_for_backward(q, k1, k2, v1, v2, out, m, rot_a, rot_b)
            ctx.meta = (rot_mode, rot_strides, w1_bounds, w2_bounds, scale, use_determinant, k2_bias, v2_bias, head_first_dim)
            return out

        core_k2_bias = k2_bias

        if rot_mode != ROT_NONE and dim >= 3:
            q_w  = _launch_metal_rot(q,  rot_a, rot_b, rot_mode, rot_strides, head_first_dim)
            k1_w = _launch_metal_rot(k1, rot_a, rot_b, rot_mode, rot_strides, head_first_dim)
            k2_w = _launch_metal_rot(k2, rot_a, rot_b, rot_mode, rot_strides, head_first_dim, bias = k2_bias)
            core_k2_bias = 0.
        else:
            q_w, k1_w, k2_w = q, k1, k2

        kernels = compile_simplicial_mps_kernels(SimplicialMPSSpec(q.dtype, dim, use_determinant))

        kernels.lib.simplicial_fwd(
            q_w, k1_w, k2_w, v1, v2, out, m,
            (seq_len, heads, kv_heads, dim),
            (*w1_bounds, *w2_bounds),
            strides_u4(q_w, head_first_dim),
            strides_u4(k1_w, head_first_dim),
            strides_u4(k2_w, head_first_dim),
            strides_u4(v1, head_first_dim),
            strides_u4(v2, head_first_dim),
            strides_u4(out, head_first_dim),
            (scale, core_k2_bias, v2_bias, 0.0),
            threads = (ceil_div(seq_len, kernels.fwd.block_outer) * kernels.fwd.threads, heads, batch),
            group_size = (kernels.fwd.threads, 1, 1)
        )

        # save rotated q/k1/k2 so backward skips re-rotating

        ctx.save_for_backward(q_w, k1_w, k2_w, v1, v2, out, m, rot_a, rot_b)
        ctx.meta = (rot_mode, rot_strides, w1_bounds, w2_bounds, scale, use_determinant, core_k2_bias, v2_bias, head_first_dim)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k1, k2, v1, v2, out, m, rot_a, rot_b = ctx.saved_tensors
        rot_mode, rot_strides, w1_bounds, w2_bounds, scale, use_determinant, core_k2_bias, v2_bias, head_first_dim = ctx.meta
        need_q, need_k1, need_k2, need_v1, need_v2 = ctx.needs_input_grad[:5]

        batch, heads, kv_heads, seq_len, dim = unpack_qkv_shape(q, k1, head_first_dim)

        if seq_len == 0 or not any((need_q, need_k1, need_k2, need_v1, need_v2)):
            grads = tuple(torch.empty_like(t) if n else None for t, n in zip((q, k1, k2, v1, v2), (need_q, need_k1, need_k2, need_v1, need_v2)))
            return (*grads, *((None,) * 11))

        dout = ensure_aligned(dout.to(q.dtype))
        kernels = compile_simplicial_mps_kernels(SimplicialMPSSpec(q.dtype, dim, use_determinant))
        unrot = rot_mode != ROT_NONE and dim >= 3

        dims = (seq_len, heads, kv_heads, dim)
        fcfg = (scale, core_k2_bias, v2_bias, 0.0)
        st_q, st_k1, st_k2, st_v1, st_v2, st_o, st_do = (strides_u4(t, head_first_dim) for t in (q, k1, k2, v1, v2, out, dout))

        # delta preprocess

        delta = torch.empty((batch, heads, seq_len), dtype = torch.float32, device = q.device)
        kernels.lib.simplicial_bwd_delta(
            out, dout, delta,
            (seq_len, heads, dim, 0), st_o, st_do,
            threads = (seq_len * 32, heads, batch),
            group_size = (32, 1, 1)
        )

        dq = dk1 = dk2 = dv1 = dv2 = None

        # dq

        if need_q:
            dq = torch.empty_like(q)
            kernels.lib.simplicial_bwd_dq(
                q, k1, k2, v1, v2, dout, m, delta, dq,
                dims, (*w1_bounds, *w2_bounds),
                st_q, st_k1, st_k2, st_v1, st_v2, st_do, strides_u4(dq, head_first_dim),
                fcfg,
                threads = (ceil_div(seq_len, kernels.dq.block_outer) * kernels.dq.threads, heads, batch),
                group_size = (kernels.dq.threads, 1, 1)
            )
            if unrot:
                _launch_metal_rot(dq, rot_a, rot_b, rot_mode, rot_strides, head_first_dim, inverse = True, in_place = True)

        # dk / dv

        num_kv_blocks = ceil_div(seq_len, kernels.dkv.block_outer)

        def run_dkv(fn, k_own, k_oth, v_own, v_oth, st_ko, st_kt, st_vo, st_vt, win, need_k, need_v):
            dk_buf = torch.empty_like(k_own)
            dv_buf = torch.empty_like(v_own)

            fn(
                q, k_own, k_oth, v_own, v_oth, dout, m, delta, dk_buf, dv_buf,
                dims, win,
                st_q, st_ko, st_kt, st_vo, st_vt, st_do,
                strides_u4(dk_buf, head_first_dim),
                strides_u4(dv_buf, head_first_dim),
                fcfg,
                threads = (num_kv_blocks * kernels.dkv.threads, kv_heads, batch),
                group_size = (kernels.dkv.threads, 1, 1)
            )

            if need_k and unrot:
                _launch_metal_rot(dk_buf, rot_a, rot_b, rot_mode, rot_strides, head_first_dim, inverse = True, in_place = True)

            return (dk_buf if need_k else None), (dv_buf if need_v else None)

        if need_k1 or need_v1:
            dk1, dv1 = run_dkv(kernels.lib.simplicial_bwd_dkv1, k1, k2, v1, v2, st_k1, st_k2, st_v1, st_v2, (*w1_bounds, *w2_bounds), need_k1, need_v1)

        if need_k2 or need_v2:
            dk2, dv2 = run_dkv(kernels.lib.simplicial_bwd_dkv2, k2, k1, v2, v1, st_k2, st_k1, st_v2, st_v1, (*w2_bounds, *w1_bounds), need_k2, need_v2)

        return dq, dk1, dk2, dv1, dv2, *((None,) * 11)

# public api

def mps_sliding_two_simplicial_attn(
    q: Tensor,
    keys: tuple[Tensor, Tensor],
    values: tuple[Tensor, Tensor],
    w1: int | tuple[int, int] | None = 512,
    w2: int | tuple[int, int] | None = 32,
    causal = True,
    use_signed_determinant = False,
    rotary_emb: Tensor | tuple[Tensor, Tensor] | None = None,
    scale: float | None = None,
    k2_bias = 0.,
    v2_bias = 0.,
    head_first_dim = False
) -> Tensor:
    assert is_mps_simplicial_available(), 'MPS with torch.mps.compile_shader is required'
    assert all(t.device.type == 'mps' for t in (q, *keys, *values)), 'all inputs must be on MPS device'
    assert is_supported_mps_dtype(q.dtype), f'unsupported MPS dtype {q.dtype}'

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
        head_first_dim = head_first_dim,
        max_dim = MAX_DIM
    )

    return _MPSSlidingTwoSimplicialAttention.apply(
        q, k1, k2, v1, v2,
        rot_a, rot_b, rot_mode, rot_strides,
        w1_bounds, w2_bounds,
        scale, bool(use_signed_determinant), k2_bias, v2_bias, bool(head_first_dim)
    )

class MPSSlidingWindowTwoSimplicialMHA(SlidingWindowTwoSimplicialMHA):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, attend_fn = mps_sliding_two_simplicial_attn, **kwargs)
