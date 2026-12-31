// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Fixed-size DP4A path for the 768 <-> 4096 NemoChonk expert. On Turing,
// issue independent loads from multiple superblocks before waiting for the
// grid lookups, retaining the reference order of the float accumulation.
template <uint32_t Type, bool Down, int C>
__device__ __forceinline__ void iq_fixed_rows(
        const uint32_t * __restrict__ grid, const uint8_t * __restrict__ row_w, int row, int k, int off,
        const int32_t * __restrict__ pairs, const float * __restrict__ weights,
        const int2 * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ out, bool local) {
    constexpr int blocks = Down ? 16 : 3;
    constexpr int stride = Down ? 768 : 4096;
    const int lane = threadIdx.x & 31, group = lane >> 2;
    int pair[C], token[C];
    float acc[C] = {};
    #pragma unroll
    for (int i = 0; i < C; ++i) {
        pair[i] = pairs[off + i];
        token[i] = Down ? (local ? off + i : pair[i]) : pair[i] / k;
    }
    constexpr int unroll = Down ? 4 : 3;
    #pragma unroll unroll
    for (int b = 0; b < blocks; ++b) {
        const uint8_t * blk = row_w + b * IqTraits<Type>::B;
        int lo, hi;
        float d, unused;
        // The CUDA weight arenas start aligned and the three supported
        // formats have even block strides, including the 82-byte IQ2_S.
        const float scale_w = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
        iq_decode8_d<Type, true, true>(blk, grid, scale_w, 0.0f, group, lane & 3, lo, hi, d, unused);
        #pragma unroll
        for (int i = 0; i < C; ++i) {
            const int block = token[i] * blocks + b;
            const int2 a = __ldg(xq + block * 32 + lane);
            const float scale = __ldg(xd + block * 8 + group);
            acc[i] += iq_dot8_dp4a<false>(lo, hi, d, 0.0f, a.x, a.y, scale);
        }
    }
    #pragma unroll
    for (int i = 0; i < C; ++i) {
        const float v = iq_warp_sum(acc[i]);
        if (lane == 0) {
            const int dest = (!Down && local) ? off + i : pair[i];
            out[dest * stride + row] = Down ? weights[pair[i]] * v : iq_clamped_relu2(v);
        }
    }
}

template <uint32_t Type, bool Down>
__global__ __launch_bounds__(256, 3) void iq_fixed_decode_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table, uint64_t stride,
        int k, const int32_t * __restrict__ uniq, const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ pairs, const int32_t * __restrict__ count,
        const float * __restrict__ weights, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ out, bool local) {
    const int u = blockIdx.y;
    if (u >= *count) { return; }
    const int e = uniq[u];
    const uint8_t * base = table ? table[e] : W + e * stride;
    if (!base) { return; }

    // All warps above take the same early exits. Stage the codebook once
    // per active block to reuse it across 8 rows and all their tokens.
    __shared__ uint32_t grid[IqTraits<Type>::TAB];
    iq_load_tab_nosync<Type, true>(grid);
    __syncthreads();

    constexpr int rb = (Down ? 16 : 3) * IqTraits<Type>::B;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const auto * q = reinterpret_cast<const int2 *>(xq);
    const uint8_t * r = base + row * rb;
    const int end = offsets[u + 1];
    int p = offsets[u];
    for (; p + 1 < end; p += 2) {
        iq_fixed_rows<Type, Down, 2>(grid, r, row, k, p, pairs, weights, q, xd, out, local);
    }
    if (p < end) {
        iq_fixed_rows<Type, Down, 1>(grid, r, row, k, p, pairs, weights, q, xd, out, local);
    }
}

static bool iq_fixed_decode_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("MAYA_NC_IQ_FIXED");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}
