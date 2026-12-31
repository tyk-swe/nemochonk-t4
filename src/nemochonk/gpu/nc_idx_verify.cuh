// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Q8 indexer for one-GPU MTP verification, without index striping.
// Keep the query tile in lane registers across the key scan. One warp
// computes one score for each query, in the same FP32 order as the
// batched reference scorer. Extra rows on the last tile are masked.
template <int Rows>
__global__ void indexer_q8_reg_kernel(const float * __restrict__ q, const float * __restrict__ w,
                                      const uint8_t * __restrict__ keys, float * __restrict__ scores, int pitch,
                                      int count, int visible, int tbase, const int64_t * __restrict__ d_pos) {
    const int lane = threadIdx.x & 31;
    const int first = (int)blockIdx.y * Rows;
    const int start = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int step = (gridDim.x * blockDim.x) >> 5;
    const int n0 = d_pos ? (int)(*d_pos + tbase + 1) : visible;
    const int end = n0 + min(count, first + Rows) - 1;
    float4 qv[Rows][4], weight[Rows];
#pragma unroll
    for (int i = 0; i < Rows; i++) {
        int t = min(first + i, count - 1);
#pragma unroll
        for (int h = 0; h < 4; h++) {
            qv[i][h] = __ldg(reinterpret_cast<const float4 *>(q) + (t * 4 + h) * 32 + lane);
        }
        weight[i] = __ldg(reinterpret_cast<const float4 *>(w) + t);
    }
    for (int n = start; n < end; n += step) {
        float4 kv;
        if constexpr (Rows == 1) {
            nc_load_idx_k_128_lane4(keys, n, 2, lane, kv.x, kv.y, kv.z, kv.w);
        } else {
            // Two alternating alignments in a 34-byte Q8 block. Only fetch
            // the next word when this lane spans it, staying inside the row.
            const int block = lane >> 3;
            const uint8_t * data = keys + (size_t)n * 136;
            const uint16_t scale = __ldg(reinterpret_cast<const uint16_t *>(data) + block * 17);
            const float d = __half2float(*reinterpret_cast<const __half *>(&scale));
            const uint32_t * ptr = reinterpret_cast<const uint32_t *>(data) + lane + ((block + 1) >> 1);
            const uint32_t lo = __ldg(ptr), hi = __ldg(ptr + ((block & 1) == 0));
            const uint32_t word = (block & 1) ? lo : __byte_perm(lo, hi, 0x5432u);
            nc_idx_decode_four_q8(word, d, kv.x, kv.y, kv.z, kv.w);
        }
#pragma unroll
        for (int i = 0; i < Rows; i++) {
            float dot[4];
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float4 a = qv[i][h];
                dot[h] = a.x * kv.x + a.y * kv.y + a.z * kv.z + a.w * kv.w;
            }
            // The first two butterfly rounds assign a different query head
            // to each eight-lane subgroup, retaining the original sum tree.
            constexpr unsigned mask = 0xffffffffu;
            bool hi = (lane & 16) != 0;
            float a = (hi ? dot[2] : dot[0]) + __shfl_xor_sync(mask, hi ? dot[0] : dot[2], 16);
            float b = (hi ? dot[3] : dot[1]) + __shfl_xor_sync(mask, hi ? dot[1] : dot[3], 16);
            bool odd = (lane & 8) != 0;
            float val = (odd ? b : a) + __shfl_xor_sync(mask, odd ? a : b, 8);
            val += __shfl_down_sync(mask, val, 4);
            val += __shfl_down_sync(mask, val, 2);
            val += __shfl_down_sync(mask, val, 1);
            dot[0] = val;
            dot[1] = __shfl_sync(mask, val, 8);
            dot[2] = __shfl_sync(mask, val, 16);
            dot[3] = __shfl_sync(mask, val, 24);
            float sum = 0.f;
            const float4 wt = weight[i];
            if (dot[0] > 0.f) {
                sum += wt.x * dot[0];
            }
            if (dot[1] > 0.f) {
                sum += wt.y * dot[1];
            }
            if (dot[2] > 0.f) {
                sum += wt.z * dot[2];
            }
            if (dot[3] > 0.f) {
                sum += wt.w * dot[3];
            }
            if (lane == 0 && first + i < count && n < n0 + first + i) {
                scores[(first + i) * pitch + n] = sum;
            }
        }
    }
}

template <int Rows, int Threads>
void launch_indexer_q8_reg(const float * q, const float * w, const uint8_t * keys, float * scores, int pitch, int count,
                           int visible, int tbase, const int64_t * d_pos, int sm, cudaStream_t st) {
    const dim3 grid((unsigned)std::max(1, sm * (1024 / Threads)), (unsigned)((count + Rows - 1) / Rows), 1u);
    indexer_q8_reg_kernel<Rows><<<grid, Threads, 0, st>>>(q, w, keys, scores, pitch, count, visible, tbase, d_pos);
}
