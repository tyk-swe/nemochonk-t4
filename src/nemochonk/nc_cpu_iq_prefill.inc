// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Prepared expert blocks for the CPU lane. IQ2_S retains the signs and
// expands grid indices to 2-bit levels. IQ3 levels plus sign fit in a nibble.
// The scales and order of the 256-weight blocks stay unchanged.
namespace prepared {
bool supported(uint32_t t) { return t == T_IQ2_S || t == T_IQ3_S || t == T_IQ3_XXS; }
static size_t stride(uint32_t t) { return t == T_IQ2_S ? 106u : 134u; }
static size_t raw_size(uint32_t t) { return t == T_IQ2_S ? 82u : t == T_IQ3_S ? 110u : 98u; }

// The three Q2 magnitudes (8,25,43) map to 0,1,2 via >>4. For
// IQ3_S (odd, 1..15) >>1 gives the level. For IQ3_XXS (4,12,..52,62)
// >>3 gives the level, including for the nonuniform last entry.
void pack(uint32_t type, const uint8_t * src, uint8_t * dst, int nblocks) {
    for (int sb = 0; sb < nblocks; ++sb) {
        const uint8_t * w = src + sb * raw_size(type);
        uint8_t * out = dst + sb * stride(type);
        if (type == T_IQ2_S) {
            for (int i = 0; i < 32; ++i) {
                const int j = w[2 + i] | (((w[66 + i / 4] >> (2 * (i % 4))) & 3) << 8);
                const uint64_t g = iq2s_grid[j];
                const uint64_t levels = (g >> 4) & 0x0303030303030303ULL;
                uint64_t v = i < 8 ? 0 : le64(out + 8 * (i % 8));
                v |= levels << (2 * (i / 8));
                std::memcpy(out + 8 * (i % 8), &v, 8);
            }
            std::memcpy(out + 64, w + 34, 32);
            std::memcpy(out + 96, w + 74, 8);
            std::memcpy(out + 104, w, 2);
        } else {
            for (int i = 0; i < 32; ++i) {
                uint64_t v = 0;
                unsigned signs;
                if (type == T_IQ3_S) {
                    const int h = (w[66 + i / 4] >> (2 * (i % 4))) & 3;
                    const int j0 = w[2 + 2 * i] | ((h & 1) << 8);
                    const int j1 = w[3 + 2 * i] | ((h >> 1) << 8);
                    v = ((uint64_t)iq3s_grid[j1] << 32) | iq3s_grid[j0];
                    v = (v >> 1) & 0x0707070707070707ULL;
                    signs = w[74 + i];
                } else {
                    const int j0 = w[2 + 2 * i], j1 = w[3 + 2 * i];
                    v = ((uint64_t)iq3xxs_grid[j1] << 32) | iq3xxs_grid[j0];
                    v = (v >> 3) & 0x0707070707070707ULL;
                    signs = ksigns_iq2xs[(le32(w + 66 + 4 * (i / 4)) >> (7 * (i % 4))) & 127];
                }
                const int off = 8 * (i % 8) + (i / 16) * 64;
                uint64_t u = (i & 8) ? le64(out + off) : 0;
#if defined(__BMI2__)
                v |= _pdep_u64(signs, 0x0808080808080808ULL);
#else
                for (int bit = 0; bit < 8; ++bit) {
                    v |= uint64_t((signs >> bit) & 1u) << (8 * bit + 3);
                }
#endif
                u |= v << ((i & 8) ? 4 : 0);
                std::memcpy(out + off, &u, 8);
            }
            for (int i = 0; i < 4; i++) {
                out[128 + i] = type == T_IQ3_S ? w[106 + i] : (w[69 + i * 8] >> 4) | (w[73 + i * 8] & 0xf0);
            }
            std::memcpy(out + 132, w, 2);
        }
    }
}
using avx512bw::f16_hw;
using avx512bw::fold512;
using avx512bw::hsum256;
template <int NT, bool IQ2>
NC_BW_ATTR void rows(uint32_t type, const uint8_t * w, int nb, const IqQ8K * const * y, float * const * ys, int r0,
                     int r1, bool skip) {
    const IqTabs & T = iq_tabs();
    constexpr int B = IQ2 ? 106 : 134;
    const __m512i levels =
            IQ2 ? _mm512_set1_epi32(0x002b1908)
                : _mm512_broadcast_i32x4(
                          type == T_IQ3_S ? _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15)
                                          : _mm_setr_epi8(4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44,
                                                          -52, -62));
    const float scale = IQ2 ? 0.125f : type == T_IQ3_S ? 1.0f : 0.25f;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t)r * nb * B;
        __m256 accf[NT];
        for (int i = 0; i < NT; ++i) {
            accf[i] = _mm256_setzero_ps();
        }
        for (int sb = 0; sb < nb; ++sb) {
            if (skip) {
                int any = 0;
                for (int t = 0; t < NT; ++t) {
                    any |= y[t][sb].nz;
                }
                if (!any) {
                    continue;
                }
            }
            const uint8_t * blk = rp + (size_t)sb * B;
            _mm_prefetch(reinterpret_cast<const char *>(blk + B * 6), _MM_HINT_T0);
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) {
                acc[t] = _mm512_setzero_si512();
            }
            const __m512i codes = _mm512_loadu_si512(blk);
            const __m512i codes2 = IQ2 ? codes : _mm512_loadu_si512(blk + 64);
            const __m128i sc =
                    IQ2 ? _mm_cvtsi64_si128((long long)le64(blk + 96)) : _mm_cvtsi32_si128((int)le32(blk + 128));
            const __m128i nibs = _mm_and_si128(_mm_unpacklo_epi8(sc, _mm_srli_epi16(sc, 4)), _mm_set1_epi8(15));
            const __m512i z = _mm512_castsi256_si512(
                    _mm256_cvtepu8_epi16(_mm_or_si128(_mm_add_epi8(nibs, nibs), _mm_set1_epi8(1))));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int p = 0; p < 4; p++) {
                __m512i g, cv;
                __mmask64 neg;
                if constexpr (IQ2) {
                    const __m512i idx = _mm512_and_si512(_mm512_srli_epi16(codes, 2 * p), _mm512_set1_epi8(3));
                    g = _mm512_shuffle_epi8(levels, idx);
                    neg = le64(blk + 64 + 8 * p);
                    cv = _mm512_permutexvar_epi16(_mm512_load_si512(T.swi2s[p]), z);
                } else {
                    const __m512i cd = p < 2 ? codes : codes2;
                    const __m512i ww = _mm512_shuffle_epi8(
                            levels, _mm512_and_si512(_mm512_srli_epi16(cd, 4 * (p & 1)), _mm512_set1_epi8(15)));
                    g = _mm512_abs_epi8(ww);
                    neg = _mm512_movepi8_mask(ww);
                    cv = _mm512_permutexvar_epi16(
                            _mm512_add_epi16(_mm512_set_epi64(0x0001000100010001LL, 0x0001000100010001LL,
                                                              0x0001000100010001LL, 0x0001000100010001LL, 0, 0, 0, 0),
                                             _mm512_set1_epi16(p * 2)),
                            z);
                }
                for (int t = 0; t < NT; ++t) {
                    const __m512i x = _mm512_load_si512(y[t][sb].qs + p * 64);
                    const __m512i sx = _mm512_mask_sub_epi8(x, neg, _mm512_setzero_si512(), x);
                    acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(g, sx), cv);
                }
            }
            const float d = f16_hw(le16(blk + B - 2));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            ys[t][r - r0] = scale * hsum256(accf[t]);
        }
    }
}
void dispatch(uint32_t type, const uint8_t * w, size_t, int k, int r0, int r1, const uint8_t * const * acts, int c,
              float * const * ys, bool skip) {
    const IqQ8K * y[8];
    for (int i = 0; i < c; ++i) {
        y[i] = reinterpret_cast<const IqQ8K *>(acts[i]);
    }
    auto run = [&](auto count) {
        constexpr int n = decltype(count)::value;
        if (type == T_IQ2_S) {
            rows<n, true>(type, w, k / 256, y, ys, r0, r1, skip);
        } else {
            rows<n, false>(type, w, k / 256, y, ys, r0, r1, skip);
        }
    };
    switch (c) {
    case 1:
        run(std::integral_constant<int, 1>{});
        break;
    case 2:
        run(std::integral_constant<int, 2>{});
        break;
    case 3:
        run(std::integral_constant<int, 3>{});
        break;
    case 4:
        run(std::integral_constant<int, 4>{});
        break;
    case 5:
        run(std::integral_constant<int, 5>{});
        break;
    case 6:
        run(std::integral_constant<int, 6>{});
        break;
    case 7:
        run(std::integral_constant<int, 7>{});
        break;
    case 8:
        run(std::integral_constant<int, 8>{});
        break;
    }
}
} // namespace prepared
