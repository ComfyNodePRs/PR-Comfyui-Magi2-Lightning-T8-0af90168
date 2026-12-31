// Fuse GGML block expansion, scaling and round-to-nearest-even BF16 stores.
// Callers validate the input and output sizes and AVX2/F16C support.
#include <cstdint>
#include <immintrin.h>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#define T8_EXPORT __declspec(dllexport)
#else
#define T8_EXPORT __attribute__((visibility("default")))
#endif

namespace {
inline float half_value(const uint8_t* ptr) {
    const int h = ptr[0] | (int(ptr[1]) << 8);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
inline __m256i eight(const uint8_t* ptr) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr)));
}
inline void store(uint16_t* ptr, __m256 v) {
    const auto bits = _mm256_castps_si256(v);
    const auto odd = _mm256_and_si256(_mm256_srli_epi32(bits,16), _mm256_set1_epi32(1));
    const auto r = _mm256_add_epi32(bits, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff)));
    const auto nan = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    const auto w = _mm256_blendv_epi8(_mm256_srli_epi32(r,16), _mm256_set1_epi32(65535),
                                      _mm256_castps_si256(nan));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr),
        _mm_packus_epi32(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w,1)));
}
template<bool q5> inline void q45_block(const uint8_t* b, uint16_t* dst) {
    const float d = half_value(b), dm = half_value(b + 2);
    for (int sub = 0; sub < 8; ++sub) {
        const int x = sub & 3;
        const int a = b[4+x], m = b[8+x], t = b[12+x];
        const int sc = sub < 4 ? a & 63 : (t & 15) | ((a >> 6) << 4);
        const int mn = sub < 4 ? m & 63 : (t >> 4) | ((m >> 6) << 4);
        const auto scale = _mm256_set1_ps(d * sc);
        const auto minimum = _mm256_set1_ps(dm * mn);
        const auto lo = b + (q5 ? 48 : 16) + 32 * (sub / 2);
        for (int j = 0; j < 32; j += 8) {
            auto codes = eight(lo + j);
            if (sub & 1) codes = _mm256_srli_epi32(codes, 4);
            codes = _mm256_and_si256(codes, _mm256_set1_epi32(15));
            if (q5) {
                auto hi = _mm256_srl_epi32(eight(b + 16 + j), _mm_cvtsi32_si128(sub));
                hi = _mm256_and_si256(hi, _mm256_set1_epi32(1));
                codes = _mm256_or_si256(codes, _mm256_slli_epi32(hi, 4));
            }
            auto values = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(codes));
            store(dst + sub*32 + j, _mm256_sub_ps(values, minimum));
        }
    }
}
inline void q6_block(const uint8_t* b, uint16_t* dst) {
    const float d = half_value(b+208);
    for (int j = 0; j < 256; j += 8) {
        auto lo = eight(b + (j / 128)*64 + j%64);
        auto hi = eight(b + 128 + (j / 128)*32 + j%32);
        const auto s = _mm256_set1_ps(d * static_cast<int8_t>(b[192 + j/16]));
        if (j & 64) lo = _mm256_srli_epi32(lo, 4);
        lo = _mm256_and_si256(lo, _mm256_set1_epi32(15));
        hi = _mm256_srl_epi32(hi, _mm_cvtsi32_si128(((j/32) & 3)*2));
        hi = _mm256_and_si256(hi, _mm256_set1_epi32(3));
        const auto u = _mm256_or_si256(lo, _mm256_slli_epi32(hi, 4));
        auto codes = _mm256_sub_epi32(u, _mm256_set1_epi32(32));
        store(dst+j, _mm256_mul_ps(s, _mm256_cvtepi32_ps(codes)));
    }
}
inline void q8_block(const uint8_t* b, uint16_t* dst) {
    auto d = _mm256_set1_ps(half_value(b));
    for (int j = 0; j < 32; j += 8) {
        auto codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b+2+j)));
        store(dst+j, _mm256_mul_ps(d, _mm256_cvtepi32_ps(codes)));
    }
}
}

extern "C" T8_EXPORT int t8_gguf(const uint8_t* raw, uint16_t* out, int64_t n, int stride) {
    if (n < 0 || (stride != 34 && stride != 144 && stride != 176 && stride != 210)) return -1;
    if (n == 0) return 0;
    const int width = stride == 34 ? 32 : 256;
    if (!raw || !out || n > (std::numeric_limits<int64_t>::max)()/2/width) return -1;
#ifdef _OPENMP
    int threads = omp_in_parallel() ? 1 : omp_get_max_threads();
    if (threads > 8) threads = 8;
    const int64_t chunks = 1 + (n*width - 1)/262144;
    if (threads > chunks) threads = static_cast<int>(chunks);
#pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
        auto* p = raw + stride*i;
        auto* q = out + width*i;
        switch (stride) {
            case 34: q8_block(p, q); break;
            case 144: q45_block<false>(p, q); break;
            case 176: q45_block<true>(p, q); break;
            case 210: q6_block(p, q); break;
        }
    }
    return 0;
}
