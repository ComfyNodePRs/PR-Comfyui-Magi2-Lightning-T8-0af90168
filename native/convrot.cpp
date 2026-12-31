// MAGI-2 ConvRot signed INT4 weights -> contiguous BF16 in the stored basis.
// AVX2 is selected by the Python caller. No torch headers or runtime required.
#include <cstdint>
#include <immintrin.h>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef T8_EXPORT
#ifdef _WIN32
#define T8_EXPORT __declspec(dllexport)
#else
#define T8_EXPORT __attribute__((visibility("default")))
#endif
#endif

namespace {

// The upper half of each float plus round-to-nearest, ties-to-even. Match
// torch's CPU 0xffff representation for NaN, including 0 * infinite scales.
inline __m256i bf16_bits(__m256 values) {
    const __m256i bits = _mm256_castps_si256(values);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    const __m256i abs_bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    const __m256i nan = _mm256_cmpgt_epi32(abs_bits, _mm256_set1_epi32(0x7f800000));
    return _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0xffff), nan);
}

inline void write_half(__m256i codes, __m256i lut_lo, __m256i lut_hi, uint16_t* dst) {
    const __m256i lo = _mm256_shuffle_epi8(lut_lo, codes);
    const __m256i hi = _mm256_shuffle_epi8(lut_hi, codes);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_unpacklo_epi8(lo, hi));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), _mm256_unpackhi_epi8(lo, hi));
}

inline void unpack_row(const int8_t* src, float scale, uint16_t* dst, int64_t bytes) {
    // There are just sixteen possible products per row. Compute them once,
    // then use byte shuffles for both BF16 bytes instead of expanding to FP32.
    const __m256 s = _mm256_set1_ps(scale);
    const __m256i positive = bf16_bits(_mm256_mul_ps(s, _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7)));
    const __m256i negative = bf16_bits(_mm256_mul_ps(s, _mm256_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1)));
    const __m256i table = _mm256_permute4x64_epi64(_mm256_packus_epi32(positive, negative), 0xd8);
    const __m256i by_byte = _mm256_shuffle_epi8(table, _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15));
    const __m256i lut_lo = _mm256_permute4x64_epi64(by_byte, _MM_SHUFFLE(2, 0, 2, 0));
    const __m256i lut_hi = _mm256_permute4x64_epi64(by_byte, _MM_SHUFFLE(3, 1, 3, 1));
    const __m256i mask = _mm256_set1_epi8(15);
    int64_t i = 0;
    for (; i + 32 <= bytes; i += 32) {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        // Put alternate 4-byte groups in opposite AVX2 lanes. The two
        // lane-local interleaves below then produce four sequential stores.
        const __m256i q = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
        const __m256i even = _mm256_and_si256(q, mask);
        const __m256i odd = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask);
        write_half(_mm256_unpacklo_epi8(even, odd), lut_lo, lut_hi, dst + 2 * i);
        write_half(_mm256_unpackhi_epi8(even, odd), lut_lo, lut_hi, dst + 2 * i + 32);
    }
    if (i < bytes) {
        alignas(32) uint16_t tail[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tail), table);
        for (; i < bytes; ++i) {
            const uint8_t q = static_cast<uint8_t>(src[i]);
            dst[2 * i] = tail[q & 15];
            dst[2 * i + 1] = tail[q >> 4];
        }
    }
}
}  // namespace

extern "C" T8_EXPORT int t8_convrot(const int8_t* packed, const float* scales,
                                    uint16_t* out, int64_t rows, int64_t columns) {
    if (rows < 0 || columns < 0 || (columns & 1)) return -1;
    if (rows == 0 || columns == 0) return 0;
    if (!packed || !scales || !out) return -1;
    if (rows > (std::numeric_limits<int64_t>::max)() / 2 / columns) return -1;
    const int64_t stride = columns / 2;
#ifdef _OPENMP
    // Avoid nested parallelism and excessive memory-bandwidth contention.
    int threads = omp_in_parallel() ? 1 : omp_get_max_threads();
    if (threads > 8) threads = 8;
    if (threads > rows) threads = static_cast<int>(rows);
    const int64_t chunks = 1 + (rows * columns - 1) / 262144;
    if (threads > chunks) threads = static_cast<int>(chunks);
#pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
#endif
    for (int64_t row = 0; row < rows; ++row) {
        unpack_row(packed + row * stride, scales[row], out + row * columns, stride);
    }
    return 0;
}
