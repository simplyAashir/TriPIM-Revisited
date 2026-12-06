// =============================================================================
// kernels.h  -  set-intersection kernels |A ∩ B| for sorted, duplicate-free
//               lists of vertex ids. All kernels return 64-bit counts.
//
//   K0 merge      : two pointers (paper's "Base" DPU kernel).
//   K1 bs_restart : for every key of B, binary search in the WHOLE list A,
//                   always restarting at A[0] (paper's "BS" DPU kernel,
//                   task_tc_bs.c lines 119-126). Keys come from B whatever
//                   the lengths are - exactly like the released code.
//   K2 gallop     : keys from the SHORTER list; each search starts where the
//                   last one ended and grows its step 1,2,4,... (galloping).
//                   Never more probes than K1 (fixes W4a and W4b).
//   K3 adaptive   : gallop when one list is much longer (ratio > 16),
//                   otherwise scalar merge.
//   K4 avx2_merge : merge on blocks of 8 ids with AVX2 (8x8 all-pairs compare
//                   by rotating one register 7 times). SIMD from the course.
//   K5 adaptive_simd : gallop when skewed, otherwise AVX2 merge.
//
// Build with -DTC_COUNT_OPS to count element comparisons / probes in a
// thread-local counter (used for the "work done" experiment only, because
// counting slows the kernels down).
// =============================================================================
#pragma once

#include <cstddef>
#include <immintrin.h>

#include "common.h"

#ifdef TC_COUNT_OPS
inline thread_local uint64_t tl_ops = 0;
#define OPS(x) (tl_ops += (x))
#else
#define OPS(x) ((void)0)
#endif

enum Kernel { K_MERGE = 0, K_BS_RESTART, K_GALLOP, K_ADAPTIVE, K_AVX2, K_ADAPTIVE_SIMD, K_COUNT };
static const char *kernel_name[K_COUNT] = {"K0_merge", "K1_bs_restart", "K2_gallop",
                                           "K3_adaptive", "K4_avx2_merge", "K5_adaptive_avx2"};

// ----------------------------------------------------------------- K0 -------
inline count_t isect_merge(const vid_t *a, size_t la, const vid_t *b, size_t lb) {
    size_t i = 0, j = 0;
    count_t c = 0;
    while (i < la && j < lb) {
        OPS(1);
        vid_t x = a[i], y = b[j];
        if (x < y) i++;
        else if (x > y) j++;
        else { c++; i++; j++; }
    }
    return c;
}

// ----------------------------------------------------------------- K1 -------
// Same loop as binarySearch() in the released task_tc_bs.c.
inline count_t isect_bs_restart(const vid_t *a, size_t la, const vid_t *b, size_t lb) {
    count_t c = 0;
    for (size_t k = 0; k < lb; k++) {
        vid_t key = b[k];
        long left = 0, right = (long)la - 1;
        while (left <= right) {
            OPS(1);
            long mid = left + ((right - left) >> 1);
            vid_t cur = a[mid];
            if (cur == key) { c++; break; }
            if (cur < key) left = mid + 1; else right = mid - 1;
        }
    }
    return c;
}

// ----------------------------------------------------------------- K2 -------
inline count_t isect_gallop(const vid_t *a, size_t la, const vid_t *b, size_t lb) {
    if (la < lb) { std::swap(a, b); std::swap(la, lb); }   // a = long, b = short keys
    count_t c = 0;
    size_t lo = 0;
    for (size_t k = 0; k < lb && lo < la; k++) {
        vid_t key = b[k];
        // gallop: find hi with a[hi] >= key, starting at lo
        size_t step = 1, hi = lo;
        OPS(1);
        if (a[lo] < key) {
            while (true) {
                hi = lo + step;
                OPS(1);
                if (hi >= la) { hi = la; break; }
                if (a[hi] >= key) break;
                lo = hi;
                step <<= 1;
            }
            // binary search in (lo, hi]
            size_t L = lo + 1, R = hi;   // first index in [L,R) with a[idx] >= key, R if none
            while (L < R) {
                OPS(1);
                size_t mid = L + ((R - L) >> 1);
                if (a[mid] < key) L = mid + 1; else R = mid;
            }
            lo = L;
        }
        if (lo < la && a[lo] == key) { c++; lo++; }
    }
    return c;
}

// ----------------------------------------------------------------- K3 -------
inline count_t isect_adaptive(const vid_t *a, size_t la, const vid_t *b, size_t lb) {
    size_t s = la < lb ? la : lb, l = la < lb ? lb : la;
    if (s == 0) return 0;
    if (l > 16 * s) return isect_gallop(a, la, b, lb);
    return isect_merge(a, la, b, lb);
}

// ----------------------------------------------------------------- K4 -------
// AVX2: compare 8 ids of A with 8 ids of B in one step. B's register is
// rotated 7 times so that every pair (a_i, b_j) of the two blocks is compared.
// Then the block whose last element is smaller moves forward (or both).
__attribute__((target("avx2,popcnt")))
inline count_t isect_avx2(const vid_t *a, size_t la, const vid_t *b, size_t lb) {
    size_t i = 0, j = 0;
    count_t c = 0;
    if (la >= 8 && lb >= 8) {
        const __m256i rot = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
        while (i + 8 <= la && j + 8 <= lb) {
            OPS(8);
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
            __m256i m = _mm256_cmpeq_epi32(va, vb);
            vb = _mm256_permutevar8x32_epi32(vb, rot); m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_permutevar8x32_epi32(vb, rot); m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_permutevar8x32_epi32(vb, rot); m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_permutevar8x32_epi32(vb, rot); m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_permutevar8x32_epi32(vb, rot); m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_permutevar8x32_epi32(vb, rot); m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_permutevar8x32_epi32(vb, rot); m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            c += __builtin_popcount((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(m)));
            vid_t amax = a[i + 7], bmax = b[j + 7];
            if (amax <= bmax) i += 8;
            if (bmax <= amax) j += 8;
        }
    }
    return c + isect_merge(a + i, la - i, b + j, lb - j);   // scalar tail
}

// ----------------------------------------------------------------- K5 -------
inline count_t isect_adaptive_simd(const vid_t *a, size_t la, const vid_t *b, size_t lb) {
    size_t s = la < lb ? la : lb, l = la < lb ? lb : la;
    if (s == 0) return 0;
    if (l > 16 * s) return isect_gallop(a, la, b, lb);
    return isect_avx2(a, la, b, lb);
}

// Run-time dispatch. Kept outside the hot loops: callers use templates.
template <int K>
inline count_t isect(const vid_t *a, size_t la, const vid_t *b, size_t lb) {
    if constexpr (K == K_MERGE) return isect_merge(a, la, b, lb);
    else if constexpr (K == K_BS_RESTART) return isect_bs_restart(a, la, b, lb);
    else if constexpr (K == K_GALLOP) return isect_gallop(a, la, b, lb);
    else if constexpr (K == K_ADAPTIVE) return isect_adaptive(a, la, b, lb);
    else if constexpr (K == K_AVX2) return isect_avx2(a, la, b, lb);
    else return isect_adaptive_simd(a, la, b, lb);
}

// Calls f.template operator()<K>() for the kernel chosen at run time.
template <class F>
inline auto dispatch_kernel(int k, F &&f) {
    switch (k) {
        case K_MERGE: return f.template operator()<K_MERGE>();
        case K_BS_RESTART: return f.template operator()<K_BS_RESTART>();
        case K_GALLOP: return f.template operator()<K_GALLOP>();
        case K_ADAPTIVE: return f.template operator()<K_ADAPTIVE>();
        case K_AVX2: return f.template operator()<K_AVX2>();
        default: return f.template operator()<K_ADAPTIVE_SIMD>();
    }
}

inline int kernel_from_name(const std::string &s) {
    for (int k = 0; k < K_COUNT; k++)
        if (s == kernel_name[k] || s == std::string(kernel_name[k]).substr(0, 2)) return k;
    return std::atoi(s.c_str());
}
