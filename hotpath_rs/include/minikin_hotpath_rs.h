/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Sum non-zero advances in advances[0..len] using AArch64 NEON128.
 * Returns 1 if at least one non-zero advance was found (writing its relative
 * index and value to out_last_nonzero_rel / out_last_nonzero_val), or 0 if all
 * entries are 0.0f.
 */
uint8_t minikin_rs_sum_run_advance(const float* advances, size_t len, float* out_advance,
                                   size_t* out_last_nonzero_rel, float* out_last_nonzero_val);

/**
 * NEON128-accelerated SparseBitSet::nextSetBit over 256-bit (8 x uint32_t) pages.
 * Returns the next set bit index >= from_index, or UINT32_MAX (kNotFound).
 */
uint32_t minikin_rs_sparse_bitset_next_set_bit(const uint32_t* bitmaps, const uint16_t* indices,
                                               uint32_t max_val, uint16_t zero_page_index,
                                               uint32_t from_index);

/**
 * NEON128-accelerated OpenType cmap Format 12 group decoder + range coalescer.
 * groups_be points to n_groups * 12 bytes of big-endian (start, end, glyph) triples.
 * out_ranges must have capacity for at least n_groups * 2 uint32_t entries.
 *
 * Return codes:
 *   0  = OK
 *   1  = OK, end == 0xFFFFFFFF observed (caller should log 62134807)
 *  -1  = invalid range end < start (caller should log 26413177)
 *  -2  = unordered range prev_end > start (caller should log 32178311)
 *  -3  = end == 0xFFFFFFFF observed AND unordered range (log 62134807 then 32178311)
 */
int32_t minikin_rs_cmap12_decode_groups(const uint8_t* groups_be, uint32_t n_groups,
                                        uint32_t* out_ranges, uint32_t* out_len);

#ifdef __cplusplus
}
#endif
