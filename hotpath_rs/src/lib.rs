// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Rust Edition 2024 + baseline AArch64 NEON128 hotpaths for libminikin.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

const MAX_UNICODE_CODE_POINT: u32 = 0x0010_FFFF;
const LOG_VALUES_PER_PAGE: u32 = 8;
const PAGE_MASK: u32 = (1 << LOG_VALUES_PER_PAGE) - 1;
const LOG_BITS_PER_EL: u32 = 5;
const EL_MASK: u32 = (1 << LOG_BITS_PER_EL) - 1;
const WORDS_PER_PAGE: usize = 1 << (LOG_VALUES_PER_PAGE - LOG_BITS_PER_EL); // 8
const K_NOT_FOUND: u32 = u32::MAX;

#[cfg(target_arch = "aarch64")]
#[inline]
fn sum_f32_slice(slice: &[f32]) -> f32 {
    let n = slice.len();
    let ptr = slice.as_ptr();
    let mut i = 0usize;
    // SAFETY: Baseline AArch64 NEON128 intrinsics; pointer bounds verified by `i + 8 <= n` / `i + 4 <= n`.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        while i + 8 <= n {
            acc0 = vaddq_f32(acc0, vld1q_f32(ptr.add(i)));
            acc1 = vaddq_f32(acc1, vld1q_f32(ptr.add(i + 4)));
            i += 8;
        }
        acc0 = vaddq_f32(acc0, acc1);
        if i + 4 <= n {
            acc0 = vaddq_f32(acc0, vld1q_f32(ptr.add(i)));
            i += 4;
        }
        let mut total = vaddvq_f32(acc0);
        while i < n {
            let v = *ptr.add(i);
            if v != 0.0 {
                total += v;
            }
            i += 1;
        }
        total
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn sum_f32_slice(slice: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for &v in slice {
        if v != 0.0 {
            total += v;
        }
    }
    total
}

/// Sum advances[0..len] and locate the last non-zero entry (if any).
///
/// # Safety
/// - If `len > 0`, `advances` must be valid for reads of `len` `f32` elements.
/// - `out_advance`, `out_last_nonzero_rel`, and `out_last_nonzero_val` must be valid, non-null
///   writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minikin_rs_sum_run_advance(
    advances: *const f32,
    len: usize,
    out_advance: *mut f32,
    out_last_nonzero_rel: *mut usize,
    out_last_nonzero_val: *mut f32,
) -> u8 {
    if out_advance.is_null() || out_last_nonzero_rel.is_null() || out_last_nonzero_val.is_null() {
        return 0;
    }
    if len == 0 || advances.is_null() {
        // SAFETY: Output pointers verified non-null above.
        unsafe {
            *out_advance = 0.0;
            *out_last_nonzero_rel = 0;
            *out_last_nonzero_val = 0.0;
        }
        return 0;
    }

    // SAFETY: Caller guarantees `advances` points to `len` readable `f32` values.
    let slice = unsafe { core::slice::from_raw_parts(advances, len) };
    let total = sum_f32_slice(slice);

    // Reverse scan for last non-zero entry (O(1) amortized in real text runs).
    let mut found = 0u8;
    let mut last_idx = 0usize;
    let mut last_val = 0.0f32;
    for (idx, &v) in slice.iter().enumerate().rev() {
        if v != 0.0 {
            found = 1;
            last_idx = idx;
            last_val = v;
            break;
        }
    }

    // SAFETY: Output pointers verified non-null above.
    unsafe {
        *out_advance = total;
        *out_last_nonzero_rel = last_idx;
        *out_last_nonzero_val = last_val;
    }
    found
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn first_nonzero_word_in_page(page_ptr: *const u32) -> Option<(usize, u32)> {
    // SAFETY: Caller guarantees `page_ptr` points to 8 readable `u32` words (one 256-bit page).
    unsafe {
        let v0 = vld1q_u32(page_ptr);
        let v1 = vld1q_u32(page_ptr.add(4));
        if vmaxvq_u32(vorrq_u32(v0, v1)) == 0 {
            return None;
        }
        if vmaxvq_u32(v0) != 0 {
            for j in 0..4 {
                let w = *page_ptr.add(j);
                if w != 0 {
                    return Some((j, w));
                }
            }
        }
        for j in 4..WORDS_PER_PAGE {
            let w = *page_ptr.add(j);
            if w != 0 {
                return Some((j, w));
            }
        }
        None
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn first_nonzero_word_in_page(page_ptr: *const u32) -> Option<(usize, u32)> {
    // SAFETY: Caller guarantees `page_ptr` points to 8 readable `u32` words.
    unsafe {
        for j in 0..WORDS_PER_PAGE {
            let w = *page_ptr.add(j);
            if w != 0 {
                return Some((j, w));
            }
        }
        None
    }
}

/// NEON128-accelerated `SparseBitSet::nextSetBit`.
///
/// # Safety
/// - `bitmaps` and `indices` must be valid pointers from `SparseBitSet::MappableData` covering all
///   pages up to `(max_val + PAGE_MASK) >> LOG_VALUES_PER_PAGE`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minikin_rs_sparse_bitset_next_set_bit(
    bitmaps: *const u32,
    indices: *const u16,
    max_val: u32,
    zero_page_index: u16,
    from_index: u32,
) -> u32 {
    if bitmaps.is_null() || indices.is_null() || from_index >= max_val {
        return K_NOT_FOUND;
    }

    let from_page = from_index >> LOG_VALUES_PER_PAGE;
    // SAFETY: `from_index < max_val` guarantees `from_page < max_page` is in bounds of `indices`,
    // and every entry in `indices` points to a valid 8-word page in `bitmaps`.
    unsafe {
        let mut bitmap = bitmaps.add(*indices.add(from_page as usize) as usize);
        let offset = ((from_index & PAGE_MASK) >> LOG_BITS_PER_EL) as usize;
        let e = *bitmap.add(offset) & (!0u32 >> (from_index & EL_MASK));
        if e != 0 {
            return (from_index & !EL_MASK) + e.leading_zeros();
        }
        for j in (offset + 1)..WORDS_PER_PAGE {
            let w = *bitmap.add(j);
            if w != 0 {
                return (from_index & !PAGE_MASK)
                    + ((j as u32) << LOG_BITS_PER_EL)
                    + w.leading_zeros();
            }
        }

        let max_page = (max_val + PAGE_MASK) >> LOG_VALUES_PER_PAGE;
        for page in (from_page + 1)..max_page {
            let index = *indices.add(page as usize);
            if index == zero_page_index {
                continue;
            }
            bitmap = bitmaps.add(index as usize);
            if let Some((j, w)) = first_nonzero_word_in_page(bitmap) {
                return (page << LOG_VALUES_PER_PAGE)
                    + ((j as u32) << LOG_BITS_PER_EL)
                    + w.leading_zeros();
            }
        }
    }

    K_NOT_FOUND
}

#[inline]
fn push_range(out: &mut [u32], len: &mut usize, start: u32, end: u32) -> bool {
    if *len == 0 || out[*len - 1] < start {
        out[*len] = start;
        out[*len + 1] = end;
        *len += 2;
        true
    } else if out[*len - 1] == start {
        out[*len - 1] = end;
        true
    } else {
        false
    }
}

#[inline]
fn process_cmap12_pair(
    out: &mut [u32],
    len: &mut usize,
    start: u32,
    end: u32,
) -> Option<i32> {
    if end < start {
        return Some(-1);
    }
    if start > MAX_UNICODE_CODE_POINT {
        return Some(0);
    }
    if end > MAX_UNICODE_CODE_POINT {
        let hit_max = end == u32::MAX;
        let ok = push_range(out, len, start, MAX_UNICODE_CODE_POINT + 1);
        return Some(match (hit_max, ok) {
            (true, true) => 1,
            (true, false) => -3,
            (false, true) => 0,
            (false, false) => -2,
        });
    }
    if !push_range(out, len, start, end + 1) {
        return Some(-2);
    }
    None
}

/// NEON128-accelerated OpenType cmap Format 12 group decoder and range coalescer.
///
/// # Safety
/// - If `n_groups > 0`, `groups_be` must be valid for reads of `n_groups * 12` bytes, and
///   `out_ranges` must be valid for writes of `n_groups * 2` `u32` entries.
/// - `out_len` must be a valid, non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minikin_rs_cmap12_decode_groups(
    groups_be: *const u8,
    n_groups: u32,
    out_ranges: *mut u32,
    out_len: *mut u32,
) -> i32 {
    if out_len.is_null() {
        return -1;
    }
    if n_groups == 0 {
        // SAFETY: `out_len` checked non-null.
        unsafe { *out_len = 0 };
        return 0;
    }
    if groups_be.is_null() || out_ranges.is_null() {
        // SAFETY: `out_len` checked non-null.
        unsafe { *out_len = 0 };
        return -1;
    }

    let n = n_groups as usize;
    // SAFETY: Caller guarantees `out_ranges` has capacity `n * 2`.
    let out = unsafe { core::slice::from_raw_parts_mut(out_ranges, n * 2) };
    let mut len = 0usize;
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        // Process 4 groups (48 bytes) per iteration using vld3q_u32 + vrev32q_u8.
        while i + 4 <= n {
            let mut starts = [0u32; 4];
            let mut ends = [0u32; 4];
            // SAFETY: `i + 4 <= n` guarantees 48 readable bytes from `groups_be.add(i * 12)`.
            // On AArch64, `vld3q_u32` handles unaligned addresses (no strict alignment fault).
            unsafe {
                let p = groups_be.add(i * 12) as *const u32;
                let triples = vld3q_u32(p);
                let s_le = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(triples.0)));
                let e_le = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(triples.1)));
                vst1q_u32(starts.as_mut_ptr(), s_le);
                vst1q_u32(ends.as_mut_ptr(), e_le);
            }
            for lane in 0..4 {
                if let Some(code) = process_cmap12_pair(out, &mut len, starts[lane], ends[lane]) {
                    // SAFETY: `out_len` checked non-null.
                    unsafe { *out_len = len as u32 };
                    return code;
                }
            }
            i += 4;
        }
    }

    while i < n {
        // SAFETY: `i < n` guarantees 12 readable bytes at `groups_be.add(i * 12)`.
        let (start, end) = unsafe {
            let p = groups_be.add(i * 12);
            let s = u32::from_be_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
            let e = u32::from_be_bytes([*p.add(4), *p.add(5), *p.add(6), *p.add(7)]);
            (s, e)
        };
        if let Some(code) = process_cmap12_pair(out, &mut len, start, end) {
            // SAFETY: `out_len` checked non-null.
            unsafe { *out_len = len as u32 };
            return code;
        }
        i += 1;
    }

    // SAFETY: `out_len` checked non-null.
    unsafe { *out_len = len as u32 };
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_run_advance() {
        let data = [0.0f32, 1.5, 0.0, 2.5, 3.0, 0.0, 4.0, 0.0, 0.0, 5.25, 0.0];
        let mut total = 0.0;
        let mut last_idx = 0;
        let mut last_val = 0.0;
        // SAFETY: Valid stack references.
        let found = unsafe {
            minikin_rs_sum_run_advance(
                data.as_ptr(),
                data.len(),
                &mut total,
                &mut last_idx,
                &mut last_val,
            )
        };
        assert_eq!(found, 1);
        assert!((total - 16.25).abs() < 1e-6);
        assert_eq!(last_idx, 9);
        assert_eq!(last_val, 5.25);
    }

    #[test]
    fn test_sparse_bitset_next_set_bit() {
        // Page 0: zero page (index 0..8)
        // Page 1: bit 3 (0x1000_0000 in word 0) and bit 200 (word 6, bit 8 -> 1 << 23)
        let mut bitmaps = [0u32; 16];
        bitmaps[8] = 1u32 << (31 - 3);
        bitmaps[8 + 6] = 1u32 << (31 - 8);
        let indices = [0u16, 8u16];
        // SAFETY: Valid stack arrays.
        unsafe {
            assert_eq!(
                minikin_rs_sparse_bitset_next_set_bit(
                    bitmaps.as_ptr(),
                    indices.as_ptr(),
                    512,
                    0,
                    0
                ),
                256 + 3
            );
            assert_eq!(
                minikin_rs_sparse_bitset_next_set_bit(
                    bitmaps.as_ptr(),
                    indices.as_ptr(),
                    512,
                    0,
                    256 + 4
                ),
                256 + 6 * 32 + 8
            );
            assert_eq!(
                minikin_rs_sparse_bitset_next_set_bit(
                    bitmaps.as_ptr(),
                    indices.as_ptr(),
                    512,
                    0,
                    256 + 6 * 32 + 9
                ),
                K_NOT_FOUND
            );
        }
    }

    #[test]
    fn test_cmap12_decode_groups() {
        let mut groups = Vec::new();
        // Contiguous groups [0x20..=0x30] and [0x31..=0x40] should coalesce to [0x20, 0x41)
        // Separate group [0x100..=0x105] -> [0x100, 0x106)
        for &(s, e, g) in &[
            (0x20u32, 0x30u32, 1u32),
            (0x31, 0x40, 18),
            (0x100, 0x105, 40),
            (0x200, 0x202, 50),
            (0x300, 0x300, 60),
        ] {
            groups.extend_from_slice(&s.to_be_bytes());
            groups.extend_from_slice(&e.to_be_bytes());
            groups.extend_from_slice(&g.to_be_bytes());
        }
        let mut out = [0u32; 10];
        let mut out_len = 0u32;
        // SAFETY: Valid buffers.
        let rc = unsafe {
            minikin_rs_cmap12_decode_groups(groups.as_ptr(), 5, out.as_mut_ptr(), &mut out_len)
        };
        assert_eq!(rc, 0);
        assert_eq!(&out[..out_len as usize], &[0x20, 0x41, 0x100, 0x106, 0x200, 0x203, 0x300, 0x301]);
    }
}
