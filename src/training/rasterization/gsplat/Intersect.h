/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "TileBatch.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    void launch_intersect_tile_kernel(
        // inputs
        const float* means2d,        // [C, N, 2] or [nnz, 2]
        const int32_t* radii,        // [C, N, 2] or [nnz, 2]
        const float* depths,         // [C, N] or [nnz]
        const int64_t* camera_ids,   // [nnz] optional (nullptr for dense)
        const int64_t* gaussian_ids, // [nnz] optional (nullptr for dense)
        uint32_t C,
        uint32_t N,   // gaussians per camera (for dense)
        uint32_t nnz, // total non-zeros (for packed)
        bool packed,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        const int64_t* cum_tiles_per_gauss, // [C, N] or [nnz] optional (nullptr for first pass)
        // outputs
        int32_t* tiles_per_gauss, // [C, N] or [nnz] optional (for first pass)
        int64_t* isect_ids,       // [n_isects] optional (for second pass)
        int32_t* flatten_ids,     // [n_isects] optional (for second pass)
        cudaStream_t stream = nullptr,
        int64_t max_isects = -1, TileRange tiles = {},
        const int32_t* order = nullptr,           // [packed ? nnz : C * N] optional: element visited by thread k
        const float* conics = nullptr,            // [C, N, 3] optional: cull tiles the ellipse misses
        const uint32_t* tile_sub_masks = nullptr, // [C, tile_height, tile_width] optional: live sub-tiles
        uint32_t* isect_keys32 = nullptr,         // optional 32-bit packed pair output
        uint32_t mask_bits = 0);                  // sub-tile mask bit count in low bits of isect_keys32

    void launch_intersect_count_rows_kernel(
        const float* means2d,
        const int32_t* radii,
        const int64_t* camera_ids,
        uint32_t C,
        uint32_t N,
        uint32_t nnz,
        bool packed,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        bool sub_masks_enabled,
        TileRange tiles,
        const float* conics,
        const uint32_t* tile_sub_masks,
        unsigned long long* row_counts, // [C * tile_height], caller zeroes
        int32_t* tiles_per_gauss,       // [packed ? nnz : C * N]
        cudaStream_t stream = nullptr);

    // Per tile, one bit per kCullSubTile sub-tile (row-major) that has a pixel of
    // weight > 0 within one sub-tile of it. The margin keeps windowed losses such as
    // SSIM exact at the mask border.
    void launch_tile_sub_masks_from_pixels(
        const float* pixel_weights, // [H, W]
        uint32_t width,
        uint32_t height,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        uint32_t* tile_sub_masks, // [tile_height, tile_width]
        cudaStream_t stream,
        uint32_t margin = kCullSubTile);

    void launch_fill_isect_sentinels_kernel(
        int64_t* isect_ids,
        int32_t* flatten_ids,
        int64_t n,
        int64_t sentinel_key,
        cudaStream_t stream);

    void launch_fill_isect_sentinels_u32_kernel(
        uint32_t* isect_keys32,
        int32_t* flatten_ids,
        int64_t n,
        uint32_t sentinel_key,
        cudaStream_t stream);

    void launch_intersect_offset_kernel(
        // inputs
        const int64_t* isect_ids, // [n_keys] sorted, unused slots hold sentinel keys
        uint32_t n_keys,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        // outputs
        int32_t* offsets, // [C * tile_height * tile_width + 1]
        cudaStream_t stream = nullptr);

    void launch_intersect_offset_u32_kernel(
        const uint32_t* isect_keys32,
        uint32_t n_keys,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        uint32_t mask_bits,
        int32_t* offsets,
        cudaStream_t stream = nullptr);

    [[nodiscard]] size_t query_radix_sort_workspace_bytes(
        int64_t n_isects,
        uint32_t tile_n_bits,
        uint32_t cam_n_bits,
        uint32_t begin_bit,
        cudaStream_t stream = nullptr);

    [[nodiscard]] size_t query_radix_sort_workspace_bytes_u32(
        int64_t n_isects,
        uint32_t tile_n_bits,
        uint32_t cam_n_bits,
        uint32_t begin_bit,
        cudaStream_t stream = nullptr);

    [[nodiscard]] size_t query_depth_sort_workspace_bytes(
        uint32_t n,
        cudaStream_t stream = nullptr);

    [[nodiscard]] size_t query_tile_order_workspace_bytes(
        uint32_t n_tiles,
        cudaStream_t stream = nullptr);

    [[nodiscard]] size_t query_cumsum_workspace_bytes(
        uint32_t n_elements,
        cudaStream_t stream = nullptr);

    void radix_sort_double_buffer(
        int64_t n_isects,
        uint32_t tile_n_bits,
        uint32_t cam_n_bits,
        uint32_t begin_bit, // 32 sorts camera and tile only, keeping the input depth order
        int64_t* isect_ids,
        int32_t* flatten_ids,
        int64_t* isect_ids_sorted,
        int32_t* flatten_ids_sorted,
        int64_t** keys_out,
        int32_t** vals_out,
        size_t& cub_ws_bytes,
        int64_t& cub_n,
        uint32_t& cub_end_bit,
        cudaStream_t stream = nullptr,
        void* explicit_cub_ws = nullptr,
        size_t explicit_cub_ws_bytes = 0);

    void radix_sort_double_buffer_u32(
        int64_t n_isects,
        uint32_t tile_n_bits,
        uint32_t cam_n_bits,
        uint32_t begin_bit,
        uint32_t* keys,
        int32_t* vals,
        uint32_t* keys_sorted,
        int32_t* vals_sorted,
        uint32_t** keys_out,
        int32_t** vals_out,
        size_t& cub_ws_bytes,
        int64_t& cub_n,
        uint32_t& cub_end_bit,
        cudaStream_t stream = nullptr,
        void* explicit_cub_ws = nullptr,
        size_t explicit_cub_ws_bytes = 0);

    // Stable order of the elements by the depth bits the pair keys carry; returns
    // values or values_alt, whichever holds the sorted indices.
    const int32_t* sort_by_depth(
        const float* depths,
        uint32_t n,
        uint32_t* keys,
        uint32_t* keys_alt,
        int32_t* values,
        int32_t* values_alt,
        cudaStream_t stream,
        const int32_t* radii = nullptr,
        void* explicit_cub_ws = nullptr,
        size_t explicit_cub_ws_bytes = 0);

    const int32_t* sort_tiles_by_count_descending(
        const int32_t* tile_offsets,
        uint32_t n_tiles,
        uint32_t* keys,
        uint32_t* keys_alt,
        int32_t* vals,
        int32_t* vals_alt,
        cudaStream_t stream,
        void* explicit_cub_ws = nullptr,
        size_t explicit_cub_ws_bytes = 0);

    void compute_cumsum_gpu(
        const int32_t* input,
        int64_t* output,
        uint32_t n_elements,
        cudaStream_t stream = nullptr,
        void* explicit_cub_ws = nullptr,
        size_t explicit_cub_ws_bytes = 0);

} // namespace gsplat_lfs
