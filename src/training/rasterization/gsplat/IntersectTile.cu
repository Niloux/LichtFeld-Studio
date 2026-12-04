/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cmath>
#include <cooperative_groups.h>
#include <cstdio>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/transform_iterator.h>

#include "Common.h"
#include "Intersect.h"
#include "Utils.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    template <bool kBatched>
    struct SplatTileFootprint {
        vec2 mean2d;
        uint2 tile_min;
        uint2 tile_max;
        float qa = 0.f;
        float qb = 0.f;
        float qc = 0.f;
        float level = 0.f;
        bool cull = false;
        EllipseBandCache band_cache;
        const uint32_t* live_subs = nullptr;
        uint32_t tile_size = 0;
        uint32_t tile_width = 0;
        bool sub_masks = false;
        TileRange tiles{};
        uint32_t subs = 0;
        float inv_sub = 0.0f;

        __device__ bool init(
            const uint32_t idx,
            const uint32_t cid,
            const float* __restrict__ means2d,
            const int32_t* __restrict__ radii,
            const uint32_t tile_size_in,
            const uint32_t tile_width_in,
            const uint32_t tile_height_in,
            const TileRange tiles_in,
            const float* __restrict__ conics,
            const uint32_t* __restrict__ tile_sub_masks,
            const bool enable_sub_masks) {
            const float radius_x = radii[idx * 2];
            const float radius_y = radii[idx * 2 + 1];
            if (radius_x <= 0 || radius_y <= 0) {
                return false;
            }
            tile_size = tile_size_in;
            tile_width = tile_width_in;
            tiles = tiles_in;
            sub_masks = enable_sub_masks;
            subs = tile_size / kCullSubTile;
            inv_sub = 1.0f / static_cast<float>(kCullSubTile);
            live_subs = tile_sub_masks != nullptr
                            ? tile_sub_masks + cid * tile_width * tile_height_in
                            : nullptr;
            mean2d = glm::make_vec2(means2d + 2 * idx);

            const float tile_radius_x = radius_x / static_cast<float>(tile_size);
            const float tile_radius_y = radius_y / static_cast<float>(tile_size);
            const float tile_x = mean2d.x / static_cast<float>(tile_size);
            const float tile_y = mean2d.y / static_cast<float>(tile_size);

            tile_min.x = min(max(0, (uint32_t)floor(tile_x - tile_radius_x)), tile_width);
            tile_min.y = min(max(0, (uint32_t)floor(tile_y - tile_radius_y)), tile_height_in);
            tile_max.x = min(max(0, (uint32_t)ceil(tile_x + tile_radius_x)), tile_width);
            tile_max.y = min(max(0, (uint32_t)ceil(tile_y + tile_radius_y)), tile_height_in);

            if constexpr (kBatched) {
                tile_min.y = max(tile_min.y, tiles.begin / tile_width);
                tile_max.y = min(tile_max.y, (tiles.end - 1) / tile_width + 1);
            }

            if (conics != nullptr) {
                qa = conics[idx * 3];
                qb = conics[idx * 3 + 1];
                qc = conics[idx * 3 + 2];
                cull = footprint_level(qa, qb, qc, radius_x, radius_y, level);
                if (cull) {
                    band_cache.init(qa, qb, qc, level);
                }
            }
            return true;
        }

        __device__ void row_span(const uint32_t row, uint32_t& x_begin, uint32_t& x_end) const {
            x_begin = tile_min.x;
            x_end = tile_max.x;
            if constexpr (kBatched) {
                if (row == tiles.begin / tile_width)
                    x_begin = max(x_begin, tiles.begin % tile_width);
                if (row == (tiles.end - 1) / tile_width)
                    x_end = min(x_end, (tiles.end - 1) % tile_width + 1);
            }
        }

        __device__ bool tile_hit(const uint32_t tx, const uint32_t ty) const {
            if (live_subs != nullptr && live_subs[ty * tile_width + tx] == 0) {
                return false;
            }
            if (!cull) {
                return true;
            }
            const float x0 = static_cast<float>(tx * tile_size) - mean2d.x;
            const float y0 = static_cast<float>(ty * tile_size) - mean2d.y;
            return ellipse_overlaps_rect(qa, qb, qc, level, x0, x0 + static_cast<float>(tile_size),
                                         y0, y0 + static_cast<float>(tile_size));
        }

        __device__ uint32_t compute_single_tile_mask(const uint32_t row, const uint32_t col) const {
            const uint32_t live = live_subs != nullptr ? live_subs[row * tile_width + col] : ~0u;
            if (live == 0u) {
                return 0u;
            }
            if (!cull) {
                const uint32_t all_bits = (subs * subs >= 32u) ? ~0u : ((1u << (subs * subs)) - 1u);
                return all_bits & live;
            }
            const int32_t first = static_cast<int32_t>(col * subs);
            const int32_t last = first + static_cast<int32_t>(subs) - 1;
            uint32_t mask = 0;
            for (uint32_t sy = 0; sy < subs; ++sy) {
                const float y0 = static_cast<float>(row * tile_size + sy * kCullSubTile) - mean2d.y;
                float x_lo, x_hi;
                if (!ellipse_band_span_cached(band_cache, y0, y0 + static_cast<float>(kCullSubTile), x_lo, x_hi)) {
                    continue;
                }
                const int32_t lo = static_cast<int32_t>(fmaxf(floorf((mean2d.x + x_lo) * inv_sub), static_cast<float>(first)));
                const int32_t hi = static_cast<int32_t>(fminf(floorf((mean2d.x + x_hi) * inv_sub), static_cast<float>(last)));
                if (lo <= hi) {
                    mask |= ((1u << (hi - lo + 1)) - 1u) << (sy * subs + (lo - first));
                }
            }
            return mask & live;
        }

        template <typename Visit>
        __device__ void for_each_masked_tile(
            const uint32_t row, const uint32_t x_begin, const uint32_t x_end, Visit&& visit) const {
            if (x_begin + 1u == x_end) {
                const uint32_t mask = compute_single_tile_mask(row, x_begin);
                if (mask != 0) {
                    (void)visit(x_begin, mask);
                }
                return;
            }
            constexpr uint32_t kMaxSubs = 5;
            int32_t lo[kMaxSubs], hi[kMaxSubs];
            for (uint32_t sy = 0; sy < subs; ++sy) {
                lo[sy] = static_cast<int32_t>(x_begin * subs);
                hi[sy] = static_cast<int32_t>(x_end * subs) - 1;
                if (!cull) {
                    continue;
                }
                const float y0 = static_cast<float>(row * tile_size + sy * kCullSubTile) - mean2d.y;
                float x_lo, x_hi;
                if (!ellipse_band_span_cached(band_cache, y0, y0 + static_cast<float>(kCullSubTile), x_lo, x_hi)) {
                    hi[sy] = lo[sy] - 1;
                    continue;
                }
                lo[sy] = static_cast<int32_t>(fmaxf(floorf((mean2d.x + x_lo) * inv_sub), static_cast<float>(lo[sy])));
                hi[sy] = static_cast<int32_t>(fminf(floorf((mean2d.x + x_hi) * inv_sub), static_cast<float>(hi[sy])));
            }
            for (uint32_t j = x_begin; j < x_end; ++j) {
                const int32_t first = static_cast<int32_t>(j * subs);
                const int32_t last = first + static_cast<int32_t>(subs) - 1;
                uint32_t mask = 0;
                for (uint32_t sy = 0; sy < subs; ++sy) {
                    const int32_t a = max(lo[sy], first);
                    const int32_t b = min(hi[sy], last);
                    if (a <= b) {
                        mask |= ((1u << (b - a + 1)) - 1u) << (sy * subs + (a - first));
                    }
                }
                if (live_subs != nullptr) {
                    mask &= live_subs[row * tile_width + j];
                }
                if (mask != 0 && !visit(j, mask)) {
                    return;
                }
            }
        }

        __device__ int32_t count_row(const uint32_t row) const {
            uint32_t x_begin = 0, x_end = 0;
            row_span(row, x_begin, x_end);
            if (x_begin >= x_end) {
                return 0;
            }
            if (sub_masks) {
                int32_t c = 0;
                for_each_masked_tile(row, x_begin, x_end, [&](uint32_t, uint32_t) { ++c; return true; });
                return c;
            }
            if (!cull && live_subs == nullptr) {
                return static_cast<int32_t>(x_end - x_begin);
            }
            int32_t c = 0;
            for (uint32_t j = x_begin; j < x_end; ++j) {
                c += tile_hit(j, row) ? 1 : 0;
            }
            return c;
        }
    };

    template <typename scalar_t, bool kBatched, bool kKeys32>
    __global__ void intersect_tile_kernel(
        const bool packed,
        const uint32_t C,
        const uint32_t N,
        const uint32_t nnz,
        const int64_t* __restrict__ camera_ids,
        const int64_t* __restrict__ gaussian_ids,
        const scalar_t* __restrict__ means2d,
        const int32_t* __restrict__ radii,
        const scalar_t* __restrict__ depths,
        const int64_t* __restrict__ cum_tiles_per_gauss,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const uint32_t tile_n_bits,
        int32_t* __restrict__ tiles_per_gauss,
        int64_t* __restrict__ isect_ids,
        int32_t* __restrict__ flatten_ids,
        const int64_t max_isects, const TileRange tiles,
        const int32_t* __restrict__ order,
        const scalar_t* __restrict__ conics,
        const uint32_t* __restrict__ tile_sub_masks,
        uint32_t* __restrict__ isect_keys32,
        const uint32_t mask_bits) {
        const uint32_t n_elements = packed ? nnz : C * N;
        const uint32_t k = cg::this_grid().thread_rank();
        const bool first_pass = cum_tiles_per_gauss == nullptr;
        if (k >= n_elements) {
            return;
        }
        const uint32_t idx = order != nullptr ? static_cast<uint32_t>(order[k]) : k;
        const uint32_t cid_u = packed ? static_cast<uint32_t>(camera_ids[idx]) : (idx / N);
        const bool sub_masks = order != nullptr && conics != nullptr && tile_keys_fit_sub_masks(tile_size);

        SplatTileFootprint<kBatched> fp;
        if (!fp.init(idx, cid_u, means2d, radii, tile_size, tile_width, tile_height,
                     tiles, conics, tile_sub_masks, sub_masks)) {
            if (first_pass) {
                tiles_per_gauss[k] = 0;
            }
            return;
        }

        if (fp.tile_min.y + 1u == fp.tile_max.y && fp.tile_min.x + 1u == fp.tile_max.x) {
            uint32_t x_begin, x_end;
            fp.row_span(fp.tile_min.y, x_begin, x_end);
            uint32_t single_mask = 0;
            bool hit = false;
            if (x_begin < x_end) {
                if (sub_masks) {
                    single_mask = fp.compute_single_tile_mask(fp.tile_min.y, x_begin);
                    hit = single_mask != 0;
                } else {
                    hit = fp.tile_hit(x_begin, fp.tile_min.y);
                }
            }
            if (first_pass) {
                tiles_per_gauss[k] = hit ? 1 : 0;
            } else if (hit) {
                const int64_t cur_idx = (k == 0) ? 0 : cum_tiles_per_gauss[k - 1];
                if (max_isects < 0 || cur_idx < max_isects) {
                    if constexpr (kKeys32) {
                        const uint32_t tile_id_u = static_cast<uint32_t>(fp.tile_min.y) * tile_width + x_begin;
                        const uint32_t low_mask = (mask_bits >= 32u) ? ~0u : ((1u << mask_bits) - 1u);
                        isect_keys32[cur_idx] = (cid_u << (mask_bits + tile_n_bits)) |
                                                (tile_id_u << mask_bits) | (single_mask & low_mask);
                    } else {
                        const int64_t cid = static_cast<int64_t>(cid_u);
                        const int64_t tile_id = static_cast<int64_t>(fp.tile_min.y) * tile_width + x_begin;
                        const int64_t low = sub_masks ? static_cast<int64_t>(single_mask)
                                                      : static_cast<int64_t>(*reinterpret_cast<const uint32_t*>(&depths[idx]));
                        isect_ids[cur_idx] = (cid << (32 + tile_n_bits)) | (tile_id << 32) | low;
                    }
                    flatten_ids[cur_idx] = static_cast<int32_t>(idx);
                }
            }
            return;
        }

        if (first_pass) {
            if (!fp.cull && fp.live_subs == nullptr) {
                int64_t count = 0;
                if (fp.tile_max.y > fp.tile_min.y && fp.tile_max.x > fp.tile_min.x) {
                    count = int64_t(fp.tile_max.y - fp.tile_min.y) * (fp.tile_max.x - fp.tile_min.x);
                    if constexpr (kBatched) {
                        if (fp.tile_min.y == tiles.begin / tile_width)
                            count -= min(fp.tile_max.x - fp.tile_min.x,
                                         max(tiles.begin % tile_width, fp.tile_min.x) - fp.tile_min.x);
                        if (fp.tile_max.y == (tiles.end - 1) / tile_width + 1)
                            count -= fp.tile_max.x - min(fp.tile_max.x,
                                                         max((tiles.end - 1) % tile_width + 1, fp.tile_min.x));
                    }
                }
                tiles_per_gauss[k] = static_cast<int32_t>(count);
                return;
            }
            int32_t count = 0;
            for (uint32_t i = fp.tile_min.y; i < fp.tile_max.y; ++i) {
                count += fp.count_row(i);
            }
            tiles_per_gauss[k] = count;
            return;
        }

        const int64_t cid_enc = static_cast<int64_t>(cid_u) << (32 + tile_n_bits);
        const uint32_t cid_enc32 = kKeys32 ? (cid_u << (mask_bits + tile_n_bits)) : 0u;
        const uint32_t low_mask32 = kKeys32 ? ((mask_bits >= 32u) ? ~0u : ((1u << mask_bits) - 1u)) : 0u;

        int32_t depth_i32 = *(int32_t*)&(depths[idx]);
        int64_t depth_id_enc = static_cast<uint32_t>(depth_i32);

        int64_t cur_idx = (k == 0) ? 0 : cum_tiles_per_gauss[k - 1];
        for (uint32_t i = fp.tile_min.y; i < fp.tile_max.y; ++i) {
            uint32_t x_begin, x_end;
            fp.row_span(i, x_begin, x_end);
            if (sub_masks) {
                bool full = false;
                fp.for_each_masked_tile(i, x_begin, x_end, [&](const uint32_t j, const uint32_t mask) {
                    if (max_isects >= 0 && cur_idx >= max_isects) {
                        full = true;
                        return false;
                    }
                    if constexpr (kKeys32) {
                        const uint32_t tile_id_u = i * tile_width + j;
                        isect_keys32[cur_idx] = cid_enc32 | (tile_id_u << mask_bits) | (mask & low_mask32);
                    } else {
                        const int64_t tile_id = i * tile_width + j;
                        isect_ids[cur_idx] = cid_enc | (tile_id << 32) | static_cast<int64_t>(mask);
                    }
                    flatten_ids[cur_idx] = static_cast<int32_t>(idx);
                    ++cur_idx;
                    return true;
                });
                if (full) {
                    return;
                }
                continue;
            }
            for (uint32_t j = x_begin; j < x_end; ++j) {
                if (!fp.tile_hit(j, i)) {
                    continue;
                }
                if (max_isects >= 0 && cur_idx >= max_isects) {
                    return;
                }
                int64_t tile_id = i * tile_width + j;
                isect_ids[cur_idx] = cid_enc | (tile_id << 32) | depth_id_enc;
                flatten_ids[cur_idx] = static_cast<int32_t>(idx);
                ++cur_idx;
            }
        }
    }

    template <bool kBatched, bool kSingleCamShmem>
    __global__ void intersect_count_rows_kernel(
        const bool packed,
        const uint32_t C,
        const uint32_t N,
        const uint32_t nnz,
        const int64_t* __restrict__ camera_ids,
        const float* __restrict__ means2d,
        const int32_t* __restrict__ radii,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const bool sub_masks_enabled,
        const TileRange tiles,
        const float* __restrict__ conics,
        const uint32_t* __restrict__ tile_sub_masks,
        unsigned long long* __restrict__ row_counts,
        int32_t* __restrict__ tiles_per_gauss) {
        extern __shared__ uint32_t s_row_counts[];
        if constexpr (kSingleCamShmem) {
            for (uint32_t r = threadIdx.x; r < tile_height; r += blockDim.x) {
                s_row_counts[r] = 0u;
            }
            __syncthreads();
        }

        const uint32_t n_elements = packed ? nnz : C * N;
        const uint32_t idx = cg::this_grid().thread_rank();
        if (idx < n_elements) {
            const uint32_t cid_u = packed ? static_cast<uint32_t>(camera_ids[idx]) : (idx / N);
            SplatTileFootprint<kBatched> fp;
            int32_t total = 0;
            if (fp.init(idx, cid_u, means2d, radii, tile_size, tile_width, tile_height,
                        tiles, conics, tile_sub_masks, sub_masks_enabled)) {
                unsigned long long* const cam_rows = row_counts + static_cast<size_t>(cid_u) * tile_height;
                for (uint32_t i = fp.tile_min.y; i < fp.tile_max.y; ++i) {
                    const int32_t row_hit = fp.count_row(i);
                    if (row_hit > 0) {
                        total += row_hit;
                        if constexpr (kSingleCamShmem) {
                            atomicAdd(&s_row_counts[i], static_cast<uint32_t>(row_hit));
                        } else {
                            atomicAdd(&cam_rows[i], static_cast<unsigned long long>(row_hit));
                        }
                    }
                }
            }
            if (tiles_per_gauss != nullptr) {
                tiles_per_gauss[idx] = total;
            }
        }

        if constexpr (kSingleCamShmem) {
            __syncthreads();
            for (uint32_t r = threadIdx.x; r < tile_height; r += blockDim.x) {
                const uint32_t v = s_row_counts[r];
                if (v != 0u) {
                    atomicAdd(&row_counts[r], static_cast<unsigned long long>(v));
                }
            }
        }
    }

    void launch_intersect_count_rows_kernel(
        const float* means2d,
        const int32_t* radii,
        const int64_t* camera_ids,
        const uint32_t C,
        const uint32_t N,
        const uint32_t nnz,
        const bool packed,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const bool sub_masks_enabled,
        const TileRange tiles,
        const float* conics,
        const uint32_t* tile_sub_masks,
        unsigned long long* row_counts,
        int32_t* tiles_per_gauss,
        cudaStream_t stream) {
        const uint32_t n_elements = packed ? nnz : C * N;
        if (n_elements == 0) {
            return;
        }
        const bool batched = tiles.end != UINT32_MAX;
        const bool use_shmem = (C == 1 && tile_height <= 2048);
        const size_t shmem_bytes = use_shmem ? static_cast<size_t>(tile_height) * sizeof(uint32_t) : 0u;
        constexpr uint32_t kThreads = 256;
        const uint32_t blocks = (n_elements + kThreads - 1) / kThreads;

        auto launch = [&]<bool kBatched, bool kShmem>() {
            intersect_count_rows_kernel<kBatched, kShmem><<<blocks, kThreads, shmem_bytes, stream>>>(
                packed, C, N, nnz, camera_ids, means2d, radii,
                tile_size, tile_width, tile_height, sub_masks_enabled,
                tiles, conics, tile_sub_masks, row_counts, tiles_per_gauss);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_count_rows");
        };
        if (batched) {
            if (use_shmem)
                launch.template operator()<true, true>();
            else
                launch.template operator()<true, false>();
        } else {
            if (use_shmem)
                launch.template operator()<false, true>();
            else
                launch.template operator()<false, false>();
        }
    }

    void launch_intersect_tile_kernel(
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        const int64_t* camera_ids,
        const int64_t* gaussian_ids,
        uint32_t C,
        uint32_t N,
        uint32_t nnz,
        bool packed,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        const int64_t* cum_tiles_per_gauss,
        int32_t* tiles_per_gauss,
        int64_t* isect_ids,
        int32_t* flatten_ids,
        cudaStream_t stream,
        int64_t max_isects, TileRange tiles, const int32_t* order, const float* conics,
        const uint32_t* tile_sub_masks, uint32_t* isect_keys32, const uint32_t mask_bits) {
        const uint32_t n_elements = packed ? nnz : C * N;

        uint32_t n_tiles = tile_width * tile_height;
        uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1;

        if (n_elements == 0) {
            return;
        }

        dim3 threads(256);
        dim3 grid((n_elements + threads.x - 1) / threads.x);

        auto launch = [&]<bool kBatched, bool kKeys32>() {
            intersect_tile_kernel<float, kBatched, kKeys32><<<grid, threads, 0, stream>>>(
                packed,
                C, N, nnz,
                camera_ids, gaussian_ids,
                means2d, radii, depths,
                cum_tiles_per_gauss,
                tile_size, tile_width, tile_height, tile_n_bits,
                tiles_per_gauss, isect_ids, flatten_ids, max_isects, tiles, order, conics,
                tile_sub_masks, isect_keys32, mask_bits);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_tile");
        };
        if (tiles.end == UINT32_MAX) {
            if (isect_keys32 != nullptr)
                launch.template operator()<false, true>();
            else
                launch.template operator()<false, false>();
        } else {
            if (isect_keys32 != nullptr)
                launch.template operator()<true, true>();
            else
                launch.template operator()<true, false>();
        }
    }

    __global__ void fill_isect_sentinels_kernel(
        int64_t* __restrict__ isect_ids,
        int32_t* __restrict__ flatten_ids,
        const int64_t n,
        const int64_t sentinel_key) {
        const int64_t idx = static_cast<int64_t>(cg::this_grid().thread_rank());
        if (idx >= n) {
            return;
        }
        isect_ids[idx] = sentinel_key;
        flatten_ids[idx] = -1;
    }

    void launch_fill_isect_sentinels_kernel(
        int64_t* isect_ids,
        int32_t* flatten_ids,
        int64_t n,
        int64_t sentinel_key,
        cudaStream_t stream) {
        if (n <= 0) {
            return;
        }
        dim3 threads(256);
        dim3 grid(static_cast<unsigned>((n + 255) / 256));
        fill_isect_sentinels_kernel<<<grid, threads, 0, stream>>>(
            isect_ids, flatten_ids, n, sentinel_key);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.fill_isect_sentinels");
    }

    __global__ void fill_isect_sentinels_u32_kernel(
        uint32_t* __restrict__ isect_keys32,
        int32_t* __restrict__ flatten_ids,
        const int64_t n,
        const uint32_t sentinel_key) {
        const int64_t idx = static_cast<int64_t>(cg::this_grid().thread_rank());
        if (idx >= n) {
            return;
        }
        isect_keys32[idx] = sentinel_key;
        flatten_ids[idx] = -1;
    }

    void launch_fill_isect_sentinels_u32_kernel(
        uint32_t* isect_keys32,
        int32_t* flatten_ids,
        int64_t n,
        uint32_t sentinel_key,
        cudaStream_t stream) {
        if (n <= 0) {
            return;
        }
        dim3 threads(256);
        dim3 grid(static_cast<unsigned>((n + 255) / 256));
        fill_isect_sentinels_u32_kernel<<<grid, threads, 0, stream>>>(
            isect_keys32, flatten_ids, n, sentinel_key);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.fill_isect_sentinels_u32");
    }

    __global__ void intersect_offset_kernel(
        const uint32_t n_keys,
        const int64_t* __restrict__ isect_ids,
        const uint32_t C,
        const uint32_t n_tiles,
        const uint32_t tile_n_bits,
        int32_t* __restrict__ offsets) {
        uint32_t idx = cg::this_grid().thread_rank();
        if (idx >= n_keys)
            return;

        const int64_t tile_mask = (1LL << tile_n_bits) - 1;
        const int64_t isect_id_curr = isect_ids[idx] >> 32;
        const int64_t cid_curr = isect_id_curr >> tile_n_bits;
        const int64_t tid_curr = isect_id_curr & tile_mask;
        const bool sentinel =
            tid_curr >= static_cast<int64_t>(n_tiles) ||
            cid_curr >= static_cast<int64_t>(C);
        const int64_t n_slots = static_cast<int64_t>(C) * static_cast<int64_t>(n_tiles);
        const int64_t id_curr = sentinel ? n_slots
                                         : cid_curr * static_cast<int64_t>(n_tiles) + tid_curr;

        auto fill_range = [&](int64_t begin, int64_t end, int32_t value) {
            if (begin < 0) {
                begin = 0;
            }
            if (end > n_slots) {
                end = n_slots;
            }
            for (int64_t i = begin; i <= end; ++i) {
                offsets[i] = value;
            }
        };

        if (idx == 0) {
            fill_range(0, id_curr, 0);
        }
        if (idx == n_keys - 1 && !sentinel) {
            fill_range(id_curr + 1, n_slots, static_cast<int32_t>(n_keys));
        }

        if (idx > 0) {
            const int64_t isect_id_prev = isect_ids[idx - 1] >> 32;
            if (isect_id_prev == isect_id_curr)
                return;

            const int64_t cid_prev = isect_id_prev >> tile_n_bits;
            const int64_t tid_prev = isect_id_prev & tile_mask;
            const bool prev_sentinel =
                tid_prev >= static_cast<int64_t>(n_tiles) ||
                cid_prev >= static_cast<int64_t>(C);
            const int64_t id_prev = prev_sentinel
                                        ? n_slots
                                        : cid_prev * static_cast<int64_t>(n_tiles) + tid_prev;
            fill_range(id_prev + 1, id_curr, static_cast<int32_t>(idx));
        }
    }

    void launch_intersect_offset_kernel(
        const int64_t* isect_ids,
        uint32_t n_keys,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* offsets,
        cudaStream_t stream) {
        const uint32_t n_tiles = tile_width * tile_height;
        const size_t offset_count =
            static_cast<size_t>(C) * static_cast<size_t>(n_tiles) + 1u;
        if (n_keys == 0) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(offsets, 0, offset_count * sizeof(int32_t), stream),
                "gsplat empty intersection-offset kernel output");
            return;
        }

        dim3 threads(256);
        dim3 grid((n_keys + threads.x - 1) / threads.x);

        uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1;

        intersect_offset_kernel<<<grid, threads, 0, stream>>>(
            n_keys, isect_ids, C, n_tiles, tile_n_bits, offsets);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_offset");
    }

    __global__ void intersect_offset_u32_kernel(
        const uint32_t n_keys,
        const uint32_t* __restrict__ isect_keys32,
        const uint32_t C,
        const uint32_t n_tiles,
        const uint32_t tile_n_bits,
        const uint32_t mask_bits,
        int32_t* __restrict__ offsets) {
        const uint32_t idx = cg::this_grid().thread_rank();
        if (idx >= n_keys)
            return;

        const uint32_t tile_mask = (tile_n_bits >= 32u) ? ~0u : ((1u << tile_n_bits) - 1u);
        const uint32_t isect_id_curr = isect_keys32[idx] >> mask_bits;
        const uint32_t cid_curr = isect_id_curr >> tile_n_bits;
        const uint32_t tid_curr = isect_id_curr & tile_mask;
        const bool sentinel = tid_curr >= n_tiles || cid_curr >= C;
        const int64_t n_slots = static_cast<int64_t>(C) * static_cast<int64_t>(n_tiles);
        const int64_t id_curr = sentinel
                                    ? n_slots
                                    : static_cast<int64_t>(cid_curr) * static_cast<int64_t>(n_tiles) +
                                          static_cast<int64_t>(tid_curr);

        auto fill_range = [&](int64_t begin, int64_t end, int32_t value) {
            if (begin < 0)
                begin = 0;
            if (end > n_slots)
                end = n_slots;
            for (int64_t i = begin; i <= end; ++i)
                offsets[i] = value;
        };

        if (idx == 0) {
            fill_range(0, id_curr, 0);
        }
        if (idx == n_keys - 1 && !sentinel) {
            fill_range(id_curr + 1, n_slots, static_cast<int32_t>(n_keys));
        }

        if (idx > 0) {
            const uint32_t isect_id_prev = isect_keys32[idx - 1] >> mask_bits;
            if (isect_id_prev == isect_id_curr)
                return;

            const uint32_t cid_prev = isect_id_prev >> tile_n_bits;
            const uint32_t tid_prev = isect_id_prev & tile_mask;
            const bool prev_sentinel = tid_prev >= n_tiles || cid_prev >= C;
            const int64_t id_prev = prev_sentinel
                                        ? n_slots
                                        : static_cast<int64_t>(cid_prev) * static_cast<int64_t>(n_tiles) +
                                              static_cast<int64_t>(tid_prev);
            fill_range(id_prev + 1, id_curr, static_cast<int32_t>(idx));
        }
    }

    void launch_intersect_offset_u32_kernel(
        const uint32_t* isect_keys32,
        uint32_t n_keys,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        uint32_t mask_bits,
        int32_t* offsets,
        cudaStream_t stream) {
        const uint32_t n_tiles = tile_width * tile_height;
        const size_t offset_count =
            static_cast<size_t>(C) * static_cast<size_t>(n_tiles) + 1u;
        if (n_keys == 0) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(offsets, 0, offset_count * sizeof(int32_t), stream),
                "gsplat empty u32 intersection-offset kernel output");
            return;
        }
        dim3 threads(256);
        dim3 grid((n_keys + threads.x - 1) / threads.x);
        const uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1;
        intersect_offset_u32_kernel<<<grid, threads, 0, stream>>>(
            n_keys, isect_keys32, C, n_tiles, tile_n_bits, mask_bits, offsets);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_offset_u32");
    }

    namespace {
        template <typename Operation>
        void run_cub_with_optional_ws(const std::string_view name,
                                      const cudaStream_t stream,
                                      void* explicit_ws,
                                      size_t explicit_ws_bytes,
                                      Operation&& operation) {
            if (explicit_ws != nullptr) {
                size_t storage_bytes = explicit_ws_bytes;
                LFS_CUDA_CHECK_MSG(operation(explicit_ws, storage_bytes),
                                   "gsplat CUB explicit workspace operation: {}", name);
                return;
            }
            run_cub_operation(name, stream, std::forward<Operation>(operation));
        }
    } // namespace

    size_t query_radix_sort_workspace_bytes(
        int64_t n_isects,
        uint32_t tile_n_bits,
        uint32_t cam_n_bits,
        uint32_t begin_bit,
        cudaStream_t stream) {
        if (n_isects <= 0) {
            return 0;
        }
        const uint32_t end_bit = 32 + tile_n_bits + cam_n_bits;
        cub::DoubleBuffer<int64_t> query_keys(nullptr, nullptr);
        cub::DoubleBuffer<int32_t> query_vals(nullptr, nullptr);
        size_t ws = 0;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortPairs(
                nullptr, ws, query_keys, query_vals, n_isects,
                begin_bit, end_bit, stream),
            "cub::DeviceRadixSort::SortPairs workspace query");
        return ws;
    }

    size_t query_radix_sort_workspace_bytes_u32(
        int64_t n_isects,
        uint32_t tile_n_bits,
        uint32_t cam_n_bits,
        uint32_t begin_bit,
        cudaStream_t stream) {
        if (n_isects <= 0) {
            return 0;
        }
        const uint32_t end_bit = begin_bit + tile_n_bits + cam_n_bits;
        cub::DoubleBuffer<uint32_t> query_keys(nullptr, nullptr);
        cub::DoubleBuffer<int32_t> query_vals(nullptr, nullptr);
        size_t ws = 0;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortPairs(
                nullptr, ws, query_keys, query_vals, n_isects,
                begin_bit, end_bit, stream),
            "cub::DeviceRadixSort::SortPairs(u32) workspace query");
        return ws;
    }

    size_t query_depth_sort_workspace_bytes(uint32_t n, cudaStream_t stream) {
        if (n == 0) {
            return 0;
        }
        cub::DoubleBuffer<uint32_t> d_keys(nullptr, nullptr);
        cub::DoubleBuffer<int32_t> d_values(nullptr, nullptr);
        size_t ws = 0;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortPairs(
                nullptr, ws, d_keys, d_values, n, 0, 32, stream),
            "cub::DeviceRadixSort::SortPairs (depth order) workspace query");
        return ws;
    }

    size_t query_tile_order_workspace_bytes(uint32_t n_tiles, cudaStream_t stream) {
        if (n_tiles == 0) {
            return 0;
        }
        cub::DoubleBuffer<uint32_t> d_keys(nullptr, nullptr);
        cub::DoubleBuffer<int32_t> d_values(nullptr, nullptr);
        size_t ws = 0;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortPairsDescending(
                nullptr, ws, d_keys, d_values, n_tiles, 0, 16, stream),
            "cub::DeviceRadixSort::SortPairsDescending (LPT tiles) workspace query");
        return ws;
    }

    size_t query_cumsum_workspace_bytes(uint32_t n_elements, cudaStream_t stream) {
        if (n_elements == 0) {
            return 0;
        }
        auto cast_op = [] __host__ __device__(int32_t x) { return static_cast<int64_t>(x); };
        auto cast_iter = thrust::make_transform_iterator(static_cast<const int32_t*>(nullptr), cast_op);
        size_t ws = 0;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceScan::InclusiveSum(
                nullptr, ws, cast_iter, static_cast<int64_t*>(nullptr), n_elements, stream),
            "cub::DeviceScan::InclusiveSum workspace query");
        return ws;
    }

    void radix_sort_double_buffer(
        int64_t n_isects,
        uint32_t tile_n_bits,
        uint32_t cam_n_bits,
        uint32_t begin_bit,
        int64_t* isect_ids,
        int32_t* flatten_ids,
        int64_t* isect_ids_sorted,
        int32_t* flatten_ids_sorted,
        int64_t** keys_out,
        int32_t** vals_out,
        size_t& cub_ws_bytes,
        int64_t& cub_n,
        uint32_t& cub_end_bit,
        cudaStream_t stream,
        void* explicit_cub_ws,
        size_t explicit_cub_ws_bytes) {
        if (n_isects <= 0) {
            if (keys_out) {
                *keys_out = isect_ids;
            }
            if (vals_out) {
                *vals_out = flatten_ids;
            }
            return;
        }

        const uint32_t end_bit = 32 + tile_n_bits + cam_n_bits;
        cub::DoubleBuffer<int64_t> d_keys(isect_ids, isect_ids_sorted);
        cub::DoubleBuffer<int32_t> d_values(flatten_ids, flatten_ids_sorted);
        void* workspace = explicit_cub_ws;
        size_t storage_bytes = explicit_cub_ws_bytes;
        if (workspace == nullptr) {
            // The cached workspace is keyed on the bit range as well as the count.
            const uint32_t bit_range = end_bit | (begin_bit << 8);
            if (n_isects != cub_n || bit_range != cub_end_bit || cub_ws_bytes == 0) {
                size_t ws = 0;
                LFS_CUDA_CHECK_MSG(
                    cub::DeviceRadixSort::SortPairs(
                        nullptr, ws, d_keys, d_values, n_isects,
                        begin_bit, end_bit, stream),
                    "cub::DeviceRadixSort::SortPairs workspace query");
                LFS_ASSERT_MSG(ws > 0,
                               "gsplat CUB radix sort returned an empty workspace");
                cub_ws_bytes = ws;
                cub_n = n_isects;
                cub_end_bit = bit_range;
            }
            workspace = ensure_gsplat_cub_workspace(cub_ws_bytes, stream);
            storage_bytes = cub_ws_bytes;
        }
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortPairs(
                workspace, storage_bytes, d_keys, d_values, n_isects,
                begin_bit, end_bit, stream),
            "cub::DeviceRadixSort::SortPairs");
        if (keys_out) {
            *keys_out = d_keys.Current();
        }
        if (vals_out) {
            *vals_out = d_values.Current();
        }
    }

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
        cudaStream_t stream,
        void* explicit_cub_ws,
        size_t explicit_cub_ws_bytes) {
        if (n_isects <= 0) {
            if (keys_out)
                *keys_out = keys;
            if (vals_out)
                *vals_out = vals;
            return;
        }

        const uint32_t end_bit = begin_bit + tile_n_bits + cam_n_bits;
        cub::DoubleBuffer<uint32_t> d_keys(keys, keys_sorted);
        cub::DoubleBuffer<int32_t> d_values(vals, vals_sorted);
        void* workspace = explicit_cub_ws;
        size_t storage_bytes = explicit_cub_ws_bytes;
        if (workspace == nullptr) {
            const uint32_t bit_range = end_bit | (begin_bit << 8) | (1u << 16);
            if (n_isects != cub_n || bit_range != cub_end_bit || cub_ws_bytes == 0) {
                size_t ws = 0;
                LFS_CUDA_CHECK_MSG(
                    cub::DeviceRadixSort::SortPairs(
                        nullptr, ws, d_keys, d_values, n_isects,
                        begin_bit, end_bit, stream),
                    "cub::DeviceRadixSort::SortPairs(u32) workspace query");
                LFS_ASSERT_MSG(ws > 0, "gsplat CUB u32 radix sort returned an empty workspace");
                cub_ws_bytes = ws;
                cub_n = n_isects;
                cub_end_bit = bit_range;
            }
            workspace = ensure_gsplat_cub_workspace(cub_ws_bytes, stream);
            storage_bytes = cub_ws_bytes;
        }
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortPairs(
                workspace, storage_bytes, d_keys, d_values, n_isects,
                begin_bit, end_bit, stream),
            "cub::DeviceRadixSort::SortPairs(u32)");
        if (keys_out)
            *keys_out = d_keys.Current();
        if (vals_out)
            *vals_out = d_values.Current();
    }

    __global__ void depth_order_keys_kernel(
        const float* __restrict__ depths,
        const int32_t* __restrict__ radii,
        const uint32_t n,
        uint32_t* __restrict__ keys,
        int32_t* __restrict__ values) {
        const uint32_t i = cg::this_grid().thread_rank();
        if (i >= n) {
            return;
        }
        const bool culled = radii != nullptr && (radii[i * 2] <= 0 || radii[i * 2 + 1] <= 0);
        // Same bit pattern the pair key carries in its low 32 bits; culled splats cluster at the end.
        keys[i] = culled ? 0xffffffffu : __float_as_uint(depths[i]);
        values[i] = static_cast<int32_t>(i);
    }

    const int32_t* sort_by_depth(
        const float* depths,
        const uint32_t n,
        uint32_t* keys,
        uint32_t* keys_alt,
        int32_t* values,
        int32_t* values_alt,
        cudaStream_t stream,
        const int32_t* radii,
        void* explicit_cub_ws,
        size_t explicit_cub_ws_bytes) {
        if (n == 0) {
            return values;
        }
        depth_order_keys_kernel<<<(n + 255) / 256, 256, 0, stream>>>(depths, radii, n, keys, values);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.depth_order_keys");
        cub::DoubleBuffer<uint32_t> d_keys(keys, keys_alt);
        cub::DoubleBuffer<int32_t> d_values(values, values_alt);
        run_cub_with_optional_ws(
            "cub::DeviceRadixSort::SortPairs (depth order)", stream,
            explicit_cub_ws, explicit_cub_ws_bytes,
            [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceRadixSort::SortPairs(
                    workspace, workspace_bytes, d_keys, d_values, n, 0, 32, stream);
            });
        return d_values.Current();
    }

    __global__ void tile_count_keys_kernel(
        const int32_t* __restrict__ tile_offsets,
        const uint32_t n_tiles,
        uint32_t* __restrict__ keys,
        int32_t* __restrict__ vals) {
        const uint32_t t = cg::this_grid().thread_rank();
        if (t >= n_tiles)
            return;
        const int32_t c = tile_offsets[t + 1] - tile_offsets[t];
        keys[t] = static_cast<uint32_t>(c > 0 ? min(c, 65535) : 0);
        vals[t] = static_cast<int32_t>(t);
    }

    const int32_t* sort_tiles_by_count_descending(
        const int32_t* tile_offsets,
        const uint32_t n_tiles,
        uint32_t* keys,
        uint32_t* keys_alt,
        int32_t* vals,
        int32_t* vals_alt,
        cudaStream_t stream,
        void* explicit_cub_ws,
        size_t explicit_cub_ws_bytes) {
        if (n_tiles == 0)
            return vals;
        tile_count_keys_kernel<<<(n_tiles + 255) / 256, 256, 0, stream>>>(
            tile_offsets, n_tiles, keys, vals);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.tile_count_keys");
        cub::DoubleBuffer<uint32_t> d_keys(keys, keys_alt);
        cub::DoubleBuffer<int32_t> d_values(vals, vals_alt);
        run_cub_with_optional_ws(
            "cub::DeviceRadixSort::SortPairsDescending (LPT tiles)", stream,
            explicit_cub_ws, explicit_cub_ws_bytes,
            [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceRadixSort::SortPairsDescending(
                    workspace, workspace_bytes, d_keys, d_values, n_tiles, 0, 16, stream);
            });
        return d_values.Current();
    }

    void compute_cumsum_gpu(
        const int32_t* input,
        int64_t* output,
        uint32_t n_elements,
        cudaStream_t stream,
        void* explicit_cub_ws,
        size_t explicit_cub_ws_bytes) {
        if (n_elements == 0) {
            return;
        }

        auto cast_op = [] __host__ __device__(int32_t x) { return static_cast<int64_t>(x); };
        auto cast_iter = thrust::make_transform_iterator(input, cast_op);

        run_cub_with_optional_ws(
            "cub::DeviceScan::InclusiveSum", stream,
            explicit_cub_ws, explicit_cub_ws_bytes,
            [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceScan::InclusiveSum(
                    workspace, workspace_bytes, cast_iter, output, n_elements, stream);
            });
    }

    __global__ void tile_sub_masks_from_pixels_kernel(
        const float* __restrict__ pixel_weights,
        const uint32_t width,
        const uint32_t height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const int32_t margin,
        uint32_t* __restrict__ tile_sub_masks) {
        const uint32_t tile = blockIdx.x;
        if (tile >= tile_width * tile_height) {
            return;
        }
        const uint32_t tid = threadIdx.x;
        const uint32_t subs = tile_size / kCullSubTile;
        const int32_t x0 = static_cast<int32_t>((tile % tile_width) * tile_size);
        const int32_t y0 = static_cast<int32_t>((tile / tile_width) * tile_size);
        const int32_t tx_begin = max(x0 - margin, 0);
        const int32_t tx_end = min(x0 + static_cast<int32_t>(tile_size) + margin, static_cast<int32_t>(width));
        const int32_t ty_begin = max(y0 - margin, 0);
        const int32_t ty_end = min(y0 + static_cast<int32_t>(tile_size) + margin, static_cast<int32_t>(height));
        const uint32_t full_mask = (subs * subs >= 32u) ? ~0u : ((1u << (subs * subs)) - 1u);

        uint32_t local_mask = 0;
        for (int32_t gy = ty_begin; gy < ty_end; ++gy) {
            uint32_t row_rep = 0;
            for (uint32_t sy = 0; sy < subs; ++sy) {
                const int32_t by = y0 + static_cast<int32_t>(sy * kCullSubTile);
                if (gy >= by - margin && gy < by + static_cast<int32_t>(kCullSubTile) + margin) {
                    row_rep |= 1u << (sy * subs);
                }
            }
            if (row_rep == 0) {
                continue;
            }
            const float* const row = pixel_weights + static_cast<size_t>(gy) * width;
            for (int32_t gx = tx_begin + static_cast<int32_t>(tid); gx < tx_end; gx += 64) {
                if (row[gx] > 0.0f) {
                    uint32_t col_mask = 0;
                    for (uint32_t sx = 0; sx < subs; ++sx) {
                        const int32_t bx = x0 + static_cast<int32_t>(sx * kCullSubTile);
                        if (gx >= bx - margin && gx < bx + static_cast<int32_t>(kCullSubTile) + margin) {
                            col_mask |= 1u << sx;
                        }
                    }
                    local_mask |= col_mask * row_rep;
                    if (local_mask == full_mask) {
                        break;
                    }
                }
            }
            if (local_mask == full_mask) {
                break;
            }
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            local_mask |= __shfl_xor_sync(0xffffffffu, local_mask, offset);
        }
        __shared__ uint32_t s_warp_masks[2];
        if ((tid & 31u) == 0u) {
            s_warp_masks[tid >> 5] = local_mask;
        }
        __syncthreads();
        if (tid == 0u) {
            tile_sub_masks[tile] = s_warp_masks[0] | s_warp_masks[1];
        }
    }

    void launch_tile_sub_masks_from_pixels(
        const float* pixel_weights,
        const uint32_t width,
        const uint32_t height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        uint32_t* tile_sub_masks,
        cudaStream_t stream,
        const uint32_t margin) {
        const uint32_t n_tiles = tile_width * tile_height;
        if (n_tiles == 0) {
            return;
        }
        constexpr uint32_t threads = 64;
        tile_sub_masks_from_pixels_kernel<<<n_tiles, threads, 0, stream>>>(
            pixel_weights, width, height, tile_size, tile_width, tile_height,
            static_cast<int32_t>(margin), tile_sub_masks);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.tile_sub_masks_from_pixels");
    }

} // namespace gsplat_lfs
