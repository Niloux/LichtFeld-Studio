/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include "TileBatch.h"
#include <cstdint>
#include <cuda_runtime.h>
#include <functional>
#include <tuple>
#include <vector>

namespace gsplat_lfs {

    //=========================================================================
    // Spherical Harmonics
    //=========================================================================

    void spherical_harmonics_swizzled_fwd(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        const float* dirs,             // [..., 3] flattened
        const float* sh0,              // [N, 1, 3] / [N, 3]
        const float* sh_rest_swizzled, // FP32 swizzle, or q16 codes when bounds are supplied
        const bool* masks,             // [...] optional (can be nullptr)
        int64_t total_elements,        // total batch size
        float* colors,                 // [..., 3] output (pre-allocated)
        uint32_t color_stride = 3,
        cudaStream_t stream = nullptr,
        const float* sh_value_bounds = nullptr);

    // Optimizer gradients the SH backward adds into, instead of writing a
    // canonical [N, K, 3] buffer for a separate accumulate pass.
    struct ShGradientTarget {
        float* sh0 = nullptr;   // [N, 1, 3]
        float* shN = nullptr;   // swizzled FP32 shN gradient, optional
        uint32_t shN_slots = 0; // float4 slots per primitive of shN
    };

    void spherical_harmonics_swizzled_bwd(
        uint32_t K,
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        const float* dirs,             // [..., 3]
        const float* sh0,              // [N, 1, 3] / [N, 3]
        const float* sh_rest_swizzled, // FP32 swizzle, or q16 codes when bounds are supplied
        const bool* masks,             // [...] optional
        const float* v_colors,         // [..., 3] gradient
        int64_t total_elements,
        bool compute_v_dirs,
        float* v_coeffs, // [..., K, 3] canonical output; unused with sh_grads
        float* v_dirs,   // [..., 3] optional output
        uint32_t color_stride = 3,
        cudaStream_t stream = nullptr,
        const float* sh_value_bounds = nullptr,
        const ShGradientTarget& sh_grads = {});

    // SH-rest storage as the model keeps it: q16 cells with one (min, max) bound per
    // 256 splats, or fp32 in the float4-swizzled layout. Set exactly one of them.
    struct ShRestSource {
        const float* f32_swizzled = nullptr;
        const uint16_t* q16_codes = nullptr;
        const float* q16_bounds = nullptr; // float2 per 256 splats
        uint32_t q16_cells = 0;            // cells per splat
    };

    // One thread per splat; reads the rest coefficients straight from their storage.
    void spherical_harmonics_streamed_fwd(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        const float* dirs, // [C, N, 3]
        const float* sh0,  // [N, 3]
        const ShRestSource& sh_rest,
        uint32_t C,
        uint32_t N,
        float* colors, // [C, N, color_stride] or [nnz, color_stride]
        uint32_t color_stride,
        cudaStream_t stream,
        const int32_t* radii = nullptr, // [C, N, 2] optional: skip invisible elements
        const int32_t* vis_gids = nullptr);

    // Adds dL/d(sh0) and the swizzled dL/d(shN) straight into the optimizer's gradient
    // buffers, summing the C cameras. One thread per splat; v_shN may be null.
    void spherical_harmonics_streamed_bwd(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        const float* dirs,     // [C, N, 3] or [nnz, 3]
        const float* v_colors, // [C, N, color_stride] or [nnz, color_stride]
        uint32_t C,
        uint32_t N,
        uint32_t color_stride,
        float* v_sh0, // [global_N, 3], accumulated
        float* v_shN, // swizzled at layout_degree, accumulated
        cudaStream_t stream,
        const int32_t* vis_gids = nullptr);

    //=========================================================================
    // Tile Intersection
    //=========================================================================

    struct IntersectTileResult {
        int32_t* tiles_per_gauss;        // [C, N] - output buffer provided by caller
        int64_t* isect_ids;              // [n_sort] sorted keys (sentinel-padded)
        uint32_t* isect_keys32 = nullptr;// [n_sort] optional 32-bit packed keys
        int32_t* flatten_ids;            // [n_sort] sorted ids (sentinel-padded)
        int64_t n_isects;                // Exact count, including an over-budget count-only result
        int32_t n_sort;                  // Sorted key count (high-water capacity)
        bool sub_tile_masks;             // Keys hold sub-tile masks in place of depths
        const int32_t* tile_order = nullptr; // [n_tiles] optional descending LPT tile order
    };

    // Called with a pair list that is sorted and has tile offsets but whose count the host has
    // not checked yet; work queued here overlaps that check.
    using IntersectQueuedFn = std::function<void(const IntersectTileResult&)>;

    struct IntersectArenaHooks {
        std::function<char*(size_t)> allocate;
        std::function<size_t()> mark;
        std::function<void(size_t)> rewind;
        std::function<void()> retain_current;
        std::function<void(size_t)> reserve;
        bool retain_outputs = true;
    };

    // An over-budget result has n_isects > 0 and n_sort == 0: subdivide whole
    // tiles before rendering. No partial list may be accepted.
    // isect_ids / flatten_ids point into a thread-local grow-only cache.
    // Do NOT cudaFree them; release via release_intersect_thread_local_cache()
    // only at thread/training shutdown.
    IntersectTileResult intersect_tile(
        const float* means2d,        // [C, N, 2]
        const int32_t* radii,        // [C, N, 2]
        const float* depths,         // [C, N]
        const int32_t* camera_ids,   // [nnz] optional (nullptr for dense)
        const int32_t* gaussian_ids, // [nnz] optional (nullptr for dense)
        uint32_t C,
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        bool sort,
        int32_t* tiles_per_gauss_out, // [C, N] pre-allocated output
        cudaStream_t stream = nullptr,
        int32_t* isect_offsets = nullptr, TileRange tiles = {}, // [C * tile_h * tile_w + 1]
        const float* conics = nullptr,                          // [C, N, 3] optional: cull missed tiles
        const uint32_t* tile_sub_masks = nullptr,               // [C, tile_h, tile_w] optional: live sub-tiles
        const IntersectQueuedFn& before_count_wait = {},
        const IntersectArenaHooks* arena_hooks = nullptr);

    struct IntersectCacheStats {
        size_t total_committed_bytes = 0;
        size_t cum_tiles_bytes = 0;
        size_t isect_ids_bytes = 0;
        size_t isect_values_bytes = 0;
        size_t sort_ids_bytes = 0;
        size_t sort_values_bytes = 0;
        size_t depth_order_bytes = 0;
        size_t tile_order_bytes = 0;
    };

    IntersectCacheStats intersect_thread_local_cache_stats() noexcept;

    bool release_intersect_thread_local_cache() noexcept;

    void intersect_offset(
        const int64_t* isect_ids, // [n_isects]
        int32_t n_isects,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* isect_offsets, // [C, tile_height, tile_width] output
        cudaStream_t stream = nullptr);

    //=========================================================================
    // Quaternion to Rotation Matrix
    //=========================================================================

    void quats_to_rotmats(
        const float* quats, // [N, 4]
        int64_t N,
        float* rotmats, // [N, 3, 3] output
        cudaStream_t stream = nullptr);

    //=========================================================================
    // Relocation (MCMC densification)
    //=========================================================================

    void relocation(
        float* opacities,    // [N] - modified in-place
        float* scales,       // [N, 3] - modified in-place
        const float* ratios, // [N]
        const float* binoms, // [n_max, n_max]
        int64_t N,
        int32_t n_max,
        float min_opacity,
        cudaStream_t stream = nullptr);

    void add_noise(
        float* raw_opacities, // [N] - modified in-place
        float* raw_scales,    // [N, 3] - modified in-place
        float* raw_quats,     // [N, 4] - modified in-place
        const float* noise,   // [N, 3]
        float* means,         // [N, 3] - modified in-place
        int64_t N,
        float current_lr,
        cudaStream_t stream = nullptr);

    //=========================================================================
    // View Direction Computation for SH
    //=========================================================================

    void compute_view_dirs(
        const float* means,    // [N, 3]
        const float* viewmats, // [C, 4, 4]
        uint32_t C,
        uint32_t N,
        float* dirs, // [C, N, 3] output
        cudaStream_t stream = nullptr,
        const int32_t* vis_gids = nullptr);

    //=========================================================================
    // Projection - Unscented Transform for 3DGS
    //=========================================================================

    void projection_ut_3dgs_fused(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional for rolling shutter
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // [C, 6/4] optional
        const float* tangential_coeffs, // [C, 2] optional
        const float* thin_prism_coeffs, // [C, 2] optional
        // outputs (pre-allocated)
        int32_t* radii,       // [C, N, 2] or [count, 2]
        float* means2d,       // [C, N, 2] or [count, 2]
        float* depths,        // [C, N] or [count]
        float* conics,        // [C, N, 3] or [count, 3]
        float* compensations, // [C, N] or [count] optional
        float* dilations,     // [C, N] or [count] optional, mip filter
        cudaStream_t stream = nullptr,
        uint32_t count = 0,
        const int32_t* vis_gids = nullptr);

    size_t query_vis_select_workspace_bytes(uint32_t N, cudaStream_t stream = nullptr);

    void projection_ut_3dgs_cull_and_select(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint8_t* vis_mask,
        int32_t* vis_gids_out,
        uint32_t* d_nnz_out,
        void* cub_ws,
        size_t cub_ws_bytes,
        cudaStream_t stream = nullptr);

    void launch_scatter_gid_to_vis(
        const int32_t* vis_gids,
        uint32_t nnz,
        uint32_t N,
        int32_t* gid_to_vis,
        cudaStream_t stream = nullptr);

    //=========================================================================
    // Rasterization - Forward
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_fwd(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, channels]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, channels] (can be nullptr) - solid color
        const float* bg_images,   // [C, channels, H, W] (can be nullptr) - per-pixel background
        const bool* masks,        // [C, tile_height, tile_width] (can be nullptr)
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // outputs (pre-allocated)
        float* renders,    // [C, image_height, image_width, channels]
        float* alphas,     // [C, image_height, image_width, 1]
        int32_t* last_ids, // [C, image_height, image_width]
        cudaStream_t stream = nullptr, TileRange tiles = {},
        float* median_depth = nullptr,
        const ScreenFootprint& footprint = {},
        int32_t* median_ids = nullptr, // lets the micro-tile forward cull sub-tiles
        float* median_deltas = nullptr,
        const int32_t* vis_gids = nullptr);

    //=========================================================================
    // Rasterization - Backward
    //=========================================================================

    struct ColorVarianceRender {
        const float* render_colors = nullptr;    // [C, channels, H, W] forward render output
        const float* pixel_weight = nullptr;     // [C, H, W] (or [H, W] when C == 1)
        const float* pixel_weight_sum = nullptr; // [1] device scalar sum(pixel_weight)
        float* loss_out = nullptr;               // [1] optional device scalar loss
        float weight = 0.0f;

#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool enabled() const { return weight > 0.0f && render_colors != nullptr; }
    };

    struct RenderGradPlanes {
        const float* v_rgb = nullptr;      // [3, H, W] CHW
        const float* v_depth = nullptr;    // [1, H, W]
        const float* v_normal = nullptr;   // [3, H, W] CHW
        const float* v_depth_sq = nullptr; // [1, H, W]

#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool enabled() const {
            return v_rgb != nullptr || v_depth != nullptr || v_normal != nullptr || v_depth_sq != nullptr;
        }
    };

    struct ExtraDepthBwd {
        const float* v_median_depth = nullptr;    // [C, H, W]
        const int32_t* median_ids = nullptr;      // [C, H, W] isect_idx from forward (-1 if none)
        const float* median_deltas = nullptr;     // [C, H, W] (d_m - d_{m-1}) from forward (0 if first splat)
        const float* free_space_limit = nullptr;  // [C, H, W] conservative max empty-air depth (>0 active)
        const float* free_space_weight = nullptr; // [C, H, W] per-pixel opacity suppression weight

#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool has_median() const { return v_median_depth != nullptr && median_ids != nullptr; }
#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool has_free_space() const {
            return free_space_limit != nullptr && free_space_weight != nullptr;
        }
#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool enabled() const { return has_median() || has_free_space(); }
    };

    void rasterize_to_pixels_from_world_3dgs_bwd(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, channels]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // forward outputs
        const float* render_alphas, // [C, image_height, image_width, 1]
        const int32_t* last_ids,    // [C, image_height, image_width]
        // gradients of outputs
        const float* v_render_colors, // [C, image_height, image_width, channels]
        const float* v_render_alphas, // [C, image_height, image_width, 1]
        // gradient outputs (pre-allocated, accumulated with atomics)
        float* v_means,                       // [N, 3]
        float* v_quats,                       // [N, 4]
        float* v_scales,                      // [N, 3]
        float* v_colors,                      // [C, N, channels]
        float* v_opacities,                   // [C, N]
        float* densification_weight,          // [N] or nullptr
        float* densification_error,           // [N] or nullptr
        const float* densification_error_map, // [H, W] or nullptr
        const void* edge_weight_map,          // [H, W] Float32 or Float16 or nullptr
        float* edge_score_out,                // [N] or nullptr
        cudaStream_t stream = nullptr, TileRange tiles = {},
        const ScreenFootprint& footprint = {},
        const ColorVarianceRender& color_variance = {},
        float* blend_peak_out = nullptr,
        const RenderGradPlanes& grad_planes = {},
        bool edge_weight_fp16 = false,
        const ExtraDepthBwd& extra_depth = {},
        const int32_t* vis_gids = nullptr);

    //=========================================================================
    // High-level API: Fully fused rasterization with SH evaluation
    //=========================================================================

    struct RasterizeWithSHResult {
        // Caller must pre-allocate these buffers:
        float* render_colors;     // [C, H, W, channels]
        float* render_alphas;     // [C, H, W, 1]
        int32_t* radii;           // [C, N, 2]
        float* means2d;           // [C, N, 2]
        float* depths;            // [C, N]
        float* colors;            // [C, N, channels]
        float* dirs;              // [C, N, 3] viewing directions for SH
        float* conics;            // [C, N, 3] covariance matrices
        int32_t* tiles_per_gauss; // [C, N]
        int32_t* tile_offsets;    // [C, tile_height, tile_width]
        int32_t* last_ids;        // [C, H, W]
        float* compensations;     // [C, N] optional (can be nullptr)
        float* dilations;         // [C, N] optional (can be nullptr)
        // Borrowed from TLS high-water isect cache — do NOT cudaFree.
        int64_t* isect_ids;                  // [n_isects]
        uint32_t* isect_keys32 = nullptr;    // [n_sort] optional 32-bit packed keys
        int32_t* flatten_ids;                // [n_sort]
        int64_t n_isects;
        int32_t n_sort = 0;
        bool sub_tile_masks = false;         // isect_ids/isect_keys32 hold sub-tile masks
        const int32_t* tile_order = nullptr; // [n_tiles] optional LPT tile order
        std::vector<TileBatch> batches;      // Empty on the ordinary single-batch path
    };

    void rasterize_from_world_with_sh_fwd(
        // Gaussian parameters
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N]
        const float* sh0,       // [N, 1, 3]
        const ShRestSource& shN,
        uint32_t sh_degree,
        uint32_t sh_layout_degree,
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // dimensions
        uint32_t N,
        uint32_t C,
        uint32_t K, // number of SH coefficients
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        // settings
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode, // 0=RGB, 1=D, 2=ED, 3=RGB_D, 4=RGB_ED
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // outputs (result struct with pre-allocated buffers)
        RasterizeWithSHResult& result,
        cudaStream_t stream = nullptr,
        // Rolling shutter: the reference camera for view directions and per-splat
        // depth/normal features. nullptr uses viewmats0.
        const float* reference_viewmats = nullptr,
        float* median_depth = nullptr,
        // [C, tile_height, tile_width] live sub-tile bits; pairs only reach those sub-tiles.
        const uint32_t* tile_sub_masks = nullptr,
        const float* cached_unit_rays = nullptr,
        int32_t* median_ids = nullptr,
        const float* sb_params = nullptr, // [N, sb_lobes * 6] optional
        uint32_t sb_lobes = 0,
        float* median_deltas = nullptr,
        const IntersectArenaHooks* arena_hooks = nullptr,
        const int32_t* vis_gids = nullptr,
        uint32_t nnz = 0);

    void rasterize_from_world_with_sh_bwd(
        // Gaussian parameters
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N]
        uint32_t sh_degree,
        uint32_t sh_layout_degree,
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // dimensions
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        // settings
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        // saved from forward
        const float* render_alphas,  // [C, H, W, 1]
        const int32_t* last_ids,     // [C, H, W]
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        uint32_t n_isects,
        const float* colors,        // [C, N, channels]
        const float* dirs,          // [C, N, 3]
        const int32_t* radii,       // [C, N, 2]
        const float* means2d,       // [C, N, 2]
        const float* depths,        // [C, N]
        const float* compensations, // [C, N]
        const float* dilations,     // [C, N]
        // gradients of outputs
        const float* v_render_colors, // [C, H, W, channels]
        const float* v_render_alphas, // [C, H, W, 1]
        // gradient outputs (pre-allocated, accumulated)
        float* v_means,                       // [N, 3]
        float* v_quats,                       // [N, 4]
        float* v_scales,                      // [N, 3]
        float* v_opacities,                   // [N]
        float* v_sh0,                         // [N, 3], accumulated
        float* v_shN,                         // swizzled SH-rest, accumulated; may be null
        float* densification_weight,          // [N] or nullptr
        float* densification_error,           // [N] or nullptr
        const float* densification_error_map, // [H, W] or nullptr
        const void* edge_weight_map,          // [H, W] Float32 or Float16 or nullptr
        float* edge_score_out,                // [N] or nullptr
        cudaStream_t stream = nullptr,
        const std::vector<TileBatch>& batches = {}, int32_t* tiles_per_gauss = nullptr,
        const float* reference_viewmats = nullptr, // as in the forward
        const float* conics = nullptr,             // [C, N, 3] the forward's, so tile batches re-cull alike
        const int64_t* tile_keys = nullptr,        // the forward's keys when they hold sub-tile masks
        const uint32_t* tile_sub_masks = nullptr,  // the forward's, so tile batches re-cull alike
        const ColorVarianceRender& color_variance = {},
        float* blend_peak_out = nullptr,
        float* color_grad_workspace = nullptr, // [C, N, channels]
        const float* cached_unit_rays = nullptr,
        const RenderGradPlanes& grad_planes = {},
        const std::function<void(const float*, const float*, uint32_t, const int32_t*, cudaStream_t)>& on_sh_colors_ready = {},
        const uint32_t* tile_keys32 = nullptr,
        bool edge_weight_fp16 = false,
        const int32_t* tile_order = nullptr,
        const ExtraDepthBwd& extra_depth = {},
        const float* sb_params = nullptr, // [N, sb_lobes * 6] optional
        uint32_t sb_lobes = 0,
        float* v_sb_params = nullptr,     // [N, sb_lobes * 6], accumulated
        const IntersectArenaHooks* arena_hooks = nullptr,
        const int32_t* vis_gids = nullptr,
        uint32_t nnz = 0);

} // namespace gsplat_lfs
