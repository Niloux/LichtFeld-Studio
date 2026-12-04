/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "gsplat/Common.h"
#include "gsplat/TileBatch.h"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/render_output.hpp"
#include <cstdint>
#include <cuda_runtime.h>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lfs::training {

    class RasterizerPhaseArena;

    // Render modes for gsplat rasterizer
    enum class GsplatRenderMode {
        RGB = 0,    // RGB only
        D = 1,      // Depth only
        ED = 2,     // Expected depth
        RGB_D = 3,  // RGB + depth
        RGB_ED = 4, // RGB + expected depth
        RGB_D_N = 5, // RGB + accumulated depth + camera-space normals + accumulated squared depth
        // Occupancy line per pixel: channel 0 is the coverage an opacity profile reaches the given
        // level at, channels 1 and 2 are the line c0, c1 whose square gives that profile at a depth.
        BAND = 6
    };

    // Forward pass context - holds raw pointers needed for backward (arena allocated)
    struct GsplatRasterizeContext {
        // Raw pointers to arena-allocated intermediate buffers
        lfs::core::Tensor camera_rays;       // [H,W,3], depth-to-camera-position multiplier
        float* render_colors_ptr = nullptr;  // [C, channels, H, W]
        float* render_alphas_ptr = nullptr;  // [C, 1, H, W]
        int32_t* radii_ptr = nullptr;        // [C, N, 2]
        float* means2d_ptr = nullptr;        // [C, N, 2]
        float* depths_ptr = nullptr;         // [C, N]
        float* colors_ptr = nullptr;         // [C, N, channels]
        float* dirs_ptr = nullptr;           // [C, N, 3]
        int32_t* tile_offsets_ptr = nullptr; // [C, tile_height, tile_width]
        int32_t* last_ids_ptr = nullptr;     // [C, H, W]
        float* compensations_ptr = nullptr;  // [C, N] or nullptr
        float* dilations_ptr = nullptr;      // [C, N] or nullptr

        // Borrowed from the gsplat TLS VMM intersection cache (do NOT free).
        // Valid from forward through backward on this thread; released by the
        // cache release hook or at thread shutdown.
        int64_t* isect_ids_ptr = nullptr;
        uint32_t* isect_keys32_ptr = nullptr;
        bool sub_tile_masks = false; // isect_ids/isect_keys32 hold sub-tile masks in place of depths
        int32_t* flatten_ids_ptr = nullptr;
        int64_t n_isects = 0;
        std::vector<gsplat_lfs::TileBatch> batches;
        int32_t* tiles_per_gauss_ptr = nullptr;
        const float* conics_ptr = nullptr; // arena; tile batches re-cull with it in backward
        int32_t n_sort = 0;
        const int32_t* tile_order_ptr = nullptr;

        // Saved input tensors (references, not copies)
        lfs::core::Tensor means;               // [N, 3]
        lfs::core::Tensor quats;               // [N, 4]
        lfs::core::Tensor scales;              // [N, 3]
        lfs::core::Tensor opacities;           // [N]
        lfs::core::Tensor sh0;                 // [N, 1, 3]
        lfs::core::Tensor shN;                 // Resident FP32 or q16 SH-rest buffer
        lfs::core::Tensor sb_params;           // [N, sb_lobes * 6] optional
        lfs::core::Tensor bg_color;            // [3] or [C, 3]

        // Camera pointers (kept alive by K_tensor)
        const float* viewmat_ptr = nullptr;      // [C, 4, 4]
        const float* cam_position_ptr = nullptr; // [3], world; owned by the camera
        const float* K_ptr = nullptr;            // [C, 3, 3]
        lfs::core::Tensor K_tensor;              // Keeps K_ptr alive

        // Rolling shutter: world-to-camera of the first and last readout line of the
        // render window. viewmat_ptr stays the reference (mid-readout) pose.
        const float* shutter_viewmats_ptr = nullptr; // [2, 4, 4] or nullptr
        ShutterType shutter_type = ShutterType::GLOBAL;
        lfs::core::Tensor shutter_viewmats; // Keeps shutter_viewmats_ptr alive

        // Distortion coefficients
        const float* radial_ptr = nullptr;
        const float* tangential_ptr = nullptr;
        const float* thin_prism_ptr = nullptr;
        lfs::core::Tensor radial_cuda;
        lfs::core::Tensor tangential_cuda;
        lfs::core::Tensor thin_prism_cuda;

        // Dimensions
        uint32_t N = 0;
        uint32_t nnz = 0;
        int32_t* vis_gids_ptr = nullptr; // [nnz] sorted surviving global Gaussian ids (nullptr when dense)
        uint32_t K_sh = 0;
        uint32_t channels = 0;
        uint32_t tile_width = 0;
        uint32_t tile_height = 0;

        // Settings
        uint32_t sh_degree = 0;
        uint32_t sh_layout_degree = 0;
        uint32_t sb_lobes = 0;
        bool sb_active = false;
        uint32_t image_width = 0;
        uint32_t image_height = 0;
        uint32_t tile_size = 0;
        float eps2d = 0.0f;
        float near_plane = 0.0f;
        float far_plane = 0.0f;
        float radius_clip = 0.0f;
        float scaling_modifier = 1.0f;
        bool calc_compensations = false;
        GsplatRenderMode render_mode = GsplatRenderMode::RGB;
        CameraModelType camera_model = PINHOLE;

        // Memory arena frame ID (for releasing arena memory in backward)
        uint64_t frame_id = 0;
        std::shared_ptr<RasterizerPhaseArena> phase_arena;
        // Stream the forward chained the arena frame on; release/backward match.
        cudaStream_t stream = nullptr;

        // Tile-based training (0 = full image)
        int render_tile_x_offset = 0;
        int render_tile_y_offset = 0;
        int render_tile_width = 0;
        int render_tile_height = 0;

        // Background image for per-pixel blending (optional, empty = use bg_color)
        lfs::core::Tensor bg_image;

        lfs::core::Tensor tile_sub_masks; // [tile_height, tile_width] live sub-tiles, or empty for all
        const float* unit_rays_ptr = nullptr;
        int32_t* median_ids_ptr = nullptr;
        lfs::core::Tensor median_ids; // Keeps median_ids_ptr alive when allocated internally
        float* median_deltas_ptr = nullptr;
        lfs::core::Tensor median_deltas; // Keeps median_deltas_ptr (d_m - d_{m-1}) alive when allocated internally
    };

    // Accumulates FP64 removal energy into aligned CUDA UInt8 [N, sizeof(double)] storage.
    // The caller zeros these bytes once; each call adds a view without clearing them.
    lfs::Status gsplat_accumulate_pop_scores(const GsplatRasterizeContext& ctx, lfs::core::Tensor& scores);

    // Forward pass with optional tiling (tile_width/height=0 = full image)
    // mip_filter: optimization.mip_filter, the smaller dilation plus opacity compensation
    // bg_image is optional - if provided, uses per-pixel background blending instead of solid color
    std::expected<std::pair<RenderOutput, GsplatRasterizeContext>, std::string> gsplat_rasterize_forward(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        int tile_x_offset = 0,
        int tile_y_offset = 0,
        int tile_width = 0,
        int tile_height = 0,
        float scaling_modifier = 1.0f,
        bool mip_filter = false,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        const lfs::core::Tensor& bg_image = {},
        // [H, W] Float32 pixel weights: pixels farther than one 8 px sub-tile from any
        // weight > 0 are not rasterized and stay background with zero alpha.
        const lfs::core::Tensor& pixel_weights = {},
        float* median_depth = nullptr,
        uint32_t cull_margin = 8,
        bool enable_sb = true);

    struct GsplatColorVarianceLoss {
        lfs::core::Tensor loss;
        float weight = 0.0f;
        lfs::core::Tensor pixel_weight;
    };

    // Temporary storage for loss work consumed before rasterizer backward.
    std::function<char*(size_t)> begin_gsplat_loss_phase(GsplatRasterizeContext& ctx);
    [[nodiscard]] size_t gsplat_loss_phase_available_bytes(const GsplatRasterizeContext& ctx);

    // Explicit backward pass - computes gradients and accumulates into optimizer
    void gsplat_rasterize_backward(
        const GsplatRasterizeContext& ctx,
        const lfs::core::Tensor& grad_image,
        const lfs::core::Tensor& grad_alpha,
        lfs::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const lfs::core::Tensor& pixel_error_map = {},
        const lfs::core::Tensor& edge_weight_map = {},
        lfs::core::Tensor edge_score_out = {},
        const lfs::core::Tensor& grad_depth = {},
        const lfs::core::Tensor& grad_normal = {},
        float flatten_weight = 0.f,
        const GsplatColorVarianceLoss& color_variance = {},
        core::Tensor blend_peak_out = {}, // [N], raised to max(alpha * T) across the view's tiles
        const lfs::core::Tensor& grad_depth_sq = {},
        int fuse_shN_iteration = -1,
        const lfs::core::Tensor& grad_median_depth = {},
        const lfs::core::Tensor& free_space_limit = {},
        const lfs::core::Tensor& free_space_weight = {});

    // Release per-thread renderer caches before the owning CUDA stream is torn down.
    bool release_gsplat_rasterizer_thread_local_caches() noexcept;

    // Convenience wrapper for inference (no backward needed)
    inline RenderOutput gsplat_rasterize(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        float scaling_modifier = 1.0f,
        bool mip_filter = false,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        bool enable_sb = true,
        const lfs::core::Tensor& bg_image = {}) {
        auto result = gsplat_rasterize_forward(
            viewpoint_camera, gaussian_model, bg_color, 0, 0, 0, 0,
            scaling_modifier, mip_filter, render_mode, use_gut,
            bg_image, {}, nullptr, 8, enable_sb);
        if (!result) {
            throw std::runtime_error(result.error());
        }
        // Isect/flatten ids live in the frame's phase_arena prefix and are released on end_frame.
        // Stream-ordered arena end_frame keeps the frame chain intact (a
        // streamless end_frame would force a device sync on the calling — often
        // UI — thread every inference render).
        const cudaStream_t stream = result->second.stream;
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        arena.end_frame(result->second.frame_id, stream);
        return result->first;
    }

    // Inference-only rasterization does not mutate the camera; this overload avoids
    // forcing callers with const camera handles to cast away constness at the call site.
    inline RenderOutput gsplat_rasterize(
        const lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        float scaling_modifier = 1.0f,
        bool mip_filter = false,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        bool enable_sb = true,
        const lfs::core::Tensor& bg_image = {}) {
        return gsplat_rasterize(
            const_cast<lfs::core::Camera&>(viewpoint_camera),
            gaussian_model,
            bg_color,
            scaling_modifier,
            mip_filter,
            render_mode,
            use_gut,
            enable_sb,
            bg_image);
    }

} // namespace lfs::training
