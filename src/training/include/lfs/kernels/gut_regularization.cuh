/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace lfs::training::kernels {

    struct GutShapeRegularization {
        const float* blend_peak = nullptr; // [N], zero for splats absent from the view
        float log_scale_weight = 0.0f;
        float* scale_loss_out = nullptr;
        float dc_max_rgb = 1.0f;
    };

    struct GutSkyNullspaceRegularization {
        const float* means = nullptr;         // [N, 3]
        const float* sh0 = nullptr;           // [N, sh0_stride], first 3 floats are DC SH coeffs
        int sh0_stride = 3;
        const float* cam_position = nullptr;  // [3] device pointer
        const float* sky_sh_coeffs = nullptr; // [K, 3] device pointer
        int sky_sh_degree = 3;
        float sky_up_x = 0.0f;
        float sky_up_y = -1.0f;
        float sky_up_z = 0.0f;
        float weight = 0.0f;
    };

    // The per-splat regularizers that FastGS folds into its fused Adam, for the GUT path, whose backward leaves
    // plain optimizer gradients: the spike-shape (effective rank) penalty on the log scales and the base-colour
    // range penalty on sh0. Same terms, normalization and loss reporting as the fused kernel; the colour gate is
    // not applied (every channel regularized). Gradients accumulate into the optimizer's; losses add to
    // caller-owned device scalars (either may be null). A zero weight skips its term.
    void launch_gut_param_regularization(
        const float* log_scales, // [N, 3]
        float* scales_grad,      // [N, 3]
        const float* sh0,        // [N, sh0_stride], first three are the DC colour coefficients
        float* sh0_grad,         // [N, sh0_stride]
        int sh0_stride,
        int n,
        float erank_weight,
        float dc_weight,
        float* erank_loss_out,
        float* dc_loss_out,
        cudaStream_t stream = nullptr,
        const GutShapeRegularization& shape = {});

    // Only projected rows have initialized mip compensation. Preserve values from other tiles.
    void capture_gut_mip_compensation(
        const int32_t* radii, const float* compensation, float* view_compensation,
        size_t n, cudaStream_t stream, const int32_t* vis_gids = nullptr);

    // One update per camera after all tiles have contributed to the MRNF coverage row.
    void launch_gut_visible_opacity_regularization(
        const float* opacity_raw, const float* coverage, const float* mip_compensation,
        float* opacity_grad, size_t n, float weight, float inverse_image_area, cudaStream_t stream,
        const GutSkyNullspaceRegularization& sky_nullspace = {});

    // Post-step Spherical Beta constraint kernel: applies visible-only decoupled color decay
    // (p_rgb -= color_decay * d_softplus(p_rgb)), floors raw RGB at -0.75 to prevent permanent
    // float32 gradient death, and clamps sharpness beta into [min_beta, max_beta].
    void launch_gut_sb_post_step(
        float* sb_params, // [N, sb_lobes * 6]
        size_t n,
        int sb_lobes,
        float min_beta,
        float max_beta,
        float color_decay,
        const float* blend_peak = nullptr, // [N], nullable; when non-null, decays visible splats only
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
