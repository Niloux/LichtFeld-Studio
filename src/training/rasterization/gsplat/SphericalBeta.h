/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    inline constexpr int kSbMaxLobes = 8;
    inline constexpr int kSbParamsPerLobe = 6;
    inline constexpr float kSbSoftplusBeta = 6.931471805599453f; // 10 * ln(2)

    void launch_spherical_beta_add_fwd_kernel(
        const float* dirs,      // [C, N, 3] unnormalized (mean - campos)
        const float* sb_params, // [N, sb_lobes * 6]
        const int32_t* radii,   // [C, N, 2] optional
        uint32_t sb_lobes,
        uint32_t C,
        uint32_t N,
        uint32_t color_stride,
        float* colors, // [C, N, color_stride], added in-place
        cudaStream_t stream = nullptr,
        const int32_t* vis_gids = nullptr);

    void launch_spherical_beta_bwd_kernel(
        const float* dirs,      // [C, N, 3] unnormalized (mean - campos)
        const float* sb_params, // [N, sb_lobes * 6]
        const float* v_colors,  // [C, N, color_stride]
        uint32_t sb_lobes,
        uint32_t C,
        uint32_t N,
        uint32_t color_stride,
        float* v_sb_params, // [N, sb_lobes * 6], accumulated
        float* v_means,     // [N, 3] optional, accumulated
        cudaStream_t stream = nullptr,
        const int32_t* vis_gids = nullptr);

} // namespace gsplat_lfs
