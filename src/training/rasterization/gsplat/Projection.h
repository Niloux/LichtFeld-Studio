/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    void launch_projection_ut_3dgs_fused_kernel(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // outputs
        int32_t* radii,       // [C, N, 2] or [count, 2]
        float* means2d,       // [C, N, 2] or [count, 2]
        float* depths,        // [C, N] or [count]
        float* conics,        // [C, N, 3] or [count, 3]
        float* compensations, // [C, N] or [count] optional (can be nullptr)
        float* dilations,     // [C, N] or [count] optional (can be nullptr)
        cudaStream_t stream = nullptr,
        uint32_t count = 0,
        const int32_t* vis_gids = nullptr,
        bool calc_compensations = false);

    size_t query_vis_select_workspace_bytes(uint32_t N, cudaStream_t stream);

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
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint8_t* vis_mask,
        int32_t* vis_gids_out,
        uint32_t* d_nnz_out,
        void* cub_ws,
        size_t cub_ws_bytes,
        cudaStream_t stream);

    void launch_scatter_gid_to_vis(
        const int32_t* vis_gids,
        uint32_t nnz,
        uint32_t N,
        int32_t* gid_to_vis,
        cudaStream_t stream);

} // namespace gsplat_lfs
