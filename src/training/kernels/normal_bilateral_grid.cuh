/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

namespace lfs::training::kernels {

    constexpr int kNormalGridX = 8;
    constexpr int kNormalGridY = 8;
    constexpr int kNormalGridZ = 4;
    constexpr float kNormalGridMaxAngleRad = 0.5f;

    void launch_normal_bilateral_grid_forward(
        const float* grid,        // [3, Z, Y, X] for active view
        const float* normal_in,   // [3, H, W] CHW camera-space prior normals
        float* normal_out,        // [3, H, W] CHW rotated normals
        int height,
        int width,
        int grid_x = kNormalGridX,
        int grid_y = kNormalGridY,
        int grid_z = kNormalGridZ,
        cudaStream_t stream = nullptr);

    void launch_normal_bilateral_grid_backward(
        const float* grid,        // [3, Z, Y, X]
        const float* normal_in,   // [3, H, W]
        const float* grad_out,    // [3, H, W]
        float* grad_grid,         // [3, Z, Y, X] (accumulated via atomicAdd)
        int height,
        int width,
        int grid_x = kNormalGridX,
        int grid_y = kNormalGridY,
        int grid_z = kNormalGridZ,
        cudaStream_t stream = nullptr);

    // Adds 3D TV gradient scaled by tv_weight, applies AdaGrad step, clamps ||w|| <= max_angle_rad, and zeroes grad_grid.
    void launch_normal_bilateral_grid_tv_adagrad_step(
        float* grid,              // [3, Z, Y, X]
        float* adagrad_accum,     // [3, Z, Y, X]
        float* grad_grid,         // [3, Z, Y, X] (zeroed on completion)
        float lr,
        float tv_weight,
        float max_angle_rad = kNormalGridMaxAngleRad,
        int grid_x = kNormalGridX,
        int grid_y = kNormalGridY,
        int grid_z = kNormalGridZ,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
