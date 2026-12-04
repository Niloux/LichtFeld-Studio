/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "training/kernels/normal_bilateral_grid.cuh"

namespace lfs::training {

    /**
     * @brief Per-view coarse 8x8x4 SO(3) bilateral grid for GT normal prior alignment.
     *
     * Models smooth view- and normal-orientation-dependent residual rotations R(w) in axis-angle
     * parameterization, regularized by 3D total variation and optimized per view with AdaGrad.
     */
    class NormalBilateralGrid {
    public:
        struct Config {
            float lr = 1e-2f;
            float tv_weight = 1.0f;
            float max_angle_rad = kernels::kNormalGridMaxAngleRad;
        };

        NormalBilateralGrid(
            int num_views,
            int grid_x = kernels::kNormalGridX,
            int grid_y = kernels::kNormalGridY,
            int grid_z = kernels::kNormalGridZ,
            Config config = {});

        [[nodiscard]] lfs::core::Tensor apply(
            const lfs::core::Tensor& target_normal,
            int view_idx,
            cudaStream_t stream = nullptr);

        void backward(
            const lfs::core::Tensor& target_normal,
            const lfs::core::Tensor& grad_output,
            int view_idx,
            cudaStream_t stream = nullptr);

        void step_view(int view_idx, float tv_weight, cudaStream_t stream = nullptr);

        void zero_grad(cudaStream_t stream = nullptr);

        [[nodiscard]] lfs::core::Tensor grid_for_view(int view_idx) const;
        [[nodiscard]] lfs::core::Tensor grad_scratch() const { return grad_; }
        [[nodiscard]] int num_views() const noexcept { return num_views_; }
        [[nodiscard]] int grid_x() const noexcept { return grid_x_; }
        [[nodiscard]] int grid_y() const noexcept { return grid_y_; }
        [[nodiscard]] int grid_z() const noexcept { return grid_z_; }

    private:
        float* view_grid_ptr(int view_idx);
        float* view_accum_ptr(int view_idx);

        int num_views_;
        int grid_x_;
        int grid_y_;
        int grid_z_;
        size_t view_stride_elems_;
        Config config_;

        lfs::core::Tensor grids_;         // [N, 3, Z, Y, X]
        lfs::core::Tensor adagrad_accum_; // [N, 3, Z, Y, X]
        lfs::core::Tensor grad_;          // [3, Z, Y, X] scratch for active view
        lfs::core::Tensor output_buffer_; // Reusable [3, H, W] buffer
    };

} // namespace lfs::training
