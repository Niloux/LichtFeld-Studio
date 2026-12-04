/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/normal_bilateral_grid.hpp"
#include "core/assert.hpp"

namespace lfs::training {

    NormalBilateralGrid::NormalBilateralGrid(
        const int num_views,
        const int grid_x,
        const int grid_y,
        const int grid_z,
        const Config config)
        : num_views_(num_views),
          grid_x_(grid_x),
          grid_y_(grid_y),
          grid_z_(grid_z),
          view_stride_elems_(3ULL * static_cast<size_t>(grid_z) * static_cast<size_t>(grid_y) * static_cast<size_t>(grid_x)),
          config_(config) {
        LFS_ASSERT_MSG(num_views > 0, "NormalBilateralGrid requires num_views > 0");
        LFS_ASSERT_MSG(grid_x > 0 && grid_y > 0 && grid_z > 0,
                       "NormalBilateralGrid dimensions must be positive");
        const lfs::core::TensorShape all_shape{
            static_cast<size_t>(num_views), 3, static_cast<size_t>(grid_z),
            static_cast<size_t>(grid_y), static_cast<size_t>(grid_x)};
        const lfs::core::TensorShape view_shape{
            3, static_cast<size_t>(grid_z), static_cast<size_t>(grid_y), static_cast<size_t>(grid_x)};
        grids_ = lfs::core::Tensor::zeros(all_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        adagrad_accum_ = lfs::core::Tensor::zeros(all_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        grad_ = lfs::core::Tensor::zeros(view_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
    }

    float* NormalBilateralGrid::view_grid_ptr(const int view_idx) {
        LFS_ASSERT_MSG(view_idx >= 0 && view_idx < num_views_, "NormalBilateralGrid view index out of range");
        return grids_.ptr<float>() + static_cast<size_t>(view_idx) * view_stride_elems_;
    }

    float* NormalBilateralGrid::view_accum_ptr(const int view_idx) {
        LFS_ASSERT_MSG(view_idx >= 0 && view_idx < num_views_, "NormalBilateralGrid view index out of range");
        return adagrad_accum_.ptr<float>() + static_cast<size_t>(view_idx) * view_stride_elems_;
    }

    lfs::core::Tensor NormalBilateralGrid::grid_for_view(const int view_idx) const {
        LFS_ASSERT_MSG(view_idx >= 0 && view_idx < num_views_, "NormalBilateralGrid view index out of range");
        return grids_.slice(0, view_idx, view_idx + 1).squeeze(0);
    }

    lfs::core::Tensor NormalBilateralGrid::apply(
        const lfs::core::Tensor& target_normal,
        const int view_idx,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(target_normal.is_valid() && target_normal.ndim() == 3 && target_normal.shape()[0] == 3,
                       "NormalBilateralGrid::apply expects [3, H, W] tensor");
        const int height = static_cast<int>(target_normal.shape()[1]);
        const int width = static_cast<int>(target_normal.shape()[2]);
        if (!output_buffer_.is_valid() || output_buffer_.shape() != target_normal.shape()) {
            output_buffer_ = lfs::core::Tensor::empty(
                target_normal.shape(), lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        }
        output_buffer_.set_stream(stream);
        grids_.sync_to_stream(stream);
        lfs::training::kernels::launch_normal_bilateral_grid_forward(
            view_grid_ptr(view_idx),
            target_normal.ptr<float>(),
            output_buffer_.ptr<float>(),
            height, width, grid_x_, grid_y_, grid_z_, stream);
        return output_buffer_;
    }

    void NormalBilateralGrid::zero_grad(cudaStream_t stream) {
        if (!grad_.is_valid())
            return;
        grad_.set_stream(stream);
        grad_.zero_();
    }

    void NormalBilateralGrid::backward(
        const lfs::core::Tensor& target_normal,
        const lfs::core::Tensor& grad_output,
        const int view_idx,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(target_normal.is_valid() && grad_output.is_valid() &&
                           target_normal.shape() == grad_output.shape(),
                       "NormalBilateralGrid::backward expects matching [3, H, W] tensors");
        const int height = static_cast<int>(target_normal.shape()[1]);
        const int width = static_cast<int>(target_normal.shape()[2]);
        grids_.sync_to_stream(stream);
        grad_.sync_to_stream(stream);
        lfs::training::kernels::launch_normal_bilateral_grid_backward(
            view_grid_ptr(view_idx),
            target_normal.ptr<float>(),
            grad_output.ptr<float>(),
            grad_.ptr<float>(),
            height, width, grid_x_, grid_y_, grid_z_, stream);
    }

    void NormalBilateralGrid::step_view(const int view_idx, const float tv_weight, cudaStream_t stream) {
        grids_.sync_to_stream(stream);
        adagrad_accum_.sync_to_stream(stream);
        grad_.sync_to_stream(stream);
        lfs::training::kernels::launch_normal_bilateral_grid_tv_adagrad_step(
            view_grid_ptr(view_idx),
            view_accum_ptr(view_idx),
            grad_.ptr<float>(),
            config_.lr,
            tv_weight,
            config_.max_angle_rad,
            grid_x_, grid_y_, grid_z_, stream);
    }

} // namespace lfs::training
