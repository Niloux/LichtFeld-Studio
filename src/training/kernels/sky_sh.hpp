/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

namespace lfs::training::kernels {

    /// Learned sky background: per-direction colour B(dir) as a degree-3 real spherical
    /// harmonic expansion, one set of 16 coefficients per RGB channel.
    inline constexpr int kSkyShDegree = 3;
    inline constexpr int kSkyShCoeffs = (kSkyShDegree + 1) * (kSkyShDegree + 1); // 16

    /// Fill `background` [3, H, W] (Float32, CUDA) with B(dir) evaluated along each pixel's
    /// camera ray. `camera_rays` is [H, W, 3] camera-space (NaN marks pixels without a ray,
    /// e.g. outside a fisheye circle); those pixels get a black background. `world_to_camera`
    /// is the row-major 4x4 view matrix. `gain` is an optional per-frame RGB multiplier.
    void launch_sky_sh_background(
        const float* coeffs,
        const float* camera_rays,
        const float* world_to_camera,
        const float* gain,
        int width,
        int height,
        float* background,
        cudaStream_t stream = nullptr);

    /// Accumulate the mean colour of high-confidence sky pixels into `sums` [3] and `count` [1]
    /// (both zero-initialised by the caller). A pixel counts as sky when its mask is outside the
    /// foreground "keep" band; inside the pure-sky band only bright pixels are used, so transient
    /// or outside-field dark samples do not seed the model.
    void launch_sky_sh_init_stats(
        const float* image,
        const float* mask,
        int width,
        int height,
        float* sums,
        float* count,
        cudaStream_t stream = nullptr);

    /// Sky-only L1 loss on the composited image C = rgb + (1 - alpha) * B(dir):
    ///   loss_sum += sum over sky pixels and channels of |C - gt|
    ///   grad_coeffs[c * 16 + k] += sum over sky pixels of sign(C - gt) * (1 - alpha) * gain_c * Y_k
    ///   grad_gain[c]            += sum over sky pixels of sign(C - gt) * (1 - alpha) * B_c
    /// No gradient is produced for rgb or alpha, so this path cannot train the Gaussians.
    /// `grad_coeffs` [48], `grad_gain` [3] and `loss_sum`/`count` must be zeroed by the caller.
    void launch_sky_sh_loss(
        const float* image,
        const float* gt,
        const float* alpha,
        const float* mask,
        const float* background,
        const float* camera_rays,
        const float* world_to_camera,
        const float* gain,
        int width,
        int height,
        float* grad_coeffs,
        float* grad_gain,
        float* loss_sum,
        float* count,
        cudaStream_t stream = nullptr);

    /// Divide the accumulated gradient/loss by 3 * count (no-op when count is zero).
    void launch_sky_sh_loss_finalize(
        float* grad_coeffs,
        float* grad_gain,
        float* loss_sum,
        const float* count,
        int num_coeffs,
        bool has_gain,
        cudaStream_t stream = nullptr);

    /// One Adam step over `n` values (SH coefficients or per-frame gains).
    void launch_sky_sh_adam(
        float* values,
        const float* grads,
        float* m,
        float* v,
        int n,
        float lr,
        int step,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
