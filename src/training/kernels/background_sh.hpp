/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // The rays of one render: a row-major world-to-camera matrix on the device and the intrinsics of the rendered
    // image, which is width x height pixels.
    struct BackgroundShCamera {
        const float* world_to_camera = nullptr;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
        int model = 0; // lfs::core::CameraModelType
    };

    // A photometric mask [H, W]: pixels it keeps show the kept background instead of the sky, and the sky learns only
    // from the others. Segment reads the mask value as the kept share; SegmentAndIgnore keeps its keep band.
    struct BackgroundShMask {
        const float* mask_f32 = nullptr;
        const uint8_t* mask_u8 = nullptr;
        bool segment_and_ignore = false;
    };

    inline constexpr int kBackgroundShFloorSamples = 64;
    // Lower-hemisphere cap (el < -20 deg) slice inside the 64-point Fibonacci sphere (z_43 = -0.3594 = sin(-21.1 deg)).
    inline constexpr int kBackgroundShLowerCapStart = 43;
    inline constexpr int kBackgroundShLowerCapCount = kBackgroundShFloorSamples - kBackgroundShLowerCapStart;

    struct BackgroundShAdam {
        float lr_dc = 0.0f;
        float lr_rest = 0.0f;
        float beta1 = 0.0f;
        float beta2 = 0.0f;
        float eps = 0.0f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        float lambda_anc = 0.0f;
        float lambda_lap = 0.0f;
        float lambda_floor = 0.0f;
        float floor_min = 0.05f;
        float lambda_lower_soft = 0.0f;
        float lower_target = 0.20f;
    };

    struct BackgroundCubemapAdam {
        float lr = 0.003f;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-8f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        float lambda_l2 = 0.01f;
        float lambda_lap = 0.08f;
        float min_val = -1.0f;
        float max_val = 4.0f;
    };

    // out [3, H, W] = max(0.5 + sum_k coeffs[k] Y_k + cubemap(d), 0) per channel, coeffs [K, 3] for degree 0..3.
    // With a mask, kept pixels blend in kept_background [3, H, W] by their kept share.
    void launch_background_sh_forward(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* kept_background,
        float* out,
        cudaStream_t stream = nullptr,
        const float* cubemap = nullptr,
        int cubemap_res = 0);

    // Adds dL/d(coeffs) [K, 3] (and optionally dL/d(cubemap)) for a render composited as
    // image = colour + (1 - alpha) * background, from grad_image [3, H, W] = dL/d(image) and alpha [H, W].
    // Each block adds its sum once per coefficient. When allow_negative_recovery is true, clamped channels (raw <= 0)
    // whose gradient pulls upward (photo_g < 0) still pass gradient so open skies cannot trap in dead ReLU regions.
    void launch_background_sh_backward(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* grad_image,
        const float* alpha,
        float* grad_coeffs,
        bool allow_negative_recovery = true,
        cudaStream_t stream = nullptr,
        const float* cubemap = nullptr,
        float* grad_cubemap = nullptr,
        int cubemap_res = 0);

    // SegmentAndIgnore variant: learns `segment` (sky) pixels via a direct Huber loss against
    // ground-truth RGB while leaving `keep` (foreground) and `ignore` pixels at exact zero gradient
    // so foreground surfaces never contaminate the learned skybox. When erode_radius > 0, `segment`
    // pixels near `keep` / `ignore` boundaries are skipped to reject 1-2px segmentation fringes.
    void launch_background_sh_backward_segment_and_ignore(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* gt_image_f32,
        const uint8_t* gt_image_u8,
        float* grad_coeffs,
        float sky_photo_weight = 1.0f,
        bool allow_negative_recovery = true,
        cudaStream_t stream = nullptr,
        const float* cubemap = nullptr,
        float* grad_cubemap = nullptr,
        int cubemap_res = 0,
        int erode_radius = 0,
        int* sky_obs_count = nullptr);

    // One Adam step on state [3, K, 3] (coefficients, first and second moments) from grad [K, 3], which it clears.
    // Adds exact gradients of the convex anchor, Dirichlet l(l+1) smoothness, and 4pi positive-floor hinge regularizers
    // before moment updates. The DC row learns at lr_dc, higher degrees (l >= 1) at lr_rest.
    // When active_count != nullptr and *active_count == 0 on device, leaves state and moments untouched.
    void launch_background_sh_adam(
        float* state,
        float* grad,
        const float* c_init,
        const float* y_sphere,
        int num_coeffs,
        const BackgroundShAdam& adam,
        cudaStream_t stream = nullptr,
        const int* active_count = nullptr);

    // One Adam step on residual cubemap state [3, 6, res, res, 3] from grad [6, res, res, 3], which it clears.
    // Applies weak L2 zero-anchor and cross-face spherical Laplacian smoothness before moment updates.
    void launch_background_cubemap_adam(
        float* state,
        float* grad,
        int res,
        const BackgroundCubemapAdam& adam,
        cudaStream_t stream = nullptr,
        const int* active_count = nullptr);

} // namespace lfs::training::kernels
