/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/kernels/gut_regularization.cuh"
#include "lfs/training/effective_rank.cuh"
#include "lfs/training/opacity_regularization.cuh"

namespace lfs::training::kernels {
    namespace {
        __global__ void capture_gut_mip_compensation_kernel(
            const int32_t* radii, const float* compensation, float* view_compensation, const size_t n) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n && radii[2 * i] > 0 && radii[2 * i + 1] > 0)
                view_compensation[i] = compensation[i];
        }

        __global__ void gut_visible_opacity_regularization_kernel(
            const float* opacity_raw, const float* coverage, const float* mip_compensation,
            float* opacity_grad, const size_t n, const float weight, const float inverse_image_area) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n || coverage[i] <= 0.0f)
                return;

            const float compensation = mip_compensation ? mip_compensation[i] : 1.0f;
            if (compensation > 0.0f) {
                const float opacity = 1.0f / (1.0f + expf(-opacity_raw[i]));
                opacity_grad[i] += lfs::training::visible_opacity_entropy_gradient(
                    weight, coverage[i] * inverse_image_area, opacity, compensation);
            }
        }

        // Mirrors the scale, effective-rank and DC terms in the FastGS backward.
        __global__ void gut_param_regularization_kernel(
            const float* __restrict__ log_scales, float* __restrict__ scales_grad,
            const float* __restrict__ sh0, float* __restrict__ sh0_grad, const int sh0_stride,
            const int n, const float erank_weight, const float dc_weight,
            float* __restrict__ erank_loss_out, float* __restrict__ dc_loss_out,
            const GutShapeRegularization shape) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            float scale_loss = 0.0f;
            float erank_loss = 0.0f;
            float dc_loss = 0.0f;
            if (i < n) {
                const bool apply_shape = !shape.blend_peak || shape.blend_peak[i] > 0.0f;
                if (apply_shape && shape.log_scale_weight > 0.0f) {
                    const float coef = shape.log_scale_weight / (3.0f * static_cast<float>(n));
                    for (int axis = 0; axis < 3; ++axis) {
                        const int offset = 3 * i + axis;
                        const float scale = log_scales[offset];
                        scale_loss += coef * fmaxf(scale, -40.0f);
                        if (scale > -40.0f)
                            scales_grad[offset] += coef;
                    }
                }
                if (apply_shape && erank_weight > 0.0f) {
                    const float* s = log_scales + 3 * i;
                    const auto penalty = lfs::training::effective_rank_penalty(s[0], s[1], s[2]);
                    const float coef = erank_weight / static_cast<float>(n);
                    erank_loss = coef * penalty.value;
                    for (int axis = 0; axis < 3; ++axis)
                        scales_grad[3 * i + axis] += coef * penalty.gradient[axis];
                }
                if (dc_weight > 0.0f) {
                    constexpr float kSh0 = 0.28209479177387814f;
                    const float lo_limit = -0.5f / kSh0;
                    const float hi_limit = (fmaxf(shape.dc_max_rgb, 1.0f) - 0.5f) / kSh0;
                    // The gradient stays per splat; the reported loss is the mean over splats.
                    const float reported_loss_weight = dc_weight / (3.0f * static_cast<float>(n));
                    const float* coeff = sh0 + i * sh0_stride;
                    for (int c = 0; c < 3; ++c) {
                        float delta = 0.0f;
                        if (coeff[c] > hi_limit)
                            delta = coeff[c] - hi_limit;
                        else if (coeff[c] < lo_limit)
                            delta = coeff[c] - lo_limit;
                        sh0_grad[i * sh0_stride + c] += (2.0f * dc_weight / 3.0f) * delta;
                        dc_loss += reported_loss_weight * delta * delta;
                    }
                }
            }
            if (shape.scale_loss_out != nullptr) {
                const float block_sum = lfs::core::warp_ops::block_reduce_sum(scale_loss);
                if (threadIdx.x == 0 && block_sum != 0.0f)
                    atomicAdd(shape.scale_loss_out, block_sum);
            }
            if (erank_loss_out != nullptr) {
                const float block_sum = lfs::core::warp_ops::block_reduce_sum(erank_loss);
                if (threadIdx.x == 0 && block_sum != 0.0f)
                    atomicAdd(erank_loss_out, block_sum);
            }
            if (dc_loss_out != nullptr) {
                const float block_sum = lfs::core::warp_ops::block_reduce_sum(dc_loss);
                if (threadIdx.x == 0 && block_sum != 0.0f)
                    atomicAdd(dc_loss_out, block_sum);
            }
        }
    } // namespace

    void capture_gut_mip_compensation(
        const int32_t* radii, const float* compensation, float* view_compensation,
        const size_t n, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || !radii || !compensation || !view_compensation)
            return;
        constexpr int kBlock = 256;
        capture_gut_mip_compensation_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            radii, compensation, view_compensation, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.gut_opacity_mip");
    }

    void launch_gut_visible_opacity_regularization(
        const float* opacity_raw, const float* coverage, const float* mip_compensation,
        float* opacity_grad, const size_t n, const float weight, const float inverse_image_area,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || weight <= 0.0f || inverse_image_area <= 0.0f ||
            !opacity_raw || !coverage || !opacity_grad)
            return;
        constexpr int kBlock = 256;
        gut_visible_opacity_regularization_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            opacity_raw, coverage, mip_compensation, opacity_grad, n, weight, inverse_image_area);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.gut_visible_opacity");
    }

    void launch_gut_param_regularization(
        const float* log_scales, float* scales_grad, const float* sh0, float* sh0_grad,
        const int sh0_stride, const int n, const float erank_weight, const float dc_weight,
        float* erank_loss_out, float* dc_loss_out, cudaStream_t stream,
        const GutShapeRegularization& shape) {
        stream = resolve_stream(stream);
        if (n <= 0 || (erank_weight <= 0.0f && dc_weight <= 0.0f && shape.log_scale_weight <= 0.0f))
            return;
        constexpr int kBlock = 256;
        gut_param_regularization_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            log_scales, scales_grad, sh0, sh0_grad, sh0_stride, n,
            erank_weight, dc_weight,
            erank_weight > 0.0f ? erank_loss_out : nullptr,
            dc_weight > 0.0f ? dc_loss_out : nullptr, shape);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.gut_params");
    }

    namespace {
        constexpr float kSbSoftplusBeta = 6.931471805599453f; // 10 * ln(2)
        constexpr float kSbMinRawRgb = -0.75f;

        __global__ void gut_sb_post_step_kernel(
            float* __restrict__ sb_params,
            const size_t n,
            const int sb_lobes,
            const float min_beta,
            const float max_beta,
            const float color_decay,
            const float* __restrict__ blend_peak) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            const bool visible = (blend_peak == nullptr || blend_peak[i] > 0.0f);
            const size_t stride = static_cast<size_t>(sb_lobes) * 6u;
            float* const p = sb_params + i * stride;
            for (int l = 0; l < sb_lobes; ++l) {
                const int off = l * 6;
                for (int c = 0; c < 3; ++c) {
                    float val = p[off + c];
                    if (visible && color_decay > 0.0f) {
                        const float z = val * kSbSoftplusBeta;
                        float d_sp = 1.0f;
                        if (z < -20.0f) {
                            d_sp = expf(z);
                        } else if (z <= 20.0f) {
                            d_sp = 1.0f / (1.0f + expf(-z));
                        }
                        val -= color_decay * d_sp;
                    }
                    p[off + c] = fmaxf(val, kSbMinRawRgb);
                }
                p[off + 5] = fminf(fmaxf(p[off + 5], min_beta), max_beta);
            }
        }
    } // namespace

    void launch_gut_sb_post_step(
        float* sb_params,
        const size_t n,
        const int sb_lobes,
        const float min_beta,
        const float max_beta,
        const float color_decay,
        const float* blend_peak,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || sb_lobes <= 0 || sb_params == nullptr) {
            return;
        }
        constexpr size_t kBlock = 256;
        gut_sb_post_step_kernel<<<static_cast<unsigned int>((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            sb_params, n, sb_lobes, min_beta, max_beta, color_decay, blend_peak);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.gut_sb_post_step");
    }

} // namespace lfs::training::kernels
