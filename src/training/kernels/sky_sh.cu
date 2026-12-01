/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "sky_sh.hpp"

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "mask_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace lfs::training::kernels {
    namespace {

        constexpr int kBlock = 256;
        constexpr int kChannels = 3;

        // Real spherical harmonics of degree 3, standard normalisation. Only the values 0..15
        // (degrees 0..3) are written.
        __device__ __forceinline__ void sh_basis_degree3(const float x, const float y, const float z, float* ysh) {
            ysh[0] = 0.28209479177387814f;
            ysh[1] = -0.4886025119029199f * y;
            ysh[2] = 0.4886025119029199f * z;
            ysh[3] = -0.4886025119029199f * x;
            ysh[4] = 1.0925484305920792f * x * y;
            ysh[5] = -1.0925484305920792f * y * z;
            ysh[6] = 0.31539156525252005f * (3.0f * z * z - 1.0f);
            ysh[7] = -1.0925484305920792f * x * z;
            ysh[8] = 0.5462742152960396f * (x * x - y * y);
            ysh[9] = -0.5900435899266435f * y * (3.0f * x * x - y * y);
            ysh[10] = 2.890611442640554f * x * y * z;
            ysh[11] = -0.4570457994644658f * y * (5.0f * z * z - 1.0f);
            ysh[12] = 0.3731763325901154f * z * (5.0f * z * z - 3.0f);
            ysh[13] = -0.4570457994644658f * x * (5.0f * z * z - 1.0f);
            ysh[14] = 1.445305721320277f * z * (x * x - y * y);
            ysh[15] = -0.5900435899266435f * x * (x * x - 3.0f * y * y);
        }

        // The same world-direction convention as the ROI kernels: world = R^T * camera ray,
        // where R is the rotation part of the row-major world-to-camera matrix.
        __device__ __forceinline__ float3 camera_ray_to_world_direction(
            const float* __restrict__ world_to_camera,
            const float3 direction) {
            return make_float3(
                world_to_camera[0] * direction.x + world_to_camera[4] * direction.y + world_to_camera[8] * direction.z,
                world_to_camera[1] * direction.x + world_to_camera[5] * direction.y + world_to_camera[9] * direction.z,
                world_to_camera[2] * direction.x + world_to_camera[6] * direction.y + world_to_camera[10] * direction.z);
        }

        __global__ void sky_sh_background_kernel(
            const float* __restrict__ coeffs,
            const float* __restrict__ camera_rays,
            const float* __restrict__ world_to_camera,
            const float* __restrict__ gain,
            const int width,
            const int height,
            float* __restrict__ background) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int num_pixels = width * height;
            if (idx >= num_pixels)
                return;

            const float3 camera_ray = make_float3(camera_rays[3 * idx], camera_rays[3 * idx + 1], camera_rays[3 * idx + 2]);
            if (!isfinite(camera_ray.x) || !isfinite(camera_ray.y) || !isfinite(camera_ray.z)) {
                // No lens ray for this pixel (outside the fisheye circle): render black.
                background[idx] = 0.0f;
                background[num_pixels + idx] = 0.0f;
                background[2 * num_pixels + idx] = 0.0f;
                return;
            }

            float3 world = camera_ray_to_world_direction(world_to_camera, camera_ray);
            const float length = sqrtf(world.x * world.x + world.y * world.y + world.z * world.z);
            if (!(length > 0.0f)) {
                background[idx] = 0.0f;
                background[num_pixels + idx] = 0.0f;
                background[2 * num_pixels + idx] = 0.0f;
                return;
            }
            const float inv_length = 1.0f / length;
            world.x *= inv_length;
            world.y *= inv_length;
            world.z *= inv_length;

            float basis[kSkyShCoeffs];
            sh_basis_degree3(world.x, world.y, world.z, basis);

            for (int c = 0; c < kChannels; ++c) {
                const float* channel = coeffs + c * kSkyShCoeffs;
                float value = 0.0f;
#pragma unroll
                for (int k = 0; k < kSkyShCoeffs; ++k)
                    value += channel[k] * basis[k];
                if (gain != nullptr)
                    value *= gain[c];
                background[static_cast<size_t>(c) * num_pixels + idx] = value;
            }
        }

        __device__ __forceinline__ bool is_high_confidence_sky(
            const float mask_value,
            const float max_channel) {
            if (mask_value >= kMaskSegmentMin && mask_value <= kMaskKeepMin)
                return true;
            // Pure-sky band: only bright samples seed the model; transient objects and the black
            // outside-field ring live in the same band on some datasets.
            return mask_value < kMaskSegmentMin && max_channel >= 0.6f;
        }

        __global__ void sky_sh_init_stats_kernel(
            const float* __restrict__ image,
            const float* __restrict__ mask,
            const int width,
            const int height,
            float* __restrict__ sums,
            float* __restrict__ count) {
            const int num_pixels = width * height;
            float local_sums[kChannels] = {0.0f, 0.0f, 0.0f};
            float local_count = 0.0f;
            for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < num_pixels;
                 idx += static_cast<int>(blockDim.x * gridDim.x)) {
                const float mask_value = mask[idx];
                if (mask_value > kMaskKeepMin)
                    continue;
                float rgb[kChannels];
                float max_channel = 0.0f;
                for (int c = 0; c < kChannels; ++c) {
                    rgb[c] = image[static_cast<size_t>(c) * num_pixels + idx];
                    max_channel = fmaxf(max_channel, rgb[c]);
                }
                if (!is_high_confidence_sky(mask_value, max_channel))
                    continue;
                for (int c = 0; c < kChannels; ++c)
                    local_sums[c] += rgb[c];
                local_count += 1.0f;
            }

            for (int c = 0; c < kChannels; ++c) {
                const float value = lfs::core::warp_ops::block_reduce_sum(local_sums[c]);
                if (threadIdx.x == 0)
                    atomicAdd(sums + c, value);
            }
            const float count_value = lfs::core::warp_ops::block_reduce_sum(local_count);
            if (threadIdx.x == 0)
                atomicAdd(count, count_value);
        }

        __global__ void sky_sh_loss_kernel(
            const float* __restrict__ image,
            const float* __restrict__ gt,
            const float* __restrict__ alpha,
            const float* __restrict__ mask,
            const float* __restrict__ background,
            const float* __restrict__ camera_rays,
            const float* __restrict__ world_to_camera,
            const float* __restrict__ gain,
            const int width,
            const int height,
            float* __restrict__ grad_coeffs,
            float* __restrict__ grad_gain,
            float* __restrict__ loss_sum,
            float* __restrict__ count) {
            const int num_pixels = width * height;
            float acc[kChannels * kSkyShCoeffs];
#pragma unroll
            for (int i = 0; i < kChannels * kSkyShCoeffs; ++i)
                acc[i] = 0.0f;
            float gain_acc[kChannels] = {0.0f, 0.0f, 0.0f};
            float local_loss = 0.0f;
            float local_count = 0.0f;

            for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < num_pixels;
                 idx += static_cast<int>(blockDim.x * gridDim.x)) {
                const float mask_value = mask[idx];
                // Sky pixels are everything outside the foreground "keep" band: the labeled sky
                // band and the pure-sky band.
                if (mask_value > kMaskKeepMin)
                    continue;
                const float gate = 1.0f - alpha[idx];
                if (!(gate > 0.0f))
                    continue;
                const float3 camera_ray = make_float3(
                    camera_rays[3 * idx], camera_rays[3 * idx + 1], camera_rays[3 * idx + 2]);
                if (!isfinite(camera_ray.x) || !isfinite(camera_ray.y) || !isfinite(camera_ray.z))
                    continue;
                float3 world = camera_ray_to_world_direction(world_to_camera, camera_ray);
                const float length = sqrtf(world.x * world.x + world.y * world.y + world.z * world.z);
                if (!(length > 0.0f))
                    continue;
                const float inv_length = 1.0f / length;
                world.x *= inv_length;
                world.y *= inv_length;
                world.z *= inv_length;

                float basis[kSkyShCoeffs];
                sh_basis_degree3(world.x, world.y, world.z, basis);

                local_count += 1.0f;
                for (int c = 0; c < kChannels; ++c) {
                    const size_t offset = static_cast<size_t>(c) * num_pixels + idx;
                    const float diff = image[offset] - gt[offset];
                    local_loss += fabsf(diff);
                    float sign = 0.0f;
                    if (diff > 0.0f)
                        sign = 1.0f;
                    else if (diff < 0.0f)
                        sign = -1.0f;
                    if (sign == 0.0f)
                        continue;
                    const float gain_value = gain != nullptr ? gain[c] : 1.0f;
                    const float coeff_scale = sign * gate * gain_value;
                    float* channel_acc = acc + c * kSkyShCoeffs;
#pragma unroll
                    for (int k = 0; k < kSkyShCoeffs; ++k)
                        channel_acc[k] += coeff_scale * basis[k];
                    if (gain != nullptr && gain_value > 1e-6f)
                        gain_acc[c] += sign * gate * (background[offset] / gain_value);
                }
            }

            // Per-block reduction of the 48 coefficient accumulators and the optional gain.
            lfs::core::warp_ops::block_reduce_sum_n(acc);
            lfs::core::warp_ops::block_reduce_sum_n(gain_acc);
            local_loss = lfs::core::warp_ops::block_reduce_sum(local_loss);
            local_count = lfs::core::warp_ops::block_reduce_sum(local_count);

            if (threadIdx.x == 0) {
#pragma unroll
                for (int i = 0; i < kChannels * kSkyShCoeffs; ++i)
                    atomicAdd(grad_coeffs + i, acc[i]);
                if (gain != nullptr) {
#pragma unroll
                    for (int c = 0; c < kChannels; ++c)
                        atomicAdd(grad_gain + c, gain_acc[c]);
                }
                atomicAdd(loss_sum, local_loss);
                atomicAdd(count, local_count);
            }
        }

        __global__ void sky_sh_loss_finalize_kernel(
            float* __restrict__ grad_coeffs,
            float* __restrict__ grad_gain,
            float* __restrict__ loss_sum,
            const float* __restrict__ count,
            const int num_coeffs) {
            const float sky_count = count[0];
            const float scale = sky_count > 0.0f ? 1.0f / (3.0f * sky_count) : 0.0f;
            const int index = static_cast<int>(threadIdx.x);
            if (index < num_coeffs)
                grad_coeffs[index] *= scale;
            if (grad_gain != nullptr && index < kChannels)
                grad_gain[index] *= scale;
            if (index == 0)
                loss_sum[0] *= scale;
        }

        __global__ void sky_sh_adam_kernel(
            float* __restrict__ values,
            const float* __restrict__ grads,
            float* __restrict__ m,
            float* __restrict__ v,
            const int n,
            const float lr,
            const int step) {
            const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (index >= n)
                return;
            constexpr float beta1 = 0.9f;
            constexpr float beta2 = 0.999f;
            constexpr float eps = 1e-8f;
            const float g = grads[index];
            m[index] = beta1 * m[index] + (1.0f - beta1) * g;
            v[index] = beta2 * v[index] + (1.0f - beta2) * g * g;
            const float bias1 = 1.0f - powf(beta1, static_cast<float>(step));
            const float bias2 = 1.0f - powf(beta2, static_cast<float>(step));
            values[index] -= lr * (m[index] / bias1) / (sqrtf(v[index] / bias2) + eps);
        }

    } // namespace

    void launch_sky_sh_background(
        const float* coeffs,
        const float* camera_rays,
        const float* world_to_camera,
        const float* gain,
        const int width,
        const int height,
        float* background,
        cudaStream_t stream) {
        const int num_pixels = width * height;
        if (num_pixels <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = (num_pixels + kBlock - 1) / kBlock;
        sky_sh_background_kernel<<<blocks, kBlock, 0, stream>>>(
            coeffs, camera_rays, world_to_camera, gain, width, height, background);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sky_sh.background");
    }

    void launch_sky_sh_init_stats(
        const float* image,
        const float* mask,
        const int width,
        const int height,
        float* sums,
        float* count,
        cudaStream_t stream) {
        const int num_pixels = width * height;
        if (num_pixels <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = std::min((num_pixels + kBlock - 1) / kBlock, 4096);
        sky_sh_init_stats_kernel<<<blocks, kBlock, 0, stream>>>(image, mask, width, height, sums, count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sky_sh.init_stats");
    }

    void launch_sky_sh_loss(
        const float* image,
        const float* gt,
        const float* alpha,
        const float* mask,
        const float* background,
        const float* camera_rays,
        const float* world_to_camera,
        const float* gain,
        const int width,
        const int height,
        float* grad_coeffs,
        float* grad_gain,
        float* loss_sum,
        float* count,
        cudaStream_t stream) {
        const int num_pixels = width * height;
        if (num_pixels <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = std::min((num_pixels + kBlock - 1) / kBlock, 4096);
        sky_sh_loss_kernel<<<blocks, kBlock, 0, stream>>>(
            image, gt, alpha, mask, background, camera_rays, world_to_camera, gain,
            width, height, grad_coeffs, grad_gain, loss_sum, count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sky_sh.loss");
    }

    void launch_sky_sh_loss_finalize(
        float* grad_coeffs,
        float* grad_gain,
        float* loss_sum,
        const float* count,
        const int num_coeffs,
        const bool has_gain,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        sky_sh_loss_finalize_kernel<<<1, 64, 0, stream>>>(
            grad_coeffs, has_gain ? grad_gain : nullptr, loss_sum, count, num_coeffs);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sky_sh.finalize");
    }

    void launch_sky_sh_adam(
        float* values,
        const float* grads,
        float* m,
        float* v,
        const int n,
        const float lr,
        const int step,
        cudaStream_t stream) {
        if (n <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = (n + kBlock - 1) / kBlock;
        sky_sh_adam_kernel<<<blocks, kBlock, 0, stream>>>(values, grads, m, v, n, lr, step);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sky_sh.adam");
    }

} // namespace lfs::training::kernels
