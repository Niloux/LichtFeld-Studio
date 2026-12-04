/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: GPL-3.0-or-later AND Apache-2.0
 *
 * Based on NVIDIA PPISP implementation.
 */

#include "core/cuda_error.hpp"
#include "lfs/kernels/ppisp.cuh"
#include "ppisp_math.cuh"
#include "ppisp_math_bwd.cuh"
#include <cassert>
#include <cub/cub.cuh>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    namespace {
        constexpr int PPISP_BLOCK_SIZE = 256;

        inline int divUp(int a, int b) { return (a + b - 1) / b; }
    } // namespace

    // Forward kernel (CHW layout). Processes a full-width row band starting at
    // y_offset within an image of full_height rows; vignetting is evaluated in
    // full-image coordinates so banded application matches the full-image pass.
    template <bool ApplyCRF>
    __global__ void ppisp_forward_chw_kernel(int height, int width, int y_offset, int full_height, int num_cameras,
                                             int num_frames, const float* __restrict__ exposure_params,
                                             const VignettingChannelParams* __restrict__ vignetting_params,
                                             const ColorPPISPParams* __restrict__ color_params,
                                             const CRFPPISPChannelParams* __restrict__ crf_params,
                                             const float* __restrict__ rgb_in, float* __restrict__ rgb_out,
                                             int camera_idx, int frame_idx) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int num_pixels = height * width;
        if (idx >= num_pixels)
            return;

        int y = idx / width;
        int x = idx % width;

        // Load RGB from CHW layout
        float3 rgb =
            make_float3(rgb_in[0 * num_pixels + idx], rgb_in[1 * num_pixels + idx], rgb_in[2 * num_pixels + idx]);

        // Pixel coordinates (center of pixel, full-image space)
        float2 pixel_coord = make_float2(x + 0.5f, y_offset + y + 0.5f);

        // ISP Pipeline
        if (frame_idx != -1) {
            ppisp_apply_exposure(rgb, exposure_params[frame_idx], rgb);
        }

        if (camera_idx != -1) {
            ppisp_apply_vignetting(rgb, &vignetting_params[camera_idx * 3], pixel_coord, (float)width,
                                   (float)full_height, rgb);
        }

        if (frame_idx != -1) {
            ppisp_apply_color_correction(rgb, &color_params[frame_idx], rgb);
        }

        if constexpr (ApplyCRF) {
            if (camera_idx != -1) {
                ppisp_apply_crf(rgb, &crf_params[camera_idx * 3], rgb);
            }
        } else if (camera_idx != -1) {
            rgb = ppisp_clamp(rgb, 0.0f, 1.0f);
        }

        // Store output (CHW layout)
        rgb_out[0 * num_pixels + idx] = rgb.x;
        rgb_out[1 * num_pixels + idx] = rgb.y;
        rgb_out[2 * num_pixels + idx] = rgb.z;
    }

    template <bool ApplyCRF>
    __global__ void ppisp_inverse_chw_kernel(int height, int width, const float* __restrict__ exposure_params,
                                             const VignettingChannelParams* __restrict__ vignetting_params,
                                             const ColorPPISPParams* __restrict__ color_params,
                                             const CRFPPISPChannelParams* __restrict__ crf_params,
                                             const float* __restrict__ rgb_in, float* __restrict__ rgb_out,
                                             int camera_idx, int frame_idx) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int num_pixels = height * width;
        if (idx >= num_pixels)
            return;
        float3 rgb = make_float3(rgb_in[idx], rgb_in[num_pixels + idx], rgb_in[2 * num_pixels + idx]);
        if constexpr (ApplyCRF) {
            rgb = ppisp_invert_crf(rgb, &crf_params[camera_idx * 3]);
        }
        rgb = ppisp_invert_color(rgb, &color_params[frame_idx]);
        rgb = ppisp_invert_vignetting(rgb, &vignetting_params[camera_idx * 3], make_float2(idx % width + 0.5f, idx / width + 0.5f),
                                      static_cast<float>(width), static_cast<float>(height));
        rgb = rgb * exp2f(-ppisp_exposure_value(exposure_params[frame_idx]));
        rgb_out[idx] = rgb.x;
        rgb_out[num_pixels + idx] = rgb.y;
        rgb_out[2 * num_pixels + idx] = rgb.z;
    }

    // Backward kernel (CHW layout)
    template <int BLOCK_SIZE, bool ApplyCRF>
    __global__ void ppisp_backward_chw_kernel(int height, int width, int num_cameras, int num_frames,
                                              const float* __restrict__ exposure_params,
                                              const VignettingChannelParams* __restrict__ vignetting_params,
                                              const ColorPPISPParams* __restrict__ color_params,
                                              const CRFPPISPChannelParams* __restrict__ crf_params,
                                              const float* __restrict__ rgb_in, const float* grad_rgb_out,
                                              float* __restrict__ grad_exposure_params,
                                              VignettingChannelParams* __restrict__ grad_vignetting_params,
                                              ColorPPISPParams* __restrict__ grad_color_params,
                                              CRFPPISPChannelParams* __restrict__ grad_crf_params,
                                              float* grad_rgb_in, int camera_idx, int frame_idx) {
        constexpr int WARP_SIZE = 32;
        constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
        static_assert(BLOCK_SIZE % WARP_SIZE == 0, "BLOCK_SIZE must be a multiple of 32");

        const int num_pixels = height * width;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & (WARP_SIZE - 1);
        const int warp = tid / WARP_SIZE;
        const int stride = static_cast<int>(gridDim.x) * BLOCK_SIZE;

        // Per-thread gradient accumulators
        float grad_exposure_local = 0.0f;
        VignettingChannelParams grad_vignetting_local[3] = {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}};
        ColorPPISPParams grad_color_local = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        CRFPPISPChannelParams grad_crf_local[3] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        for (int idx = static_cast<int>(blockIdx.x) * BLOCK_SIZE + tid; idx < num_pixels; idx += stride) {
            float3 grad_rgb = make_float3(grad_rgb_out[0 * num_pixels + idx], grad_rgb_out[1 * num_pixels + idx],
                                          grad_rgb_out[2 * num_pixels + idx]);
            if (grad_rgb.x == 0.0f && grad_rgb.y == 0.0f && grad_rgb.z == 0.0f) {
                grad_rgb_in[0 * num_pixels + idx] = 0.0f;
                grad_rgb_in[1 * num_pixels + idx] = 0.0f;
                grad_rgb_in[2 * num_pixels + idx] = 0.0f;
                continue;
            }

            const int y = idx / width;
            const int x = idx % width;

            // Load input from CHW
            const float3 rgb_input = make_float3(rgb_in[0 * num_pixels + idx], rgb_in[1 * num_pixels + idx],
                                                 rgb_in[2 * num_pixels + idx]);
            const float2 pixel_coord = make_float2(x + 0.5f, y + 0.5f);

            // Recompute forward pass
            float3 rgb = rgb_input;
            float3 rgb_after_exp = rgb;
            float3 rgb_after_vig = rgb;
            float3 rgb_after_color = rgb;

            if (frame_idx != -1) {
                ppisp_apply_exposure(rgb, exposure_params[frame_idx], rgb_after_exp);
                rgb = rgb_after_exp;
            }

            if (camera_idx != -1) {
                ppisp_apply_vignetting(rgb, &vignetting_params[camera_idx * 3], pixel_coord, (float)width,
                                       (float)height, rgb_after_vig);
                rgb = rgb_after_vig;
            } else {
                rgb_after_vig = rgb;
            }

            if (frame_idx != -1) {
                ppisp_apply_color_correction(rgb, &color_params[frame_idx], rgb_after_color);
                rgb = rgb_after_color;
            } else {
                rgb_after_color = rgb;
            }

            // Backward pass (reverse order)
            if constexpr (ApplyCRF) {
                if (camera_idx != -1) {
                    ppisp_apply_crf_bwd(rgb_after_color, &crf_params[camera_idx * 3], grad_rgb, grad_rgb, grad_crf_local);
                }
            } else if (camera_idx != -1) {
                if (rgb_after_color.x <= 0.0f || rgb_after_color.x >= 1.0f)
                    grad_rgb.x = 0.0f;
                if (rgb_after_color.y <= 0.0f || rgb_after_color.y >= 1.0f)
                    grad_rgb.y = 0.0f;
                if (rgb_after_color.z <= 0.0f || rgb_after_color.z >= 1.0f)
                    grad_rgb.z = 0.0f;
            }

            if (frame_idx != -1) {
                ppisp_apply_color_correction_bwd(rgb_after_vig, &color_params[frame_idx], grad_rgb, grad_rgb,
                                                 &grad_color_local);
            }

            if (camera_idx != -1) {
                ppisp_apply_vignetting_bwd(rgb_after_exp, &vignetting_params[camera_idx * 3], pixel_coord, (float)width,
                                           (float)height, grad_rgb, grad_rgb, grad_vignetting_local);
            }

            if (frame_idx != -1) {
                // ppisp_apply_exposure_bwd assigns (does not +=) its output scalar.
                float grad_exp_px = 0.0f;
                ppisp_apply_exposure_bwd(rgb_input, exposure_params[frame_idx], grad_rgb, grad_rgb, grad_exp_px);
                grad_exposure_local += grad_exp_px;
            }

            // Store RGB input gradient (CHW)
            grad_rgb_in[0 * num_pixels + idx] = grad_rgb.x;
            grad_rgb_in[1 * num_pixels + idx] = grad_rgb.y;
            grad_rgb_in[2 * num_pixels + idx] = grad_rgb.z;
        }

        // Single-barrier warp-shuffle block reduction over active parameter accumulators.
        float acc[36];
        acc[0] = grad_exposure_local;
        acc[1] = grad_color_local.b.x;
        acc[2] = grad_color_local.b.y;
        acc[3] = grad_color_local.r.x;
        acc[4] = grad_color_local.r.y;
        acc[5] = grad_color_local.g.x;
        acc[6] = grad_color_local.g.y;
        acc[7] = grad_color_local.n.x;
        acc[8] = grad_color_local.n.y;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            acc[9 + ch * 5 + 0] = grad_vignetting_local[ch].cx;
            acc[9 + ch * 5 + 1] = grad_vignetting_local[ch].cy;
            acc[9 + ch * 5 + 2] = grad_vignetting_local[ch].alpha0;
            acc[9 + ch * 5 + 3] = grad_vignetting_local[ch].alpha1;
            acc[9 + ch * 5 + 4] = grad_vignetting_local[ch].alpha2;
        }
        if constexpr (ApplyCRF) {
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                acc[24 + ch * 4 + 0] = grad_crf_local[ch].toe;
                acc[24 + ch * 4 + 1] = grad_crf_local[ch].shoulder;
                acc[24 + ch * 4 + 2] = grad_crf_local[ch].gamma;
                acc[24 + ch * 4 + 3] = grad_crf_local[ch].center;
            }
        }

        __shared__ float warp_sums[(ApplyCRF ? 36 : 24) * NUM_WARPS];
        const int k_begin = (frame_idx != -1) ? 0 : 9;
        const int k_end = (camera_idx != -1) ? (ApplyCRF ? 36 : 24) : 9;
        for (int k = k_begin; k < k_end; ++k) {
            float val = acc[k];
#pragma unroll
            for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffffu, val, offset);
            }
            if (lane == 0) {
                warp_sums[k * NUM_WARPS + warp] = val;
            }
        }
        __syncthreads();

        if (tid >= k_begin && tid < k_end) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                sum += warp_sums[tid * NUM_WARPS + w];
            }
            if (sum != 0.0f) {
                if (tid == 0) {
                    atomicAdd(&grad_exposure_params[frame_idx], sum);
                } else if (tid < 9) {
                    ColorPPISPParams* out_c = &grad_color_params[frame_idx];
                    switch (tid) {
                    case 1: atomicAdd(&out_c->b.x, sum); break;
                    case 2: atomicAdd(&out_c->b.y, sum); break;
                    case 3: atomicAdd(&out_c->r.x, sum); break;
                    case 4: atomicAdd(&out_c->r.y, sum); break;
                    case 5: atomicAdd(&out_c->g.x, sum); break;
                    case 6: atomicAdd(&out_c->g.y, sum); break;
                    case 7: atomicAdd(&out_c->n.x, sum); break;
                    default: atomicAdd(&out_c->n.y, sum); break;
                    }
                } else if (tid < 24) {
                    const int v = tid - 9;
                    VignettingChannelParams* out_v = &grad_vignetting_params[camera_idx * 3 + (v / 5)];
                    switch (v % 5) {
                    case 0: atomicAdd(&out_v->cx, sum); break;
                    case 1: atomicAdd(&out_v->cy, sum); break;
                    case 2: atomicAdd(&out_v->alpha0, sum); break;
                    case 3: atomicAdd(&out_v->alpha1, sum); break;
                    default: atomicAdd(&out_v->alpha2, sum); break;
                    }
                } else if constexpr (ApplyCRF) {
                    const int c = tid - 24;
                    CRFPPISPChannelParams* out_crf = &grad_crf_params[camera_idx * 3 + (c / 4)];
                    switch (c % 4) {
                    case 0: atomicAdd(&out_crf->toe, sum); break;
                    case 1: atomicAdd(&out_crf->shoulder, sum); break;
                    case 2: atomicAdd(&out_crf->gamma, sum); break;
                    default: atomicAdd(&out_crf->center, sum); break;
                    }
                }
            }
        }
    }

    __device__ __forceinline__ void ppisp_adam_one(float* params, float* exp_avg, float* exp_avg_sq,
                                                   const float* grad, int idx, float lr, float beta1,
                                                   float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps) {
        const bool valid_param = isfinite(params[idx]);
        const float parameter = valid_param ? params[idx] : 0.0f;
        const float g = valid_param && isfinite(grad[idx]) ? grad[idx] : 0.0f;
        float m = valid_param && isfinite(exp_avg[idx]) ? exp_avg[idx] : 0.0f;
        float v = valid_param && isfinite(exp_avg_sq[idx]) && exp_avg_sq[idx] >= 0.0f
                      ? exp_avg_sq[idx]
                      : 0.0f;

        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;

        const float m_hat = m * bc1_rcp;
        const float v_hat_sqrt = sqrtf(v) * bc2_sqrt_rcp;
        const float updated = parameter - lr * m_hat / (v_hat_sqrt + eps);

        if (isfinite(updated) && isfinite(m) && isfinite(v)) {
            params[idx] = updated;
            exp_avg[idx] = m;
            exp_avg_sq[idx] = v;
        } else {
            params[idx] = parameter;
            exp_avg[idx] = 0.0f;
            exp_avg_sq[idx] = 0.0f;
        }
    }

    // Adam update kernel
    __global__ void ppisp_adam_update_kernel(float* params, float* exp_avg, float* exp_avg_sq, const float* grad,
                                             int num_elements, float lr, float beta1, float beta2, float bc1_rcp,
                                             float bc2_sqrt_rcp, float eps) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;
        ppisp_adam_one(params, exp_avg, exp_avg_sq, grad, idx, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps);
    }

    __global__ void ppisp_adam_update_batched_kernel(PPISPAdamGroup g0, PPISPAdamGroup g1, PPISPAdamGroup g2,
                                                     PPISPAdamGroup g3, float lr, float beta1, float beta2,
                                                     float bc1_rcp, float bc2_sqrt_rcp, float eps) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int n0 = g0.n > 0 ? g0.n : 0;
        const int n1 = g1.n > 0 ? g1.n : 0;
        const int n2 = g2.n > 0 ? g2.n : 0;
        const int n3 = g3.n > 0 ? g3.n : 0;
        const int t01 = n0 + n1;
        const int t012 = t01 + n2;
        const int total = t012 + n3;
        if (idx >= total)
            return;
        if (idx < n0) {
            ppisp_adam_one(g0.params, g0.exp_avg, g0.exp_avg_sq, g0.grad, idx, lr, beta1, beta2, bc1_rcp,
                           bc2_sqrt_rcp, eps);
        } else if (idx < t01) {
            ppisp_adam_one(g1.params, g1.exp_avg, g1.exp_avg_sq, g1.grad, idx - n0, lr, beta1, beta2, bc1_rcp,
                           bc2_sqrt_rcp, eps);
        } else if (idx < t012) {
            ppisp_adam_one(g2.params, g2.exp_avg, g2.exp_avg_sq, g2.grad, idx - t01, lr, beta1, beta2, bc1_rcp,
                           bc2_sqrt_rcp, eps);
        } else {
            ppisp_adam_one(g3.params, g3.exp_avg, g3.exp_avg_sq, g3.grad, idx - t012, lr, beta1, beta2, bc1_rcp,
                           bc2_sqrt_rcp, eps);
        }
    }

    // One thread owns one camera's 15 vignetting params so grad += needs no atomics.
    __global__ void ppisp_vignetting_reg_kernel(const float* __restrict__ vig, float* __restrict__ grad,
                                                float* __restrict__ loss, int num_cameras, float w_center,
                                                float w_channel, float w_non_pos, float w_alpha_l2) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;

        float local_loss = 0.0f;
        const int cam = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (cam < num_cameras) {
            const float* p = vig + static_cast<size_t>(cam) * 15;
            float* g = grad ? grad + static_cast<size_t>(cam) * 15 : nullptr;
            const float inv_center = 1.0f / static_cast<float>(num_cameras * 3);
            const float inv_non_pos = 1.0f / static_cast<float>(num_cameras * 3 * 3);
            const float inv_channel = 1.0f / static_cast<float>(num_cameras * 5 * 3);

            if (w_center != 0.0f) {
                const float s = w_center * 2.0f * inv_center;
                for (int ch = 0; ch < 3; ++ch) {
                    const float cx = p[ch * 5 + 0];
                    const float cy = p[ch * 5 + 1];
                    local_loss += w_center * (cx * cx + cy * cy) * inv_center;
                    if (g) {
                        g[ch * 5 + 0] += s * cx;
                        g[ch * 5 + 1] += s * cy;
                    }
                }
            }
            if (w_non_pos != 0.0f || w_alpha_l2 != 0.0f) {
                const float s_l2 = w_alpha_l2 * 2.0f * inv_non_pos;
                for (int ch = 0; ch < 3; ++ch) {
                    for (int a = 0; a < 3; ++a) {
                        const float alpha = p[ch * 5 + 2 + a];
                        if (w_non_pos != 0.0f && alpha > 0.0f) {
                            local_loss += w_non_pos * alpha * inv_non_pos;
                            if (g)
                                g[ch * 5 + 2 + a] += w_non_pos * inv_non_pos;
                        }
                        if (w_alpha_l2 != 0.0f) {
                            local_loss += w_alpha_l2 * alpha * alpha * inv_non_pos;
                            if (g)
                                g[ch * 5 + 2 + a] += s_l2 * alpha;
                        }
                    }
                }
            }
            if (w_channel != 0.0f) {
                const float s = w_channel * 2.0f * inv_channel;
                for (int param = 0; param < 5; ++param) {
                    float vals[3];
                    float mean = 0.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        vals[ch] = p[ch * 5 + param];
                        mean += vals[ch];
                    }
                    mean /= 3.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        const float diff = vals[ch] - mean;
                        local_loss += w_channel * diff * diff * inv_channel;
                        if (g)
                            g[ch * 5 + param] += s * diff;
                    }
                }
            }
        }

        const float block_loss = BlockReduce(temp).Sum(local_loss);
        if (loss && threadIdx.x == 0 && block_loss != 0.0f)
            atomicAdd(loss, block_loss);
    }

    // Block 0: affine-invariant EXIF exposure prior L2.
    // Block 1: per-frame ZCA color latent L2.
    __global__ void ppisp_frame_reg_kernel(const float* __restrict__ exposure_params,
                                           float* __restrict__ exposure_grad,
                                           const float* __restrict__ color_params,
                                           float* __restrict__ color_grad,
                                           const float* __restrict__ exif_ev_centered,
                                           const float* __restrict__ exif_ev_valid,
                                           const int exif_ev_count,
                                           const float exif_ev_ss,
                                           float* __restrict__ loss,
                                           const int num_frames,
                                           const float w_exposure_prior,
                                           const float w_color_l2) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;
        __shared__ float s_mean_e;
        __shared__ float s_slope;

        if (blockIdx.x == 0) {
            if (w_exposure_prior <= 0.0f || !exposure_params || !exif_ev_centered || !exif_ev_valid ||
                exif_ev_count <= 0 || num_frames <= 0)
                return;

            float local_e = 0.0f;
            float local_xe = 0.0f;
            for (int f = static_cast<int>(threadIdx.x); f < num_frames; f += PPISP_BLOCK_SIZE) {
                if (exif_ev_valid[f] > 0.0f) {
                    const float e = ppisp_finite_or_zero(exposure_params[f]);
                    local_e += e;
                    local_xe += ppisp_finite_or_zero(exif_ev_centered[f]) * e;
                }
            }
            const float sum_e = BlockReduce(temp).Sum(local_e);
            __syncthreads();
            const float sum_xe = BlockReduce(temp).Sum(local_xe);
            if (threadIdx.x == 0) {
                s_mean_e = sum_e / static_cast<float>(exif_ev_count);
                s_slope = (exif_ev_ss > 1.0e-4f)
                              ? fminf(0.60f, fmaxf(0.30f, sum_xe / exif_ev_ss))
                              : 0.0f;
            }
            __syncthreads();

            const float mean_e = s_mean_e;
            const float slope = s_slope;
            const float inv_count = 1.0f / static_cast<float>(exif_ev_count);
            const float g_scale = 2.0f * w_exposure_prior * inv_count;
            float local_loss = 0.0f;
            for (int f = static_cast<int>(threadIdx.x); f < num_frames; f += PPISP_BLOCK_SIZE) {
                if (exif_ev_valid[f] > 0.0f) {
                    const float e = ppisp_finite_or_zero(exposure_params[f]);
                    const float x = ppisp_finite_or_zero(exif_ev_centered[f]);
                    const float r = e - (mean_e + slope * x);
                    local_loss += w_exposure_prior * r * r * inv_count;
                    if (exposure_grad)
                        exposure_grad[f] += g_scale * r;
                }
            }
            __syncthreads();
            const float block_loss = BlockReduce(temp).Sum(local_loss);
            if (loss && threadIdx.x == 0 && block_loss != 0.0f)
                atomicAdd(loss, block_loss);
        } else {
            if (w_color_l2 <= 0.0f || !color_params || num_frames <= 0)
                return;
            const int total = num_frames * 8;
            const float inv_total = 1.0f / static_cast<float>(total);
            const float g_scale = 2.0f * w_color_l2 * inv_total;
            float local_loss = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < total; i += PPISP_BLOCK_SIZE) {
                const float c = ppisp_finite_or_zero(color_params[i]);
                local_loss += w_color_l2 * c * c * inv_total;
                if (color_grad)
                    color_grad[i] += g_scale * c;
            }
            const float block_loss = BlockReduce(temp).Sum(local_loss);
            if (loss && threadIdx.x == 0 && block_loss != 0.0f)
                atomicAdd(loss, block_loss);
        }
    }

    __global__ void ppisp_project_mean_kernel(float* __restrict__ exposure, float* __restrict__ color, int n) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;
        __shared__ float smean;
        __shared__ float col_mean[8];

        if (blockIdx.x == 0) {
            float local = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += PPISP_BLOCK_SIZE)
                local += exposure[i];
            const float sum = BlockReduce(temp).Sum(local);
            if (threadIdx.x == 0)
                smean = n > 0 ? sum / static_cast<float>(n) : 0.0f;
            __syncthreads();
            const float mean = smean;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += PPISP_BLOCK_SIZE)
                exposure[i] -= mean;
        } else {
            for (int c = 0; c < 8; ++c) {
                float local = 0.0f;
                for (int f = static_cast<int>(threadIdx.x); f < n; f += PPISP_BLOCK_SIZE)
                    local += color[f * 8 + c];
                const float sum = BlockReduce(temp).Sum(local);
                if (threadIdx.x == 0)
                    col_mean[c] = n > 0 ? sum / static_cast<float>(n) : 0.0f;
                __syncthreads();
            }
            for (int i = static_cast<int>(threadIdx.x); i < n * 8; i += PPISP_BLOCK_SIZE)
                color[i] -= col_mean[i % 8];
        }
    }

    // Inverse of bounded_positive_forward: find raw value that produces target
    // bounded_positive_forward(raw, min_value) = min_value + log(1 + exp(raw))
    // Inverse: raw = log(exp(target - min_value) - 1)
    __device__ __forceinline__ float bounded_positive_inverse(float target, float min_value) {
        float delta = target - min_value;
        return __logf(__expf(delta) - 1.0f);
    }

    // Initialize parameters to zero/identity
    __global__ void ppisp_init_identity_kernel(float* exposure, float* vignetting, float* color, float* crf,
                                               int num_cameras, int num_frames) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < num_frames) {
            exposure[idx] = 0.0f;
        }

        int vig_total = num_cameras * 3 * 5;
        if (idx < vig_total) {
            vignetting[idx] = 0.0f;
        }

        int color_total = num_frames * 8;
        if (idx < color_total) {
            color[idx] = 0.0f;
        }

        // CRF: Initialize to identity curve (toe=1, shoulder=1, gamma=1, center=0.5)
        // CRF layout: [num_cameras * 3 channels * 4 params] where params are [toe, shoulder, gamma, center]
        int crf_total = num_cameras * 3 * 4;
        if (idx < crf_total) {
            int param_idx = idx % 4; // Which of the 4 CRF params
            float raw_value;
            switch (param_idx) {
            case 0: // toe: target=1.0, min_value=0.3
                raw_value = bounded_positive_inverse(1.0f, 0.3f);
                break;
            case 1: // shoulder: target=1.0, min_value=0.3
                raw_value = bounded_positive_inverse(1.0f, 0.3f);
                break;
            case 2: // gamma: target=1.0, min_value=0.1
                raw_value = bounded_positive_inverse(1.0f, 0.1f);
                break;
            default: // case 3: center: sigmoid(0) = 0.5 (identity)
                raw_value = 0.0f;
                break;
            }
            crf[idx] = raw_value;
        }
    }

    // Regularization backward kernel
    // Launch functions
    void launch_ppisp_forward_chw_region(const float* exposure_params, const float* vignetting_params,
                                         const float* color_params, const float* crf_params, const float* rgb_in,
                                         float* rgb_out, int band_height, int width, int y_offset, int full_height,
                                         int num_cameras, int num_frames, int camera_idx, int frame_idx,
                                         cudaStream_t stream, bool apply_crf) {
        assert(band_height > 0 && width > 0);
        assert(y_offset >= 0 && y_offset + band_height <= full_height);
        stream = resolve_stream(stream);
        int num_pixels = band_height * width;
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(num_pixels, threads);

        if (apply_crf) {
            ppisp_forward_chw_kernel<true><<<blocks, threads, 0, stream>>>(
                band_height, width, y_offset, full_height, num_cameras, num_frames, exposure_params,
                reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                reinterpret_cast<const CRFPPISPChannelParams*>(crf_params), rgb_in, rgb_out, camera_idx, frame_idx);
        } else {
            ppisp_forward_chw_kernel<false><<<blocks, threads, 0, stream>>>(
                band_height, width, y_offset, full_height, num_cameras, num_frames, exposure_params,
                reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                reinterpret_cast<const CRFPPISPChannelParams*>(crf_params), rgb_in, rgb_out, camera_idx, frame_idx);
        }

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP forward kernel launch failed");
    }

    void launch_ppisp_inverse_chw(const float* exposure_params, const float* vignetting_params, const float* color_params,
                                  const float* crf_params, const float* rgb_in, float* rgb_out, int height, int width,
                                  int camera_idx, int frame_idx, cudaStream_t stream, bool apply_crf) {
        stream = resolve_stream(stream);
        if (apply_crf) {
            ppisp_inverse_chw_kernel<true><<<divUp(height * width, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
                height, width, exposure_params, reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params), reinterpret_cast<const CRFPPISPChannelParams*>(crf_params),
                rgb_in, rgb_out, camera_idx, frame_idx);
        } else {
            ppisp_inverse_chw_kernel<false><<<divUp(height * width, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
                height, width, exposure_params, reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params), reinterpret_cast<const CRFPPISPChannelParams*>(crf_params),
                rgb_in, rgb_out, camera_idx, frame_idx);
        }
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP inverse kernel launch failed");
    }

    void launch_ppisp_forward_chw(const float* exposure_params, const float* vignetting_params,
                                  const float* color_params, const float* crf_params, const float* rgb_in,
                                  float* rgb_out, int height, int width, int num_cameras, int num_frames,
                                  int camera_idx, int frame_idx, cudaStream_t stream, bool apply_crf) {
        launch_ppisp_forward_chw_region(exposure_params, vignetting_params, color_params, crf_params, rgb_in, rgb_out,
                                        height, width, 0, height, num_cameras, num_frames, camera_idx, frame_idx,
                                        stream, apply_crf);
    }

    void launch_ppisp_backward_chw(const float* exposure_params, const float* vignetting_params,
                                   const float* color_params, const float* crf_params, const float* rgb_in,
                                   const float* grad_rgb_out, float* grad_exposure_params,
                                   float* grad_vignetting_params, float* grad_color_params, float* grad_crf_params,
                                   float* grad_rgb_in, int height, int width, int num_cameras, int num_frames,
                                   int camera_idx, int frame_idx, cudaStream_t stream, bool apply_crf) {
        stream = resolve_stream(stream);
        int num_pixels = height * width;
        if (num_pixels <= 0)
            return;
        int threads = PPISP_BLOCK_SIZE;
        int blocks = min(divUp(num_pixels, threads), 512);

        if (apply_crf) {
            ppisp_backward_chw_kernel<PPISP_BLOCK_SIZE, true><<<blocks, threads, 0, stream>>>(
                height, width, num_cameras, num_frames, exposure_params,
                reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                reinterpret_cast<const CRFPPISPChannelParams*>(crf_params), rgb_in, grad_rgb_out, grad_exposure_params,
                reinterpret_cast<VignettingChannelParams*>(grad_vignetting_params),
                reinterpret_cast<ColorPPISPParams*>(grad_color_params),
                reinterpret_cast<CRFPPISPChannelParams*>(grad_crf_params), grad_rgb_in, camera_idx, frame_idx);
        } else {
            ppisp_backward_chw_kernel<PPISP_BLOCK_SIZE, false><<<blocks, threads, 0, stream>>>(
                height, width, num_cameras, num_frames, exposure_params,
                reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                reinterpret_cast<const CRFPPISPChannelParams*>(crf_params), rgb_in, grad_rgb_out, grad_exposure_params,
                reinterpret_cast<VignettingChannelParams*>(grad_vignetting_params),
                reinterpret_cast<ColorPPISPParams*>(grad_color_params),
                reinterpret_cast<CRFPPISPChannelParams*>(grad_crf_params), grad_rgb_in, camera_idx, frame_idx);
        }

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP backward kernel launch failed");
    }

    void launch_ppisp_adam_update(float* params, float* exp_avg, float* exp_avg_sq, const float* grad, int num_elements,
                                  float lr, float beta1, float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                  cudaStream_t stream) {
        stream = resolve_stream(stream);
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(num_elements, threads);

        ppisp_adam_update_kernel<<<blocks, threads, 0, stream>>>(params, exp_avg, exp_avg_sq, grad, num_elements, lr,
                                                                 beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps);

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP Adam update kernel launch failed");
    }

    void launch_ppisp_adam_update_batched(PPISPAdamGroup exposure, PPISPAdamGroup vignetting, PPISPAdamGroup color,
                                          PPISPAdamGroup crf, float lr, float beta1, float beta2, float bc1_rcp,
                                          float bc2_sqrt_rcp, float eps, cudaStream_t stream) {
        const int n0 = exposure.n > 0 ? exposure.n : 0;
        const int n1 = vignetting.n > 0 ? vignetting.n : 0;
        const int n2 = color.n > 0 ? color.n : 0;
        const int n3 = crf.n > 0 ? crf.n : 0;
        const int total = n0 + n1 + n2 + n3;
        if (total <= 0)
            return;
        stream = resolve_stream(stream);
        const int threads = PPISP_BLOCK_SIZE;
        const int blocks = divUp(total, threads);
        ppisp_adam_update_batched_kernel<<<blocks, threads, 0, stream>>>(
            exposure, vignetting, color, crf, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP batched Adam update kernel launch failed");
    }

    void launch_ppisp_vignetting_reg(const float* vignetting_params, float* vignetting_grad, float* loss,
                                     int num_cameras, float vig_center, float vig_channel, float vig_non_pos,
                                     cudaStream_t stream, float vig_alpha_l2) {
        if (num_cameras <= 0)
            return;
        stream = resolve_stream(stream);
        const int threads = PPISP_BLOCK_SIZE;
        const int blocks = divUp(num_cameras, threads);
        ppisp_vignetting_reg_kernel<<<blocks, threads, 0, stream>>>(
            vignetting_params, vignetting_grad, loss, num_cameras, vig_center, vig_channel, vig_non_pos,
            vig_alpha_l2);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP vignetting reg kernel launch failed");
    }

    void launch_ppisp_frame_reg(const float* exposure_params, float* exposure_grad,
                                const float* color_params, float* color_grad,
                                const float* exif_ev_centered, const float* exif_ev_valid,
                                int exif_ev_count, float exif_ev_ss,
                                float* loss, int num_frames,
                                float exposure_prior_weight, float color_l2_weight,
                                cudaStream_t stream) {
        if (num_frames <= 0 || (exposure_prior_weight <= 0.0f && color_l2_weight <= 0.0f))
            return;
        stream = resolve_stream(stream);
        ppisp_frame_reg_kernel<<<2, PPISP_BLOCK_SIZE, 0, stream>>>(
            exposure_params, exposure_grad, color_params, color_grad,
            exif_ev_centered, exif_ev_valid, exif_ev_count, exif_ev_ss,
            loss, num_frames, exposure_prior_weight, color_l2_weight);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP frame reg kernel launch failed");
    }

    void launch_ppisp_project_mean(float* exposure_params, float* color_params, int num_frames, cudaStream_t stream) {
        if (num_frames <= 0)
            return;
        stream = resolve_stream(stream);
        ppisp_project_mean_kernel<<<2, PPISP_BLOCK_SIZE, 0, stream>>>(exposure_params, color_params, num_frames);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP project_mean kernel launch failed");
    }

    void launch_ppisp_init_identity(float* exposure, float* vignetting, float* color, float* crf, int num_cameras,
                                    int num_frames, cudaStream_t stream) {
        stream = resolve_stream(stream);
        int a = num_frames;
        int b = num_cameras * 3 * 5;
        int c = num_frames * 8;
        int d = num_cameras * 3 * 4;
        int max_elements = std::max(std::max(a, b), std::max(c, d));
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(max_elements, threads);

        ppisp_init_identity_kernel<<<blocks, threads, 0, stream>>>(exposure, vignetting, color, crf, num_cameras,
                                                                   num_frames);

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP init kernel launch failed");
    }

} // namespace lfs::training::kernels
