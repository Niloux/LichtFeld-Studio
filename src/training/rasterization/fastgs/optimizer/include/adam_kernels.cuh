/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "adam_api.h"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/training/effective_rank.cuh"
#include "lfs/training/joint_adam_codec.cuh"
#include "lfs/training/mean_step_scale.cuh"
#include "lfs/training/ray_depth_step.cuh"
#include "lfs/training/screen_share.cuh"

#include <cstdint>

namespace fast_lfs::optimizer::kernels::adam {

    inline constexpr int kMaxContiguousBatch = 6;

    struct JointContiguousBatch {
        JointContiguousBatchEntry entries[kMaxContiguousBatch];
    };

    // Non-fused joint Adam step for contiguous [n_prims, n_attr] params.
    // Grid = ceil(n_prims/256), block = 256 so blockIdx.x == bounds block index
    // (matches fused preprocess_backward / joint_adam::kBlockSizeDevice).
    // Frozen / crop-damped rows with zero lr skip the Adam update but still
    // re-encode under the new block bounds (same as fused adam_step_row_joint).
    template <int BITS, int MAX_ATTR = 16>
    __global__ void adam_step_joint_contiguous_cu(
        float* param,
        uint8_t* packed,
        float* bounds, // float4 per 256-splat block
        const float* param_grad,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int n_attr,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        const float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty,
        const uint32_t sr_seed = 0u) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr float kInf = 1e30f;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;

        const int prim = static_cast<int>(blockIdx.x) * kBS + static_cast<int>(threadIdx.x);
        const bool in_range = prim < n_prims && n_attr > 0;

        float row_lr = lr;
        bool apply_step = in_range;
        if (in_range && frozen_mask != nullptr && prim < frozen_mask_size && frozen_mask[prim]) {
            if (frozen_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= frozen_lr_scale;
        }
        if (in_range && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
            crop_damping_mask[prim]) {
            if (cropbox_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= cropbox_lr_scale;
        }
        const int bidx = static_cast<int>(blockIdx.x);
        const float4 old_mm = (bounds != nullptr)
                                  ? *reinterpret_cast<const float4*>(bounds + 4 * bidx)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        constexpr int kMaxAttr = MAX_ATTR;
        float us_u[kMaxAttr];
        float us_s[kMaxAttr];
        float local_u_min = kInf, local_u_max = -kInf;
        float local_s_min = kInf, local_s_max = -kInf;
        const int row = in_range ? min(n_attr, kMaxAttr) : 0;
        const float step_size = row_lr * bias_correction1_rcp;
        const float beta1_comp = 1.0f - beta1;
        const float beta2_comp = 1.0f - beta2;

        if (in_range) {
#pragma unroll
            for (int i = 0; i < kMaxAttr; ++i) {
                if (i >= row)
                    break;
                const int64_t cell = static_cast<int64_t>(prim) * n_attr + i;
                const float2 mv = C::decode_g1g2(packed, cell, old_mm);
                float m = mv.x;
                float v = mv.y;
                if (apply_step) {
                    float grad = param_grad[static_cast<int64_t>(prim) * n_attr + i];
                    float hinge = 0.0f;
                    if (screen_share_max != nullptr && prim < screen_share_n) {
                        hinge = lfs::training::screen_share_hinge_extra_grad(
                            screen_share_max[prim], screen_share_limit, screen_share_penalty,
                            mv.y, bias_correction2_sqrt_rcp, eps);
                    }
                    m = beta1 * mv.x + beta1_comp * (grad + hinge);
                    v = beta2 * mv.y + beta2_comp * grad * grad;
                    const float denom = sqrtf(v) * bias_correction2_sqrt_rcp + eps;
                    param[static_cast<int64_t>(prim) * n_attr + i] -= step_size * m / denom;
                }
                const float2 prim_us = C::g1g2_to_us(m, v);
                us_u[i] = prim_us.x;
                us_s[i] = prim_us.y;
                local_u_min = fminf(local_u_min, prim_us.x);
                local_u_max = fmaxf(local_u_max, prim_us.x);
                local_s_min = fminf(local_s_min, prim_us.y);
                local_s_max = fmaxf(local_s_max, prim_us.y);
            }
        }

        const float4 red = lfs::core::warp_ops::block_reduce_min4(
            make_float4(local_u_min, -local_u_max, local_s_min, -local_s_max));
        const float u_min = red.x;
        const float u_max = -red.y;
        const float s_min = red.z;
        const float s_max = -red.w;

        __shared__ float4 sm_bounds;
        if (threadIdx.x == 0) {
            float4 nb;
            if (u_min > u_max) {
                nb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                nb = make_float4(u_min, u_max, s_min, s_max);
            }
            sm_bounds = nb;
            if (bounds != nullptr) {
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = nb;
            }
        }
        __syncthreads();
        const float4 new_mm = sm_bounds;
        const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
        const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);

        if (in_range) {
#pragma unroll
            for (int i = 0; i < kMaxAttr; ++i) {
                if (i >= row)
                    break;
                C::encode_us_sr(packed, static_cast<int64_t>(prim) * n_attr + i,
                                us_u[i], us_s[i], new_mm.x, new_mm.z, inv_u, inv_s, sr_seed);
            }
        }
    }

    template <int BITS, bool MEAN_STEP_ENABLED = true>
    __global__ void adam_step_joint_contiguous_batched_cu(
        const __grid_constant__ JointContiguousBatch batch,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps,
        const float* mean_step_scale_raw,
        const int mean_step_scale_n,
        const float mean_step_median_extent,
        const bool* mean_step_far_mask,
        const int mean_step_far_mask_n,
        const float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty,
        const GutRegularizationArgs gut_reg = {},
        const bool flush_only = false) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr float kInf = 1e30f;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        constexpr int kMaxAttr = 4;

        const int e = static_cast<int>(blockIdx.y);
        const JointContiguousBatchEntry& ent = batch.entries[e];
        float* const param = ent.param;
        uint8_t* const packed = ent.packed;
        float* const bounds = ent.bounds;
        float* const param_grad = ent.grad;
        const int n_prims = ent.n_prims;
        const int n_attr = ent.n_attr;
        const float lr = ent.lr;
        const float bias_correction1_rcp = ent.bias_correction1_rcp;
        const float bias_correction2_sqrt_rcp = ent.bias_correction2_sqrt_rcp;
        const uint32_t sr_seed = ent.sr_seed;

        const int bidx = static_cast<int>(blockIdx.x);
        if (bidx * kBS >= n_prims || n_attr <= 0) {
            return;
        }
        const int prim = bidx * kBS + static_cast<int>(threadIdx.x);
        const bool in_range = prim < n_prims;

        const int grad_stride = ent.grad_stride > 0 ? ent.grad_stride : n_attr;
        const int32_t grad_row =
            in_range ? ((ent.grad_index_map != nullptr) ? ent.grad_index_map[prim] : prim) : -1;
        const int last_step = (ent.lazy_step != nullptr) ? ent.lazy_step[bidx] : (ent.step_count - 1);
        if (flush_only) {
            if (ent.lazy_step == nullptr || last_step >= ent.step_count) {
                return;
            }
        } else if (ent.allow_lazy && ent.lazy_step != nullptr) {
            bool prim_active = false;
            if (in_range) {
                if (ent.check_grad_for_active && param_grad != nullptr && grad_row >= 0) {
#pragma unroll
                    for (int i = 0; i < kMaxAttr; ++i) {
                        if (i >= n_attr)
                            break;
                        if (param_grad[static_cast<int64_t>(grad_row) * grad_stride + i] != 0.0f) {
                            prim_active = true;
                        }
                    }
                } else if (gut_reg.blend_peak != nullptr) {
                    prim_active = gut_reg.blend_peak[prim] > 0.0f;
                }
                if (!prim_active && ent.apply_screen_share && screen_share_max != nullptr &&
                    prim < screen_share_n && screen_share_max[prim] > screen_share_limit) {
                    prim_active = true;
                }
            }
            if (!__syncthreads_or(prim_active)) {
                return;
            }
        }

        const int gap = (ent.lazy_step != nullptr)
                            ? max(0, flush_only ? (ent.step_count - last_step) : ((ent.step_count - 1) - last_step))
                            : 0;
        float catchup_b1 = 1.0f;
        float catchup_b2 = 1.0f;
        float catchup_geom = 0.0f;
        if (gap > 0) {
            const float gf = static_cast<float>(gap);
            catchup_b1 = powf(beta1, gf);
            catchup_b2 = powf(beta2, gf);
            const float rho = beta1 * rsqrtf(beta2);
            const float one_minus_rho = 1.0f - rho;
            catchup_geom = (fabsf(one_minus_rho) > 1e-6f)
                               ? (rho * (1.0f - powf(rho, gf)) / one_minus_rho)
                               : gf;
        }

        float row_lr = lr;
        bool apply_step = in_range;
        if (in_range && frozen_mask != nullptr && prim < frozen_mask_size && frozen_mask[prim]) {
            if (frozen_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= frozen_lr_scale;
        }
        if (in_range && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
            crop_damping_mask[prim]) {
            if (cropbox_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= cropbox_lr_scale;
        }
        if constexpr (MEAN_STEP_ENABLED) {
            if (ent.apply_mean_step && mean_step_scale_raw != nullptr &&
                mean_step_far_mask != nullptr && prim < mean_step_far_mask_n &&
                mean_step_far_mask[prim]) {
                const int sb = prim * 3;
                if (sb + 2 < mean_step_scale_n) {
                    row_lr *= lfs::training::per_splat_mean_step_ratio(
                        mean_step_scale_raw[sb],
                        mean_step_scale_raw[sb + 1],
                        mean_step_scale_raw[sb + 2],
                        mean_step_median_extent);
                }
            }
        }

        const float4 old_mm = (bounds != nullptr)
                                  ? *reinterpret_cast<const float4*>(bounds + 4 * bidx)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float us_u[kMaxAttr];
        float us_s[kMaxAttr];
        float local_u_min = kInf, local_u_max = -kInf;
        float local_s_min = kInf, local_s_max = -kInf;
        const int row = in_range ? min(n_attr, kMaxAttr) : 0;
        const float step_size = row_lr * bias_correction1_rcp;
        const float beta1_comp = 1.0f - beta1;
        const float beta2_comp = 1.0f - beta2;

        if (in_range) {
            float extra_grad[3] = {0.0f, 0.0f, 0.0f};
            if (!flush_only && ent.apply_gut_scale_reg && n_attr == 3) {
                const bool apply_shape = !gut_reg.blend_peak || gut_reg.blend_peak[prim] > 0.0f;
                if (apply_shape) {
                    const float s0 = param[3 * prim + 0];
                    const float s1 = param[3 * prim + 1];
                    const float s2 = param[3 * prim + 2];
                    if (gut_reg.log_scale_weight > 0.0f) {
                        const float coef = gut_reg.log_scale_weight / (3.0f * static_cast<float>(n_prims));
                        if (s0 > -40.0f)
                            extra_grad[0] += coef;
                        if (s1 > -40.0f)
                            extra_grad[1] += coef;
                        if (s2 > -40.0f)
                            extra_grad[2] += coef;
                    }
                    if (gut_reg.erank_weight > 0.0f) {
                        const auto pen = lfs::training::effective_rank_penalty(s0, s1, s2);
                        const float coef = gut_reg.erank_weight / static_cast<float>(n_prims);
                        for (int axis = 0; axis < 3; ++axis)
                            extra_grad[axis] += coef * pen.gradient[axis];
                    }
                    if (gut_reg.flatten_weight > 0.0f) {
                        const int min_a = (s0 <= s1 && s0 <= s2) ? 0 : (s1 <= s2 ? 1 : 2);
                        const float s_min = (min_a == 0) ? s0 : (min_a == 1 ? s1 : s2);
                        extra_grad[min_a] += gut_reg.flatten_weight * expf(s_min) / static_cast<float>(n_prims);
                    }
                }
            }
            if (!flush_only && ent.apply_gut_dc_reg && n_attr == 3 && gut_reg.dc_weight > 0.0f) {
                constexpr float kSh0 = 0.28209479177387814f;
                const float lo_limit = -0.5f / kSh0;
                const float hi_limit = (fmaxf(gut_reg.dc_max_rgb, 1.0f) - 0.5f) / kSh0;
                const float dc_scale = 2.0f * gut_reg.dc_weight / 3.0f;
                for (int c = 0; c < 3; ++c) {
                    const float v = param[3 * prim + c];
                    const float delta = v > hi_limit ? (v - hi_limit) : (v < lo_limit ? (v - lo_limit) : 0.0f);
                    extra_grad[c] += dc_scale * delta;
                }
            }

#pragma unroll
            for (int i = 0; i < kMaxAttr; ++i) {
                if (i >= row)
                    break;
                const int64_t cell = static_cast<int64_t>(prim) * n_attr + i;
                float2 mv = C::decode_g1g2(packed, cell, old_mm);
                if (gap > 0) {
                    if (apply_step && mv.x != 0.0f) {
                        const float denom_c = sqrtf(mv.y) * bias_correction2_sqrt_rcp + eps;
                        param[cell] -= (step_size * catchup_geom) * mv.x / denom_c;
                    }
                    mv.x *= catchup_b1;
                    mv.y *= catchup_b2;
                }
                float m = mv.x;
                float v = mv.y;
                if (!flush_only && param_grad != nullptr) {
                    float raw_grad = 0.0f;
                    if (grad_row >= 0) {
                        const int64_t grad_cell = static_cast<int64_t>(grad_row) * grad_stride + i;
                        raw_grad = param_grad[grad_cell];
                        if (ent.zero_grad && raw_grad != 0.0f) {
                            param_grad[grad_cell] = 0.0f;
                        }
                    }
                    float grad = raw_grad * ent.grad_scale;
                    if (apply_step) {
                        if (i < 3) {
                            grad += extra_grad[i];
                        }
                        float hinge = 0.0f;
                        if (ent.apply_screen_share && screen_share_max != nullptr &&
                            prim < screen_share_n) {
                            hinge = lfs::training::screen_share_hinge_extra_grad(
                                screen_share_max[prim], screen_share_limit, screen_share_penalty,
                                mv.y, bias_correction2_sqrt_rcp, eps);
                        }
                        m = beta1 * mv.x + beta1_comp * (grad + hinge);
                        v = beta2 * mv.y + beta2_comp * grad * grad;
                        const float denom = sqrtf(v) * bias_correction2_sqrt_rcp + eps;
                        param[cell] -= step_size * m / denom;
                    }
                }
                const float2 prim_us = C::g1g2_to_us(m, v);
                us_u[i] = prim_us.x;
                us_s[i] = prim_us.y;
                local_u_min = fminf(local_u_min, prim_us.x);
                local_u_max = fmaxf(local_u_max, prim_us.x);
                local_s_min = fminf(local_s_min, prim_us.y);
                local_s_max = fmaxf(local_s_max, prim_us.y);
            }
        }

        const float4 red = lfs::core::warp_ops::block_reduce_min4(
            make_float4(local_u_min, -local_u_max, local_s_min, -local_s_max));
        const float u_min = red.x;
        const float u_max = -red.y;
        const float s_min = red.z;
        const float s_max = -red.w;

        __shared__ float4 sm_bounds;
        if (threadIdx.x == 0) {
            float4 nb;
            if (u_min > u_max) {
                nb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                nb = make_float4(u_min, u_max, s_min, s_max);
            }
            sm_bounds = nb;
            if (bounds != nullptr) {
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = nb;
            }
            if (ent.lazy_step != nullptr) {
                ent.lazy_step[bidx] = ent.step_count;
            }
        }
        __syncthreads();
        const float4 new_mm = sm_bounds;
        const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
        const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);

        if (in_range) {
#pragma unroll
            for (int i = 0; i < kMaxAttr; ++i) {
                if (i >= row)
                    break;
                C::encode_us_sr(packed, static_cast<int64_t>(prim) * n_attr + i,
                                us_u[i], us_s[i], new_mm.x, new_mm.z, inv_u, inv_s, sr_seed);
            }
        }
    }

    __global__ void ray_depth_propose_cu(const RayDepthStepArgs args) {
        namespace rd = lfs::training::ray_depth;
        const int prim = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (prim >= args.n)
            return;
        const int64_t b3 = static_cast<int64_t>(prim) * 3;
        const float lr_scale = rd::row_lr_scale(
            static_cast<unsigned>(prim), args.frozen_mask, args.frozen_mask_size, args.frozen_lr_scale,
            args.crop_damping_mask, args.crop_damping_mask_size, args.cropbox_lr_scale);
        float row_mean_lr = args.mean_lr * lr_scale;
        if (args.mean_step_far_mask != nullptr && prim < args.mean_step_far_mask_n &&
            args.mean_step_far_mask[prim]) {
            row_mean_lr *= lfs::training::per_splat_mean_step_ratio(
                args.log_scales[b3], args.log_scales[b3 + 1], args.log_scales[b3 + 2],
                args.mean_step_median_extent);
        }
        const auto p = rd::propose(args.state + static_cast<int64_t>(prim) * rd::kStateStride,
                                   args.means + b3, args.log_scales + b3,
                                   args.rotations + static_cast<int64_t>(prim) * 4, args.camera,
                                   args.means_grad + b3, args.lr * lr_scale,
                                   rd::kSidewaysSteps * row_mean_lr);
        args.proposals[prim] = p.bperp2 >= 0.0f ? p.dt : rd::kNotObserved;
    }

    __global__ void ray_depth_commit_cu(const RayDepthStepArgs args) {
        namespace rd = lfs::training::ray_depth;
        const int prim = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (prim >= args.n)
            return;
        const float dt = args.proposals[prim];
        const int64_t b3 = static_cast<int64_t>(prim) * 3;
        rd::commit(args.state + static_cast<int64_t>(prim) * rd::kStateStride, args.means + b3,
                   args.log_scales + b3, args.camera, dt, dt != rd::kNotObserved, args.far_limit);
    }

    // Expand block bounds to include (u,log_s)=(0,0) so encode_us(0,0) is
    // representable. Raw zero codes under bounds that exclude 0 decode to the
    // block minimum, not (m,v)=(0,0).
    __device__ __forceinline__ float4 joint_expand_bounds_include_zero(const float4 mm) {
        return make_float4(fminf(mm.x, 0.0f), fmaxf(mm.y, 0.0f),
                           fminf(mm.z, 0.0f), fmaxf(mm.w, 0.0f));
    }

    __device__ __forceinline__ bool joint_bounds_equal(const float4 a, const float4 b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
    }

    __global__ void joint_encode_zero_mark_cu(
        uint8_t* flags,
        uint8_t* block_touched,
        const int64_t* indices,
        const int n_indices,
        const int n_prims) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_indices)
            return;
        const int64_t prim = indices[idx];
        if (prim < 0 || prim >= static_cast<int64_t>(n_prims))
            return;
        flags[prim] = 1;
        const int bidx = static_cast<int>(prim / lfs::training::joint_adam::kBlockSizeDevice);
        const unsigned int word = static_cast<unsigned int>(bidx) >> 2;
        const unsigned int shift = (static_cast<unsigned int>(bidx) & 3u) * 8u;
        atomicOr(reinterpret_cast<unsigned int*>(block_touched) + word, 1u << shift);
    }

    // Each thread owns primitive p = blockIdx.x * 256 + threadIdx.x and only
    // that primitive's cells; no cross-thread overlap on packed data.
    template <int BITS>
    __global__ void joint_encode_zero_rows_cu(
        uint8_t* packed,
        float* bounds,
        const uint8_t* flags,
        const uint8_t* block_touched,
        const int n_attr,
        const int n_prims) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int bidx = static_cast<int>(blockIdx.x);
        if (!block_touched[bidx])
            return;

        const int t = static_cast<int>(threadIdx.x);
        const int p = bidx * kBS + t;
        const bool valid = p < n_prims;

        __shared__ float4 sm_old;
        __shared__ float4 sm_new;
        if (t == 0) {
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            sm_old = old_mm;
            sm_new = joint_expand_bounds_include_zero(old_mm);
        }
        __syncthreads();

        const float4 old_mm = sm_old;
        const float4 new_mm = sm_new;
        if (!joint_bounds_equal(old_mm, new_mm) && valid) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                const float2 us = C::decode_us(packed, cell, old_mm);
                C::encode_us(packed, cell, us.x, us.y, new_mm);
            }
        }
        __syncthreads();

        if (valid && flags[p] != 0) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                C::encode_us(packed, cell, 0.0f, 0.0f, new_mm);
            }
        }
        if (t == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    // Each thread owns primitive p = blockIdx.x * 256 + threadIdx.x and only
    // that primitive's swizzled shN cells; no cross-thread overlap on packed data.
    template <int BITS>
    __global__ void joint_encode_zero_shN_cu(
        uint8_t* packed,
        float* bounds,
        const uint8_t* flags,
        const uint8_t* block_touched,
        const int slots_per_primitive,
        const int n_prims) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        constexpr uint32_t R = 32u;
        const int bidx = static_cast<int>(blockIdx.x);
        if (!block_touched[bidx])
            return;

        const int t = static_cast<int>(threadIdx.x);
        const int p = bidx * kBS + t;
        const bool valid = p < n_prims;
        const uint32_t slots = static_cast<uint32_t>(slots_per_primitive);

        auto sh_cell = [&](const uint32_t prim, const uint32_t k, const int c) -> int64_t {
            const uint32_t slot = (prim / R) * (slots * R) + k * R + (prim % R);
            return static_cast<int64_t>(slot) * 4 + c;
        };

        __shared__ float4 sm_old;
        __shared__ float4 sm_new;
        if (t == 0) {
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            sm_old = old_mm;
            sm_new = joint_expand_bounds_include_zero(old_mm);
        }
        __syncthreads();

        const float4 old_mm = sm_old;
        const float4 new_mm = sm_new;
        if (!joint_bounds_equal(old_mm, new_mm) && valid && slots > 0u) {
            for (uint32_t k = 0; k < slots; ++k) {
                for (int c = 0; c < 4; ++c) {
                    const int64_t cell = sh_cell(static_cast<uint32_t>(p), k, c);
                    const float2 us = C::decode_us(packed, cell, old_mm);
                    C::encode_us(packed, cell, us.x, us.y, new_mm);
                }
            }
        }
        __syncthreads();

        if (valid && flags[p] != 0 && slots > 0u) {
            for (uint32_t k = 0; k < slots; ++k) {
                for (int c = 0; c < 4; ++c) {
                    C::encode_us(packed, sh_cell(static_cast<uint32_t>(p), k, c),
                                 0.0f, 0.0f, new_mm);
                }
            }
        }
        if (t == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    // after raw gather of packed codes across blocks, re-encode each new
    // row under its destination block bounds (decode under source bounds).
    template <int BITS>
    __global__ void joint_transcode_gathered_rows_cu(
        uint8_t* packed,
        const float* bounds,
        const int64_t* indices,
        const int n_new,
        const int old_N,
        const int n_attr) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        const int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= n_new)
            return;
        const int64_t src = indices[k];
        const int64_t dst = static_cast<int64_t>(old_N) + k;
        if (src < 0)
            return;
        const float4 src_mm = *reinterpret_cast<const float4*>(bounds + 4 * static_cast<int>(src / 256));
        const float4 dst_mm = *reinterpret_cast<const float4*>(bounds + 4 * static_cast<int>(dst / 256));
        // Same block + identical bounds: codes already correct after raw gather.
        if (src_mm.x == dst_mm.x && src_mm.y == dst_mm.y &&
            src_mm.z == dst_mm.z && src_mm.w == dst_mm.w &&
            (src / 256) == (dst / 256)) {
            return;
        }
        for (int a = 0; a < n_attr; ++a) {
            // Raw gather left src codes at dst; decode with src bounds, encode with dst.
            const int64_t dst_cell = dst * n_attr + a;
            const float2 us = C::decode_us(packed, dst_cell, src_mm);
            C::encode_us(packed, dst_cell, us.x, us.y, dst_mm);
        }
    }

} // namespace fast_lfs::optimizer::kernels::adam
