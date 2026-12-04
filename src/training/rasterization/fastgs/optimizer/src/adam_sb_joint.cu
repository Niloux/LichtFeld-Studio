/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_api.h"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/training/joint_adam_codec.cuh"
#include "utils.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace fast_lfs::optimizer {

    namespace {
        constexpr int kSbMaxLobes = 8;
        constexpr int kSbParamsPerLobe = 6;
        constexpr float kSbSoftplusBeta = 6.931471805599453f; // 10 * ln(2)
        constexpr float kSbMinRawRgb = -0.75f;

        __device__ __forceinline__ float sb_softplus(const float x) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                return x;
            }
            return log1pf(expf(z)) / kSbSoftplusBeta;
        }

        __device__ __forceinline__ float sb_softplus_deriv(const float x) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                return 1.0f;
            }
            if (z < -20.0f) {
                return expf(z);
            }
            return 1.0f / (1.0f + expf(-z));
        }

        template <int BITS, int MAX_LOBES>
        __global__ void adam_step_sb_joint_from_color_cu(
            float* __restrict__ sb_params,
            std::uint8_t* __restrict__ packed,
            float* __restrict__ bounds,
            std::int32_t* __restrict__ lazy_step,
            const float* __restrict__ v_colors,
            const float* __restrict__ dirs,
            float* __restrict__ v_means,
            const int color_stride,
            const bool* __restrict__ frozen_mask,
            const int frozen_mask_size,
            const float frozen_lr_scale,
            const bool* __restrict__ crop_damping_mask,
            const int crop_damping_mask_size,
            const float cropbox_lr_scale,
            const int n_prims,
            const int sb_lobes,
            const float lr,
            const float beta1,
            const float beta2,
            const float eps,
            const float bias_correction1_rcp,
            const float bias_correction2_sqrt_rcp,
            const float min_beta,
            const float max_beta,
            const float color_decay,
            const float* __restrict__ blend_peak,
            const int step_count,
            const bool allow_lazy,
            const bool flush_only,
            const std::uint32_t sr_seed,
            const std::int32_t* __restrict__ gid_to_vis) {
            using C = lfs::training::joint_adam::DeviceCodec<BITS>;
            constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
            constexpr int kMaxAttr = MAX_LOBES * kSbParamsPerLobe;
            constexpr float kInf = 1e30f;

            const int bidx = static_cast<int>(blockIdx.x);
            if (bidx * kBS >= n_prims || sb_lobes <= 0 || sb_lobes > MAX_LOBES) {
                return;
            }
            const int prim = bidx * kBS + static_cast<int>(threadIdx.x);
            const bool in_range = prim < n_prims;
            const int n_attr = sb_lobes * kSbParamsPerLobe;
            const std::int32_t vid =
                (!in_range) ? -1 : ((gid_to_vis != nullptr) ? gid_to_vis[prim] : prim);

            const int last_step = (lazy_step != nullptr) ? lazy_step[bidx] : (step_count - 1);
            if (flush_only) {
                if (lazy_step == nullptr || last_step >= step_count) {
                    return;
                }
            } else if (allow_lazy && lazy_step != nullptr) {
                bool prim_active = false;
                if (in_range) {
                    if (vid >= 0 && v_colors != nullptr) {
                        const float* const vc = v_colors + static_cast<int64_t>(vid) * color_stride;
                        prim_active = (vc[0] != 0.0f || vc[1] != 0.0f || vc[2] != 0.0f);
                    }
                    if (!prim_active && color_decay > 0.0f &&
                        (blend_peak == nullptr || blend_peak[prim] > 0.0f)) {
                        prim_active = true;
                    }
                }
                if (!__syncthreads_or(prim_active)) {
                    return;
                }
            }

            const int gap = (lazy_step != nullptr)
                                ? max(0, flush_only ? (step_count - last_step) : ((step_count - 1) - last_step))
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

            float g_sb[kMaxAttr];
            float us_s[kMaxAttr];
            if (in_range) {
                for (int k = 0; k < n_attr; ++k) {
                    g_sb[k] = 0.0f;
                }
                if (!flush_only && vid >= 0 && v_colors != nullptr && dirs != nullptr) {
                    const float* const vc = v_colors + static_cast<int64_t>(vid) * color_stride;
                    const float vr = vc[0];
                    const float vg = vc[1];
                    const float vb = vc[2];
                    if (vr != 0.0f || vg != 0.0f || vb != 0.0f) {
                        const float dx = dirs[static_cast<int64_t>(vid) * 3 + 0];
                        const float dy = dirs[static_cast<int64_t>(vid) * 3 + 1];
                        const float dz = dirs[static_cast<int64_t>(vid) * 3 + 2];
                        const float dir_sq = dx * dx + dy * dy + dz * dz;
                        if (dir_sq > 1e-12f) {
                            const float inv_len = rsqrtf(dir_sq);
                            const float vx = dx * inv_len;
                            const float vy = dy * inv_len;
                            const float vz = dz * inv_len;

                            const float* const row = sb_params + static_cast<int64_t>(prim) * n_attr;
                            float g_vx = 0.0f;
                            float g_vy = 0.0f;
                            float g_vz = 0.0f;

                            for (int l = 0; l < sb_lobes; ++l) {
                                const int off = l * kSbParamsPerLobe;
                                const float r_raw = row[off + 0];
                                const float g_raw = row[off + 1];
                                const float b_raw = row[off + 2];
                                const float theta = row[off + 3];
                                const float phi = row[off + 4];
                                const float beta_raw = row[off + 5];

                                float sin_t = 0.0f, cos_t = 0.0f, sin_p = 0.0f, cos_p = 0.0f;
                                sincosf(theta, &sin_t, &cos_t);
                                sincosf(phi, &sin_p, &cos_p);

                                const float ax = sin_t * cos_p;
                                const float ay = sin_t * sin_p;
                                const float az = cos_t;
                                const float cos_sim = vx * ax + vy * ay + vz * az;
                                if (cos_sim <= 1e-7f) {
                                    continue;
                                }

                                const float beta_clamped = fminf(fmaxf(beta_raw, -4.0f), 4.0f);
                                const float exponent = 4.0f * expf(beta_clamped);
                                const float w = powf(cos_sim, exponent);

                                const float ar = sb_softplus(r_raw);
                                const float ag = sb_softplus(g_raw);
                                const float ab = sb_softplus(b_raw);

                                g_sb[off + 0] += vr * w * sb_softplus_deriv(r_raw);
                                g_sb[off + 1] += vg * w * sb_softplus_deriv(g_raw);
                                g_sb[off + 2] += vb * w * sb_softplus_deriv(b_raw);

                                const float dot_c = vr * ar + vg * ag + vb * ab;
                                const float d_safe = (exponent < 1.0f) ? fmaxf(cos_sim, 1e-3f) : cos_sim;
                                const float v_cos = dot_c * exponent * powf(d_safe, exponent - 1.0f);

                                if (beta_raw >= -4.0f && beta_raw <= 4.0f) {
                                    g_sb[off + 5] += dot_c * w * exponent * logf(fmaxf(cos_sim, 1e-7f));
                                }

                                const float d_theta = vx * (cos_t * cos_p) + vy * (cos_t * sin_p) - vz * sin_t;
                                const float d_phi = vx * (-sin_t * sin_p) + vy * (sin_t * cos_p);

                                g_sb[off + 3] += v_cos * d_theta;
                                g_sb[off + 4] += v_cos * d_phi;

                                g_vx += v_cos * ax;
                                g_vy += v_cos * ay;
                                g_vz += v_cos * az;
                            }

                            if (v_means != nullptr) {
                                const float dot_vv = g_vx * vx + g_vy * vy + g_vz * vz;
                                v_means[static_cast<int64_t>(prim) * 3 + 0] += (g_vx - dot_vv * vx) * inv_len;
                                v_means[static_cast<int64_t>(prim) * 3 + 1] += (g_vy - dot_vv * vy) * inv_len;
                                v_means[static_cast<int64_t>(prim) * 3 + 2] += (g_vz - dot_vv * vz) * inv_len;
                            }
                        }
                    }
                }
            }

            float row_lr = lr;
            bool apply_step = in_range;
            if (in_range && frozen_mask != nullptr && prim < frozen_mask_size && frozen_mask[prim]) {
                if (frozen_lr_scale == 0.0f) {
                    apply_step = false;
                } else {
                    row_lr *= frozen_lr_scale;
                }
            }
            if (in_range && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
                crop_damping_mask[prim]) {
                if (cropbox_lr_scale == 0.0f) {
                    apply_step = false;
                } else {
                    row_lr *= cropbox_lr_scale;
                }
            }

            const float4 old_mm = (bounds != nullptr)
                                      ? *reinterpret_cast<const float4*>(bounds + 4 * bidx)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            float local_u_min = kInf, local_u_max = -kInf;
            float local_s_min = kInf, local_s_max = -kInf;
            const float step_size = row_lr * bias_correction1_rcp;
            const float beta1_comp = 1.0f - beta1;
            const float beta2_comp = 1.0f - beta2;

            if (in_range) {
                const bool visible = (blend_peak == nullptr || blend_peak[prim] > 0.0f);
                const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;
                for (int i = 0; i < n_attr; ++i) {
                    const int64_t cell = base_cell + i;
                    float2 mv = C::decode_g1g2(packed, cell, old_mm);
                    bool p_dirty = false;
                    float pval = sb_params[cell];
                    if (gap > 0) {
                        if (apply_step && mv.x != 0.0f) {
                            const float denom_c = sqrtf(mv.y) * bias_correction2_sqrt_rcp + eps;
                            pval -= (step_size * catchup_geom) * mv.x / denom_c;
                            p_dirty = true;
                        }
                        mv.x *= catchup_b1;
                        mv.y *= catchup_b2;
                    }
                    float m = mv.x;
                    float v = mv.y;
                    if (!flush_only && apply_step) {
                        const float grad = g_sb[i];
                        m = beta1 * mv.x + beta1_comp * grad;
                        v = beta2 * mv.y + beta2_comp * grad * grad;
                        const float denom = sqrtf(v) * bias_correction2_sqrt_rcp + eps;
                        pval -= step_size * m / denom;
                        p_dirty = true;
                    }
                    if (!flush_only || p_dirty) {
                        const int comp = i % kSbParamsPerLobe;
                        if (comp < 3) {
                            if (!flush_only && visible && color_decay > 0.0f) {
                                pval -= color_decay * sb_softplus_deriv(pval);
                                p_dirty = true;
                            }
                            const float clamped = fmaxf(pval, kSbMinRawRgb);
                            if (clamped != pval || p_dirty) {
                                sb_params[cell] = clamped;
                            }
                        } else if (comp == 5) {
                            const float clamped = fminf(fmaxf(pval, min_beta), max_beta);
                            if (clamped != pval || p_dirty) {
                                sb_params[cell] = clamped;
                            }
                        } else if (p_dirty) {
                            sb_params[cell] = pval;
                        }
                    }
                    const float2 prim_us = C::g1g2_to_us(m, v);
                    g_sb[i] = prim_us.x; // reuse g_sb buffer for encoded u values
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
                if (lazy_step != nullptr) {
                    lazy_step[bidx] = step_count;
                }
            }
            __syncthreads();
            const float4 new_mm = sm_bounds;
            const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
            const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);

            if (in_range) {
                const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;
                for (int i = 0; i < n_attr; ++i) {
                    C::encode_us_sr(packed, base_cell + i,
                                    g_sb[i], us_s[i], new_mm.x, new_mm.z, inv_u, inv_s, sr_seed);
                }
            }
        }
    } // namespace

    void adam_step_sb_joint_from_color(
        float* sb_params,
        std::uint8_t* packed,
        float* bounds,
        std::int32_t* lazy_step,
        const float* v_colors,
        const float* dirs,
        float* v_means,
        const int color_stride,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int sb_lobes,
        const int bits,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        const float min_beta,
        const float max_beta,
        const float color_decay,
        const float* blend_peak,
        const int step_count,
        const bool allow_lazy,
        const bool flush_only,
        cudaStream_t stream,
        const std::uint32_t sr_seed,
        const std::int32_t* gid_to_vis) {
        if (n_prims <= 0 || sb_lobes <= 0) {
            return;
        }
        LFS_VALIDATE_CUDA_DEVICE_POINTER(sb_params, "sb_params");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "joint_packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "joint_bounds");
        if (lazy_step != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(lazy_step, "lazy_step");
        }
        if (gid_to_vis != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gid_to_vis, "gid_to_vis");
        }
        if (flush_only && lazy_step == nullptr) {
            throw std::runtime_error("adam_step_sb_joint_from_color: flush_only requires lazy_step");
        }
        if (!flush_only) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(v_colors, "v_colors");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(dirs, "dirs");
            if (color_stride < 3) {
                throw std::runtime_error("adam_step_sb_joint_from_color: color_stride must be at least 3");
            }
        }
        if (v_means != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(v_means, "v_means");
        }
        if (blend_peak != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(blend_peak, "blend_peak");
        }
        if (sb_lobes > kSbMaxLobes) {
            throw std::runtime_error("adam_step_sb_joint_from_color: sb_lobes exceeds maximum");
        }
        if (bits != 8 && bits != 16) {
            throw std::runtime_error("adam_step_sb_joint_from_color: bits must be 8 or 16");
        }

        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int n_blocks = (n_prims + kBS - 1) / kBS;

        auto launch = [&]<int BITS, int MAX_LOBES>() {
            adam_step_sb_joint_from_color_cu<BITS, MAX_LOBES><<<n_blocks, kBS, 0, stream>>>(
                sb_params, packed, bounds, lazy_step,
                v_colors, dirs, v_means, color_stride,
                frozen_mask, frozen_mask_size, frozen_lr_scale,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                n_prims, sb_lobes, lr, beta1, beta2, eps,
                bias_correction1_rcp, bias_correction2_sqrt_rcp,
                min_beta, max_beta, color_decay, blend_peak,
                step_count, allow_lazy, flush_only, sr_seed, gid_to_vis);
            LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_sb_joint_from_color");
        };

        auto dispatch_lobes = [&]<int BITS>() {
            if (sb_lobes <= 2)
                launch.template operator()<BITS, 2>();
            else if (sb_lobes <= 4)
                launch.template operator()<BITS, 4>();
            else
                launch.template operator()<BITS, 8>();
        };

        if (bits == 8)
            dispatch_lobes.template operator()<8>();
        else
            dispatch_lobes.template operator()<16>();
    }

} // namespace fast_lfs::optimizer
