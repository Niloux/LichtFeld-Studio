/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace fast_lfs::optimizer {

    struct JointContiguousBatchEntry {
        float* param = nullptr;
        std::uint8_t* packed = nullptr;
        float* bounds = nullptr;
        float* grad = nullptr;
        int n_prims = 0;
        int n_attr = 0;
        float lr = 0.0f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        // per-splat mean-step scaling applies to this entry (Means only)
        int apply_mean_step = 0;
        // screen-share hinge applies to this entry (Scaling only)
        int apply_screen_share = 0;
        // sparse in-place gradient zeroing after reading
        int zero_grad = 0;
        // per-splat GUT shape / DC regularization flags (Scaling / Sh0)
        int apply_gut_scale_reg = 0;
        int apply_gut_dc_reg = 0;
        // optional strided / scaled input gradient view (0 = contiguous n_attr)
        int grad_stride = 0;
        float grad_scale = 1.0f;
        const std::int32_t* grad_index_map = nullptr; // optional global -> compact gradient row map (-1 = culled)
        // stochastic rounding seed (0 = round-to-nearest)
        std::uint32_t sr_seed = 0;
        // Per-256-splat-block lazy update tracking
        std::int32_t* lazy_step = nullptr;
        int step_count = 0;
        int allow_lazy = 0;
        int check_grad_for_active = 0;
    };

    struct GutRegularizationArgs {
        const float* blend_peak = nullptr; // [n_prims], optional rendered-only gate
        float log_scale_weight = 0.0f;
        float erank_weight = 0.0f;
        float flatten_weight = 0.0f;
        float dc_weight = 0.0f;
        float* scale_loss_out = nullptr;
        float* erank_loss_out = nullptr;
        float* dc_loss_out = nullptr;
        float dc_max_rgb = 1.0f;
    };

    // Ray-depth coordinate around the unfused Adam step (lfs/training/ray_depth_step.cuh).
    struct RayDepthStepArgs {
        float* state = nullptr;           // [n, kStateStride]
        float* means = nullptr;           // [n, 3]
        float* log_scales = nullptr;      // [n, 3]
        const float* rotations = nullptr; // [n, 4]
        const float* means_grad = nullptr;
        const float* camera = nullptr; // [3], world
        float far_limit = 0.0f;        // the rasterizer's far plane, world units
        float* proposals = nullptr;    // [n]: dt, or kNotObserved
        int n = 0;
        float lr = 0.0f;
        float mean_lr = 0.0f; // position learning rate, world units
        const bool* frozen_mask = nullptr;
        int frozen_mask_size = 0;
        float frozen_lr_scale = 0.0f;
        const bool* crop_damping_mask = nullptr;
        int crop_damping_mask_size = 0;
        float cropbox_lr_scale = 1.0f;
        // Per-splat mean-step ratio of far rows; null when off.
        const bool* mean_step_far_mask = nullptr;
        int mean_step_far_mask_n = 0;
        float mean_step_median_extent = 0.0f;
    };

    // Before the step: steps 1-7 from the rendered parameters into proposals.
    void ray_depth_propose(const RayDepthStepArgs& args, cudaStream_t stream);
    // After the step: the move and the observer statistics.
    void ray_depth_commit(const RayDepthStepArgs& args, cudaStream_t stream);

    // Pure CUDA interface - no torch dependencies

    // Non-fused joint (u,log_s) Adam step for contiguous [n_prims, n_attr] parameters.
    // Launches one 256-thread block per joint-bounds block (blockIdx.x is the bounds row).
    // bits is the joint codec cell width (8 or 16). Swizzled shN uses
    // adam_step_shN_joint_from_grad instead of this contiguous step.
    void adam_step_joint_contiguous_raw(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        const float* param_grad,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int n_attr,
        int bits,
        float lr,
        float beta1,
        float beta2,
        float eps,
        float bias_correction1_rcp,
        float bias_correction2_sqrt_rcp,
        cudaStream_t stream = nullptr,
        const float* screen_share_max = nullptr,
        int screen_share_n = 0,
        float screen_share_limit = 0.0f,
        float screen_share_penalty = 0.0f,
        std::uint32_t sr_seed = 0);

    // One launch over a fixed-size value batch of contiguous joint params
    // (means/sh0/scale/rot/opa).
    void adam_step_joint_contiguous_batched(
        const JointContiguousBatchEntry* host_entries,
        int n_entries,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        float beta1,
        float beta2,
        float eps,
        cudaStream_t stream = nullptr,
        const float* mean_step_scale_raw = nullptr,
        int mean_step_scale_n = 0,
        float mean_step_median_extent = 0.0f,
        const bool* mean_step_far_mask = nullptr,
        int mean_step_far_mask_n = 0,
        const float* screen_share_max = nullptr,
        int screen_share_n = 0,
        float screen_share_limit = 0.0f,
        float screen_share_penalty = 0.0f,
        const GutRegularizationArgs& gut_reg = {},
        bool flush_only = false);

    // Standalone joint 8-bit shN Adam over a swizzled fp32 gradient buffer.
    // Reuses apply_shN_grads_packed_joint (same device code as fused FastGS).
    // Grid is ceil(n_prims/256) blocks of 256 threads; blockIdx.x is the bounds row.
    // active_sh_bases is 4/9/16 for SH degree 1/2/3. sh_value_bits is 0 (fp32),
    // 16 with bounds (q16), or 16 without bounds (IEEE f16 swizzle).
    void adam_step_shN_joint_from_grad(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        float* sh_value_bounds,
        float* shN_grad,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int sh_layout_slots,
        int active_sh_bases,
        int sh_value_bits,
        int sh_value_n_cells,
        float step_size,
        float beta1,
        float beta2,
        float eps,
        float bias_correction2_sqrt_rcp,
        cudaStream_t stream = nullptr,
        // L2 pull of the active rest coefficients toward zero, normalized like the fused FastGS term.
        float sh_rest_reg_weight = 0.0f,
        float* sh_rest_reg_loss_out = nullptr,
        bool zero_grad = false,
        std::uint32_t sr_seed = 0);

    // Zero-materialization GUT shN Adam: derives per-coeff SH-rest gradients directly
    // from v_colors [N, color_stride] and dirs [N, 3] without materializing v_shN.
    void adam_step_shN_joint_from_color(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        float* sh_value_bounds,
        const float* v_colors,
        const float* dirs,
        int color_stride,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int sh_layout_slots,
        int active_sh_bases,
        int sh_value_bits,
        int sh_value_n_cells,
        float step_size,
        float beta1,
        float beta2,
        float eps,
        float bias_correction2_sqrt_rcp,
        cudaStream_t stream = nullptr,
        float sh_rest_reg_weight = 0.0f,
        float* sh_rest_reg_loss_out = nullptr,
        std::uint32_t sr_seed = 0,
        const std::int32_t* gid_to_vis = nullptr);

    // Zero-materialization GUT Spherical Beta Adam: derives v_sb_params directly
    // from v_colors [n_prims, color_stride] and dirs [n_prims, 3], adds v_means
    // contribution, updates joint (u,log_s) moments + sb_params, and applies post-step
    // color decay and clamping inline.
    void adam_step_sb_joint_from_color(
        float* sb_params,
        std::uint8_t* packed,
        float* bounds,
        std::int32_t* lazy_step,
        const float* v_colors,
        const float* dirs,
        float* v_means,
        int color_stride,
        const bool* frozen_mask,
        int frozen_mask_size,
        float frozen_lr_scale,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int sb_lobes,
        int bits,
        float lr,
        float beta1,
        float beta2,
        float eps,
        float bias_correction1_rcp,
        float bias_correction2_sqrt_rcp,
        float min_beta,
        float max_beta,
        float color_decay,
        const float* blend_peak,
        int step_count,
        bool allow_lazy,
        bool flush_only,
        cudaStream_t stream = nullptr,
        std::uint32_t sr_seed = 0,
        const std::int32_t* gid_to_vis = nullptr);

    // Joint (u,log_s) densify reset: encode true (m,v)=(0,0). Widens block
    // bounds to include 0 when needed and re-encodes the block.
    // Contiguous params: n_attr cells/row, bits 8 or 16. n_prims = live N.
    void joint_encode_zero_rows_at_indices(
        std::uint8_t* packed,
        float* bounds, // float4 per 256-splat block (mutable — may widen)
        const int64_t* indices_device,
        const int n_indices,
        const int n_attr,
        const int bits,
        const int n_prims,
        cudaStream_t stream = nullptr);

    // Same for swizzled shN: walks float4 slots via shAt layout.
    void joint_encode_zero_shN_at_indices(
        std::uint8_t* packed,
        float* bounds,
        const int64_t* indices_device,
        const int n_indices,
        const int slots_per_primitive,
        const int bits,
        const int n_prims,
        cudaStream_t stream = nullptr);

    void fill_u16_at_indices(
        std::uint16_t* data,
        const int64_t* indices_device,
        int n_indices,
        int n_prims,
        std::uint16_t value,
        cudaStream_t stream = nullptr);

    void fill_u16_range(
        std::uint16_t* data,
        int start,
        int count,
        std::uint16_t value,
        cudaStream_t stream = nullptr);

    // re-encode gathered joint rows under destination block bounds.
    void joint_transcode_gathered_rows_at_indices(
        std::uint8_t* packed,
        const float* bounds,
        const int64_t* indices_device,
        const int n_new,
        const int old_N,
        const int n_attr,
        const int bits,
        cudaStream_t stream = nullptr);

} // namespace fast_lfs::optimizer
