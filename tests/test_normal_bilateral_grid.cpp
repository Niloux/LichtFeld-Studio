/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "components/normal_bilateral_grid.hpp"
#include "core/tensor.hpp"
#include "kernels/normal_loss.hpp"
#include <cmath>
#include <cuda_runtime.h>
#include <vector>

namespace {

    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::training::NormalBilateralGrid;

    TEST(NormalBilateralGridTest, IdentityInitAndSentinelPreservation) {
        constexpr int H = 8, W = 10;
        std::vector<float> n_h(3 * H * W, 0.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int i = y * W + x;
                if (x < W / 2) {
                    // Valid unit normal; sentinel left on x >= W/2 as (0,0,0).
                    n_h[0 * H * W + i] = 0.36f;
                    n_h[1 * H * W + i] = -0.48f;
                    n_h[2 * H * W + i] = 0.80f;
                }
            }
        }
        auto target = Tensor::from_vector(n_h, {3, size_t(H), size_t(W)}, Device::CUDA);
        NormalBilateralGrid grid(2);
        auto out = grid.apply(target, 0).cpu().to_vector();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        ASSERT_EQ(out.size(), n_h.size());
        for (size_t i = 0; i < out.size(); ++i) {
            EXPECT_NEAR(out[i], n_h[i], 1e-6f) << "idx " << i;
        }
    }

    TEST(NormalBilateralGridTest, BackwardMatchesFiniteDifferences) {
        constexpr int H = 12, W = 16;
        std::vector<float> n_h(3 * H * W, 0.0f);
        std::vector<float> g_h(3 * H * W, 0.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int i = y * W + x;
                float nx = 0.25f * std::sin(0.3f * float(x));
                float ny = 0.30f * std::cos(0.4f * float(y));
                float nz = -std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
                n_h[0 * H * W + i] = nx;
                n_h[1 * H * W + i] = ny;
                n_h[2 * H * W + i] = nz;
                g_h[0 * H * W + i] = 0.4f * std::cos(0.2f * float(x + y));
                g_h[1 * H * W + i] = -0.5f * std::sin(0.15f * float(y));
                g_h[2 * H * W + i] = 0.3f;
            }
        }
        auto n = Tensor::from_vector(n_h, {3, size_t(H), size_t(W)}, Device::CUDA);
        auto grad_out = Tensor::from_vector(g_h, {3, size_t(H), size_t(W)}, Device::CUDA);

        for (int pass = 0; pass < 2; ++pass) {
            SCOPED_TRACE(pass);
            NormalBilateralGrid grid(1);
            auto v = grid.grid_for_view(0);
            if (pass == 1) {
                // Non-zero axis-angle field to verify full trigonometric Rodrigues Jacobian (theta > 1e-4).
                std::vector<float> init(3 * 4 * 8 * 8);
                for (size_t i = 0; i < init.size(); ++i)
                    init[i] = 0.08f * std::sin(0.37f * float(i + 1));
                v.copy_from(Tensor::from_vector(init, v.shape(), Device::CUDA));
            }
            grid.zero_grad();
            grid.backward(n, grad_out, 0);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ana = grid.grad_scratch().cpu().to_vector();
            auto base_v = v.cpu().to_vector();

            constexpr float kEps = 2e-3f;
            auto eval_obj = [&](const std::vector<float>& vals) {
                v.copy_from(Tensor::from_vector(vals, v.shape(), Device::CUDA));
                const auto out_v = grid.apply(n, 0).cpu().to_vector();
                double acc = 0.0;
                for (size_t k = 0; k < out_v.size(); ++k)
                    acc += double(out_v[k]) * double(g_h[k]);
                return acc;
            };

            // Check a deterministic stride of voxels across all 3 axis-angle channels and z bins.
            for (size_t idx = 0; idx < ana.size(); idx += 17) {
                auto vp = base_v;
                auto vm = base_v;
                vp[idx] += kEps;
                vm[idx] -= kEps;
                const double fd = (eval_obj(vp) - eval_obj(vm)) / (2.0 * kEps);
                EXPECT_NEAR(ana[idx], fd, std::max(5e-4, 2e-3 * std::abs(fd))) << "idx " << idx;
            }
        }
    }

    TEST(NormalBilateralGridTest, ConvergesOnRotatedNormalField) {
        constexpr int H = 16, W = 16;
        constexpr float kAngle = 0.1745329f; // 10 degrees around Y axis.
        const float c = std::cos(kAngle), s = std::sin(kAngle);
        std::vector<float> rendered_h(3 * H * W, 0.0f);
        std::vector<float> target_h(3 * H * W, 0.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int i = y * W + x;
                float rx = 0.25f * (float(x) / float(W - 1) - 0.5f);
                float ry = 0.25f * (float(y) / float(H - 1) - 0.5f);
                float rz = -std::sqrt(std::max(0.0f, 1.0f - rx * rx - ry * ry));
                rendered_h[0 * H * W + i] = rx;
                rendered_h[1 * H * W + i] = ry;
                rendered_h[2 * H * W + i] = rz;
                // Rotate rendered normal by -10 deg to synthesize tilted prior target.
                target_h[0 * H * W + i] = c * rx - s * rz;
                target_h[1 * H * W + i] = ry;
                target_h[2 * H * W + i] = s * rx + c * rz;
            }
        }
        auto rendered = Tensor::from_vector(rendered_h, {3, size_t(H), size_t(W)}, Device::CUDA);
        auto raw_target = Tensor::from_vector(target_h, {3, size_t(H), size_t(W)}, Device::CUDA);
        auto alpha = Tensor::ones({size_t(H), size_t(W)}, Device::CUDA);
        auto grad_render = Tensor::empty_like(rendered);
        auto grad_target = Tensor::empty_like(rendered);
        auto loss_out = Tensor::zeros({1}, Device::CUDA);
        auto partials = Tensor::empty({lfs::training::kernels::normal_loss_partial_count(H * W)}, Device::CUDA);

        NormalBilateralGrid grid(1, 8, 8, 4, {.lr = 0.05f, .tv_weight = 0.5f});
        float init_cos = 0.0f, final_cos = 0.0f;
        for (int step = 0; step < 120; ++step) {
            auto adjusted = grid.apply(raw_target, 0);
            lfs::training::kernels::launch_normal_loss(
                rendered.ptr<float>(), alpha.ptr<float>(), adjusted.ptr<float>(),
                grad_render.ptr<float>(), loss_out.ptr<float>(), partials.ptr<float>(),
                W, H, 1.0f, nullptr, nullptr, grad_target.ptr<float>());
            grid.zero_grad();
            grid.backward(raw_target, grad_target, 0);
            grid.step_view(0, 0.5f);
            if (step == 0 || step == 119) {
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                const float mean_loss = loss_out.cpu().to_vector()[0];
                if (step == 0)
                    init_cos = 1.0f - mean_loss;
                else
                    final_cos = 1.0f - mean_loss;
            }
        }
        const float final_deg = std::acos(std::clamp(final_cos, -1.0f, 1.0f)) * 180.0f / 3.14159265f;
        EXPECT_LT(init_cos, 0.99f);
        EXPECT_LT(final_deg, 0.5f) << "final mean angle error (deg): " << final_deg;
    }

} // namespace
