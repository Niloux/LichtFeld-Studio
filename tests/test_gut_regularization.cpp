/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The GUT path's erank / dc / SH-rest regularizers, which FastGS fuses into its backward.

#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/gut_regularization.cuh"
#include "training/optimizer/adam_optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <random>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

namespace {

    constexpr int kN = 37;

    struct Params {
        std::vector<float> log_scales, sh0;
        Params() : log_scales(3 * kN), sh0(3 * kN) {
            std::mt19937 rng(7);
            std::uniform_real_distribution<float> scale(-4.0f, -1.0f);
            std::uniform_real_distribution<float> colour(-3.0f, 3.0f);
            for (auto& v : log_scales)
                v = scale(rng);
            // Some needles, so the spike penalty is active.
            for (int i = 0; i < kN; i += 3)
                log_scales[3 * i] += 3.0f;
            for (auto& v : sh0)
                v = colour(rng);
        }
    };

    struct Result {
        float erank_loss, dc_loss;
        std::vector<float> scales_grad, sh0_grad;
    };

    Result evaluate(const Params& p, float erank_weight, float dc_weight) {
        auto scales = Tensor::from_vector(p.log_scales, {kN, 3}, Device::CUDA);
        auto sh0 = Tensor::from_vector(p.sh0, {kN, 1, 3}, Device::CUDA);
        auto scales_grad = Tensor::zeros({kN, 3}, Device::CUDA);
        auto sh0_grad = Tensor::zeros({kN, 1, 3}, Device::CUDA);
        auto erank_loss = Tensor::zeros({1}, Device::CUDA);
        auto dc_loss = Tensor::zeros({1}, Device::CUDA);
        kernels::launch_gut_param_regularization(
            scales.ptr<float>(), scales_grad.ptr<float>(), sh0.ptr<float>(), sh0_grad.ptr<float>(), 3, kN,
            erank_weight, dc_weight, erank_loss.ptr<float>(), dc_loss.ptr<float>());
        return {erank_loss.item<float>(), dc_loss.item<float>(), scales_grad.cpu().to_vector(),
                sh0_grad.cpu().to_vector()};
    }

    class GutRegularizationTest : public ::testing::Test {
    protected:
        void SetUp() override {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
                GTEST_SKIP() << "No CUDA device available";
        }
    };

} // namespace

TEST_F(GutRegularizationTest, VisibleOpacityUsesCombinedViewCoverageAndEachProjectedMipCompensation) {
    constexpr size_t count = 4;
    auto logits = Tensor::zeros({count}, Device::CUDA);
    auto coverage = Tensor::from_vector({16.0f, 16.0f, 0.0f, 16.0f}, {count}, Device::CUDA);
    auto gradient = Tensor::ones({count}, Device::CUDA);
    auto view_compensation = Tensor::zeros({count}, Device::CUDA);
    auto first_tile = Tensor::from_vector(std::vector<int32_t>{3, 3, 0, 0, 2, 2, 1, 1}, {count, 2}, Device::CUDA);
    auto second_tile = Tensor::from_vector(std::vector<int32_t>{0, 0, 3, 3, 0, 0, 0, 0}, {count, 2}, Device::CUDA);
    auto tile_compensation = Tensor::from_vector({0.5f, 1.0f, 0.7f, 1.0f}, {count}, Device::CUDA);
    const auto stream = getCurrentCUDAStream();
    for (const auto* tile : {&first_tile, &second_tile}) {
        kernels::capture_gut_mip_compensation(
            tile->ptr<int32_t>(), tile_compensation.ptr<float>(), view_compensation.ptr<float>(), count, stream);
    }
    kernels::launch_gut_visible_opacity_regularization(
        logits.ptr<float>(), coverage.ptr<float>(), view_compensation.ptr<float>(),
        gradient.ptr<float>(), count, 0.9f, 1.0f / 1024.0f, stream);
    const auto actual = gradient.cpu().to_vector();
    const auto expected = [](float compensation) {
        const float visible_weight = 16.0f / 1024.0f;
        const float effective_opacity = 0.5f * compensation;
        const float area = visible_weight / effective_opacity;
        const float transparency = 1.0f - effective_opacity;
        return 1.0f + 0.9f * area * (1.0f + 6000.0f * area * transparency) *
                          visible_weight * transparency * transparency * 0.5f;
    };
    EXPECT_NEAR(actual[0], expected(0.5f), 1e-6f);
    EXPECT_NEAR(actual[1], expected(1.0f), 1e-6f);
    EXPECT_FLOAT_EQ(actual[2], 1.0f);
    EXPECT_NEAR(actual[3], expected(1.0f), 1e-6f);
}

TEST_F(GutRegularizationTest, VisibleOpacityHandlesEmptyNullAndZeroAreaGuards) {
    constexpr size_t count = 4;
    auto logits = Tensor::zeros({count}, Device::CUDA);
    auto coverage = Tensor::ones({count}, Device::CUDA);
    auto gradient = Tensor::ones({count}, Device::CUDA);
    auto view_compensation = Tensor::zeros({count}, Device::CUDA);
    auto radii = Tensor::from_vector(std::vector<int32_t>{2, 2, 2, 2, 2, 2, 2, 2}, {count, 2}, Device::CUDA);
    auto tile_comp = Tensor::full({count}, 0.5f, Device::CUDA);

    // Null stream, zero count, and invalid pointers must return cleanly without CUDA errors.
    kernels::capture_gut_mip_compensation(nullptr, tile_comp.ptr<float>(), view_compensation.ptr<float>(), count, nullptr);
    kernels::capture_gut_mip_compensation(radii.ptr<int32_t>(), tile_comp.ptr<float>(), view_compensation.ptr<float>(), 0, nullptr);
    kernels::capture_gut_mip_compensation(radii.ptr<int32_t>(), tile_comp.ptr<float>(), view_compensation.ptr<float>(), count, nullptr);
    EXPECT_EQ(view_compensation.cpu().to_vector(), (std::vector<float>{0.5f, 0.5f, 0.5f, 0.5f}));

    // Zero weight, zero inverse_image_area, zero count, and null pointers leave gradient untouched.
    kernels::launch_gut_visible_opacity_regularization(
        logits.ptr<float>(), coverage.ptr<float>(), view_compensation.ptr<float>(),
        gradient.ptr<float>(), 0, 0.9f, 1.0f / 1024.0f, nullptr);
    kernels::launch_gut_visible_opacity_regularization(
        logits.ptr<float>(), coverage.ptr<float>(), view_compensation.ptr<float>(),
        gradient.ptr<float>(), count, 0.0f, 1.0f / 1024.0f, nullptr);
    kernels::launch_gut_visible_opacity_regularization(
        logits.ptr<float>(), coverage.ptr<float>(), view_compensation.ptr<float>(),
        gradient.ptr<float>(), count, 0.9f, 0.0f, nullptr);
    kernels::launch_gut_visible_opacity_regularization(
        logits.ptr<float>(), nullptr, view_compensation.ptr<float>(),
        gradient.ptr<float>(), count, 0.9f, 1.0f / 1024.0f, nullptr);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(gradient.cpu().to_vector(), (std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f}));
}

TEST_F(GutRegularizationTest, EffectiveRankGradientIsTheReportedLossDerivative) {
    Params p;
    constexpr float weight = 0.3f;
    const auto analytic = evaluate(p, weight, 0.0f);
    EXPECT_GT(analytic.erank_loss, 0.0f);
    EXPECT_EQ(analytic.dc_loss, 0.0f);
    // The penalty in double, as in test_fused_reg_loss.cpp; differentiated numerically there too, since
    // the float kernel's own loss is too noisy near needles (-log of a small rank gap) to difference.
    const auto penalty = [](const double* s) {
        const double peak = std::max({s[0], s[1], s[2]});
        double q[3], sum = 0.0;
        for (int d = 0; d < 3; ++d)
            sum += q[d] = std::exp(2.0 * (s[d] - peak));
        double entropy = 0.0;
        for (const double value : q)
            entropy -= value / sum * std::log(value / sum);
        return std::max(-std::log(std::exp(entropy) - 0.99999), 0.0);
    };
    const double coef = static_cast<double>(weight) / kN;
    double expected_loss = 0.0;
    for (int i = 0; i < kN; ++i) {
        double s[3] = {p.log_scales[3 * i], p.log_scales[3 * i + 1], p.log_scales[3 * i + 2]};
        expected_loss += coef * penalty(s);
        for (int axis = 0; axis < 3; ++axis) {
            SCOPED_TRACE(::testing::Message() << "splat=" << i << " axis=" << axis);
            constexpr double h = 1.0e-6;
            double plus[3] = {s[0], s[1], s[2]}, minus[3] = {s[0], s[1], s[2]};
            plus[axis] += h;
            minus[axis] -= h;
            const double grad = coef * (penalty(plus) - penalty(minus)) / (2.0 * h);
            EXPECT_NEAR(analytic.scales_grad[3 * i + axis], grad, 1.0e-6 + 1.0e-2 * std::abs(grad));
        }
    }
    EXPECT_NEAR(analytic.erank_loss, expected_loss, 1.0e-4 * expected_loss);
    for (float g : analytic.sh0_grad)
        EXPECT_EQ(g, 0.0f);
}

TEST_F(GutRegularizationTest, ColourRangeMatchesTheFusedTerms) {
    // FastGS: gradient (2 w / 3) * delta per splat, loss w / (3 N) * sum(delta^2), delta the excess
    // past +-0.5 / C0.
    const Params p;
    constexpr float weight = 0.25f;
    const auto result = evaluate(p, 0.0f, weight);
    const float limit = 0.5f / 0.28209479177387814f;
    double loss = 0.0;
    for (int i = 0; i < 3 * kN; ++i) {
        const float v = p.sh0[i];
        const float delta = v > limit ? v - limit : (v < -limit ? v + limit : 0.0f);
        EXPECT_FLOAT_EQ(result.sh0_grad[i], (2.0f * weight / 3.0f) * delta) << i;
        loss += static_cast<double>(weight) / (3.0 * kN) * delta * delta;
    }
    EXPECT_GT(loss, 0.0);
    EXPECT_NEAR(result.dc_loss, loss, 1.0e-6 + 1.0e-5 * loss);
    for (float g : result.scales_grad)
        EXPECT_EQ(g, 0.0f);
}

TEST_F(GutRegularizationTest, ZeroWeightsLeaveGradientsUntouched) {
    const auto result = evaluate(Params{}, 0.0f, 0.0f);
    EXPECT_EQ(result.erank_loss, 0.0f);
    EXPECT_EQ(result.dc_loss, 0.0f);
    for (float g : result.scales_grad)
        EXPECT_EQ(g, 0.0f);
    for (float g : result.sh0_grad)
        EXPECT_EQ(g, 0.0f);
}

TEST_F(GutRegularizationTest, ShapeTermsUseTheCurrentViewsBlendPeak) {
    const Params p;
    constexpr float erank_weight = 0.3f;
    constexpr float dc_weight = 0.4f;
    constexpr float scale_weight = 0.6f;
    const auto full = evaluate(p, erank_weight, dc_weight);
    const auto scales = Tensor::from_vector(p.log_scales, {kN, 3}, Device::CUDA);
    const auto sh0 = Tensor::from_vector(p.sh0, {kN, 1, 3}, Device::CUDA);
    auto grad_scale = Tensor::zeros({kN, 3}, Device::CUDA);
    auto grad_sh0 = Tensor::zeros({kN, 1, 3}, Device::CUDA);
    auto scale_loss = Tensor::zeros({1}, Device::CUDA);
    std::vector<float> visible(kN, 0.0f);
    visible.front() = 0.1f;
    const auto peak = Tensor::from_vector(visible, {kN}, Device::CUDA);
    kernels::launch_gut_param_regularization(
        scales.ptr<float>(), grad_scale.ptr<float>(), sh0.ptr<float>(), grad_sh0.ptr<float>(),
        3, kN, erank_weight, dc_weight, nullptr, nullptr, nullptr,
        {.blend_peak = peak.ptr<float>(), .log_scale_weight = scale_weight, .scale_loss_out = scale_loss.ptr<float>()});
    const auto actual = grad_scale.cpu().to_vector();
    const float coef = scale_weight / (3.0f * kN);
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(actual[axis], full.scales_grad[axis] + coef, 1e-7f);
    EXPECT_TRUE(std::all_of(actual.begin() + 3, actual.end(), [](float g) { return g == 0.0f; }));
    EXPECT_EQ(grad_sh0.cpu().to_vector(), full.sh0_grad);
    EXPECT_NEAR(scale_loss.item<float>(), coef * (p.log_scales[0] + p.log_scales[1] + p.log_scales[2]), 1e-7f);
}

TEST_F(GutRegularizationTest, ShRestRegularizerEqualsItsGradientInTheShNStep) {
    // A step with the regularizer and a zero gradient equals a step whose gradient is the
    // regularizer's own: 2 w / (N * 3 * rest) * value per rest coefficient.
    constexpr size_t n = 300;
    constexpr int sh_degree = 3;
    constexpr int past_warmup = 1001;
    constexpr float weight = 0.4f;
    const size_t rest = sh_degree * (sh_degree + 2);
    std::vector<float> sh0(n * 3, 0.1f), means(n * 3), scaling(n * 3, -2.0f), rotation(n * 4, 0.0f),
        opacity(n, 0.0f), shN(n * rest * 3);
    for (size_t i = 0; i < n; ++i) {
        means[3 * i] = 0.01f * static_cast<float>(i);
        rotation[4 * i] = 1.0f;
    }
    for (size_t i = 0; i < shN.size(); ++i)
        shN[i] = 0.03f * static_cast<float>(static_cast<int>(i % 13) - 6);
    const auto make = [&] {
        return SplatData(sh_degree, Tensor::from_vector(means, {n, 3}, Device::CUDA),
                         Tensor::from_vector(sh0, {n, 1, 3}, Device::CUDA),
                         Tensor::from_vector(shN, {n, rest, 3}, Device::CUDA),
                         Tensor::from_vector(scaling, {n, 3}, Device::CUDA),
                         Tensor::from_vector(rotation, {n, 4}, Device::CUDA),
                         Tensor::from_vector(opacity, {n, 1}, Device::CUDA), 1.0f);
    };
    auto regularized = make();
    auto reference = make();
    ASSERT_FALSE(regularized.shN_value_quantized());
    ASSERT_EQ(regularized.active_sh_coeffs_rest(), rest);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = 512;
    AdamOptimizer opt_regularized(regularized, cfg);
    AdamOptimizer opt_reference(reference, cfg);
    opt_regularized.allocate_gradients(512);
    opt_reference.allocate_gradients(512);

    auto loss = Tensor::zeros({1}, Device::CUDA);
    opt_regularized.get_grad(ParamType::ShN).zero_();
    opt_regularized.set_sh_rest_regularization(weight, loss.ptr<float>());
    // The swizzled layout's pad cells hold zeros, so the gradient is elementwise in the values.
    const float reg_scale = weight / (static_cast<float>(n) * static_cast<float>(rest * 3));
    auto values = reference.shN().cpu().to_vector();
    std::vector<float> grad(values.size());
    double expected_loss = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        grad[i] = 2.0f * reg_scale * values[i];
        expected_loss += static_cast<double>(reg_scale) * values[i] * values[i];
    }
    auto& reference_grad = opt_reference.get_grad(ParamType::ShN);
    ASSERT_EQ(reference_grad.numel(), grad.size());
    ASSERT_EQ(cudaMemcpy(reference_grad.ptr<float>(), grad.data(), grad.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    ASSERT_NO_THROW(opt_regularized.step(past_warmup));
    ASSERT_NO_THROW(opt_reference.step(past_warmup));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto a = regularized.shN().cpu().to_vector();
    const auto b = reference.shN().cpu().to_vector();
    ASSERT_EQ(a.size(), b.size());
    size_t moved = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_NEAR(a[i], b[i], 1.0e-7f) << i;
        moved += a[i] != values[i];
    }
    EXPECT_GT(moved, a.size() / 2);
    EXPECT_NEAR(loss.item<float>(), expected_loss, 1.0e-6 * expected_loss + 1.0e-9);
}

TEST_F(GutRegularizationTest, ColourRangeRespectsHdrDcMaxRgbHeadroom) {
    constexpr float kC0 = 0.28209479177387814f;
    constexpr float kWeight = 0.3f;
    constexpr float kMaxRgb = 1.8f;
    constexpr int kCount = 4;
    // Per-element RGB values: {-0.2 (below 0), 0.7 (in-range), 1.4 (above 1.0 but <= 1.8), 2.0 (above 1.8)}.
    const std::vector<float> rgb_vals = {
        -0.2f, 0.7f, 1.4f,
        2.0f, 1.0f, 0.0f,
        1.8f, 1.5f, -0.05f,
        0.5f, 1.9f, 1.3f,
    };
    std::vector<float> sh0_vals(rgb_vals.size());
    for (size_t i = 0; i < rgb_vals.size(); ++i)
        sh0_vals[i] = (rgb_vals[i] - 0.5f) / kC0;

    const auto scales = Tensor::zeros({kCount, 3}, Device::CUDA);
    const auto sh0 = Tensor::from_vector(sh0_vals, {kCount, 1, 3}, Device::CUDA);
    auto scales_grad = Tensor::zeros({kCount, 3}, Device::CUDA);
    auto sh0_grad = Tensor::zeros({kCount, 1, 3}, Device::CUDA);
    auto dc_loss = Tensor::zeros({1}, Device::CUDA);

    kernels::launch_gut_param_regularization(
        scales.ptr<float>(), scales_grad.ptr<float>(), sh0.ptr<float>(), sh0_grad.ptr<float>(),
        3, kCount, 0.0f, kWeight, nullptr, dc_loss.ptr<float>(), nullptr,
        {.dc_max_rgb = kMaxRgb});

    const auto grads = sh0_grad.cpu().to_vector();
    const float lo_limit = -0.5f / kC0;
    const float hi_limit = (kMaxRgb - 0.5f) / kC0;
    double expected_loss = 0.0;
    for (size_t i = 0; i < sh0_vals.size(); ++i) {
        const float v = sh0_vals[i];
        const float delta = v > hi_limit ? (v - hi_limit) : (v < lo_limit ? (v - lo_limit) : 0.0f);
        EXPECT_NEAR(grads[i], (2.0f * kWeight / 3.0f) * delta, 1.0e-6f) << i;
        expected_loss += static_cast<double>(kWeight) / (3.0 * kCount) * delta * delta;
    }
    EXPECT_EQ(grads[2], 0.0f);  // rawRGB = 1.4 inside [0, 1.8]
    EXPECT_GT(grads[3], 0.0f);  // rawRGB = 2.0 above 1.8
    EXPECT_LT(grads[0], 0.0f);  // rawRGB = -0.2 below 0
    EXPECT_NEAR(dc_loss.item<float>(), expected_loss, 1.0e-6 + 1.0e-5 * expected_loss);
}
