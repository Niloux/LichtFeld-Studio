/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/scene.hpp"
#include "core/sh_value_quant.hpp"
#include "core/skybox_shell.hpp"

#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <mutex>
#include <set>
#include <string>

namespace {

    constexpr float kShC0 = 0.28209479177387814f;

    lfs::core::SkyboxSHSnapshot make_skybox(const bool black) {
        lfs::core::SkyboxSHSnapshot snap{.degree = 3, .revision = black ? 1u : 7u};
        if (black) {
            const float dc = -lfs::core::kSkyboxShColorOffset / kShC0;
            snap.coeffs[0] = snap.coeffs[1] = snap.coeffs[2] = dc;
        } else {
            snap.coeffs[0] = (0.55f - lfs::core::kSkyboxShColorOffset) / kShC0;
            snap.coeffs[1] = (0.68f - lfs::core::kSkyboxShColorOffset) / kShC0;
            snap.coeffs[2] = (0.85f - lfs::core::kSkyboxShColorOffset) / kShC0;
            snap.coeffs[3] = 0.08f;
            snap.coeffs[4] = 0.10f;
            snap.coeffs[5] = 0.12f;
        }
        return snap;
    }

    std::unique_ptr<lfs::core::SplatData> make_ref_model() {
        using namespace lfs::core;
        constexpr size_t N = 64;
        std::vector<float> means(N * 3), rot(N * 4, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            const float a = static_cast<float>(i) * 0.2f;
            means[i * 3 + 0] = 2.0f + 3.0f * std::cos(a);
            means[i * 3 + 1] = -1.0f + 0.5f * std::sin(a);
            means[i * 3 + 2] = 4.0f + 3.0f * std::sin(a);
            rot[i * 4 + 0] = 1.0f;
        }
        return std::make_unique<SplatData>(
            3, Tensor::from_vector(means, {N, 3}, Device::CUDA), Tensor::zeros({N, 1, 3}, Device::CUDA),
            Tensor::zeros({N, 15, 3}, Device::CUDA), Tensor::full({N, 3}, -4.0f, Device::CUDA),
            Tensor::from_vector(rot, {N, 4}, Device::CUDA), Tensor::zeros({N, 1}, Device::CUDA), 5.0f,
            SplatData::ShNLayout::Canonical);
    }

    TEST(SkyboxShellTest, ClosedBlackSkyboxProducesNoShellOrNode) {
        const auto black = make_skybox(true);
        EXPECT_FALSE(lfs::core::skybox_snapshot_is_non_black(black));
        auto ref = make_ref_model();
        EXPECT_EQ(lfs::core::build_skybox_shell_splat_data(black, ref.get()), nullptr);

        lfs::core::Scene scene;
        const auto model_id = scene.addSplat("Model", std::move(ref));
        ASSERT_NE(model_id, lfs::core::NULL_NODE);
        scene.setTrainingModelNode(model_id);
        EXPECT_EQ(lfs::core::upsert_skybox_background_node(scene, black), lfs::core::NULL_NODE);
        EXPECT_EQ(scene.getNode(std::string(lfs::core::kSkyboxBackgroundNodeName)), nullptr);
    }

    TEST(SkyboxShellTest, BuildsSeamlessOrientedSphereMatchingSHRadiance) {
        const auto sky = make_skybox(false);
        EXPECT_TRUE(lfs::core::skybox_snapshot_is_non_black(sky));
        auto ref = make_ref_model();
        lfs::core::SkyboxShellOptions opts{.subdivisions = 4};
        auto shell = lfs::core::build_skybox_shell_splat_data(sky, ref.get(), opts);
        ASSERT_NE(shell, nullptr);
        ASSERT_EQ(shell->size(), 2562u);

        const auto means = shell->means().cpu().contiguous();
        const auto sh0 = shell->sh0().cpu().contiguous();
        const auto scaling = shell->scaling_raw().cpu().contiguous();
        const auto rotation = shell->rotation_raw().cpu().contiguous();
        const auto opacity = shell->opacity_raw().cpu().contiguous();
        const float *m = means.ptr<float>(), *c = sh0.ptr<float>(), *s = scaling.ptr<float>();
        const float *q = rotation.ptr<float>(), *o = opacity.ptr<float>();

        glm::vec3 avg(0.0f);
        for (size_t i = 0; i < shell->size(); ++i)
            avg += glm::vec3(m[i * 3], m[i * 3 + 1], m[i * 3 + 2]);
        avg /= static_cast<float>(shell->size());
        const float radius = glm::length(glm::vec3(m[0], m[1], m[2]) - avg);
        EXPECT_GE(radius, 24.9f);
        EXPECT_LE(radius, 15000.1f);

        for (size_t i = 0; i < shell->size(); i += 17) {
            const glm::vec3 rel = glm::vec3(m[i * 3], m[i * 3 + 1], m[i * 3 + 2]) - avg;
            EXPECT_NEAR(glm::length(rel), radius, 1e-2f);
            const glm::vec3 u = glm::normalize(rel);
            const auto expected_rgb = lfs::core::eval_skybox_sh_rgb(sky, u.x, u.y, u.z);
            for (int ch = 0; ch < 3; ++ch)
                EXPECT_NEAR(c[i * 3 + ch] * kShC0 + lfs::core::kSkyboxShColorOffset, expected_rgb[ch], 1e-4f);
            EXPECT_NEAR(s[i * 3 + 0], s[i * 3 + 1], 1e-5f);
            EXPECT_GT(s[i * 3 + 0], s[i * 3 + 2] + 2.0f);
            const glm::quat quat(q[i * 4 + 0], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]);
            EXPECT_NEAR(std::abs(glm::dot(glm::mat3_cast(quat)[2], u)), 1.0f, 1e-4f);
            EXPECT_NEAR(1.0f / (1.0f + std::exp(-o[i])), opts.opacity, 1e-4f);
        }
    }

    TEST(SkyboxShellTest, UpsertCreatesSeparateSiblingNodeAndPreservesVisibility) {
        const auto sky = make_skybox(false);
        lfs::core::Scene scene;
        const auto group_id = scene.addGroup("data");
        const auto model_id = scene.addSplat("Model", make_ref_model(), group_id);
        scene.setNodeTransform(model_id, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        scene.setTrainingModelNode(model_id);

        const auto bg1 = lfs::core::upsert_skybox_background_node(scene, sky, {.subdivisions = 3});
        ASSERT_NE(bg1, lfs::core::NULL_NODE);
        const auto* node = scene.getNode(std::string(lfs::core::kSkyboxBackgroundNodeName));
        ASSERT_NE(node, nullptr);
        EXPECT_EQ(node->parent_id, group_id);
        EXPECT_EQ(node->model->size(), 642u);

        scene.setNodeVisibility(bg1, false);
        ASSERT_NE(lfs::core::upsert_skybox_background_node(scene, sky, {.subdivisions = 4}), lfs::core::NULL_NODE);
        int bg_count = 0;
        for (const auto* n : scene.getNodes()) {
            if (n && n->name == lfs::core::kSkyboxBackgroundNodeName) {
                ++bg_count;
                EXPECT_FALSE(n->visible);
                EXPECT_EQ(n->model->size(), 2562u);
            }
        }
        EXPECT_EQ(bg_count, 1);
    }

    TEST(SkyboxShellTest, CombinedModelWithBackgroundUsesConfiguredAllocator) {
        const auto sky = make_skybox(false);
        auto ref = make_ref_model();
        const size_t model_size = static_cast<size_t>(ref->size());
        if (lfs::core::sh_value_quant::enabled()) {
            ASSERT_TRUE(ref->apply_shN_value_quant());
            ASSERT_TRUE(ref->shN_value_quantized());
        }

        lfs::core::Scene scene;
        const auto model_id = scene.addSplat("Model", std::move(ref));
        ASSERT_NE(model_id, lfs::core::NULL_NODE);
        scene.setTrainingModelNode(model_id);

        std::mutex alloc_mutex;
        std::set<std::string> allocated_names;
        scene.setCombinedModelAllocator(
            [&alloc_mutex, &allocated_names](lfs::core::TensorShape shape,
                                             const size_t capacity,
                                             const lfs::core::DataType dtype,
                                             const std::string_view name) {
                {
                    std::lock_guard lock(alloc_mutex);
                    allocated_names.emplace(name);
                }
                const size_t alloc_cap =
                    shape.rank() > 0 ? std::max(capacity, shape[0]) : capacity;
                return lfs::core::Tensor::zeros_direct(
                    std::move(shape), alloc_cap, lfs::core::Device::CUDA, dtype);
            });

        const auto bg_id = lfs::core::upsert_skybox_background_node(scene, sky, {.subdivisions = 3});
        ASSERT_NE(bg_id, lfs::core::NULL_NODE);
        const auto* bg_node = scene.getNodeById(bg_id);
        ASSERT_NE(bg_node, nullptr);
        ASSERT_NE(bg_node->model, nullptr);
        const size_t bg_size = static_cast<size_t>(bg_node->model->size());

        const auto* combined = scene.getCombinedModel();
        ASSERT_NE(combined, nullptr);
        EXPECT_EQ(static_cast<size_t>(combined->size()), model_size + bg_size);

        EXPECT_TRUE(allocated_names.contains("SplatData.means"));
        EXPECT_TRUE(allocated_names.contains("SplatData.sh0"));
        EXPECT_TRUE(allocated_names.contains("SplatData.scaling"));
        EXPECT_TRUE(allocated_names.contains("SplatData.rotation"));
        EXPECT_TRUE(allocated_names.contains("SplatData.opacity"));
        EXPECT_TRUE(allocated_names.contains("SplatData.shN"));
        if (combined->shN_value_quantized()) {
            EXPECT_TRUE(allocated_names.contains("SplatData.shN_value_bounds"));
        }
    }

    TEST(SkyboxShellTest, BuildsSphereWithCubemapResidualMatchingSnapshot) {
        auto sky = make_skybox(false);
        sky.cubemap_res = 4;
        sky.cubemap_residual.assign(6 * 4 * 4 * 3, 0.0f);
        for (size_t i = 0; i < sky.cubemap_residual.size(); ++i)
            sky.cubemap_residual[i] = 0.06f * std::sin(static_cast<float>(i) * 0.19f);

        auto ref = make_ref_model();
        auto shell = lfs::core::build_skybox_shell_splat_data(sky, ref.get(), {.subdivisions = 4});
        ASSERT_NE(shell, nullptr);
        const auto means = shell->means().cpu().contiguous();
        const auto sh0 = shell->sh0().cpu().contiguous();
        const float* m = means.ptr<float>();
        const float* c = sh0.ptr<float>();

        glm::vec3 avg(0.0f);
        for (size_t i = 0; i < shell->size(); ++i)
            avg += glm::vec3(m[i * 3], m[i * 3 + 1], m[i * 3 + 2]);
        avg /= static_cast<float>(shell->size());

        for (size_t i = 0; i < shell->size(); i += 19) {
            const glm::vec3 u = glm::normalize(glm::vec3(m[i * 3], m[i * 3 + 1], m[i * 3 + 2]) - avg);
            const auto expected_rgb = lfs::core::eval_skybox_sh_rgb(sky, u.x, u.y, u.z);
            for (int ch = 0; ch < 3; ++ch)
                EXPECT_NEAR(c[i * 3 + ch] * kShC0 + lfs::core::kSkyboxShColorOffset, expected_rgb[ch], 1e-4f);
        }
    }

} // namespace
