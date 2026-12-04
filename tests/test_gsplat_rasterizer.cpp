/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Gsplat / 3DGUT path: forward smoke + persistent high-water isect buffers.
 */

#include "core/alloc_counter.hpp"
#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda/vmm_device_buffer.hpp"
#include "core/environment.hpp"
#include "core/image_io.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "lfs/kernels/gut_regularization.cuh"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "training/components/ppisp.hpp"
#include "training/depth_anchor/depth_anchor_cache.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/depth_distortion_loss.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/normal_consistency_loss.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat/GeometryFeatures.h"
#include "training/rasterization/gsplat/IntersectionCount.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace lfs::training;
using namespace lfs::core;

namespace {

    void release_ctx_arena(GsplatRasterizeContext& ctx) {
        // Isect pointers are TLS high-water — never cudaFree them.
        ctx.isect_ids_ptr = nullptr;
        ctx.flatten_ids_ptr = nullptr;
        GlobalArenaManager::instance().get_arena().end_frame(ctx.frame_id, ctx.stream);
    }

    Camera make_camera(int w, int h) {
        // Qualify CameraModelType: gsplat Common.h also defines a global enum
        // of the same name (Cameras.cuh compat), which shadows lfs::core's.
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {0, 0, 3};
        auto R = Tensor::from_blob(R_data.data(), {3, 3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        auto T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        return Camera(
            R, T,
            500.f, 500.f,
            static_cast<float>(w) * 0.5f, static_cast<float>(h) * 0.5f,
            Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE,
            "test",
            "",
            std::filesystem::path{},
            w, h,
            0);
    }

    // London OPENCV_FISHEYE (COLMAP model 5, 3504x2336) scaled to (w,h).
    Camera make_fisheye_camera(int w, int h) {
        std::vector<float> R_data = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> T_data = {0, 0, 3};
        auto R = Tensor::from_blob(R_data.data(), {3, 3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        auto T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);
        const float fx = 1212.4493198497419f * (static_cast<float>(w) / 3504.f);
        const float fy = 1212.5428599857478f * (static_cast<float>(h) / 2336.f);
        auto radial = Tensor::from_vector(
            {0.03556234340872849f, 0.007709264733622488f,
             0.0006652110074087792f, -0.0003144582282973898f},
            {4}, Device::CPU);
        return Camera(
            R, T,
            fx, fy,
            static_cast<float>(w) * 0.5f, static_cast<float>(h) * 0.5f,
            radial, Tensor(),
            lfs::core::CameraModelType::FISHEYE,
            "test_fisheye",
            "",
            std::filesystem::path{},
            w, h,
            0);
    }

    std::unique_ptr<SplatData> make_visible_splat(int n) {
        auto means = Tensor::zeros({static_cast<size_t>(n), 3}, Device::CUDA);
        if (n > 0) {
            auto cpu = means.to(Device::CPU);
            float* p = cpu.ptr<float>();
            for (int i = 0; i < n; ++i) {
                p[i * 3 + 0] = (i % 5) * 0.3f - 0.6f;
                p[i * 3 + 1] = (i / 5) * 0.3f - 0.6f;
                p[i * 3 + 2] = 0.0f; // in front of camera at z=3
            }
            means = cpu.to(Device::CUDA);
        }
        auto sh0 = Tensor::full({static_cast<size_t>(n), 1, 3}, 0.5f, Device::CUDA);
        auto shN = Tensor::zeros({static_cast<size_t>(n), 0, 3}, Device::CUDA);
        auto scaling = Tensor::full({static_cast<size_t>(n), 3}, -2.0f, Device::CUDA);
        std::vector<float> rot(static_cast<size_t>(n) * 4, 0.f);
        for (int i = 0; i < n; ++i) {
            rot[static_cast<size_t>(i) * 4] = 1.f;
        }
        auto rotation = Tensor::from_blob(rot.data(), {static_cast<size_t>(n), 4}, Device::CPU, DataType::Float32)
                            .to(Device::CUDA);
        auto opacity = Tensor::full({static_cast<size_t>(n)}, 2.0f, Device::CUDA);
        return std::make_unique<SplatData>(0, means, sh0, shN, scaling, rotation, opacity, 1.0f);
    }

    // Deterministic ~50k-splat GUT fixture for gradient / image parity.
    std::unique_ptr<SplatData> make_parity_splat(int n, uint32_t seed) {
        std::vector<float> means(static_cast<size_t>(n) * 3);
        std::vector<float> sh0(static_cast<size_t>(n) * 3);
        std::vector<float> scaling(static_cast<size_t>(n) * 3);
        std::vector<float> rotation(static_cast<size_t>(n) * 4);
        std::vector<float> opacity(static_cast<size_t>(n));
        uint32_t s = seed;
        auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
        };
        for (int i = 0; i < n; ++i) {
            means[static_cast<size_t>(i) * 3 + 0] = rnd() * 2.4f - 1.2f;
            means[static_cast<size_t>(i) * 3 + 1] = rnd() * 2.4f - 1.2f;
            means[static_cast<size_t>(i) * 3 + 2] = rnd() * 1.0f - 0.5f;
            sh0[static_cast<size_t>(i) * 3 + 0] = rnd() * 0.8f + 0.1f;
            sh0[static_cast<size_t>(i) * 3 + 1] = rnd() * 0.8f + 0.1f;
            sh0[static_cast<size_t>(i) * 3 + 2] = rnd() * 0.8f + 0.1f;
            scaling[static_cast<size_t>(i) * 3 + 0] = -3.2f + rnd() * 0.6f;
            scaling[static_cast<size_t>(i) * 3 + 1] = -3.2f + rnd() * 0.6f;
            scaling[static_cast<size_t>(i) * 3 + 2] = -3.2f + rnd() * 0.6f;
            rotation[static_cast<size_t>(i) * 4 + 0] = 0.7f + rnd();
            rotation[static_cast<size_t>(i) * 4 + 1] = rnd() * 0.4f - 0.2f;
            rotation[static_cast<size_t>(i) * 4 + 2] = rnd() * 0.4f - 0.2f;
            rotation[static_cast<size_t>(i) * 4 + 3] = rnd() * 0.4f - 0.2f;
            opacity[static_cast<size_t>(i)] = 0.5f + rnd() * 2.0f;
        }
        auto means_t = Tensor::from_blob(means.data(), {static_cast<size_t>(n), 3}, Device::CPU, DataType::Float32)
                           .to(Device::CUDA);
        auto sh0_t = Tensor::from_blob(sh0.data(), {static_cast<size_t>(n), 1, 3}, Device::CPU, DataType::Float32)
                         .to(Device::CUDA);
        auto shN_t = Tensor::zeros({static_cast<size_t>(n), 0, 3}, Device::CUDA);
        auto scaling_t = Tensor::from_blob(scaling.data(), {static_cast<size_t>(n), 3}, Device::CPU, DataType::Float32)
                             .to(Device::CUDA);
        auto rotation_t = Tensor::from_blob(rotation.data(), {static_cast<size_t>(n), 4}, Device::CPU, DataType::Float32)
                              .to(Device::CUDA);
        auto opacity_t = Tensor::from_blob(opacity.data(), {static_cast<size_t>(n)}, Device::CPU, DataType::Float32)
                             .to(Device::CUDA);
        return std::make_unique<SplatData>(0, means_t, sh0_t, shN_t, scaling_t, rotation_t, opacity_t, 1.0f);
    }

    void write_float_bin(const std::filesystem::path& path, const Tensor& t) {
        auto cpu = t.cpu();
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out) << "failed to write " << path;
        const auto n = static_cast<size_t>(cpu.numel());
        out.write(reinterpret_cast<const char*>(cpu.ptr<float>()),
                  static_cast<std::streamsize>(n * sizeof(float)));
        ASSERT_TRUE(out) << "failed to write " << path;
    }

    std::vector<float> read_float_bin(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        EXPECT_TRUE(in) << "failed to read " << path;
        if (!in) {
            return {};
        }
        const auto bytes = static_cast<size_t>(in.tellg());
        in.seekg(0);
        std::vector<float> v(bytes / sizeof(float));
        in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
        return v;
    }

    float max_rel_diff(const Tensor& a, const std::vector<float>& b) {
        auto cpu = a.cpu();
        const auto n = static_cast<size_t>(cpu.numel());
        EXPECT_EQ(n, b.size());
        if (n != b.size()) {
            return 1.0f;
        }
        const float* p = cpu.ptr<float>();
        float max_abs = 0.0f;
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::abs(p[i]));
            max_diff = std::max(max_diff, std::abs(p[i] - b[i]));
        }
        const float denom = std::max(max_abs, 1e-8f);
        return max_diff / denom;
    }

    float max_rel_diff_tensors(const Tensor& a, const Tensor& b) {
        auto ac = a.cpu();
        auto bc = b.cpu();
        const auto n = static_cast<size_t>(ac.numel());
        EXPECT_EQ(n, static_cast<size_t>(bc.numel()));
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float max_abs = 0.0f;
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::abs(pa[i]));
            max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
        }
        return max_diff / std::max(max_abs, 1e-8f);
    }

    float max_abs_diff_tensors(const Tensor& a, const Tensor& b) {
        auto ac = a.cpu();
        auto bc = b.cpu();
        const auto n = static_cast<size_t>(ac.numel());
        EXPECT_EQ(n, static_cast<size_t>(bc.numel()));
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, std::abs(pa[i] - pb[i]));
        }
        return max_diff;
    }

} // namespace

class GsplatRasterizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create minimal test data
        const size_t N = 100; // Number of Gaussians
        const int sh_degree = 0;

        // Create random Gaussian parameters
        means_ = Tensor::randn({N, 3}, Device::CUDA, DataType::Float32);
        sh0_ = Tensor::randn({N, 1, 3}, Device::CUDA, DataType::Float32);            // sh0 is [N, 1, 3]
        shN_ = Tensor::zeros({N, 0, 3}, Device::CUDA, DataType::Float32);            // No higher SH for degree 0
        scaling_ = Tensor::randn({N, 3}, Device::CUDA, DataType::Float32).mul(0.1f); // Small scales
        rotation_ = Tensor::randn({N, 4}, Device::CUDA, DataType::Float32);
        opacity_ = Tensor::randn({N}, Device::CUDA, DataType::Float32);

        // Create SplatData
        splat_data_ = std::make_unique<SplatData>(
            sh_degree,
            means_,
            sh0_,
            shN_,
            scaling_,
            rotation_,
            opacity_,
            1.0f // scene_scale
        );

        // Create camera
        auto R = Tensor::eye(3, Device::CUDA);
        auto T = Tensor::zeros({3}, Device::CUDA, DataType::Float32);

        // Set camera at z=3 looking at origin
        std::vector<float> T_data = {0.0f, 0.0f, 3.0f};
        T = Tensor::from_blob(T_data.data(), {3}, Device::CPU, DataType::Float32).to(Device::CUDA);

        camera_ = std::make_unique<Camera>(
            R, T,
            500.0f, 500.0f, // focal_x, focal_y
            320.0f, 240.0f, // center_x, center_y
            Tensor(),       // radial_distortion
            Tensor(),       // tangential_distortion
            lfs::core::CameraModelType::PINHOLE,
            "test_image",
            "",
            std::filesystem::path{}, // mask_path
            640, 480,                // camera_width, camera_height (constructor sets image_width/height too)
            0                        // uid
        );

        // Background color
        bg_color_ = Tensor::zeros({3}, Device::CUDA, DataType::Float32);
        bg_color_.fill_(0.5f); // Gray background
    }

    void TearDown() override {
#if LFS_CUDA_FAILURE_INJECTION_ENABLED
        gsplat_lfs::set_cuda_allocation_failure_for_testing(false);
#endif
        (void)gsplat_lfs::release_intersect_thread_local_cache();
        (void)release_gsplat_rasterizer_thread_local_caches();
        GlobalArenaManager::instance().get_arena().full_reset();
    }

    std::unique_ptr<SplatData> splat_data_;
    std::unique_ptr<Camera> camera_;
    Tensor means_, sh0_, shN_, scaling_, rotation_, opacity_;
    Tensor bg_color_;
};

TEST(VmmDeviceBufferTest, GrowsInPlace) {
    constexpr size_t kMiB = 1024u * 1024u;
    constexpr size_t kFirstCommit = 256u * kMiB;
    constexpr size_t kSecondCommit = 512u * kMiB;
    constexpr size_t kKeptPrefix = 128u * kMiB;
    auto result = VmmDeviceBuffer::create(1024u * kMiB,
                                          "test.gsplat.vmm_intersection");
    ASSERT_TRUE(result) << format_for_developer(result.error());
    auto buffer = std::move(*result);
    const size_t granularity = buffer.granularity_bytes();

    ASSERT_TRUE(buffer.commit(kFirstCommit));
    void* const initial_address = buffer.data();
    EXPECT_EQ(buffer.committed_bytes(), kFirstCommit);

    ASSERT_TRUE(buffer.commit(kSecondCommit));
    EXPECT_EQ(buffer.data(), initial_address);
    EXPECT_EQ(buffer.committed_bytes(), kSecondCommit);

    ASSERT_EQ(cudaMemset(buffer.data(), 0x5a, kKeptPrefix), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    size_t free_before = 0;
    size_t total_bytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_before, &total_bytes), cudaSuccess);
    ASSERT_TRUE(buffer.decommit_tail(kKeptPrefix));
    EXPECT_EQ(buffer.data(), initial_address);
    EXPECT_GE(buffer.committed_bytes(), kKeptPrefix);
    EXPECT_EQ(buffer.committed_bytes() % granularity, 0u);

    std::array<unsigned char, 4> kept_prefix{};
    ASSERT_EQ(cudaMemcpy(kept_prefix.data(), buffer.data(), kept_prefix.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(kept_prefix, (std::array<unsigned char, 4>{0x5a, 0x5a, 0x5a, 0x5a}));

    size_t free_after = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_after, &total_bytes), cudaSuccess);
    ASSERT_TRUE(buffer.commit(kSecondCommit));
    EXPECT_EQ(buffer.data(), initial_address);
    EXPECT_EQ(buffer.committed_bytes(), kSecondCommit);
    ASSERT_EQ(cudaMemcpy(kept_prefix.data(), buffer.data(), kept_prefix.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(kept_prefix, (std::array<unsigned char, 4>{0x5a, 0x5a, 0x5a, 0x5a}));

    if (free_after < free_before + 256u * kMiB) {
        GTEST_SKIP() << "CUDA free-memory jitter masked VMM decommit reclaim: before="
                     << free_before << " after=" << free_after;
    }
}

TEST(VmmDeviceBufferTest, StandaloneVmmAccountingExcludesOptedOutBuffers) {
    constexpr size_t kMiB = 1024u * 1024u;
    const size_t base_total = VmmDeviceBuffer::total_committed_bytes();
    const size_t base_standalone = VmmDeviceBuffer::standalone_committed_bytes();

    auto standalone_res = VmmDeviceBuffer::create(16u * kMiB, "test.vmm.standalone", true);
    ASSERT_TRUE(standalone_res) << format_for_developer(standalone_res.error());
    auto standalone = std::move(*standalone_res);
    ASSERT_TRUE(standalone.commit(4u * kMiB));
    const size_t c1 = standalone.committed_bytes();
    EXPECT_GE(c1, 4u * kMiB);
    EXPECT_EQ(VmmDeviceBuffer::total_committed_bytes(), base_total + c1);
    EXPECT_EQ(VmmDeviceBuffer::standalone_committed_bytes(), base_standalone + c1);

    // Move-construct must not double-count or double-subtract on destruction.
    auto moved = std::move(standalone);
    EXPECT_EQ(VmmDeviceBuffer::total_committed_bytes(), base_total + c1);
    EXPECT_EQ(VmmDeviceBuffer::standalone_committed_bytes(), base_standalone + c1);

    // Non-standalone buffer (like LazyDeviceStorage) contributes to total but not standalone.
    auto tracked_res = VmmDeviceBuffer::create(16u * kMiB, "test.vmm.lazy", false);
    ASSERT_TRUE(tracked_res) << format_for_developer(tracked_res.error());
    auto tracked = std::move(*tracked_res);
    ASSERT_TRUE(tracked.commit(4u * kMiB));
    const size_t c2 = tracked.committed_bytes();
    EXPECT_EQ(VmmDeviceBuffer::total_committed_bytes(), base_total + c1 + c2);
    EXPECT_EQ(VmmDeviceBuffer::standalone_committed_bytes(), base_standalone + c1);

    ASSERT_TRUE(moved.decommit_tail(2u * kMiB));
    const size_t c1_trimmed = moved.committed_bytes();
    EXPECT_EQ(VmmDeviceBuffer::total_committed_bytes(), base_total + c1_trimmed + c2);
    EXPECT_EQ(VmmDeviceBuffer::standalone_committed_bytes(), base_standalone + c1_trimmed);

    moved.release();
    tracked.release();
    EXPECT_EQ(VmmDeviceBuffer::total_committed_bytes(), base_total);
    EXPECT_EQ(VmmDeviceBuffer::standalone_committed_bytes(), base_standalone);
}

#if LFS_CUDA_FAILURE_INJECTION_ENABLED
TEST_F(GsplatRasterizerTest, CudaAllocationFailureAbortsAndRecovers) {
    gsplat_lfs::set_cuda_allocation_failure_for_testing(true);
    EXPECT_THROW(
        (void)gsplat_rasterize_forward(
            *camera_, *splat_data_, bg_color_,
            0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB),
        std::runtime_error);

    gsplat_lfs::set_cuda_allocation_failure_for_testing(false);
    auto result = gsplat_rasterize_forward(
        *camera_, *splat_data_, bg_color_,
        0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB);
    ASSERT_TRUE(result.has_value());

    auto& ctx = result->second;
    release_ctx_arena(ctx);
}
#endif

TEST(GsplatRasterizerPPISP, NegativeShRadianceDoesNotCreateBrightPixels) {
    constexpr int width = 32;
    constexpr int height = 32;
    auto camera = make_camera(width, height);
    auto model = make_visible_splat(1);
    model->means_raw().fill_(0.0f);
    auto background = Tensor::zeros({3}, Device::CUDA);
    PPISP ppisp(100);
    ppisp.register_frame(0, 0);
    ppisp.finalize();

    for (const auto& color : {std::array{-0.20f, 0.05f, 0.05f},
                              std::array{-0.10f, -0.10f, 0.05f}}) {
        const std::vector<float> sh{
            (color[0] - 0.5f) / 0.28209479177387814f,
            (color[1] - 0.5f) / 0.28209479177387814f,
            (color[2] - 0.5f) / 0.28209479177387814f};
        model->sh0_raw() = Tensor::from_vector(sh, {1, 1, 3}, Device::CUDA);
        auto result = gsplat_rasterize_forward(
            camera, *model, background,
            0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        auto raw = result->first.image.clone();
        release_ctx_arena(result->second);
        ASSERT_LT(raw.min().item<float>(), -0.01f) << "Fixture must reach PPISP with negative radiance";
        const auto corrected = ppisp.apply(raw, 0, 0).cpu();
        const auto* pixels = corrected.ptr<float>();
        for (int c = 0; c < 3; ++c) {
            for (int p = 0; p < width * height; ++p) {
                ASSERT_TRUE(std::isfinite(pixels[c * width * height + p]));
                ASSERT_LE(pixels[c * width * height + p], std::max(color[c], 0.0f) + 1e-4f)
                    << "channel=" << c << ", pixel=" << p;
            }
        }
    }
}

TEST_F(GsplatRasterizerTest, ForwardPassBasic) {
    // Just test that forward pass doesn't crash
    auto result = gsplat_rasterize_forward(
        *camera_, *splat_data_, bg_color_,
        0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB);

    ASSERT_TRUE(result.has_value()) << "Forward pass failed: " << result.error();

    auto& [render_output, ctx] = result.value();

    // Check output dimensions
    EXPECT_EQ(render_output.width, 640);
    EXPECT_EQ(render_output.height, 480);
    EXPECT_TRUE(render_output.image.is_valid());
    EXPECT_EQ(render_output.image.shape()[0], 3); // CHW format
    EXPECT_EQ(render_output.image.shape()[1], 480);
    EXPECT_EQ(render_output.image.shape()[2], 640);

    // Check alpha
    EXPECT_TRUE(render_output.alpha.is_valid());
    EXPECT_EQ(render_output.alpha.shape()[0], 1);
    EXPECT_EQ(render_output.alpha.shape()[1], 480);
    EXPECT_EQ(render_output.alpha.shape()[2], 640);

    std::cout << "Forward pass succeeded!" << std::endl;
    std::cout << "  Image shape: [" << render_output.image.shape()[0] << ", "
              << render_output.image.shape()[1] << ", "
              << render_output.image.shape()[2] << "]" << std::endl;

    release_ctx_arena(ctx);
}

TEST_F(GsplatRasterizerTest, StreamedShMatchesCanonicalKernelsForQ16AndFp32) {
    // Spans several 256-splat bound blocks and ends mid swizzle block.
    constexpr uint32_t count = 600;
    for (const uint32_t layout_degree : {1u, 2u, 3u}) {
        const uint32_t layout_rest = (layout_degree + 1u) * (layout_degree + 1u) - 1u;
        const uint32_t cells = layout_rest * 3u;
        const uint32_t slots = (cells + 3u) / 4u;
        const uint32_t padded = (count + 31u) / 32u * 32u;
        const uint32_t n_bounds = (count + 255u) / 256u;

        // q16 codes in their swizzled layout and the fp32 copy they decode to.
        std::vector<uint16_t> codes(static_cast<size_t>(padded) * cells, 0);
        std::vector<float> bounds(n_bounds * 2u);
        std::vector<float> swizzled(static_cast<size_t>(padded) * slots * 4u, 0.0f);
        for (uint32_t b = 0; b < n_bounds; ++b) {
            bounds[b * 2u + 0] = -0.3f - 0.05f * static_cast<float>(b);
            bounds[b * 2u + 1] = 0.25f + 0.07f * static_cast<float>(b);
        }
        for (uint32_t p = 0; p < count; ++p) {
            const float lo = bounds[(p / 256u) * 2u], hi = bounds[(p / 256u) * 2u + 1u];
            for (uint32_t cell = 0; cell < cells; ++cell) {
                const auto q = static_cast<uint16_t>((p * 7919u + cell * 104729u) % 65536u);
                codes[(p / 32u) * (cells * 32u) + cell * 32u + p % 32u] = q;
                const float value = lo + (hi - lo) * (static_cast<float>(q) * (1.0f / 65535.0f));
                swizzled[((p / 32u) * (slots * 32u) + (cell / 4u) * 32u + p % 32u) * 4u + cell % 4u] = value;
            }
        }
        std::vector<float> dirs(count * 3u), sh0(count * 3u);
        for (uint32_t p = 0; p < count; ++p) {
            dirs[p * 3u + 0] = std::sin(0.37f * static_cast<float>(p));
            dirs[p * 3u + 1] = std::cos(0.11f * static_cast<float>(p)) - 0.2f;
            dirs[p * 3u + 2] = 0.5f + 0.001f * static_cast<float>(p);
            for (uint32_t c = 0; c < 3u; ++c)
                sh0[p * 3u + c] = 0.01f * static_cast<float>((p + c * 13u) % 17u) - 0.08f;
        }

        uint16_t* codes_gpu = nullptr;
        ASSERT_EQ(cudaMalloc(&codes_gpu, codes.size() * sizeof(uint16_t)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(codes_gpu, codes.data(), codes.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
                  cudaSuccess);
        const auto bounds_gpu = Tensor::from_vector(bounds, {bounds.size()}, Device::CUDA);
        const auto shn_gpu = Tensor::from_vector(swizzled, {swizzled.size()}, Device::CUDA);
        const auto dirs_gpu = Tensor::from_vector(dirs, {count, 3u}, Device::CUDA);
        const auto sh0_gpu = Tensor::from_vector(sh0, {count, 3u}, Device::CUDA);
        const gsplat_lfs::ShRestSource q16_source{
            .q16_codes = codes_gpu, .q16_bounds = bounds_gpu.ptr<float>(), .q16_cells = cells};
        const gsplat_lfs::ShRestSource f32_source{.f32_swizzled = shn_gpu.ptr<float>()};

        for (uint32_t active = 0; active <= layout_degree; ++active) {
            for (const uint32_t stride : {3u, 8u}) {
                SCOPED_TRACE("layout " + std::to_string(layout_degree) + " active " + std::to_string(active) +
                             " stride " + std::to_string(stride));
                const float* dirs_ptr = active > 0 ? dirs_gpu.ptr<float>() : nullptr;

                auto reference = Tensor::zeros({count, stride}, Device::CUDA);
                gsplat_lfs::spherical_harmonics_swizzled_fwd(
                    active, layout_degree, dirs_ptr, sh0_gpu.ptr<float>(), shn_gpu.ptr<float>(), nullptr,
                    count, reference.ptr<float>(), stride);
                const auto expected = reference.cpu();
                for (const auto* source : {&q16_source, &f32_source}) {
                    auto colors = Tensor::zeros({count, stride}, Device::CUDA);
                    gsplat_lfs::spherical_harmonics_streamed_fwd(
                        active, layout_degree, dirs_ptr, sh0_gpu.ptr<float>(), *source, 1u, count,
                        colors.ptr<float>(), stride, nullptr);
                    const auto actual = colors.cpu();
                    float error = 0.0f;
                    for (uint32_t i = 0; i < count * stride; ++i)
                        error = std::max(error, std::abs(actual.ptr<float>()[i] - expected.ptr<float>()[i]));
                    EXPECT_LT(error, 1e-6f) << (source == &q16_source ? "q16" : "fp32") << " forward";
                }

                // Backward: canonical kernel + the old host-side accumulate into preset buffers.
                std::vector<float> v_colors(count * stride);
                for (uint32_t i = 0; i < count * stride; ++i)
                    v_colors[i] = 0.001f * static_cast<float>((i * 31u) % 97u) - 0.04f;
                std::vector<float> preset_sh0(count * 3u), preset_shn(swizzled.size());
                for (size_t i = 0; i < preset_sh0.size(); ++i)
                    preset_sh0[i] = 0.5f + 0.001f * static_cast<float>(i % 13u);
                for (size_t i = 0; i < preset_shn.size(); ++i)
                    preset_shn[i] = -0.25f + 0.002f * static_cast<float>(i % 11u);
                const auto v_colors_gpu = Tensor::from_vector(v_colors, {count, stride}, Device::CUDA);

                const uint32_t K = (active + 1u) * (active + 1u);
                auto canonical = Tensor::zeros({count, K, 3u}, Device::CUDA);
                gsplat_lfs::spherical_harmonics_swizzled_bwd(
                    K, active, layout_degree, dirs_ptr, sh0_gpu.ptr<float>(), shn_gpu.ptr<float>(), nullptr,
                    v_colors_gpu.ptr<float>(), count, false, canonical.ptr<float>(), nullptr, stride);
                const auto canonical_cpu = canonical.cpu();
                std::vector<float> expected_sh0 = preset_sh0, expected_shn = preset_shn;
                for (uint32_t p = 0; p < count; ++p) {
                    for (uint32_t c = 0; c < 3u; ++c)
                        expected_sh0[p * 3u + c] += canonical_cpu.ptr<float>()[p * K * 3u + c];
                    for (uint32_t k = 1; k < K; ++k) {
                        for (uint32_t c = 0; c < 3u; ++c) {
                            const uint32_t cell = (k - 1u) * 3u + c;
                            expected_shn[((p / 32u) * (slots * 32u) + (cell / 4u) * 32u + p % 32u) * 4u + cell % 4u] +=
                                canonical_cpu.ptr<float>()[p * K * 3u + k * 3u + c];
                        }
                    }
                }

                auto v_sh0 = Tensor::from_vector(preset_sh0, {count, 3u}, Device::CUDA);
                auto v_shn = Tensor::from_vector(preset_shn, {preset_shn.size()}, Device::CUDA);
                gsplat_lfs::spherical_harmonics_streamed_bwd(
                    active, layout_degree, dirs_ptr, v_colors_gpu.ptr<float>(), 1u, count, stride,
                    v_sh0.ptr<float>(), v_shn.ptr<float>(), nullptr);
                const auto actual_sh0 = v_sh0.cpu();
                const auto actual_shn = v_shn.cpu();
                float sh0_error = 0.0f, shn_error = 0.0f;
                for (size_t i = 0; i < expected_sh0.size(); ++i)
                    sh0_error = std::max(sh0_error, std::abs(actual_sh0.ptr<float>()[i] - expected_sh0[i]));
                for (size_t i = 0; i < expected_shn.size(); ++i)
                    shn_error = std::max(shn_error, std::abs(actual_shn.ptr<float>()[i] - expected_shn[i]));
                EXPECT_LT(sh0_error, 1e-6f) << "sh0 gradient";
                EXPECT_LT(shn_error, 1e-6f) << "shN gradient (incl. untouched padding and inactive cells)";
            }
        }
        cudaFree(codes_gpu);
    }
}

TEST_F(GsplatRasterizerTest, ShDegreeRampUpUsesAllocatedLayoutForForwardAndGradient) {
    constexpr uint32_t count = 65;
    constexpr uint32_t active_degree = 1;
    constexpr uint32_t layout_degree = 3;
    constexpr uint32_t slots_per_primitive = 12; // 45 RGB-rest floats, padded to float4
    constexpr float sh_c0 = 0.2820947917738781f;
    constexpr float sh_c1 = 0.48860251190292f;

    std::vector<float> dirs(count * 3u);
    std::vector<float> sh0(count * 3u);
    std::vector<float> swizzled(((count + 31u) / 32u) * slots_per_primitive * 32u * 4u, -7.0f);
    std::vector<float> color_grads(count * 3u);
    auto coeff = [&](const uint32_t primitive, const uint32_t rest, const uint32_t channel) {
        const uint32_t flat = rest * 3u + channel;
        const uint32_t slot = flat / 4u;
        const uint32_t component = flat % 4u;
        const uint32_t index = (primitive / 32u) * (slots_per_primitive * 32u) +
                               slot * 32u + primitive % 32u;
        return swizzled[index * 4u + component];
    };
    for (uint32_t i = 0; i < count; ++i) {
        dirs[i * 3u + 0] = 0.1f + static_cast<float>(i) * 0.003f;
        dirs[i * 3u + 1] = -0.4f + static_cast<float>(i) * 0.001f;
        dirs[i * 3u + 2] = 1.0f + static_cast<float>(i % 7u) * 0.02f;
        color_grads[i * 3u + 0] = 0.3f;
        color_grads[i * 3u + 1] = 0.7f;
        color_grads[i * 3u + 2] = 1.1f;
        for (uint32_t c = 0; c < 3u; ++c) {
            sh0[i * 3u + c] = 0.02f * static_cast<float>(c + 1u);
            for (uint32_t k = 0; k < 15u; ++k) {
                const uint32_t flat = k * 3u + c;
                const uint32_t slot = flat / 4u;
                const uint32_t component = flat % 4u;
                const uint32_t index = (i / 32u) * (slots_per_primitive * 32u) +
                                       slot * 32u + i % 32u;
                swizzled[index * 4u + component] =
                    0.0007f * static_cast<float>(1u + i * 19u + k * 5u + c);
            }
        }
    }

    const auto dirs_gpu = Tensor::from_vector(dirs, {count, 3u}, Device::CUDA);
    const auto sh0_gpu = Tensor::from_vector(sh0, {count, 1u, 3u}, Device::CUDA);
    const auto shn_gpu = Tensor::from_vector(swizzled, {swizzled.size()}, Device::CUDA);
    const auto grads_gpu = Tensor::from_vector(color_grads, {count, 3u}, Device::CUDA);
    auto colors_gpu = Tensor::empty({count, 3u}, Device::CUDA, DataType::Float32);
    gsplat_lfs::spherical_harmonics_swizzled_fwd(
        active_degree, layout_degree, dirs_gpu.ptr<float>(), sh0_gpu.ptr<float>(),
        shn_gpu.ptr<float>(), nullptr, count, colors_gpu.ptr<float>(), 3u);

    auto expected_color = std::vector<float>(count * 3u);
    for (uint32_t i = 0; i < count; ++i) {
        const float x0 = dirs[i * 3u + 0];
        const float y0 = dirs[i * 3u + 1];
        const float z0 = dirs[i * 3u + 2];
        const float inv = 1.0f / std::sqrt(x0 * x0 + y0 * y0 + z0 * z0);
        for (uint32_t c = 0; c < 3u; ++c) {
            expected_color[i * 3u + c] = 0.5f + sh_c0 * sh0[i * 3u + c] + sh_c1 * (-y0 * inv * coeff(i, 0u, c) + z0 * inv * coeff(i, 1u, c) - x0 * inv * coeff(i, 2u, c));
        }
    }
    const auto actual_color = colors_gpu.cpu();
    float first_block_color_error = 0.0f;
    float later_block_color_error = 0.0f;
    for (uint32_t i = 0; i < count * 3u; ++i) {
        const float error = std::abs(actual_color.ptr<float>()[i] - expected_color[i]);
        if (i / 3u < 32u) {
            first_block_color_error = std::max(first_block_color_error, error);
        } else {
            later_block_color_error = std::max(later_block_color_error, error);
        }
    }
    EXPECT_LT(first_block_color_error, 2e-5f);
    EXPECT_LT(later_block_color_error, 2e-5f) << "forward error after primitive 31";

    constexpr uint32_t active_coefficients = 4;
    auto coeff_grads_gpu = Tensor::zeros({count, active_coefficients, 3u}, Device::CUDA);
    auto dir_grads_gpu = Tensor::zeros({count, 3u}, Device::CUDA);
    gsplat_lfs::spherical_harmonics_swizzled_bwd(
        active_coefficients, active_degree, layout_degree, dirs_gpu.ptr<float>(),
        sh0_gpu.ptr<float>(), shn_gpu.ptr<float>(), nullptr, grads_gpu.ptr<float>(),
        count, true, coeff_grads_gpu.ptr<float>(), dir_grads_gpu.ptr<float>(), 3u);

    auto actual_coeff_grads = coeff_grads_gpu.cpu();
    auto actual_dir_grads = dir_grads_gpu.cpu();
    float coefficient_gradient_error = 0.0f;
    float direction_gradient_error = 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
        const float x0 = dirs[i * 3u + 0];
        const float y0 = dirs[i * 3u + 1];
        const float z0 = dirs[i * 3u + 2];
        const float inv = 1.0f / std::sqrt(x0 * x0 + y0 * y0 + z0 * z0);
        const float x = x0 * inv, y = y0 * inv, z = z0 * inv;
        for (uint32_t c = 0; c < 3u; ++c) {
            const float v = color_grads[i * 3u + c];
            const auto base = i * active_coefficients * 3u;
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + c] - sh_c0 * v));
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + 3u + c] + sh_c1 * y * v));
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + 6u + c] - sh_c1 * z * v));
            coefficient_gradient_error = std::max(coefficient_gradient_error,
                                                  std::abs(actual_coeff_grads.ptr<float>()[base + 9u + c] + sh_c1 * x * v));
        }

        auto reference = [&](float dx, float dy, float dz) {
            const float norm = std::sqrt(dx * dx + dy * dy + dz * dz);
            const float nx = dx / norm, ny = dy / norm, nz = dz / norm;
            float value = 0.0f;
            for (uint32_t c = 0; c < 3u; ++c) {
                value += color_grads[i * 3u + c] * sh_c1 *
                         (-ny * coeff(i, 0u, c) + nz * coeff(i, 1u, c) - nx * coeff(i, 2u, c));
            }
            return value;
        };
        constexpr float eps = 1e-3f;
        const std::array expected_dir_grad{
            (reference(x0 + eps, y0, z0) - reference(x0 - eps, y0, z0)) / (2.0f * eps),
            (reference(x0, y0 + eps, z0) - reference(x0, y0 - eps, z0)) / (2.0f * eps),
            (reference(x0, y0, z0 + eps) - reference(x0, y0, z0 - eps)) / (2.0f * eps)};
        for (uint32_t axis = 0; axis < 3u; ++axis) {
            direction_gradient_error = std::max(direction_gradient_error,
                                                std::abs(actual_dir_grads.ptr<float>()[i * 3u + axis] - expected_dir_grad[axis]));
        }
    }
    EXPECT_LT(coefficient_gradient_error, 1e-6f);
    EXPECT_LT(direction_gradient_error, 2e-3f);
    EXPECT_EQ(active_degree, 1u);
    EXPECT_EQ(layout_degree, 3u);
}

TEST_F(GsplatRasterizerTest, GutDepthModesMatchSingleSplatCpuCompositing) {
    constexpr int width = 32;
    constexpr int height = 32;
    constexpr size_t center = (height / 2) * width + width / 2;
    constexpr float camera_depth = 3.0f;
    auto camera = make_camera(width, height);
    auto splat = make_visible_splat(1);
    splat->means_raw().fill_(0.0f);
    auto background = Tensor::zeros({3u}, Device::CUDA);

    struct ModeCase {
        GsplatRenderMode mode;
        bool returns_rgb;
        bool returns_expected_depth;
    };
    const std::array cases{
        ModeCase{GsplatRenderMode::D, false, false},
        ModeCase{GsplatRenderMode::ED, false, true},
        ModeCase{GsplatRenderMode::RGB_D, true, false},
        ModeCase{GsplatRenderMode::RGB_ED, true, true}};

    for (const auto& mode_case : cases) {
        auto result = gsplat_rasterize_forward(
            camera, *splat, background, 0, 0, 0, 0, 1.0f, false,
            mode_case.mode, /*use_gut=*/true);
        ASSERT_TRUE(result.has_value()) << result.error();
        auto output = std::move(result->first);
        auto context = std::move(result->second);
        const auto alpha = output.alpha.cpu();
        const float opacity = alpha.ptr<float>()[center];
        ASSERT_GT(opacity, 0.1f) << "fixture's center ray must hit the splat";
        ASSERT_TRUE(output.depth.is_valid());
        const auto depth = output.depth.cpu();
        // CPU reference: a single constant-depth splat contributes z * alpha;
        // expected depth divides that accumulated contribution by alpha.
        const float expected = mode_case.returns_expected_depth ? camera_depth : camera_depth * opacity;
        EXPECT_NEAR(depth.ptr<float>()[center], expected, 1e-4f)
            << "render_mode=" << static_cast<int>(mode_case.mode);
        if (mode_case.returns_rgb) {
            ASSERT_TRUE(output.image.is_valid());
            EXPECT_EQ(output.image.shape()[0], 3u);
        }
        release_ctx_arena(context);
    }
}

TEST_F(GsplatRasterizerTest, InferenceWrapper) {
    // Test the convenience wrapper
    EXPECT_NO_THROW({
        auto output = gsplat_rasterize(*camera_, *splat_data_, bg_color_);
        EXPECT_TRUE(output.image.is_valid());
    });
}

TEST_F(GsplatRasterizerTest, GutBlendPeakMatchesCompositedWeightsAcrossTiles) {
    constexpr int tile_width = 32;
    constexpr int height = 48;
    auto camera = make_camera(2 * tile_width, height);
    auto splats = make_visible_splat(3);
    splats->means_raw().copy_(Tensor::from_vector(
        {-0.06f, 0.0f, 0.0f, -0.03f, 0.0f, 0.4f, 0.0f, 0.0f, -8.0f}, {3, 3}, Device::CUDA));
    auto bg = Tensor::zeros({3}, Device::CUDA);
    auto front = make_visible_splat(1);
    front->means_raw().copy_(splats->means_raw().slice(0, 0, 1));
    auto rear = make_visible_splat(1);
    rear->means_raw().copy_(splats->means_raw().slice(0, 1, 2));
    AdamConfig cfg;
    AdamOptimizer optimizer(*splats, cfg);
    optimizer.allocate_gradients(3);

    for (const auto mode : {GsplatRenderMode::RGB, GsplatRenderMode::RGB_D_N}) {
        auto peaks = Tensor::zeros({3}, Device::CUDA);
        std::array<float, 2> expected{};
        for (const int x : {0, tile_width}) {
            const auto isolated_alpha = [&](SplatData& model) {
                auto result = gsplat_rasterize_forward(
                    camera, model, bg, x, 0, tile_width, height, 1.0f, false, mode, true);
                auto& [output, ctx] = result.value();
                auto alpha = output.alpha.cpu().to_vector();
                release_ctx_arena(ctx);
                return alpha;
            };
            const auto front_alpha = isolated_alpha(*front);
            const auto rear_alpha = isolated_alpha(*rear);
            for (size_t i = 0; i < front_alpha.size(); ++i) {
                expected[0] = std::max(expected[0], front_alpha[i]);
                expected[1] = std::max(expected[1], (1.0f - front_alpha[i]) * rear_alpha[i]);
            }
            auto result = gsplat_rasterize_forward(
                camera, *splats, bg, x, 0, tile_width, height, 1.0f, false, mode, true);
            ASSERT_TRUE(result.has_value()) << result.error();
            auto& [output, ctx] = *result;
            auto scratch = begin_gsplat_loss_phase(ctx);
            auto* temporary = scratch(8192);
            ASSERT_NE(temporary, nullptr);
            ASSERT_EQ(cudaMemsetAsync(temporary, 0xff, 8192, ctx.stream), cudaSuccess);
            scratch = {};
            gsplat_rasterize_backward(ctx, Tensor::zeros_like(output.image), Tensor::zeros_like(output.alpha),
                                      *splats, optimizer, {}, {}, {}, {}, {}, 0.0f, {}, peaks);
        }
        ASSERT_GT(expected[0], 0.5f);
        ASSERT_GT(expected[1], 0.01f);
        const auto actual = peaks.cpu().to_vector();
        EXPECT_NEAR(actual[0], expected[0], 1e-5f);
        EXPECT_NEAR(actual[1], expected[1], 1e-5f);
        EXPECT_EQ(actual[2], 0.0f);
    }
}

// The gsplat intersection buffers are grow-only thread-local storage; a second
// same-size forward must not allocate them again.
TEST_F(GsplatRasterizerTest, SteadyStateSecondForwardHasZeroIsectAllocs) {
    // Visible fixture so n_isects > 0 and the isect/sort path runs.
    auto camera = make_camera(64, 64);
    auto splat = make_visible_splat(32);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    auto run_once = [&]() {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
            /*use_gut=*/true);
        ASSERT_TRUE(r.has_value()) << r.error();
        ASSERT_GT(r->second.n_isects, 0)
            << "fixture must produce intersections so the isect path runs";
        release_ctx_arena(r->second);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    // Warmup: arena + TLS image caches + first isect/sort/CUB growth.
    run_once();
    // Second pass at same size — may still finish residual growth; absorb it.
    {
        const auto snap = alloc_counter::snapshot();
        run_once();
        (void)alloc_counter::delta_since(snap);
    }

    // Steady-state third forward: high-water pools must issue 0 driver allocs.
    const auto snap2 = alloc_counter::snapshot();
    run_once();
    const auto delta2 = alloc_counter::delta_since(snap2);
    EXPECT_EQ(delta2, 0u)
        << "steady-state gsplat forward at fixed size must issue 0 real device "
           "allocs (isect_ids, flatten_ids, sort pairs, CUB WS, cum_tiles are "
           "grow-only). Observed delta="
        << delta2;
}

TEST_F(GsplatRasterizerTest, GutModeSteadyStateAllocs) {
    auto camera = make_camera(128, 128);
    auto splat = make_visible_splat(256);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    constexpr int kWarmup = 5;
    constexpr int kIters = 30;

    for (int i = 0; i < kWarmup; ++i) {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(r.has_value()) << r.error();
        release_ctx_arena(r->second);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::uint64_t allocs = 0;
    for (int i = 0; i < kIters; ++i) {
        const auto snap = alloc_counter::snapshot();
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(r.has_value()) << r.error();
        ASSERT_GT(r->second.n_isects, 0);
        release_ctx_arena(r->second);
        allocs += alloc_counter::delta_since(snap);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const double allocs_per = static_cast<double>(allocs) / static_cast<double>(kIters);

    // Steady high-water: average allocs per forward should be ~0.
    EXPECT_LT(allocs_per, 0.5)
        << "gut steady-state should not touch the driver every forward";
}

// gut/gsplat forward+backward with default quant ON + sh_degree>0.
// Forward and backward retain the resident q16 storage.
TEST(GsplatRasterizerQuantTest, GutForwardBackwardWithDefaultQuantAndShDegree) {
    // Default flags: quant ON (no force-off).
    lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(true);

    auto camera = make_camera(64, 64);
    constexpr size_t n = 24;
    constexpr int sh_degree = 3;
    constexpr size_t rest = 15;

    std::vector<float> means(n * 3, 0.0f);
    std::vector<float> rots(n * 4, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        means[i * 3 + 0] = (static_cast<float>(i % 5) * 0.3f) - 0.6f;
        means[i * 3 + 1] = (static_cast<float>(i / 5) * 0.3f) - 0.6f;
        means[i * 3 + 2] = 0.0f;
        rots[i * 4] = 1.0f;
    }
    auto shN = Tensor::full({n, rest, size_t{3}}, 0.05f, Device::CUDA);
    auto splat = SplatData(
        sh_degree,
        Tensor::from_vector(means, {n, size_t{3}}, Device::CUDA),
        Tensor::full({n, size_t{1}, size_t{3}}, 0.5f, Device::CUDA),
        std::move(shN),
        Tensor::full({n, size_t{3}}, -2.0f, Device::CUDA),
        Tensor::from_vector(rots, {n, size_t{4}}, Device::CUDA),
        Tensor::full({n, size_t{1}}, 2.0f, Device::CUDA),
        1.0f);
    ASSERT_TRUE(lfs::training::sh_value::apply_shN_value_quant(splat));
    ASSERT_TRUE(splat.shN_value_quantized());

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = n * 2;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients(n * 2);

    auto bg = Tensor::zeros({3}, Device::CUDA);
    auto result = gsplat_rasterize_forward(
        camera, splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
        /*use_gut=*/true);
    ASSERT_TRUE(result.has_value()) << result.error();
    auto& [output, ctx] = *result;
    ASSERT_TRUE(ctx.shN.is_valid());
    EXPECT_EQ(ctx.shN.dtype(), DataType::Float16);
    EXPECT_EQ(ctx.shN.data_ptr(), splat.shN().data_ptr());

    auto grad_image = Tensor::ones_like(output.image);
    auto grad_alpha = Tensor::zeros_like(output.alpha);
    ASSERT_NO_THROW({
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, splat, opt, Tensor{});
    });
    const auto sh0_grad = opt.get_grad(ParamType::Sh0).cpu();
    float sh0_grad_sum = 0.0f;
    for (size_t i = 0; i < n * 3; ++i)
        sh0_grad_sum += std::abs(sh0_grad.ptr<float>()[i]);
    EXPECT_GT(sh0_grad_sum, 0.0f) << "the SH backward wrote no sh0 gradient";

    // Arena cleanup
    ctx.isect_ids_ptr = nullptr;
    ctx.flatten_ids_ptr = nullptr;
    GlobalArenaManager::instance().get_arena().end_frame(ctx.frame_id, ctx.stream);

    lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt);
}

TEST(GsplatRasterizerQuantTest, RejectsFloat16ShRestWithoutQ16Bounds) {
    auto camera = make_camera(32, 32);
    constexpr size_t n = 4;
    constexpr size_t rest = 3;

    std::vector<float> rotations(n * 4, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        rotations[i * 4] = 1.0f;
    }
    auto splat = SplatData(
        1,
        Tensor::zeros({n, size_t{3}}, Device::CUDA),
        Tensor::full({n, size_t{1}, size_t{3}}, 0.5f, Device::CUDA),
        Tensor::full({n, rest, size_t{3}}, 0.05f, Device::CUDA),
        Tensor::full({n, size_t{3}}, -2.0f, Device::CUDA),
        Tensor::from_vector(rotations, {n, size_t{4}}, Device::CUDA),
        Tensor::full({n, size_t{1}}, 2.0f, Device::CUDA),
        1.0f);
    // Canonical construction currently accepts Float32 only. Convert the valid
    // resident float4 swizzle afterward to model the viewer's IEEE-f16 storage
    // without q16 bounds.
    splat.shN() = splat.shN().to(DataType::Float16);
    ASSERT_EQ(splat.shN().dtype(), DataType::Float16);
    ASSERT_FALSE(splat.shN_value_quantized());

    auto background = Tensor::zeros({3}, Device::CUDA);
    try {
        (void)gsplat_rasterize_forward(
            camera, splat, background, 0, 0, 0, 0, 1.0f, false,
            GsplatRenderMode::RGB, /*use_gut=*/true);
        FAIL() << "gsplat accepted non-q16 Float16 SH-rest";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string_view(error.what()).find("unsupported SH-rest storage"),
                  std::string_view::npos);
    }
}

TEST(GsplatRasterizerEdgeScores, GutFusedScoresRespectEdgeMapAndCameraModel) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    auto run = [](Camera camera, const Tensor& edge_map) {
        auto splat = make_visible_splat(32);
        AdamConfig cfg;
        cfg.lr = 1e-3f;
        cfg.initial_capacity = 64;
        AdamOptimizer optimizer(*splat, cfg);
        optimizer.allocate_gradients(64);
        auto background = Tensor::zeros({3}, Device::CUDA);
        auto scores = Tensor::zeros({32}, Device::CUDA);

        auto result = gsplat_rasterize_forward(
            camera, *splat, background, 0, 0, 0, 0, 1.0f, false,
            GsplatRenderMode::RGB, true);
        EXPECT_TRUE(result.has_value()) << result.error();
        if (!result) {
            return scores.cpu();
        }
        auto output = std::move(result->first);
        auto context = std::move(result->second);
        if (context.n_isects == 0) {
            ADD_FAILURE() << "fixture must produce intersections";
            return scores.cpu();
        }
        auto grad_image = Tensor::ones_like(output.image);
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(
            context, grad_image, grad_alpha, *splat, optimizer, Tensor{}, edge_map, scores);
        return scores.cpu();
    };

    const auto pinhole_ones = run(make_camera(64, 64), Tensor::ones({64, 64}, Device::CUDA));
    bool has_positive = false;
    for (size_t i = 0; i < static_cast<size_t>(pinhole_ones.numel()); ++i) {
        const float value = pinhole_ones.ptr<float>()[i];
        ASSERT_TRUE(std::isfinite(value));
        ASSERT_GE(value, 0.0f);
        has_positive |= value > 0.0f;
    }
    EXPECT_TRUE(has_positive);

    const auto pinhole_zeros = run(make_camera(64, 64), Tensor::zeros({64, 64}, Device::CUDA));
    for (size_t i = 0; i < static_cast<size_t>(pinhole_zeros.numel()); ++i) {
        EXPECT_FLOAT_EQ(pinhole_zeros.ptr<float>()[i], 0.0f);
    }

    const auto fisheye_ones = run(make_fisheye_camera(64, 64), Tensor::ones({64, 64}, Device::CUDA));
    bool fisheye_has_positive = false;
    for (size_t i = 0; i < static_cast<size_t>(fisheye_ones.numel()); ++i) {
        const float value = fisheye_ones.ptr<float>()[i];
        ASSERT_TRUE(std::isfinite(value));
        ASSERT_GE(value, 0.0f);
        fisheye_has_positive |= value > 0.0f;
    }
    EXPECT_TRUE(fisheye_has_positive);
}

TEST(GsplatRasterizerEdgeScores, GutAndFastGsHavePositiveScoreCorrelation) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    constexpr int width = 64;
    constexpr int height = 64;
    constexpr int count = 32;
    auto camera = make_camera(width, height);
    const auto edge_map = Tensor::ones({height, width}, Device::CUDA);

    auto gut_model = make_visible_splat(count);
    AdamConfig gut_config;
    gut_config.lr = 1e-3f;
    gut_config.initial_capacity = 64;
    AdamOptimizer gut_optimizer(*gut_model, gut_config);
    gut_optimizer.allocate_gradients(64);
    auto background = Tensor::zeros({3}, Device::CUDA);
    auto gut_scores = Tensor::zeros({count}, Device::CUDA);
    auto gut_result = gsplat_rasterize_forward(
        camera, *gut_model, background, 0, 0, 0, 0, 1.0f, false,
        GsplatRenderMode::RGB, true);
    ASSERT_TRUE(gut_result.has_value()) << gut_result.error();
    auto gut_output = std::move(gut_result->first);
    auto gut_context = std::move(gut_result->second);
    gsplat_rasterize_backward(
        gut_context, Tensor::ones_like(gut_output.image), Tensor::zeros_like(gut_output.alpha),
        *gut_model, gut_optimizer, Tensor{}, edge_map, gut_scores);

    auto fast_model = make_visible_splat(count);
    AdamOptimizer fast_optimizer(*fast_model, gut_config);
    fast_optimizer.allocate_gradients(64);
    auto fast_result = fast_rasterize_forward(
        camera, *fast_model, background, 0, 0, 0, 0, false);
    ASSERT_TRUE(fast_result.has_value()) << lfs::format_for_developer(fast_result.error());
    auto fast_output = std::move(fast_result->first);
    auto fast_context = std::move(fast_result->second);
    auto fast_scores = Tensor::zeros({count}, Device::CUDA);
    FastGSFusedExtraGradients fused;
    fused.edge_weight_map = edge_map.ptr<float>();
    fused.edge_score_out = fast_scores.ptr<float>();
    fast_rasterize_backward(
        fast_context, Tensor::ones_like(fast_output.image), *fast_model, fast_optimizer,
        Tensor{}, Tensor{}, DensificationType::None, 0, fused);

    const auto gut_cpu = gut_scores.cpu();
    const auto fast_cpu = fast_scores.cpu();
    float gut_mean = 0.0f;
    float fast_mean = 0.0f;
    for (int i = 0; i < count; ++i) {
        gut_mean += gut_cpu.ptr<float>()[i];
        fast_mean += fast_cpu.ptr<float>()[i];
    }
    gut_mean /= static_cast<float>(count);
    fast_mean /= static_cast<float>(count);
    float covariance = 0.0f;
    float gut_variance = 0.0f;
    float fast_variance = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float gut_delta = gut_cpu.ptr<float>()[i] - gut_mean;
        const float fast_delta = fast_cpu.ptr<float>()[i] - fast_mean;
        covariance += gut_delta * fast_delta;
        gut_variance += gut_delta * gut_delta;
        fast_variance += fast_delta * fast_delta;
    }
    ASSERT_GT(gut_variance, 0.0f);
    ASSERT_GT(fast_variance, 0.0f);
    const float correlation = covariance / std::sqrt(gut_variance * fast_variance);
    EXPECT_GT(correlation, 0.75f);
}

TEST(GsplatRasterizerEdgeScores, Float16EdgeWeightMapMatchesFloat32) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    constexpr int width = 64;
    constexpr int height = 64;
    constexpr int count = 32;
    auto camera = make_camera(width, height);

    std::vector<float> edge_h(width * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            edge_h[y * width + x] = 0.25f + 0.03f * static_cast<float>((x * 7 + y * 13) % 41);
        }
    }
    const auto edge_f32 = Tensor::from_vector(edge_h, {static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CUDA);
    const auto edge_f16 = edge_f32.to(DataType::Float16);
    auto background = Tensor::zeros({3}, Device::CUDA);

    auto run_with_map = [&](const Tensor& map) {
        auto model = make_visible_splat(count);
        AdamConfig cfg;
        cfg.lr = 1e-3f;
        cfg.initial_capacity = 64;
        AdamOptimizer optimizer(*model, cfg);
        optimizer.allocate_gradients(64);
        auto scores = Tensor::zeros({count}, Device::CUDA);
        auto fwd = gsplat_rasterize_forward(
            camera, *model, background, 0, 0, 0, 0, 1.0f, false,
            GsplatRenderMode::RGB, true);
        EXPECT_TRUE(fwd.has_value());
        auto output = std::move(fwd->first);
        auto context = std::move(fwd->second);
        gsplat_rasterize_backward(
            context, Tensor::ones_like(output.image), Tensor::zeros_like(output.alpha),
            *model, optimizer, Tensor{}, map, scores);
        return scores.cpu();
    };

    const auto scores_f32 = run_with_map(edge_f32);
    const auto scores_f16 = run_with_map(edge_f16);
    for (int i = 0; i < count; ++i) {
        const float expected = scores_f32.ptr<float>()[i];
        const float tol = std::max(5e-3f, 1e-3f * std::abs(expected));
        EXPECT_NEAR(scores_f16.ptr<float>()[i], expected, tol) << "idx=" << i;
    }
}

namespace {
    // Splats whose scales lie in [e^log_scale, e^(log_scale + 1.53)], in front of make_camera (f = 500, depth 2.7
    // to 3.3), so their screen sigma is about 167 times the scale.
    std::unique_ptr<SplatData> make_mixed_size_splat(int n, float log_scale, float log_scale_span) {
        std::vector<float> means, sh0, scaling, rotation, opacity;
        uint32_t s = 0x5EED3940u;
        auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
        };
        for (int i = 0; i < n; ++i) {
            means.insert(means.end(), {rnd() * 0.5f - 0.25f, rnd() * 0.34f - 0.17f, rnd() * 0.6f - 0.3f});
            sh0.insert(sh0.end(), {rnd() * 0.8f + 0.1f, rnd() * 0.8f + 0.1f, rnd() * 0.8f + 0.1f});
            const float base = log_scale + log_scale_span * rnd();
            scaling.insert(scaling.end(), {base + rnd() * 0.6f, base + rnd() * 0.6f, base + rnd() * 0.6f});
            rotation.insert(rotation.end(), {0.7f + rnd(), rnd() * 0.4f - 0.2f, rnd() * 0.4f - 0.2f, rnd() * 0.4f - 0.2f});
            opacity.push_back(0.5f + rnd() * 2.0f);
        }
        const auto rows = static_cast<size_t>(n);
        return std::make_unique<SplatData>(
            0, Tensor::from_vector(means, {rows, 3}, Device::CUDA), Tensor::from_vector(sh0, {rows, 1, 3}, Device::CUDA),
            Tensor::zeros({rows, 0, 3}, Device::CUDA), Tensor::from_vector(scaling, {rows, 3}, Device::CUDA),
            Tensor::from_vector(rotation, {rows, 4}, Device::CUDA), Tensor::from_vector(opacity, {rows}, Device::CUDA), 1.0f);
    }

    double mean_abs_diff(const Tensor& a, const Tensor& b) {
        const auto ac = a.cpu();
        const auto bc = b.cpu();
        EXPECT_EQ(ac.numel(), bc.numel());
        double sum = 0.0;
        for (size_t i = 0; i < ac.numel(); ++i)
            sum += std::abs(static_cast<double>(ac.ptr<float>()[i]) - bc.ptr<float>()[i]);
        return sum / static_cast<double>(ac.numel());
    }

    double image_sum(const Tensor& image) {
        const auto host = image.cpu();
        double sum = 0.0;
        for (size_t i = 0; i < host.numel(); ++i)
            sum += host.ptr<float>()[i];
        return sum;
    }

    // A single splat; scales and quaternion as given, opacity logit 0.
    SplatData make_single_splat(const std::array<float, 3>& mean, const std::array<float, 3>& log_scales,
                                const std::array<float, 4>& quat) {
        return SplatData(0, Tensor::from_vector({mean[0], mean[1], mean[2]}, {1, 3}, Device::CUDA),
                         Tensor::full({1, 1, 3}, .5f, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
                         Tensor::from_vector({log_scales[0], log_scales[1], log_scales[2]}, {1, 3}, Device::CUDA),
                         Tensor::from_vector({quat[0], quat[1], quat[2], quat[3]}, {1, 4}, Device::CUDA),
                         Tensor::from_vector({0.f}, {1}, Device::CUDA), 1.f);
    }
} // namespace

// GUT with the mip filter against FastGS with the filter, by splat size. The GUT kernel is the 3D Gaussian along
// each pixel ray, FastGS splats the EWA 2D Gaussian, so the two never agree exactly; the filter must bring GUT
// clearly closer to FastGS's filtered image than GUT ignoring the setting, most of all for sub-pixel splats.
TEST_F(GsplatRasterizerTest, GutMipFilterMatchesFastGsMipFilter) {
    auto camera = make_camera(96, 64);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    auto compare = [&](SplatData& model) {
        auto render = [&](const bool gut, const bool mip_filter) {
            auto output = gut ? gsplat_rasterize(camera, model, bg, 1.0f, mip_filter, GsplatRenderMode::RGB, true)
                              : fast_rasterize(camera, model, bg, mip_filter);
            return output.image.clone();
        };
        const auto fast_mip = render(false, true);
        return std::array{mean_abs_diff(render(false, false), render(true, false)),
                          mean_abs_diff(fast_mip, render(true, true)), mean_abs_diff(fast_mip, render(true, false))};
    };
    auto mixed = make_mixed_size_splat(400, -8.0f, 4.0f);
    const auto [plain, filtered, ignored] = compare(*mixed);
    std::cout << "mean |fastgs - gsplat|: plain=" << plain << " mip=" << filtered << " mip ignored=" << ignored << std::endl;
    EXPECT_LE(filtered, plain);
    EXPECT_GT(ignored, 2.0 * filtered);
    for (float log_scale = -8.0f; log_scale < -2.5f; log_scale += 1.0f) {
        auto band = make_mixed_size_splat(400, log_scale, 0.93f);
        const auto [band_plain, band_filtered, band_ignored] = compare(*band);
        const double sigma_px = 500.0 / 3.0 * std::exp(log_scale);
        std::cout << "sigma " << sigma_px << " to " << sigma_px * std::exp(1.53) << " px: plain=" << band_plain
                  << " mip=" << band_filtered << " mip ignored=" << band_ignored << std::endl;
        EXPECT_LE(band_filtered, band_ignored) << "sigma from " << sigma_px << " px";
        if (sigma_px * std::exp(1.53) < 2.0)
            EXPECT_LE(2.0 * band_filtered, band_ignored) << "sigma from " << sigma_px << " px";
    }
}

// What the filter is for: a sub-pixel splat moved across a pixel. Without the filter the pixel grid samples its
// narrow kernel and the rendered sum swings with the offset; with it the swing shrinks to that of FastGS's filter
// (a sampled Gaussian of variance v swings about 4 exp(-2 pi^2 v), 6 % at v = 0.35^2 + 0.1 px^2) and the sums match.
TEST_F(GsplatRasterizerTest, GutMipFilterKeepsSubPixelSplatSumAcrossOffsets) {
    auto camera = make_camera(16, 16); // f = 500, principal point (8, 8), splat depth 3
    auto bg = Tensor::zeros({3}, Device::CUDA);
    const float log_scale = std::log(0.35f * 3.f / 500.f); // sigma 0.35 px
    std::vector<double> plain, filtered, fast;
    for (int k = 0; k < 8; ++k) {
        const float offset_px = 0.125f * static_cast<float>(k);
        auto splat = make_single_splat({offset_px * 3.f / 500.f, 0.25f * 3.f / 500.f, 0.f},
                                       {log_scale, log_scale, log_scale}, {1.f, 0.f, 0.f, 0.f});
        plain.push_back(image_sum(gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB, true).image));
        filtered.push_back(image_sum(gsplat_rasterize(camera, splat, bg, 1.f, true, GsplatRenderMode::RGB, true).image));
        fast.push_back(image_sum(fast_rasterize(camera, splat, bg, true).image));
    }
    auto swing = [](const std::vector<double>& v) {
        const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
        return (*hi - *lo) / *hi;
    };
    std::cout << "sum swing over offsets: plain=" << swing(plain) << " mip=" << swing(filtered)
              << " fastgs mip=" << swing(fast) << std::endl;
    EXPECT_GT(swing(plain), 0.1);
    EXPECT_LT(swing(filtered), 0.08);
    EXPECT_LT(4.0 * swing(filtered), swing(plain));
    for (size_t k = 0; k < fast.size(); ++k)
        EXPECT_NEAR(filtered[k] / fast[k], 1.0, 0.02) << "offset " << 0.125 * static_cast<double>(k) << " px";
}

// Gradients with the filter on against central differences of the rendered, weighted image. The backward holds the
// per-camera world variance sigma2 and the opacity compensation c constant, so the comparison removes what flows
// through them: numeric = FD(loss) - dL/dc * FD(c) - dL/dsigma2 * FD(sigma2). dL/dc follows from the opacity
// (the loss sees c only through sigmoid(o) * c), and dL/dsigma2 from the scales (it adds to every squared scale):
// dL/dsigma2 = sum_i (FD_i(loss) - dL/dc * FD_i(c)) / (2 s_i^2) over the log scales i.
TEST_F(GsplatRasterizerTest, GutMipFilterGradientsMatchFiniteDifferences) {
    constexpr size_t w = 64, h = 64;
    auto camera = make_camera(w, h); // f = 500
    const std::array<float, 3> log_scales = {-5.5f, -6.2f, -4.8f};
    auto splat = make_single_splat({.02f, -.015f, .3f}, log_scales, {1.f, .08f, -.05f, .3f});
    auto bg = Tensor::zeros({3}, Device::CUDA);

    // Pixels near the 1/255 alpha cut get no weight: a step of the mean moves the cut across pixels, and the steps
    // in the rendered sum would swamp the central differences. Weighted pixels keep alpha above 8/255.
    const auto alpha0 = gsplat_rasterize(camera, splat, bg, 1.f, true, GsplatRenderMode::RGB, true).alpha.cpu();
    std::vector<float> weights(3 * w * h);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = alpha0.ptr<float>()[i % (w * h)] > 8.f / 255.f
                         ? std::sin(0.37f * static_cast<float>(i % w) + 0.23f * static_cast<float>(i / w % h) +
                                    static_cast<float>(i / (w * h)))
                         : 0.f;
    const auto grad_image = Tensor::from_vector(weights, {3, h, w}, Device::CUDA);
    auto objective = [&]() {
        const auto image = gsplat_rasterize(camera, splat, bg, 1.f, true, GsplatRenderMode::RGB, true).image.cpu();
        double sum = 0.0;
        for (size_t i = 0; i < weights.size(); ++i)
            sum += static_cast<double>(weights[i]) * image.ptr<float>()[i];
        return sum;
    };
    auto mip_terms = [&]() {
        auto result = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, true, GsplatRenderMode::RGB, true);
        EXPECT_TRUE(result.has_value());
        std::array<float, 2> values{};
        EXPECT_NE(result->second.dilations_ptr, nullptr);
        EXPECT_EQ(cudaMemcpy(&values[0], result->second.compensations_ptr, sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpy(&values[1], result->second.dilations_ptr, sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        release_ctx_arena(result->second);
        return values;
    };
    auto central_difference = [&](Tensor& param, const size_t j, auto&& f, const float eps = 1e-3f) {
        const float original = param.cpu().ptr<float>()[j];
        float v = original + eps;
        EXPECT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        const double plus = f();
        v = original - eps;
        EXPECT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        const double minus = f();
        EXPECT_EQ(cudaMemcpy(param.ptr<float>() + j, &original, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        return (plus - minus) / (2.0 * eps);
    };
    auto compensation = [&]() { return static_cast<double>(mip_terms()[0]); };
    auto sigma2 = [&]() { return static_cast<double>(mip_terms()[1]); };
    const double compensation0 = compensation();
    // Near the optical axis sigma2 is 0.1 px^2 at depth 3.3 and f = 500 (forward differences: 0.5 % slack).
    const double expected_sigma2 = 0.1 * (3.3 / 500.0) * (3.3 / 500.0);
    EXPECT_NEAR(sigma2(), expected_sigma2, 5e-3 * expected_sigma2);
    EXPECT_LT(compensation0, 0.99);

    AdamConfig cfg;
    cfg.initial_capacity = 1;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients(1);
    auto result = gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, true, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(result.has_value()) << result.error();
    gsplat_rasterize_backward(result->second, grad_image, Tensor::zeros_like(result->first.alpha), splat, opt);

    const double numeric_opacity = central_difference(splat.opacity_raw(), 0, objective);
    std::cout << "opacity: analytic " << opt.get_grad(ParamType::Opacity).cpu().ptr<float>()[0] << ", numeric "
              << numeric_opacity << "; sigma2 " << sigma2() << " (expected " << expected_sigma2 << "), c " << compensation0
              << std::endl;
    EXPECT_NEAR(opt.get_grad(ParamType::Opacity).cpu().ptr<float>()[0], numeric_opacity, 1e-3 * std::abs(numeric_opacity));
    const double dloss_dcompensation = 2.0 * numeric_opacity / compensation0; // sigmoid(0) / sigmoid'(0) = 2
    double dloss_dsigma2 = 0.0;
    std::array<double, 3> scale_numeric{};
    for (size_t j = 0; j < 3; ++j) {
        scale_numeric[j] = central_difference(splat.scaling_raw(), j, objective) -
                           dloss_dcompensation * central_difference(splat.scaling_raw(), j, compensation);
        dloss_dsigma2 += scale_numeric[j] / (2.0 * std::exp(2.0 * log_scales[j]));
    }
    auto check = [&](ParamType type, const size_t j, const double numeric, const char* name) {
        const float analytic = opt.get_grad(type).cpu().ptr<float>()[j];
        std::cout << name << " " << j << ": analytic " << analytic << ", numeric " << numeric << std::endl;
        // The floor is float noise: the ray distance cancels |o - mu| / s ~ 800 down to a few units.
        EXPECT_NEAR(analytic, numeric, 5e-3 + .05 * std::abs(numeric)) << name << " component " << j;
    };
    for (size_t j = 0; j < 3; ++j)
        check(ParamType::Scaling, j, scale_numeric[j], "log scale");
    for (size_t j = 0; j < 4; ++j)
        check(ParamType::Rotation, j,
              central_difference(splat.rotation_raw(), j, objective) -
                  dloss_dcompensation * central_difference(splat.rotation_raw(), j, compensation),
              "rotation");
    constexpr float mean_step = 2.5e-4f; // 0.04 px: the filtered splat is only 0.4 px wide along its thinnest axis
    for (size_t j = 0; j < 3; ++j)
        check(ParamType::Means, j,
              central_difference(splat.means(), j, objective, mean_step) -
                  dloss_dcompensation * central_difference(splat.means(), j, compensation, mean_step) -
                  dloss_dsigma2 * central_difference(splat.means(), j, sigma2, mean_step),
              "mean");
}

// These count checks do not allocate tensors or call CUDA.
TEST(GsplatIntersectionCount, AcceptsNonnegativeAggregateCounts) {
    for (const int64_t count : {int64_t{0}, int64_t{1}, gsplat_lfs::kMaxIntersectionCount,
                                gsplat_lfs::kMaxIntersectionCount + 1, int64_t{2241098778},
                                std::numeric_limits<int64_t>::max()}) {
        EXPECT_TRUE(gsplat_lfs::validate_intersection_count(count)) << count;
    }
}

TEST(GsplatIntersectionCount, RejectsNegativeCount) {
    for (const int64_t count : {int64_t{-1}, std::numeric_limits<int64_t>::min()}) {
        const auto status = gsplat_lfs::validate_intersection_count(count);
        ASSERT_FALSE(status);
        EXPECT_EQ(status.error().code(), lfs::ErrorCode::Internal);
    }
}

TEST(GsplatIntersectionCount, RoundedCapacityCannotOverflowSignedSortCount) {
    const size_t limit = static_cast<size_t>(gsplat_lfs::kMaxIntersectionCount);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(0, limit), 0u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(1024, limit), 1024u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit, limit), limit);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 1, limit), limit);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 65536, limit), limit);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 65536, 1024), 1024u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(512, 1024), 512u);
    EXPECT_EQ(gsplat_lfs::intersection_sort_capacity(limit + 65536, limit + 65536), limit);
}

TEST(GsplatRasterizerTestPositive, AggregateIntersectionsRenderOnColdAndWarmCache) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }
    struct CacheCleanup {
        ~CacheCleanup() { (void)gsplat_lfs::release_intersect_thread_local_cache(); }
    } cleanup;

    // Preserve #2185's 32769-splat / 256x256-tile fixture and exact pair count.
    // Project coincident splats across the full grid, then exercise the production
    // partitioner and renderer. 64 copies already saturate every pixel, providing
    // an independent unbatched reference for the large frame.
    constexpr uint32_t n = 32769;
    constexpr uint32_t tiles = 256;
    constexpr int64_t count = int64_t{n} * tiles * tiles;
    static_assert(count == 2147549184LL);
    auto make_model = [](size_t size) {
        auto rotations = Tensor::zeros({size, 4}, Device::CPU);
        for (size_t i = 0; i < size; ++i)
            rotations.ptr<float>()[4 * i] = 1.f;
        return SplatData(0, Tensor::zeros({size, 3}, Device::CUDA),
                         Tensor::full({size, 1, 3}, 0.5f, Device::CUDA),
                         Tensor::zeros({size, 0, 3}, Device::CUDA),
                         Tensor::zeros({size, 3}, Device::CUDA),
                         rotations.to(Device::CUDA), Tensor::full({size}, 2.f, Device::CUDA), 1.f);
    };
    auto model = make_model(n);
    auto reference_model = make_model(64);
    auto R = Tensor::eye(3, Device::CUDA);
    auto T = Tensor::from_vector({0.f, 0.f, 3.f}, {3}, Device::CUDA);
    Camera camera(R, T, 5000.f, 5000.f, 2048.f, 2048.f, Tensor(), Tensor(),
                  lfs::core::CameraModelType::PINHOLE, "aggregate_2185", "",
                  std::filesystem::path{}, 4096, 4096, 0);
    auto background = Tensor::full({3}, 0.25f, Device::CUDA);
    auto render = [&](SplatData& splats) {
        return gsplat_rasterize_forward(camera, splats, background,
                                        0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    };
    auto reference = render(reference_model);
    ASSERT_TRUE(reference.has_value()) << reference.error();
    ASSERT_TRUE(reference->second.batches.empty());
    auto reference_image = reference->first.image.clone();
    auto reference_alpha = reference->first.alpha.clone();
    auto reference_image_cpu = reference_image.cpu();
    auto reference_alpha_cpu = reference_alpha.cpu();
    bool saturated_reference = true;
    for (size_t i = 0; i < reference_alpha_cpu.numel(); ++i) {
        const float alpha = reference_alpha_cpu.ptr<float>()[i];
        saturated_reference = saturated_reference && std::isfinite(alpha) && alpha > 0.999f && alpha < 1.f;
    }
    ASSERT_TRUE(saturated_reference);
    release_ctx_arena(reference->second);
    reference = {};

    for (const bool warm : {false, true}) {
        SCOPED_TRACE(warm ? "warm cache" : "cold cache");
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        if (warm) {
            auto seed = render(reference_model);
            ASSERT_TRUE(seed.has_value()) << seed.error();
            ASSERT_TRUE(seed->second.batches.empty());
            release_ctx_arena(seed->second);
        }
        auto result = render(model);
        ASSERT_TRUE(result.has_value()) << result.error();
        EXPECT_EQ(result->second.n_isects, count);
        ASSERT_GT(result->second.batches.size(), 1u);
        int64_t sum = 0;
        uint32_t next_tile = 0;
        for (const auto& batch : result->second.batches) {
            EXPECT_EQ(batch.tiles.begin, next_tile);
            EXPECT_GT(batch.tiles.end, batch.tiles.begin);
            EXPECT_EQ(batch.count, int64_t{n} * (batch.tiles.end - batch.tiles.begin));
            EXPECT_LE(batch.count, gsplat_lfs::kMaxIntersectionCount);
            sum += batch.count;
            next_tile = batch.tiles.end;
        }
        EXPECT_EQ(sum, count);
        EXPECT_EQ(next_tile, tiles * tiles);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto image_cpu = result->first.image.cpu();
        auto alpha_cpu = result->first.alpha.cpu();
        EXPECT_EQ(std::memcmp(reference_image_cpu.ptr<float>(), image_cpu.ptr<float>(),
                              image_cpu.numel() * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(reference_alpha_cpu.ptr<float>(), alpha_cpu.ptr<float>(),
                              alpha_cpu.numel() * sizeof(float)),
                  0);
        std::cout << "#2185 " << (warm ? "warm" : "cold") << " pairs=" << sum
                  << " batches=" << result->second.batches.size()
                  << " RGB/alpha match unbatched reference" << std::endl;
        release_ctx_arena(result->second);
    }
}

TEST(GsplatRasterizerErrors, GutArenaExhaustionPreservesTypedResourceError) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    lfs::core::RasterizerMemoryArena::Config config;
    config.virtual_size = 64ULL << 20;
    config.max_physical = 4ULL << 10;
    config.granularity = 4ULL << 10;
    config.enable_vmm = false;
    auto& manager = lfs::core::GlobalArenaManager::instance();
    manager.reconfigure_for_testing(config);

    auto camera = make_camera(64, 64);
    auto splat = make_visible_splat(32);
    auto background = Tensor::zeros({3}, Device::CUDA);
    bool caught_typed_resource_error = false;
    try {
        (void)gsplat_rasterize_forward(
            camera, *splat, background, 0, 0, 0, 0, 1.0f, false,
            GsplatRenderMode::RGB, true);
    } catch (const lfs::Exception& exception) {
        caught_typed_resource_error =
            exception.error().code() == lfs::ErrorCode::ResourceExhausted &&
            exception.error().detail().find("gsplat forward arena allocation failed") !=
                std::string::npos;
    }
    manager.reset();
    EXPECT_TRUE(caught_typed_resource_error);
}

TEST_F(GsplatRasterizerTest, ForwardWritesChwAndBackwardIsStable) {
    auto camera = make_camera(32, 32);
    auto splat = make_visible_splat(16);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = 32;
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(32);

    auto run_once = [&]() {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
            /*use_gut=*/true);
        EXPECT_TRUE(r.has_value()) << r.error();
        auto output = std::move(r->first);
        auto ctx = std::move(r->second);
        EXPECT_TRUE(output.image.is_valid());
        EXPECT_EQ(output.image.ndim(), 3);
        EXPECT_EQ(output.image.shape()[0], 3u);
        auto grad_image = Tensor::ones_like(output.image);
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, *splat, opt, Tensor{});
        return output.image.clone();
    };

    auto image0 = run_once();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto means_g = opt.get_grad(ParamType::Means).clone().cpu();
    auto scale_g = opt.get_grad(ParamType::Scaling).clone().cpu();
    auto quat_g = opt.get_grad(ParamType::Rotation).clone().cpu();
    auto opa_g = opt.get_grad(ParamType::Opacity).clone().cpu();
    float max_abs = 0.0f;
    auto bump = [&](const Tensor& t) {
        const auto* p = t.ptr<float>();
        for (size_t i = 0; i < static_cast<size_t>(t.numel()); ++i) {
            max_abs = std::max(max_abs, std::abs(p[i]));
            EXPECT_TRUE(std::isfinite(p[i]));
        }
    };
    bump(means_g);
    bump(scale_g);
    bump(quat_g);
    bump(opa_g);
    EXPECT_GT(max_abs, 0.0f);

    opt.zero_grad(1);
    auto image1 = run_once();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto means_g2 = opt.get_grad(ParamType::Means).cpu();
    const auto* a = means_g.ptr<float>();
    const auto* b = means_g2.ptr<float>();
    float max_rel = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(means_g.numel()); ++i) {
        const float denom = std::max(max_abs, 1e-8f);
        max_rel = std::max(max_rel, std::abs(a[i] - b[i]) / denom);
    }
    EXPECT_LT(max_rel, 1e-5f);

    auto img0 = image0.cpu();
    auto img1 = image1.cpu();
    ASSERT_EQ(img0.numel(), img1.numel());
    const auto* p0 = img0.ptr<float>();
    const auto* p1 = img1.ptr<float>();
    for (size_t i = 0; i < static_cast<size_t>(img0.numel()); ++i) {
        EXPECT_EQ(p0[i], p1[i]);
        EXPECT_TRUE(std::isfinite(p0[i]));
    }
}

void run_gut_from_world_parity(Camera& camera, const char* dump_env, const char* ref_env, const bool mip_filter = false) {
    constexpr int kN = 50000;
    auto splat = make_parity_splat(kN, 0xC0FFEE01u);
    splat->_max_screen_share = Tensor::zeros({static_cast<size_t>(kN)}, Device::CUDA);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    bg.fill_(0.25f);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = static_cast<size_t>(kN);
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(static_cast<size_t>(kN));

    Tensor image0, image1, alpha0, alpha1;
    auto run_once = [&](Tensor& image_out, Tensor& alpha_out) {
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, mip_filter, GsplatRenderMode::RGB,
            /*use_gut=*/true);
        ASSERT_TRUE(r.has_value()) << r.error();
        auto output = std::move(r->first);
        auto ctx = std::move(r->second);
        ASSERT_GT(ctx.n_isects, 0);
        std::cout << "pairs=" << ctx.n_isects << " batches=" << std::max(size_t{1}, ctx.batches.size()) << std::endl;
        if (std::getenv("LFS_GSPLAT_PAIR_BUDGET"))
            EXPECT_GT(ctx.batches.size(), 1u);
        auto grad_image = Tensor::ones_like(output.image);
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, *splat, opt, Tensor{});
        EXPECT_EQ(splat->_max_screen_share.max().item<float>(), 0.f);
        image_out = output.image.clone();
        alpha_out = output.alpha.clone();
        ctx.isect_ids_ptr = nullptr;
        ctx.flatten_ids_ptr = nullptr;
    };

    run_once(image0, alpha0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto means_g = opt.get_grad(ParamType::Means).clone();
    auto scale_g = opt.get_grad(ParamType::Scaling).clone();
    auto quat_g = opt.get_grad(ParamType::Rotation).clone();
    auto opa_g = opt.get_grad(ParamType::Opacity).clone();
    auto color_g = opt.get_grad(ParamType::Sh0).clone();

    opt.zero_grad(1);
    run_once(image1, alpha1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(max_abs_diff_tensors(image0, image1), 0.0f);
    EXPECT_EQ(max_abs_diff_tensors(alpha0, alpha1), 0.0f);
    EXPECT_LT(max_rel_diff_tensors(means_g, opt.get_grad(ParamType::Means)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(scale_g, opt.get_grad(ParamType::Scaling)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(quat_g, opt.get_grad(ParamType::Rotation)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(opa_g, opt.get_grad(ParamType::Opacity)), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(color_g, opt.get_grad(ParamType::Sh0)), 1e-4f);

    if (const char* dump_dir = std::getenv(dump_env)) {
        std::filesystem::create_directories(dump_dir);
        write_float_bin(std::filesystem::path(dump_dir) / "v_means.bin", means_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_scales.bin", scale_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_quats.bin", quat_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_opacities.bin", opa_g);
        write_float_bin(std::filesystem::path(dump_dir) / "v_colors.bin", color_g);
        write_float_bin(std::filesystem::path(dump_dir) / "render.bin", image0);
        write_float_bin(std::filesystem::path(dump_dir) / "alpha.bin", alpha0);
        std::cout << dump_env << " wrote tensors to " << dump_dir << std::endl;
    }
    if (const char* ref_dir = std::getenv(ref_env)) {
        const auto rel_means = max_rel_diff(means_g, read_float_bin(std::filesystem::path(ref_dir) / "v_means.bin"));
        const auto rel_scales = max_rel_diff(scale_g, read_float_bin(std::filesystem::path(ref_dir) / "v_scales.bin"));
        const auto rel_quats = max_rel_diff(quat_g, read_float_bin(std::filesystem::path(ref_dir) / "v_quats.bin"));
        const auto rel_opa = max_rel_diff(opa_g, read_float_bin(std::filesystem::path(ref_dir) / "v_opacities.bin"));
        const auto rel_color = max_rel_diff(color_g, read_float_bin(std::filesystem::path(ref_dir) / "v_colors.bin"));
        auto alpha_ref = read_float_bin(std::filesystem::path(ref_dir) / "alpha.bin");
        auto alpha_cpu = alpha0.cpu();
        ASSERT_EQ(alpha_ref.size(), alpha_cpu.numel());
        EXPECT_EQ(std::memcmp(alpha_ref.data(), alpha_cpu.ptr<float>(), alpha_ref.size() * sizeof(float)), 0);
        auto render_ref = read_float_bin(std::filesystem::path(ref_dir) / "render.bin");
        auto render_cpu = image0.cpu();
        float render_max_abs = 0.0f;
        const auto nimg = static_cast<size_t>(render_cpu.numel());
        ASSERT_EQ(nimg, render_ref.size());
        const float* pi = render_cpu.ptr<float>();
        bool render_bit_identical = true;
        for (size_t i = 0; i < nimg; ++i) {
            render_max_abs = std::max(render_max_abs, std::abs(pi[i] - render_ref[i]));
            render_bit_identical = render_bit_identical && (pi[i] == render_ref[i]);
        }
        std::cout << ref_env << " max|a-b|/max|a| means=" << rel_means
                  << " scales=" << rel_scales << " quats=" << rel_quats
                  << " opacities=" << rel_opa << " colors=" << rel_color
                  << " render_max_abs=" << render_max_abs
                  << " render_bit_identical=" << (render_bit_identical ? "yes" : "no")
                  << std::endl;
        EXPECT_LT(rel_means, 1e-4f);
        EXPECT_LT(rel_scales, 1e-4f);
        EXPECT_LT(rel_quats, 1e-4f);
        EXPECT_LT(rel_opa, 1e-4f);
        EXPECT_LT(rel_color, 1e-4f);
        EXPECT_EQ(render_max_abs, 0.f);
        EXPECT_EQ(std::memcmp(render_ref.data(), pi, nimg * sizeof(float)), 0);
        EXPECT_TRUE(render_bit_identical);
    }
}

TEST_F(GsplatRasterizerTest, GutFromWorldGradParity) {
    constexpr int kW = 96;
    constexpr int kH = 64;
    auto camera = make_camera(kW, kH);
    run_gut_from_world_parity(camera, "GUT_GRAD_DUMP", "GUT_GRAD_REF");
}

TEST_F(GsplatRasterizerTest, GutFromWorldFisheyeGradParity) {
    constexpr int kW = 96;
    constexpr int kH = 64;
    auto camera = make_fisheye_camera(kW, kH);
    run_gut_from_world_parity(camera, "GUT_FISHEYE_GRAD_DUMP", "GUT_FISHEYE_GRAD_REF");
}

TEST_F(GsplatRasterizerTest, GutFromWorldMipFilterGradParity) {
    auto camera = make_camera(96, 64);
    run_gut_from_world_parity(camera, "GUT_MIP_GRAD_DUMP", "GUT_MIP_GRAD_REF", true);
}

TEST_F(GsplatRasterizerTest, GutFromWorldFisheyeMipFilterGradParity) {
    auto camera = make_fisheye_camera(96, 64);
    run_gut_from_world_parity(camera, "GUT_FISHEYE_MIP_GRAD_DUMP", "GUT_FISHEYE_MIP_GRAD_REF", true);
}

namespace {
    // A rolling shutter moves the ray origin from one readout line to the next, along
    // rows or along columns.
    void run_rolling_shutter_parity(const bool readout_rows, const char* dump_env, const char* ref_env) {
        constexpr int kW = 96;
        constexpr int kH = 64;
        auto camera = make_fisheye_camera(kW, kH);
        lfs::core::RollingShutterMotion motion;
        motion.readout_rows = readout_rows;
        motion.rotation = {0.02f, -0.03f, 0.01f};
        motion.displacement = {0.08f, -0.05f, 0.04f};
        camera.set_rolling_shutter(motion);
        run_gut_from_world_parity(camera, dump_env, ref_env);
    }
} // namespace

TEST_F(GsplatRasterizerTest, GutFromWorldRollingRowsGradParity) {
    run_rolling_shutter_parity(true, "GUT_ROLLING_ROWS_GRAD_DUMP", "GUT_ROLLING_ROWS_GRAD_REF");
}

TEST_F(GsplatRasterizerTest, GutFromWorldRollingColumnsGradParity) {
    run_rolling_shutter_parity(false, "GUT_ROLLING_COLUMNS_GRAD_DUMP", "GUT_ROLLING_COLUMNS_GRAD_REF");
}

namespace {
    Camera make_extra_parity_camera(lfs::core::CameraModelType model, int w = 96, int h = 64) {
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::from_vector({0.f, 0.f, 3.f}, {3}, Device::CUDA);
        Tensor radial, tangential;
        if (model == lfs::core::CameraModelType::PINHOLE) {
            radial = Tensor::from_vector(
                {0.03f, -0.01f, 0.002f, 0.004f, -0.001f, 0.0002f},
                {6}, Device::CPU);
            tangential = Tensor::from_vector({0.001f, -0.002f}, {2}, Device::CPU);
        } else if (model == lfs::core::CameraModelType::THIN_PRISM_FISHEYE) {
            radial = Tensor::from_vector({0.035f, 0.007f, 0.0006f, -0.0003f}, {4}, Device::CPU);
            tangential = Tensor::from_vector({0.001f, -0.002f, 0.0003f, -0.0004f}, {4}, Device::CPU);
        }
        return Camera(R, T, 40.f, 40.f, w * 0.5f, h * 0.5f,
                      radial, tangential, model, "parity", "", std::filesystem::path{}, w, h, 0);
    }
} // namespace

TEST_F(GsplatRasterizerTest, GutFromWorldDistortedGradParity) {
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::PINHOLE);
    run_gut_from_world_parity(camera, "GUT_DISTORTED_GRAD_DUMP", "GUT_DISTORTED_GRAD_REF");
}
TEST_F(GsplatRasterizerTest, GutFromWorldEquirectangularGradParity) {
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::EQUIRECTANGULAR);
    run_gut_from_world_parity(camera, "GUT_EQUIRECTANGULAR_GRAD_DUMP", "GUT_EQUIRECTANGULAR_GRAD_REF");
}
TEST_F(GsplatRasterizerTest, GutFromWorldThinPrismGradParity) {
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::THIN_PRISM_FISHEYE);
    run_gut_from_world_parity(camera, "GUT_THIN_PRISM_GRAD_DUMP", "GUT_THIN_PRISM_GRAD_REF");
}

// Pixel weights cull the sub-tiles with no weighted pixel within one sub-tile: those stay
// background, the rest render bit-identically, and gradients through the weights match.
TEST_F(GsplatRasterizerTest, GutPixelWeightsCullFarSubTilesOnly) {
    constexpr int kW = 96;
    constexpr int kH = 64;
    constexpr int kKeptColumns = 40;
    auto camera = make_camera(kW, kH);
    constexpr int kN = 50000;
    auto splat = make_parity_splat(kN, 0xC0FFEE02u);
    splat->_max_screen_share = Tensor::zeros({static_cast<size_t>(kN)}, Device::CUDA);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    bg.fill_(0.25f);

    auto weights_cpu = Tensor::zeros({static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CPU);
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kKeptColumns; ++x)
            weights_cpu.ptr<float>()[y * kW + x] = 1.0f;
    const auto weights = weights_cpu.cuda();

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = static_cast<size_t>(kN);
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(static_cast<size_t>(kN));

    struct Run {
        Tensor image, alpha, means_g, opa_g, color_g;
        int64_t pairs = 0;
    };
    auto run = [&](const Tensor& pixel_weights) {
        Run out;
        opt.zero_grad(1);
        auto r = gsplat_rasterize_forward(
            camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB,
            /*use_gut=*/true, Tensor{}, pixel_weights);
        EXPECT_TRUE(r.has_value()) << r.error();
        auto output = std::move(r->first);
        auto ctx = std::move(r->second);
        out.pairs = ctx.n_isects;
        auto grad_image = weights.unsqueeze(0).expand({3, kH, kW}).contiguous();
        auto grad_alpha = Tensor::zeros_like(output.alpha);
        gsplat_rasterize_backward(ctx, grad_image, grad_alpha, *splat, opt, Tensor{});
        out.image = output.image.clone().cpu();
        out.alpha = output.alpha.clone().cpu();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        out.means_g = opt.get_grad(ParamType::Means).clone();
        out.opa_g = opt.get_grad(ParamType::Opacity).clone();
        out.color_g = opt.get_grad(ParamType::Sh0).clone();
        return out;
    };

    const Run full = run(Tensor{});
    const Run culled = run(weights);
    EXPECT_LT(culled.pairs, full.pairs);

    // Sub-tiles starting at x >= 48 have no weighted pixel within 8 px.
    constexpr int kFirstCulledColumn = 48;
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t i = (static_cast<size_t>(c) * kH + y) * kW + x;
                if (x < kFirstCulledColumn)
                    ASSERT_EQ(culled.image.ptr<float>()[i], full.image.ptr<float>()[i]) << x << "," << y;
                else
                    ASSERT_EQ(culled.image.ptr<float>()[i], 0.25f) << x << "," << y;
            }
        }
    }
    for (int y = 0; y < kH; ++y) {
        for (int x = kFirstCulledColumn; x < kW; ++x)
            ASSERT_EQ(culled.alpha.ptr<float>()[y * kW + x], 0.0f);
    }
    EXPECT_LT(max_rel_diff_tensors(culled.means_g, full.means_g), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(culled.opa_g, full.opa_g), 1e-4f);
    EXPECT_LT(max_rel_diff_tensors(culled.color_g, full.color_g), 1e-4f);
}

// Geometry render modes with image, alpha, depth and normal gradients all nonzero.
// GUT_GEOMETRY_GRAD_DUMP=<dir> writes the gradients; GUT_GEOMETRY_GRAD_REF=<dir> compares against them.
void run_gut_geometry_parity(Camera& camera, const GsplatRenderMode mode, const std::string& tag) {
    constexpr int kN = 50000;
    auto splat = make_parity_splat(kN, 0xC0FFEE02u);
    splat->_max_screen_share = Tensor::zeros({static_cast<size_t>(kN)}, Device::CUDA);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    bg.fill_(0.25f);
    const size_t w = static_cast<size_t>(camera.image_width());
    const size_t h = static_cast<size_t>(camera.image_height());

    auto pattern = [](const size_t n, const float freq, const float amp) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = amp * std::sin(freq * static_cast<float>(i) + 0.3f);
        return v;
    };
    const bool normals = mode == GsplatRenderMode::RGB_D_N;
    auto grad_image = Tensor::from_vector(pattern(3 * w * h, 0.37f, 1e-2f), {3, h, w}, Device::CUDA);
    auto grad_alpha = Tensor::from_vector(pattern(w * h, 0.11f, 5e-3f), {1, h, w}, Device::CUDA);
    auto grad_depth = Tensor::from_vector(pattern(w * h, 0.23f, 4e-3f), {h, w}, Device::CUDA);
    auto grad_normal = normals ? Tensor::from_vector(pattern(3 * w * h, 0.17f, 3e-3f), {3, h, w}, Device::CUDA)
                               : Tensor{};

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.initial_capacity = static_cast<size_t>(kN);
    AdamOptimizer opt(*splat, cfg);
    opt.allocate_gradients(static_cast<size_t>(kN));

    auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, mode, true);
    ASSERT_TRUE(r.has_value()) << r.error();
    ASSERT_GT(r->second.n_isects, 0);
    gsplat_rasterize_backward(r->second, grad_image, grad_alpha, *splat, opt, {}, {}, {},
                              grad_depth, grad_normal, 0.f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::pair<const char*, ParamType> params[] = {
        {"v_means.bin", ParamType::Means},
        {"v_scales.bin", ParamType::Scaling},
        {"v_quats.bin", ParamType::Rotation},
        {"v_opacities.bin", ParamType::Opacity},
        {"v_colors.bin", ParamType::Sh0}};
    if (const char* dump_dir = std::getenv("GUT_GEOMETRY_GRAD_DUMP")) {
        const auto dir = std::filesystem::path(dump_dir) / tag;
        std::filesystem::create_directories(dir);
        for (const auto& [file, type] : params)
            write_float_bin(dir / file, opt.get_grad(type));
    }
    if (const char* ref_dir = std::getenv("GUT_GEOMETRY_GRAD_REF")) {
        const auto dir = std::filesystem::path(ref_dir) / tag;
        for (const auto& [file, type] : params) {
            const float rel = max_rel_diff(opt.get_grad(type), read_float_bin(dir / file));
            std::cout << tag << " " << file << " max|a-b|/max|a| = " << rel << std::endl;
            EXPECT_LT(rel, 1e-4f) << tag << " " << file;
        }
    }
}

TEST_F(GsplatRasterizerTest, GutGeometryGradParity) {
    auto pinhole = make_camera(96, 64);
    auto fisheye = make_fisheye_camera(96, 64);
    run_gut_geometry_parity(pinhole, GsplatRenderMode::RGB_D, "pinhole_rgbd");
    run_gut_geometry_parity(pinhole, GsplatRenderMode::RGB_D_N, "pinhole_rgbdn");
    run_gut_geometry_parity(fisheye, GsplatRenderMode::RGB_D, "fisheye_rgbd");
    run_gut_geometry_parity(fisheye, GsplatRenderMode::RGB_D_N, "fisheye_rgbdn");
}

// Opt-in because this emits 2.4986 billion pairs, bounded by the tile batches.
TEST_F(GsplatRasterizerTest, AggregateOverflowTrainingStep) {
    if (!std::getenv("GUT_LARGE_FRAME"))
        GTEST_SKIP();
    constexpr size_t n = 2600000;
    auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
    auto T = Tensor::zeros({3}, Device::CUDA);
    Camera camera(R, T, 1920.f, 1920.f, 1920.f, 1080.f, Tensor(), Tensor(),
                  lfs::core::CameraModelType::PINHOLE, "aggregate", "", std::filesystem::path{}, 3840, 2160, 0);
    auto means = Tensor::zeros({n, 3}, Device::CPU);
    auto rotations = Tensor::zeros({n, 4}, Device::CPU);
    for (size_t i = 0; i < n; ++i) {
        means.ptr<float>()[3 * i + 2] = 5.f;
        rotations.ptr<float>()[4 * i] = 1.f;
    }
    SplatData model(0, means.to(Device::CUDA), Tensor::full({n, 1, 3}, 0.5f, Device::CUDA),
                    Tensor::zeros({n, 0, 3}, Device::CUDA), Tensor::full({n, 3}, std::log(0.2f), Device::CUDA),
                    rotations.to(Device::CUDA), Tensor::zeros({n}, Device::CUDA), 1.f);
    AdamConfig cfg;
    cfg.initial_capacity = n;
    AdamOptimizer opt(model, cfg);
    opt.allocate_gradients(n);
    auto background = Tensor::zeros({3}, Device::CUDA);
    auto r = gsplat_rasterize_forward(camera, model, background,
                                      0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_EQ(static_cast<int64_t>(r->second.n_isects), 2498600000LL);
    ASSERT_GT(r->second.batches.size(), 1u);
    int64_t sum = 0, largest = 0;
    for (const auto& batch : r->second.batches) {
        sum += batch.count;
        largest = std::max(largest, batch.count);
    }
    EXPECT_EQ(sum, 2498600000LL);
    std::cout << "large batches=" << r->second.batches.size() << " max_pairs=" << largest << std::endl;
    auto before = model.sh0().clone();
    gsplat_rasterize_backward(r->second, Tensor::ones_like(r->first.image),
                              Tensor::zeros_like(r->first.alpha), model, opt, Tensor{});
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto after = model.sh0();
    EXPECT_GT(max_abs_diff_tensors(before, after), 0.f);
    std::cout << "Aggregate frame: forward/backward/Adam step complete, pairs=2498600000" << std::endl;
}

TEST_F(GsplatRasterizerTest, TileRangesPreserveCountsAndStableDepthOrder) {
    constexpr uint32_t n = 64, tw = 7, th = 5;
    std::vector<float> means(n * 2);
    std::vector<int32_t> radii(n * 2);
    for (uint32_t i = 0; i < n; ++i) {
        means[2 * i] = float((i * 17) % 140);
        means[2 * i + 1] = float((i * 23) % 100);
        radii[2 * i] = i % 9 == 0 ? 0 : 8 + (i * 11) % 80;
        radii[2 * i + 1] = 4 + (i * 7) % 70;
    }
    auto m = Tensor::from_blob(means.data(), {n, 2}, Device::CPU, DataType::Float32).to(Device::CUDA);
    auto r = Tensor::from_blob(radii.data(), {n, 2}, Device::CPU, DataType::Int32).to(Device::CUDA);
    auto d = Tensor::ones({n}, Device::CUDA); // Equal depth: stable tie order matters.
    auto counts = Tensor::empty({n}, Device::CUDA, DataType::Int32);
    auto offsets = Tensor::empty({tw * th + 1}, Device::CUDA, DataType::Int32);
    auto intersect = [&](gsplat_lfs::TileRange range) {
        return gsplat_lfs::intersect_tile(m.ptr<float>(), r.ptr<int32_t>(), d.ptr<float>(),
                                          nullptr, nullptr, 1, n, 16, tw, th, true, counts.ptr<int32_t>(), nullptr,
                                          offsets.ptr<int32_t>(), range);
    };
    const auto full = intersect({});
    ASSERT_GT(full.n_sort, 0);
    std::vector<int64_t> keys(full.n_isects);
    std::vector<int32_t> ids(full.n_isects), totals(n, 0), expected_counts(n);
    ASSERT_EQ(cudaMemcpy(keys.data(), full.isect_ids, keys.size() * sizeof(int64_t), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ids.data(), full.flatten_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(expected_counts.data(), counts.ptr<int32_t>(), n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
    int64_t sum = 0;
    // Includes partial rows, empty tiles, one-tile ranges and the last tile.
    for (uint32_t begin = 0; begin < tw * th;) {
        const uint32_t end = std::min(tw * th, begin + 1 + begin % 6);
        const auto batch = intersect({begin, end});
        std::vector<int64_t> batch_keys(batch.n_isects);
        std::vector<int32_t> batch_ids(batch.n_isects), batch_counts(n);
        ASSERT_EQ(cudaMemcpy(batch_keys.data(), batch.isect_ids, batch_keys.size() * sizeof(int64_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(batch_ids.data(), batch.flatten_ids, batch_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(batch_counts.data(), counts.ptr<int32_t>(), n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        std::vector<int64_t> wanted_keys;
        std::vector<int32_t> wanted_ids;
        for (size_t j = 0; j < keys.size(); ++j) {
            const auto tile = uint32_t(uint64_t(keys[j]) >> 32);
            if (tile >= begin && tile < end) {
                wanted_keys.push_back(keys[j]);
                wanted_ids.push_back(ids[j]);
            }
        }
        EXPECT_EQ(batch_keys, wanted_keys);
        EXPECT_EQ(batch_ids, wanted_ids);
        for (size_t j = 0; j < n; ++j)
            totals[j] += batch_counts[j];
        sum += batch.n_isects;
        begin = end;
    }
    EXPECT_EQ(totals, expected_counts);
    EXPECT_EQ(sum, full.n_isects);
}

TEST_F(GsplatRasterizerTest, TileBatchesPreserveShRestAlphaAndDensificationGradients) {
    constexpr size_t n = 50000;
    auto seed = make_parity_splat(n, 0xC0FFEE01u);
    SplatData model(3, seed->means_raw(), seed->sh0_raw(),
                    Tensor::full({n, 15, 3}, 0.025f, Device::CUDA),
                    seed->scaling_raw(), seed->rotation_raw(), seed->opacity_raw(), 1.f);
    model.set_active_sh_degree(3);
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::THIN_PRISM_FISHEYE, 99, 67);
    auto bg = Tensor::full({3}, 0.25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(model, config);
    opt.allocate_gradients(n);
    auto error_map = Tensor::full({67, 99}, 0.2f, Device::CUDA);
    auto edge_map = Tensor::full({67, 99}, 0.3f, Device::CUDA);
    auto scores = Tensor::zeros({n}, Device::CUDA);
    const auto prior = lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET");
    struct RestoreBudget {
        std::optional<std::string> prior;
        ~RestoreBudget() {
            (void)lfs::core::environment::set_value("LFS_GSPLAT_PAIR_BUDGET", prior.value_or(""));
        }
    } restore{prior};
    Tensor reference_image, reference_alpha, reference_scores, reference_densification;
    std::vector<Tensor> gradients;
    for (int arm = 0; arm < 2; ++arm) {
        ASSERT_TRUE(gsplat_lfs::release_intersect_thread_local_cache());
        ASSERT_TRUE(lfs::core::environment::set_value("LFS_GSPLAT_PAIR_BUDGET", arm ? "1" : ""));
        opt.zero_grad(1);
        scores.fill_(0.f);
        model._densification_info = Tensor::zeros({2, n}, Device::CUDA);
        auto result = gsplat_rasterize_forward(camera, model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        EXPECT_EQ(result->second.batches.empty(), arm == 0);
        // Nonzero opacity-output derivatives exercise the alpha/background terms.
        gsplat_rasterize_backward(result->second, Tensor::full(result->first.image.shape(), 0.7f, Device::CUDA),
                                  Tensor::full(result->first.alpha.shape(), 0.4f, Device::CUDA), model, opt,
                                  error_map, edge_map, scores);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (arm == 0) {
            reference_image = result->first.image.clone();
            reference_alpha = result->first.alpha.clone();
            reference_scores = scores.clone();
            reference_densification = model._densification_info.clone();
            for (auto param : AdamOptimizer::all_param_types())
                gradients.push_back(opt.get_grad(param).clone());
        } else {
            EXPECT_EQ(max_abs_diff_tensors(reference_image, result->first.image), 0.f);
            EXPECT_EQ(max_abs_diff_tensors(reference_alpha, result->first.alpha), 0.f);
            EXPECT_LT(max_rel_diff_tensors(reference_scores, scores), 1e-4f);
            EXPECT_LT(max_rel_diff_tensors(reference_densification, model._densification_info), 1e-4f);
            size_t i = 0;
            for (auto param : AdamOptimizer::all_param_types()) {
                EXPECT_LT(max_rel_diff_tensors(gradients[i++], opt.get_grad(param)), 1e-4f);
            }
        }
    }
}

// [N] holds the error row alone: it must equal row 1 of [2, N], and dropping
// the weight row must leave every parameter gradient unchanged.
TEST_F(GsplatRasterizerTest, ErrorRowOnlyMatchesTwoRowLayout) {
    constexpr size_t n = 4096;
    auto model = make_parity_splat(n, 0xC0FFEE02u);
    auto camera = make_extra_parity_camera(lfs::core::CameraModelType::PINHOLE, 96, 64);
    auto bg = Tensor::full({3}, 0.25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(*model, config);
    opt.allocate_gradients(n);
    for (const bool with_error_map : {true, false}) {
        SCOPED_TRACE(with_error_map ? "pixel error map" : "screen gradient");
        const auto error_map = with_error_map ? Tensor::full({64, 96}, 0.2f, Device::CUDA) : Tensor{};
        Tensor two_rows;
        std::vector<Tensor> gradients;
        for (const bool error_row_only : {false, true}) {
            opt.zero_grad(1);
            model->_densification_info = error_row_only ? Tensor::zeros({n}, Device::CUDA)
                                                        : Tensor::zeros({2, n}, Device::CUDA);
            auto result = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
            ASSERT_TRUE(result.has_value()) << result.error();
            gsplat_rasterize_backward(result->second, Tensor::full(result->first.image.shape(), 0.7f, Device::CUDA),
                                      Tensor::full(result->first.alpha.shape(), 0.4f, Device::CUDA), *model, opt,
                                      error_map);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            if (!error_row_only) {
                two_rows = model->_densification_info.clone();
                EXPECT_GT(two_rows.slice(0, 0, 1).abs().max().item<float>(), 0.f) << "weight row";
                for (auto param : AdamOptimizer::all_param_types())
                    gradients.push_back(opt.get_grad(param).clone());
                continue;
            }
            ASSERT_EQ(model->_densification_info.ndim(), 1u);
            const auto error_row = two_rows.slice(0, 1, 2).contiguous().reshape({static_cast<int>(n)});
            EXPECT_LT(max_rel_diff_tensors(error_row, model->_densification_info), 1e-4f);
            if (with_error_map)
                EXPECT_GT(model->_densification_info.abs().max().item<float>(), 0.f);
            size_t i = 0;
            for (auto param : AdamOptimizer::all_param_types())
                EXPECT_LT(max_rel_diff_tensors(gradients[i++], opt.get_grad(param)), 1e-4f);
        }
    }
}

TEST(FastGSInference, PreservesTrainingStateAndScaleRefinement) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    if (device_count == 0)
        GTEST_SKIP() << "CUDA device unavailable";

    auto model = make_visible_splat(1);
    model->means() = Tensor::zeros({1, 3}, Device::CUDA);
    model->scaling_raw() = Tensor::zeros({1, 3}, Device::CUDA);
    model->_max_screen_share = Tensor::zeros({1}, Device::CUDA);
    model->_densification_info = Tensor::full({2, 1}, 0.125f, Device::CUDA);
    auto camera = make_camera(64, 64);
    auto background = Tensor::zeros({3}, Device::CUDA);

    const std::array<const Tensor*, 8> state{
        &model->means(), &model->sh0(), &model->rotation_raw(),
        &model->scaling_raw(), &model->opacity_raw(), &model->shN(),
        &model->_densification_info, &model->_max_screen_share};
    std::vector<Tensor> before;
    for (const auto* tensor : state)
        before.push_back(tensor->cpu().clone());

    auto reference_scales = model->scaling_raw().clone();
    auto reference_share = model->_max_screen_share.clone();
    const auto output = fast_rasterize(camera, *model, background);
    ASSERT_TRUE(output.image.is_valid());
    ASSERT_GT(output.alpha.max().item<float>(), 0.f);
    for (size_t i = 0; i < state.size(); ++i) {
        SCOPED_TRACE(i);
        const auto after = state[i]->cpu();
        ASSERT_EQ(before[i].bytes(), after.bytes());
        if (after.bytes() != 0)
            EXPECT_EQ(std::memcmp(before[i].data_ptr(), after.data_ptr(), after.bytes()), 0);
    }

    // Both strategies consume this statistic through the same scale clip.
    kernels::launch_clip_log_scale_by_screen_share(
        reference_scales.ptr<float>(), reference_share.ptr<float>(), nullptr, 0, 0.01f, 1);
    kernels::launch_clip_log_scale_by_screen_share(
        model->scaling_raw().ptr<float>(), model->_max_screen_share.ptr<float>(), nullptr, 0, 0.01f, 1);
    const auto expected = reference_scales.cpu();
    const auto actual = model->scaling_raw().cpu();
    EXPECT_EQ(std::memcmp(expected.data_ptr(), actual.data_ptr(), expected.bytes()), 0);

    // The training forward must still collect a nonzero measurement.
    auto training = fast_rasterize_forward(camera, *model, background);
    ASSERT_TRUE(training.has_value());
    training->second.release_forward_context();
    EXPECT_GT(model->_max_screen_share.max().item<float>(), 0.01f);
}

// Regression for issue #2189. Run with and without the existing pair-budget
// test override to cover both the single-list and tile replay dispatch paths.
class GutScreenShare : public ::testing::TestWithParam<int> {};

TEST_P(GutScreenShare, PublishedOncePerFrameAndConstrainsOnlyWhenEnabled) {
    using Model = lfs::core::CameraModelType;
    const int variant = GetParam();
    auto camera = variant == 0 ? make_camera(96, 64)
                               : make_extra_parity_camera(variant == 1   ? Model::PINHOLE
                                                          : variant == 2 ? Model::FISHEYE
                                                          : variant == 3 ? Model::EQUIRECTANGULAR
                                                                         : Model::THIN_PRISM_FISHEYE);
    constexpr size_t n = 50000;
    auto model = make_parity_splat(n, 0xC0FFEE01u);
    model->_max_screen_share = Tensor::zeros({n}, Device::CUDA);
    auto bg = Tensor::full({3}, .25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(*model, config);
    opt.allocate_gradients(n);
    opt.set_collect_projected_screen_share(true);
    // Statistics must not depend on hinge strength: clipping and splitting
    // still need them when the hinge is disabled.
    opt.set_screen_share_cap(model->_max_screen_share.ptr<float>(), n, .0001f, 0.f);
    auto r = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(r.has_value()) << r.error();
    if (lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET") == "1")
        EXPECT_GT(r->second.batches.size(), 1u);
    EXPECT_EQ(model->_max_screen_share.max().item<float>(), 0.f);
    auto reference = r->first.image.clone();
    gsplat_rasterize_backward(r->second, Tensor::ones_like(r->first.image), Tensor{}, *model, opt);
    auto shares = model->_max_screen_share.clone();
    ASSERT_GT(shares.max().item<float>(), 0.f) << "GUT must publish screen-share measurements";
    EXPECT_LE(shares.max().item<float>(), 1.f);
    auto again = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(max_abs_diff_tensors(reference, again->first.image), 0.f);
    gsplat_rasterize_backward(again->second, Tensor::ones_like(again->first.image), Tensor{}, *model, opt);
    EXPECT_EQ(max_abs_diff_tensors(shares, model->_max_screen_share), 0.f)
        << "Revisiting the same splat in tiles/frames must not sum its area";

    // With no reconstruction gradient, an unset limit is a strict Adam no-op.
    auto before = model->scaling_raw().clone();
    opt.zero_grad(1);
    opt.set_screen_share_cap(nullptr, 0, 0.f, 0.f);
    opt.step(1);
    EXPECT_EQ(max_abs_diff_tensors(before, model->scaling_raw()), 0.f);
    // The configured limit must actually alter oversized splats via production Adam.
    opt.set_screen_share_cap(model->_max_screen_share.ptr<float>(), n, .0001f, 1.f);
    opt.step(2);
    EXPECT_GT(max_abs_diff_tensors(before, model->scaling_raw()), 0.f);
    auto a = before.cpu(), b = model->scaling_raw().cpu(), h = shares.cpu();
    size_t oversized = 0;
    for (size_t i = 0; i < n; ++i) {
        if (h.ptr<float>()[i] > .0001f) {
            ++oversized;
            EXPECT_LT(b.ptr<float>()[3 * i], a.ptr<float>()[3 * i]);
        } else {
            EXPECT_FLOAT_EQ(b.ptr<float>()[3 * i], a.ptr<float>()[3 * i]);
        }
    }
    EXPECT_GT(oversized, 0u);
}

INSTANTIATE_TEST_SUITE_P(CameraModels, GutScreenShare, ::testing::Values(0, 1, 2, 3, 4));

TEST_P(GutScreenShare, MatchesClippedProjectionAndKeepsRefinementWindowMaximum) {
    using Model = lfs::core::CameraModelType;
    const int variant = GetParam();
    auto camera = variant == 0 ? make_camera(96, 64)
                               : make_extra_parity_camera(variant == 1   ? Model::PINHOLE
                                                          : variant == 2 ? Model::FISHEYE
                                                          : variant == 3 ? Model::EQUIRECTANGULAR
                                                                         : Model::THIN_PRISM_FISHEYE);
    constexpr size_t n = 50000;
    auto model = make_parity_splat(n, 0xC0FFEE01u);
    model->_max_screen_share = Tensor::zeros({n}, Device::CUDA);
    auto bg = Tensor::full({3}, .25f, Device::CUDA);
    AdamConfig config;
    config.initial_capacity = n;
    AdamOptimizer opt(*model, config);
    opt.allocate_gradients(n);
    opt.set_collect_projected_screen_share(true);
    opt.set_screen_share_cap(model->_max_screen_share.ptr<float>(), n, .1f, 0.f);
    Tensor first;
    for (int frame = 0; frame < 3; ++frame) {
        if (frame == 1)
            model->scaling_raw().add_(-1.f);
        if (frame == 2)
            model->_max_screen_share.zero_();
        auto prior = model->_max_screen_share.cpu();
        auto r = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(r.has_value()) << r.error();
        std::vector<int32_t> radii(2 * n, 0);
        std::vector<float> means2d(2 * n, 0.f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (r->second.vis_gids_ptr != nullptr) {
            const uint32_t nnz = r->second.nnz;
            ASSERT_LE(nnz, n);
            if (nnz > 0) {
                std::vector<int32_t> vis_gids(nnz);
                std::vector<int32_t> vis_radii(2 * nnz);
                std::vector<float> vis_means2d(2 * nnz);
                ASSERT_EQ(cudaMemcpy(vis_gids.data(), r->second.vis_gids_ptr, nnz * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(vis_radii.data(), r->second.radii_ptr, 2 * nnz * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(vis_means2d.data(), r->second.means2d_ptr, 2 * nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                for (uint32_t vid = 0; vid < nnz; ++vid) {
                    const size_t gid = static_cast<size_t>(vis_gids[vid]);
                    ASSERT_LT(gid, n);
                    radii[2 * gid + 0] = vis_radii[2 * vid + 0];
                    radii[2 * gid + 1] = vis_radii[2 * vid + 1];
                    means2d[2 * gid + 0] = vis_means2d[2 * vid + 0];
                    means2d[2 * gid + 1] = vis_means2d[2 * vid + 1];
                }
            }
        } else {
            ASSERT_EQ(cudaMemcpy(radii.data(), r->second.radii_ptr, 2 * n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(means2d.data(), r->second.means2d_ptr, 2 * n * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        }
        gsplat_rasterize_backward(r->second, Tensor::ones_like(r->first.image), Tensor{}, *model, opt);
        auto actual = model->_max_screen_share.cpu();
        for (size_t i = 0; i < n; ++i) {
            float expected = prior.ptr<float>()[i];
            if (radii[2 * i] > 0 && radii[2 * i + 1] > 0) {
                const float x = means2d[2 * i], y = means2d[2 * i + 1];
                const float dx = std::max(0.f, std::min(96.f, x + radii[2 * i]) - std::max(0.f, x - radii[2 * i]));
                const float dy = std::max(0.f, std::min(64.f, y + radii[2 * i + 1]) - std::max(0.f, y - radii[2 * i + 1]));
                expected = std::max(expected, (dx / 96.f) * (dy / 64.f));
            }
            EXPECT_NEAR(actual.ptr<float>()[i], expected, 1e-7f) << "splat=" << i << " frame=" << frame;
        }
        if (frame == 0)
            first = model->_max_screen_share.clone();
        // Shrinking 3D scales can also move the unscented projected center;
        // the per-splat CPU comparison above verifies the running maximum.
        if (frame == 2)
            EXPECT_LT(model->_max_screen_share.max().item<float>(), first.max().item<float>());
    }
}

TEST_P(GutScreenShare, MrnfPreservesGrowthCoverageAndConstrainsMatureSplats) {
    using Model = lfs::core::CameraModelType;
    const int variant = GetParam();
    auto camera = variant == 0 ? make_camera(96, 64)
                               : make_extra_parity_camera(variant == 1   ? Model::PINHOLE
                                                          : variant == 2 ? Model::FISHEYE
                                                          : variant == 3 ? Model::EQUIRECTANGULAR
                                                                         : Model::THIN_PRISM_FISHEYE);
    constexpr size_t n = 50000;
    for (bool enabled : {false, true}) {
        for (bool mature : {false, true}) {
            auto model = make_parity_splat(n, 0xC0FFEE01u);
            MRNF strategy(*model);
            auto params = lfs::core::param::OptimizationParameters::mrnf_defaults();
            params.gut = true;
            params.sh_degree = 0;
            params.max_cap = n;
            params.use_edge_map = false;
            params.start_refine = 2000;
            params.refine_every = 250;
            params.grow_until_iter = 15000;
            params.stop_refine = 28500;
            params.iterations = 30000;
            params.max_screen_share = enabled ? .0001f : 0.f;
            params.screen_share_penalty = 1.f;
            params.means_noise_weight = 0.f;
            params.scale_decay = 0.f;
            params.opacity_decay = 0.f;
            strategy.initialize(params);
            auto& opt = strategy.get_optimizer();
            opt.allocate_gradients(n);
            const int iteration = mature ? 15001 : 100;
            auto bg = Tensor::full({3}, .25f, Device::CUDA);
            auto r = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
            ASSERT_TRUE(r.has_value()) << r.error();
            auto before = model->scaling_raw().clone();
            gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image), Tensor{}, *model, opt);
            if (enabled)
                EXPECT_GT(model->_max_screen_share.max().item<float>(), params.max_screen_share);
            opt.zero_grad(iteration);
            // Exercise the actual strategy publication/schedule, not a test
            // manually binding the cap directly to Adam.
            strategy.step(iteration);
            const float diff = max_abs_diff_tensors(before, model->scaling_raw());
            if (enabled && mature)
                EXPECT_GT(diff, 0.f);
            else
                EXPECT_EQ(diff, 0.f);
        }
    }
}

TEST(GutScreenShareGeometry, ClippingVisibilityWindowResetAndNonDefaultStream) {
    auto radii = Tensor::from_vector(std::vector<int32_t>{10, 10, 10, 10, 0, 10, 100, 100}, {4, 2}, Device::CUDA);
    auto centers = Tensor::from_vector({5.f, 5.f, 95.f, 45.f, 50.f, 25.f, 50.f, 25.f}, {4, 2}, Device::CUDA);
    auto shares = Tensor::from_vector({.1f, 0.f, .3f, 0.f}, {4}, Device::CUDA);
    struct Stream {
        cudaStream_t value = nullptr;
        ~Stream() {
            if (value)
                cudaStreamDestroy(value);
        }
    } stream;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream.value, cudaStreamNonBlocking), cudaSuccess);
    auto record = [&] {
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        kernels::launch_accumulate_projected_screen_share(radii.ptr<int32_t>(), centers.ptr<float>(), shares.ptr<float>(), 4, 100, 50, stream.value);
        ASSERT_EQ(cudaStreamSynchronize(stream.value), cudaSuccess);
    };
    record();
    auto h = shares.cpu();
    EXPECT_FLOAT_EQ(h.ptr<float>()[0], .1f);
    EXPECT_NEAR(h.ptr<float>()[1], 225.f / 5000.f, 1e-7f);
    EXPECT_FLOAT_EQ(h.ptr<float>()[2], .3f); // invisible retains earlier views
    EXPECT_FLOAT_EQ(h.ptr<float>()[3], 1.f);
    auto previous = shares.clone();
    radii = Tensor::from_vector(std::vector<int32_t>{1, 1, 1, 1, 0, 1, 1, 1}, {4, 2}, Device::CUDA);
    record();
    EXPECT_EQ(max_abs_diff_tensors(previous, shares), 0.f);
    shares.zero_();
    record();
    h = shares.cpu();
    for (size_t i : {0u, 1u, 3u})
        EXPECT_NEAR(h.ptr<float>()[i], 4.f / 5000.f, 1e-8f);
    EXPECT_EQ(h.ptr<float>()[2], 0.f);
}

TEST(GutScreenShareStrategy, RendererSwitchStartsANewMeasurementWindow) {
    auto model = make_parity_splat(100, 42);
    MRNF strategy(*model);
    auto params = lfs::core::param::OptimizationParameters::mrnf_defaults();
    params.gut = true;
    params.max_cap = 100;
    params.sh_degree = 0;
    strategy.initialize(params);
    ASSERT_TRUE(strategy.get_optimizer().collect_projected_screen_share());
    model->_max_screen_share.fill_(.5f);
    params.gut = false;
    strategy.set_optimization_params(params);
    EXPECT_FALSE(strategy.get_optimizer().collect_projected_screen_share());
    EXPECT_EQ(model->_max_screen_share.max().item<float>(), 0.f);
    model->_max_screen_share.fill_(.5f);
    params.gut = true;
    strategy.set_optimization_params(params);
    EXPECT_TRUE(strategy.get_optimizer().collect_projected_screen_share());
    EXPECT_EQ(model->_max_screen_share.max().item<float>(), 0.f);
    params.max_screen_share = 0.f;
    strategy.set_optimization_params(params);
    EXPECT_FALSE(strategy.get_optimizer().collect_projected_screen_share());
}

TEST_F(GsplatRasterizerTest, GeometryChannelsAndGradientsMatchEveryCameraModel) {
    struct ForwardStream {
        cudaStream_t stream = nullptr;
        ForwardStream() {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("failed to create test stream");
        }
        ~ForwardStream() {
            release_gsplat_rasterizer_thread_local_caches();
            gsplat_lfs::release_intersect_thread_local_cache();
            CudaMemoryPool::instance().release_stream(stream);
            cudaStreamDestroy(stream);
        }
    } forward_stream;
    for (const auto model : {lfs::core::CameraModelType::PINHOLE,
                             lfs::core::CameraModelType::FISHEYE,
                             lfs::core::CameraModelType::EQUIRECTANGULAR,
                             lfs::core::CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(model));
        const size_t w = 64, h = 48;
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::zeros({3}, Device::CUDA);
        const bool pinhole = model == lfs::core::CameraModelType::PINHOLE;
        Camera camera(R, T, 28.f, 28.f, w / 2.f, h / 2.f,
                      Tensor::zeros({pinhole ? 3UL : 4UL}, Device::CPU),
                      Tensor::zeros({pinhole ? 2UL : 4UL}, Device::CPU),
                      model, "geometry", "", {}, w, h, 0);
        auto means = Tensor::from_vector({.4f, .2f, 3.f}, {1, 3}, Device::CUDA);
        auto rotation = Tensor::from_vector({1.f, .1f, .2f, .05f}, {1, 4}, Device::CUDA);
        auto scales = Tensor::from_vector({-.3f, -.5f, -1.5f}, {1, 3}, Device::CUDA);
        SplatData splat(0, means, Tensor::full({1, 1, 3}, .5f, Device::CUDA),
                        Tensor::zeros({1, 0, 3}, Device::CUDA), scales, rotation,
                        Tensor::full({1}, 2.f, Device::CUDA), 1.f);
        auto bg = Tensor::full({3}, .25f, Device::CUDA);
        auto rgb = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB, true).image.cpu();
        auto plain_depth = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D, true);
        auto depth_cpu = plain_depth.depth.cpu();
        auto alpha_cpu = plain_depth.alpha.cpu();
        auto image_cpu = plain_depth.image.cpu();

        // CPU reference for per-pixel ray-Gaussian closest-approach depth (T = 0, R = I in camera above).
        auto rays_gpu = Tensor::empty({h, w, 3}, Device::CUDA);
        const bool equi = model == lfs::core::CameraModelType::EQUIRECTANGULAR;
        auto K_ray = Tensor::from_vector(
            {equi ? float(w) : 28.f, 0.f, equi ? 0.f : w / 2.f,
             0.f, equi ? float(h) : 28.f, equi ? 0.f : h / 2.f,
             0.f, 0.f, 1.f},
            {9}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(
            rays_gpu.ptr<float>(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
            K_ray.ptr<float>(), static_cast<::CameraModelType>(model),
            nullptr, nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto rays_cpu = rays_gpu.cpu();
        const glm::vec3 mean_w{0.4f, 0.2f, 3.0f};
        const glm::quat q_norm = glm::normalize(glm::quat{1.0f, 0.1f, 0.2f, 0.05f});
        const glm::vec3 scl{std::exp(-0.3f), std::exp(-0.5f), std::exp(-1.5f)};
        const glm::mat3 R_splat = glm::mat3_cast(q_norm);
        const glm::mat3 S_inv{
            1.f / scl.x, 0.f, 0.f,
            0.f, 1.f / scl.y, 0.f,
            0.f, 0.f, 1.f / scl.z};
        const glm::mat3 M_t = S_inv * glm::transpose(R_splat);
        const glm::vec3 gro = M_t * (-mean_w);

        int covered = 0;
        float min_depth = std::numeric_limits<float>::infinity();
        float max_depth = 0.f;
        for (size_t i = 0; i < w * h; ++i) {
            if (alpha_cpu.ptr<float>()[i] > .1f) {
                ++covered;
                glm::vec3 rd{
                    rays_cpu.ptr<float>()[3 * i + 0],
                    rays_cpu.ptr<float>()[3 * i + 1],
                    rays_cpu.ptr<float>()[3 * i + 2]};
                rd = glm::normalize(rd);
                const glm::vec3 grd = M_t * rd;
                const float t_hit = -glm::dot(grd, gro) / glm::dot(grd, grd);
                const float depth_scale = pinhole ? rd.z : 1.0f;
                const float expected = t_hit > 0.f ? t_hit * depth_scale : 0.f;
                const float actual = depth_cpu.ptr<float>()[i] / alpha_cpu.ptr<float>()[i];
                EXPECT_NEAR(actual, expected, 2e-5f);
                min_depth = std::min(min_depth, actual);
                max_depth = std::max(max_depth, actual);
            }
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(image_cpu.ptr<float>()[c * w * h + i], rgb.ptr<float>()[c * w * h + i], 2e-5f);
        }
        EXPECT_GT(covered, 10);
        EXPECT_GT(max_depth - min_depth, 0.05f) << "tilted splat must produce varying per-pixel ray depth";
        AdamConfig cfg;
        cfg.initial_capacity = 1;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(1);
        auto r = [&] {
            CUDAStreamGuard guard(forward_stream.stream);
            return gsplat_rasterize_forward(camera, splat, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB_D_N, true);
        }();
        ASSERT_TRUE(r.has_value());
        std::vector<float> depth_weights(w * h);
        for (size_t i = 0; i < w * h; ++i)
            depth_weights[i] = alpha_cpu.ptr<float>()[i] > .2f ? .3f / (w * h) : 0.f;
        auto gd = Tensor::from_vector(depth_weights, {h, w}, Device::CUDA);
        std::vector<float> normal_weights(3 * w * h);
        for (size_t i = 0; i < w * h; ++i) {
            normal_weights[i] = depth_weights[i] * (2.f / 3.f);
            normal_weights[w * h + i] = depth_weights[i] * (-4.f / 3.f);
            normal_weights[2 * w * h + i] = depth_weights[i] / 3.f;
        }
        auto gn = Tensor::from_vector(normal_weights, {3, h, w}, Device::CUDA);
        gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image),
                                  Tensor::zeros_like(r->first.alpha), splat, opt, {}, {}, {}, gd, gn);
        auto gm = opt.get_grad(ParamType::Means).cpu();
        auto gq = opt.get_grad(ParamType::Rotation).cpu();
        auto gs = opt.get_grad(ParamType::Scaling).cpu();
        auto objective = [&]() {
            auto out = gsplat_rasterize(camera, splat, bg, 1.f, false, GsplatRenderMode::RGB_D_N, true);
            auto d = out.depth.cpu(), n = out.normal.cpu();
            double sum = 0;
            for (size_t i = 0; i < w * h; ++i)
                sum += depth_weights[i] * d.ptr<float>()[i] + normal_weights[i] * n.ptr<float>()[i] + normal_weights[w * h + i] * n.ptr<float>()[w * h + i] + normal_weights[2 * w * h + i] * n.ptr<float>()[2 * w * h + i];
            return sum;
        };
        auto check = [&](Tensor& param, const Tensor& grad) {
            auto host = param.cpu();
            for (size_t j = 0; j < param.numel(); ++j) {
                const float original = host.ptr<float>()[j], eps = 1e-3f;
                float v = original + eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double plus = objective();
                v = original - eps;
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double minus = objective();
                ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &original, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                const double numeric = (plus - minus) / (2 * eps);
                EXPECT_NEAR(grad.ptr<float>()[j], numeric, 2e-4 + .03 * std::abs(numeric)) << "component " << j;
            }
        };
        check(means, gm);
        check(rotation, gq);
        check(scales, gs);
    }
}

TEST_F(GsplatRasterizerTest, GeometryAnchorsAndDepthNormalsFollowCameraRays) {
    constexpr size_t w = 64, h = 48, pixels = w * h;
    auto view = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f}, {16}, Device::CUDA);
    for (const auto model : {::CameraModelType::PINHOLE, ::CameraModelType::FISHEYE,
                             ::CameraModelType::EQUIRECTANGULAR, ::CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(model));
        const bool equi = model == ::CameraModelType::EQUIRECTANGULAR;
        auto K = Tensor::from_vector({equi ? float(w) : 28.f, 0.f, equi ? 0.f : w / 2.f,
                                      0.f, equi ? float(h) : 28.f, equi ? 0.f : h / 2.f, 0.f, 0.f, 1.f},
                                     {9}, Device::CUDA);
        auto radial = Tensor::from_vector({.02f, -.003f, 0.f, 0.f, 0.f, 0.f}, {6}, Device::CUDA);
        auto rays = Tensor::empty({h, w, 3}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(rays.ptr<float>(), w, h, K.ptr<float>(), model, radial.ptr<float>(), nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto host = rays.cpu();
        std::vector<float> points(3 * pixels), prior(pixels), normals(3 * pixels), depths(pixels, 2.f);
        size_t valid = 0;
        for (size_t i = 0; i < pixels; ++i) {
            const float d = 2.f + .001f * i;
            prior[i] = 2.f * d + 1.f;
            if (std::isfinite(host.ptr<float>()[3 * i]))
                ++valid;
            for (int c = 0; c < 3; ++c) {
                points[3 * i + c] = d * host.ptr<float>()[3 * i + c];
                normals[c * pixels + i] = model == ::CameraModelType::PINHOLE ? (c == 2 ? -1.f : 0.f) : -host.ptr<float>()[3 * i + c];
            }
        }
        auto pts = Tensor::from_vector(points, {pixels, 3}, Device::CUDA);
        auto pr = Tensor::from_vector(prior, {h, w}, Device::CUDA);
        kernels::DepthCameraProjection projection;
        projection.model = static_cast<int>(model);
        projection.radial[0] = .02f;
        projection.radial[1] = -.003f;
        const float lo[3] = {-100, -100, -100}, hi[3] = {100, 100, 100};
        auto pairs = kernels::collect_depth_anchor_samples(pts.ptr<float>(), pixels, view.ptr<float>(), 28, 28, w / 2.f, h / 2.f,
                                                           pr.ptr<float>(), w, h, .01f, lo, hi, nullptr, projection);
        EXPECT_EQ(pairs.size(), valid);
        EXPECT_GT(pairs.size(), pixels / 2);
        for (auto pair : pairs)
            EXPECT_NEAR(pair.y, (pair.x - 1.f) / 2.f, 2e-5f);
        const auto fit = kernels::fit_depth_anchor_from_samples(pairs);
        ASSERT_TRUE(fit.depth.valid);
        EXPECT_NEAR(fit.depth.scale, .5f, 2e-4f);
        EXPECT_NEAR(fit.depth.shift, -.5f, 2e-4f);
        auto normal = Tensor::from_vector(normals, {3, h, w}, Device::CUDA);
        auto depth = Tensor::from_vector(depths, {h, w}, Device::CUDA);
        auto alpha = Tensor::ones({h, w}, Device::CUDA);
        auto gn = Tensor::zeros_like(normal), gd = Tensor::zeros_like(depth), ga = Tensor::zeros_like(depth);
        auto loss = Tensor::zeros({1}, Device::CUDA);
        auto partials = Tensor::empty({kernels::normal_consistency_partial_count(pixels)}, Device::CUDA);
        kernels::launch_normal_consistency_loss(normal.ptr<float>(), depth.ptr<float>(), alpha.ptr<float>(),
                                                gn.ptr<float>(), gd.ptr<float>(), ga.ptr<float>(), loss.ptr<float>(), partials.ptr<float>(),
                                                w, h, 28, 28, w / 2.f, h / 2.f, 1.f, nullptr, nullptr, rays.ptr<float>(), equi);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(loss.cpu().ptr<float>()[0], 0.f, 2e-4f);
        const auto stats = partials.cpu();
        EXPECT_EQ(stats.ptr<float>()[kernels::normal_consistency_slots::kValid], 1.f);
        if (equi)
            EXPECT_EQ(stats.ptr<float>()[kernels::normal_consistency_slots::kCount], float(w * (h - 2)));
    }
}

class DepthAnchorSetupTest : public ::testing::Test {
protected:
    std::filesystem::path directory;
    Tensor means;

    void SetUp() override {
        directory = std::filesystem::temp_directory_path() /
                    ("lfs_anchor_setup_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(directory);
        means = Tensor::from_vector({0.f, 0.f, 2.f}, {1, 3}, Device::CUDA);
    }

    void TearDown() override { std::filesystem::remove_all(directory); }

    std::shared_ptr<Camera> camera(const std::filesystem::path& depth_path) {
        auto rotation = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU);
        auto cam = std::make_shared<Camera>(
            rotation, Tensor::zeros({3}, Device::CPU), 50, 50, 32, 24, Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE, "view.png", std::filesystem::path{}, std::filesystem::path{},
            64, 48, 0, 0, depth_path);
        cam->set_image_dimensions(64, 48);
        return cam;
    }
};

TEST_F(DepthAnchorSetupTest, FingerprintTracksDepthContentWithPreservedMetadata) {
    const auto path = directory / "view.png";
    std::vector<std::uint16_t> prior(64 * 48, 100);
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 0));
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    const auto size = std::filesystem::file_size(path);
    const auto mtime = std::filesystem::last_write_time(path);
    prior[100] = 200;
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 0));
    std::filesystem::last_write_time(path, mtime);
    ASSERT_EQ(std::filesystem::file_size(path), size);
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
}

TEST_F(DepthAnchorSetupTest, FingerprintTracksObservedGeometry) {
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    cam->set_sfm_observations({{0.f, 0.f, 0.f, 0.f, 2.f}});
    const auto original = computeAnchorFingerprint(means, {cam});
    cam->set_sfm_observations({{0.f, 0.f, 0.f, 0.f, 4.f}});
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
}

TEST_F(DepthAnchorSetupTest, FingerprintTracksSeedGeometryAndPreservesDeviceParity) {
    // The original v3 fingerprint with no cameras equals the persisted seed prefix.
    // Preserve its exact value when changing the sidecar schema in the future.
    EXPECT_EQ(computeAnchorSeedFingerprint(means), 0xc215545aa50c5be4ULL);
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    EXPECT_EQ(computeAnchorFingerprint(means.cpu(), {cam}), original);
    const auto changed = Tensor::from_vector({0.f, 0.f, 4.f}, {1, 3}, Device::CUDA);
    const auto sidecar = depthAnchorSidecarPath({cam});
    ASSERT_TRUE(writeDepthAnchorSidecar(sidecar, {}, original));
    EXPECT_NE(computeAnchorFingerprint(changed, {cam}), original);
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, computeAnchorFingerprint(changed, {cam})));
    EXPECT_TRUE(readDepthAnchorSidecar(sidecar, computeAnchorFingerprint(means, {cam})));
}

TEST_F(DepthAnchorSetupTest, UnreadableDepthCannotReuseOrPublishSidecar) {
    const auto path = directory / "missing.png";
    const auto cam = camera(path);
    const auto fingerprint = computeAnchorFingerprint(means, {cam});
    const auto sidecar = depthAnchorSidecarPath({cam});
    EXPECT_FALSE(writeDepthAnchorSidecar(sidecar, {}, fingerprint));
    std::ofstream(sidecar) << R"({"schema_version":0,"fingerprint":"0000000000000000","anchors":{}})";
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, fingerprint));
}

TEST_F(DepthAnchorSetupTest, FingerprintAndSidecarPreserveUnchangedInputs) {
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    EXPECT_EQ(computeAnchorFingerprint(means, {nullptr, camera({}), cam}), original);
    EXPECT_EQ(computeAnchorFingerprint(means, {camera(path)}), original);
    const auto copy = directory / "copy.png";
    std::filesystem::copy_file(path, copy);
    std::filesystem::last_write_time(copy, std::filesystem::last_write_time(path));
    EXPECT_EQ(computeAnchorFingerprint(means, {camera(copy)}), original);

    kernels::DepthAnchor anchor;
    anchor.valid = true;
    anchor.model = 1;
    anchor.scale = 3.25f;
    anchor.shift = 0.5f;
    anchor.floor = 0.01f;
    anchor.corr = 0.98f;
    anchor.samples = 250;
    anchor.depth = {true, 3.25f, 0.5f, 0.98f, 250};
    const auto sidecar = depthAnchorSidecarPath({cam});
    ASSERT_TRUE(writeDepthAnchorSidecar(sidecar, {{cam->image_name(), anchor}}, original));
    const auto cached = readDepthAnchorSidecar(sidecar, original);
    ASSERT_TRUE(cached);
    ASSERT_EQ(cached->size(), 1);
    const auto& actual = cached->at(cam->image_name());
    EXPECT_EQ(actual.valid, anchor.valid);
    EXPECT_EQ(actual.model, anchor.model);
    EXPECT_EQ(actual.scale, anchor.scale);
    EXPECT_EQ(actual.shift, anchor.shift);
    EXPECT_EQ(actual.floor, anchor.floor);
    EXPECT_EQ(actual.corr, anchor.corr);
    EXPECT_EQ(actual.samples, anchor.samples);
    EXPECT_EQ(actual.depth.valid, anchor.depth.valid);
    EXPECT_EQ(actual.depth.scale, anchor.depth.scale);
    EXPECT_EQ(actual.depth.shift, anchor.depth.shift);
    EXPECT_EQ(actual.depth.corr, anchor.depth.corr);
    EXPECT_EQ(actual.depth.samples, anchor.depth.samples);
    auto mismatch = original;
    ++mismatch.hash;
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, mismatch));
    mismatch = original;
    ++mismatch.version;
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, mismatch));
    std::ofstream(sidecar) << "{invalid";
    EXPECT_FALSE(readDepthAnchorSidecar(sidecar, original));
}

TEST_F(DepthAnchorSetupTest, FingerprintStillTracksMetadataAndPose) {
    const auto path = directory / "view.png";
    std::ofstream(path) << "depth";
    const auto cam = camera(path);
    const auto original = computeAnchorFingerprint(means, {cam});
    const auto mtime = std::filesystem::last_write_time(path);
    std::filesystem::last_write_time(path, mtime + std::chrono::seconds(1));
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
    std::filesystem::last_write_time(path, mtime);
    cam->translate(Tensor::from_vector({1.f, 0.f, 0.f}, {3}, Device::CPU));
    EXPECT_NE(computeAnchorFingerprint(means, {cam}), original);
}

TEST_F(DepthAnchorSetupTest, DamagedDepthPropagatesDecodeError) {
    const auto path = directory / "view.tiff";
    std::ofstream(path) << "not an image\n";
    auto cam = camera(path);
    // The caller must receive the decoder error after the fit workers have joined.
    EXPECT_THROW((void)computeRawDepthAnchors(means, {cam}, -1, 0), std::exception);
}

TEST_F(DepthAnchorSetupTest, ProgressFailurePropagatesWithIdleWorkers) {
    const auto path = directory / "view.png";
    std::vector<std::uint16_t> prior(64 * 48, 0);
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 1));
    auto cam = camera(path);
    EXPECT_THROW((void)computeRawDepthAnchors(means, {cam}, -1, 0,
                                              [](std::size_t, std::size_t) { throw std::runtime_error("progress failed"); }),
                 std::runtime_error);
}

TEST_F(DepthAnchorSetupTest, MissingAndZeroDepthRemainEmpty) {
    EXPECT_TRUE(computeRawDepthAnchors(means, {nullptr, camera({})}, -1, 0).empty());
    const auto path = directory / "view.png";
    std::vector<std::uint16_t> prior(64 * 48, 0);
    ASSERT_TRUE(save_png(path, prior.data(), 64, 48, 1, 16, 1));
    std::size_t calls = 0;
    EXPECT_TRUE(computeRawDepthAnchors(means, {nullptr, camera({}), camera(path)}, -1, 0,
                                       [&](std::size_t completed, std::size_t total) {
                                           EXPECT_EQ(completed, 1);
                                           EXPECT_EQ(total, 1);
                                           ++calls;
                                       })
                    .empty());
    EXPECT_EQ(calls, 1);
    EXPECT_TRUE(computeRawDepthAnchors(Tensor(), {camera(path)}, -1, 0).empty());
}

// The anchor must come from the surface the camera sees. The sparse cloud also holds points behind that surface on
// the same rays; fitting the prior against them made every target too far. Here the hidden points are the
// majority, so an anchor fitted against the whole cloud lands on them (shift near 3) instead of the surface.
TEST(DepthAnchorFit, UsesOnlyThePointsTheCameraObserved) {
    constexpr int width = 64;
    constexpr int height = 48;
    constexpr float focal = 50.0f;
    const auto surface_depth = [](const float u) { return 2.0f + 2.0f * u / width; };

    const auto directory = std::filesystem::temp_directory_path() / "lfs_depth_anchor_visible";
    std::filesystem::create_directories(directory);
    const auto depth_path = directory / "view.png";
    std::vector<std::uint16_t> prior(static_cast<size_t>(width) * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            prior[static_cast<size_t>(y) * width + x] =
                static_cast<std::uint16_t>(std::lround(surface_depth(x + 0.5f) / 10.0f * 65535.0f));
    ASSERT_TRUE(lfs::core::save_png(depth_path, prior.data(), width, height, 1, 16, 1));

    auto R = Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, Device::CPU);
    auto T = Tensor::zeros({3}, Device::CPU);
    auto camera = std::make_shared<lfs::core::Camera>(
        R, T, focal, focal, width / 2.0f, height / 2.0f, Tensor(), Tensor(), lfs::core::CameraModelType::PINHOLE,
        "view.png", std::filesystem::path{}, std::filesystem::path{}, width, height, 0, 0, depth_path);
    camera->set_image_dimensions(width, height);

    std::vector<lfs::core::Camera::SfmObservation> observations;
    std::vector<float> cloud;
    for (int y = 1; y < height; y += 2) {
        for (int x = 1; x < width; x += 2) {
            const float u = x + 0.5f;
            const float v = y + 0.5f;
            const float rx = (u - width / 2.0f) / focal;
            const float ry = (v - height / 2.0f) / focal;
            const float z = surface_depth(u);
            observations.push_back({u, v, rx * z, ry * z, z});
            cloud.insert(cloud.end(), {rx * z, ry * z, z});
            for (int k = 0; k < 3; ++k) {
                const float hidden = z + 3.0f + 0.01f * k;
                cloud.insert(cloud.end(), {rx * hidden, ry * hidden, hidden});
            }
        }
    }
    camera->set_sfm_observations(std::move(observations));
    const auto means = Tensor::from_vector(cloud, {cloud.size() / 3, size_t{3}}, Device::CUDA);

    const auto anchors = lfs::training::computeRawDepthAnchors(means, {camera}, -1, 0);
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(anchors.contains("view.png"));
    const auto& depth = anchors.at("view.png").depth;
    ASSERT_TRUE(depth.valid);
    EXPECT_NEAR(depth.scale, 10.0f, 0.1f);
    EXPECT_NEAR(depth.shift, 0.0f, 0.05f);
}

namespace {
    // Two stacked splats at the given camera depths; the camera sits 3 m from z = 0.
    std::unique_ptr<SplatData> make_stacked_splats(const float near_depth, const float far_depth, const float opacity_logit = 1.f) {
        auto means = Tensor::from_vector({0.f, 0.f, near_depth - 3.f, 0.f, 0.f, far_depth - 3.f}, {2, 3}, Device::CUDA);
        auto rotations = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f}, {2, 4}, Device::CUDA);
        return std::make_unique<SplatData>(
            0, means, Tensor::full({2, 1, 3}, 0.5f, Device::CUDA), Tensor::zeros({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({std::log(0.05f), std::log(0.05f), std::log(0.001f), std::log(0.05f), std::log(0.05f), std::log(0.001f)}, {2, 3}, Device::CUDA),
            rotations, Tensor::full({2}, opacity_logit, Device::CUDA), 1.f);
    }

    double depth_distortion_value(const RenderOutput& output, const std::vector<double>* fixed_denom = nullptr) {
        const auto s1 = output.depth.cpu().contiguous();
        const auto s2 = output.depth_sq.cpu().contiguous();
        const auto alpha = output.alpha.cpu().contiguous();
        double sum = 0.0;
        const double eps2 = std::pow(double(lfs::training::kernels::kDepthDistortionRelEpsilon), 2);
        const double tau = double(lfs::training::kernels::kDepthDistortionRelSaturation);
        const double floor_d = double(lfs::training::kernels::kDepthDistortionDepthFloor);
        for (size_t i = 0; i < alpha.numel(); ++i) {
            const double a = alpha.ptr<float>()[i];
            const double s1v = s1.ptr<float>()[i];
            if (a <= lfs::training::kernels::kDepthDistortionMinAlpha || s1v <= 0.0)
                continue;
            const double e = s1v / a;
            if (e <= lfs::training::kernels::kDepthDistortionMinExpectedDepth)
                continue;
            const double s2v = s2.ptr<float>()[i];
            const double denom = fixed_denom ? (*fixed_denom)[i] : std::max(e, floor_d);
            const double var = std::max(s2v / a - e * e, 0.0);
            const double r2 = var / (denom * denom);
            if (r2 > 1.0e-6) {
                const double rho = std::sqrt(r2 + eps2);
                sum += tau * std::log(1.0 + rho / tau);
            }
        }
        return sum / static_cast<double>(alpha.numel());
    }
} // namespace

TEST_F(GsplatRasterizerTest, RenderedSquaredDepthAccumulatesLikeDepth) {
    auto camera = make_camera(96, 64);
    auto splat = make_stacked_splats(3.f, 3.f);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(r.has_value()) << r.error();
    ASSERT_TRUE(r->first.depth_sq.is_valid());
    AdamConfig config;
    config.initial_capacity = 2;
    AdamOptimizer optimizer(*splat, config);
    optimizer.allocate_gradients(2);
    // The forward holds the arena frame until its backward releases it.
    gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image), Tensor::zeros_like(r->first.alpha), *splat, optimizer);
    const auto s1 = r->first.depth.cpu().contiguous();
    const auto s2 = r->first.depth_sq.cpu().contiguous();
    const auto alpha = r->first.alpha.cpu().contiguous();
    const size_t center = 32 * 96 + 48;
    ASSERT_GT(alpha.ptr<float>()[center], 0.5f);
    EXPECT_NEAR(s1.ptr<float>()[center] / alpha.ptr<float>()[center], 3.f, 1e-3f);
    EXPECT_NEAR(s2.ptr<float>()[center] / alpha.ptr<float>()[center], 9.f, 5e-3f);
}

TEST_F(GsplatRasterizerTest, DepthDistortionGradientsMatchFiniteDifferences) {
    using lfs::training::kernels::launch_depth_distortion_loss;
    auto camera = make_camera(96, 64);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    constexpr float near_depth = 3.f;
    constexpr float far_depth = 3.06f;

    auto splat = make_stacked_splats(near_depth, far_depth);
    auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(r.has_value()) << r.error();
    auto depth = r->first.depth.squeeze(0).contiguous();
    auto depth_sq = r->first.depth_sq.squeeze(0).contiguous();
    auto alpha = r->first.alpha.squeeze(0).contiguous();
    std::vector<double> base_denom(alpha.numel(), double(lfs::training::kernels::kDepthDistortionDepthFloor));
    {
        const auto s1_h = depth.cpu();
        const auto a_h = alpha.cpu();
        const double floor_d = double(lfs::training::kernels::kDepthDistortionDepthFloor);
        for (size_t i = 0; i < alpha.numel(); ++i) {
            const double a = a_h.ptr<float>()[i];
            const double s1v = s1_h.ptr<float>()[i];
            if (a > 0.0 && s1v > 0.0)
                base_denom[i] = std::max(s1v / a, floor_d);
        }
    }
    const auto value_at = [&](const float a, const float b, const float logit) {
        auto model = make_stacked_splats(a, b, logit);
        auto out = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(out.has_value());
        AdamConfig config;
        config.initial_capacity = 2;
        AdamOptimizer optimizer(*model, config);
        optimizer.allocate_gradients(2);
        gsplat_rasterize_backward(out->second, Tensor::zeros_like(out->first.image), Tensor::zeros_like(out->first.alpha), *model, optimizer);
        return depth_distortion_value(out->first, &base_denom);
    };
    auto grad_depth = Tensor::zeros(depth.shape(), Device::CUDA);
    auto grad_alpha = Tensor::zeros(depth.shape(), Device::CUDA);
    auto grad_depth_sq = Tensor::empty(depth.shape(), Device::CUDA);
    launch_depth_distortion_loss(depth.ptr<float>(), depth_sq.ptr<float>(), alpha.ptr<float>(), grad_depth.ptr<float>(),
                                 grad_depth_sq.ptr<float>(), grad_alpha.ptr<float>(), 96, 64, 1.f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    AdamConfig config;
    config.initial_capacity = 2;
    AdamOptimizer optimizer(*splat, config);
    optimizer.allocate_gradients(2);
    gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image), grad_alpha, *splat, optimizer, {}, {}, {},
                              grad_depth, {}, 0.f, {}, {}, grad_depth_sq);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto means_grad = optimizer.get_grad(ParamType::Means).cpu().contiguous();
    const auto opacity_grad = optimizer.get_grad(ParamType::Opacity).cpu().contiguous();

    constexpr float step = 0.002f;
    const double near_numeric = (value_at(near_depth + step, far_depth, 1.f) - value_at(near_depth - step, far_depth, 1.f)) / (2.0 * step);
    const double far_numeric = (value_at(near_depth, far_depth + step, 1.f) - value_at(near_depth, far_depth - step, 1.f)) / (2.0 * step);
    EXPECT_NEAR(means_grad.ptr<float>()[2], near_numeric, 0.1 * std::abs(near_numeric));
    EXPECT_NEAR(means_grad.ptr<float>()[5], far_numeric, 0.1 * std::abs(far_numeric));
    // Moving apart must raise the loss, so the descent direction pulls the two together.
    EXPECT_LT(means_grad.ptr<float>()[2], 0.f);
    EXPECT_GT(means_grad.ptr<float>()[5], 0.f);

    constexpr float logit_step = 0.02f;
    const double opacity_numeric = (value_at(near_depth, far_depth, 1.f + logit_step) - value_at(near_depth, far_depth, 1.f - logit_step)) / (2.0 * logit_step);
    const double opacity_sum = opacity_grad.ptr<float>()[0] + opacity_grad.ptr<float>()[1];
    EXPECT_NEAR(opacity_sum, opacity_numeric, 0.15 * std::abs(opacity_numeric) + 1e-5);
}

TEST_F(GsplatRasterizerTest, DepthDistortionHasZeroNetDepthDriftAndSymmetricOpacity) {
    using lfs::training::kernels::launch_depth_distortion_loss;
    auto camera = make_camera(96, 64);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    auto splat = make_stacked_splats(3.0f, 3.6f, 0.2f);
    auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(r.has_value()) << r.error();

    auto depth = r->first.depth.squeeze(0).contiguous();
    auto depth_sq = r->first.depth_sq.squeeze(0).contiguous();
    auto alpha = r->first.alpha.squeeze(0).contiguous();
    auto grad_depth = Tensor::zeros(depth.shape(), Device::CUDA);
    auto grad_alpha = Tensor::zeros(depth.shape(), Device::CUDA);
    auto grad_depth_sq = Tensor::empty(depth.shape(), Device::CUDA);
    launch_depth_distortion_loss(depth.ptr<float>(), depth_sq.ptr<float>(), alpha.ptr<float>(), grad_depth.ptr<float>(),
                                 grad_depth_sq.ptr<float>(), grad_alpha.ptr<float>(), 96, 64, 1.f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    AdamConfig config;
    config.initial_capacity = 2;
    AdamOptimizer optimizer(*splat, config);
    optimizer.allocate_gradients(2);
    gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image), grad_alpha, *splat, optimizer, {}, {}, {},
                              grad_depth, {}, 0.f, {}, {}, grad_depth_sq);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto means_grad = optimizer.get_grad(ParamType::Means).cpu().contiguous();
    const auto opacity_grad = optimizer.get_grad(ParamType::Opacity).cpu().contiguous();

    EXPECT_LT(means_grad.ptr<float>()[2], 0.f);
    EXPECT_GT(means_grad.ptr<float>()[5], 0.f);
    EXPECT_NEAR(means_grad.ptr<float>()[2] + means_grad.ptr<float>()[5], 0.f,
                0.05f * std::abs(means_grad.ptr<float>()[2]) + 1e-6f);
    EXPECT_LT(opacity_grad.ptr<float>()[0], 0.f) << "dominant front layer must preserve opacity";
    EXPECT_GT(opacity_grad.ptr<float>()[1], 0.f) << "subordinate back layer must be suppressed";
}

TEST_F(GsplatRasterizerTest, DepthDistortionSkipsDepthEdgesAndThinAlpha) {
    using lfs::training::kernels::launch_depth_distortion_loss;
    // Pixels: a one-layer surface, a 5 cm stack, two surfaces 1 m apart, a transparent one.
    auto s1 = Tensor::from_vector({3.f, 3.05f * 0.9f, 3.5f * 0.9f, 3.f * 0.2f}, {1, 4}, Device::CUDA);
    auto s2 = Tensor::from_vector({9.f, (3.f * 3.f + 3.1f * 3.1f) * 0.45f, (9.f + 16.f) * 0.45f, 9.f * 0.2f}, {1, 4}, Device::CUDA);
    auto alpha = Tensor::from_vector({1.f, 0.9f, 0.9f, 0.2f}, {1, 4}, Device::CUDA);
    auto gd = Tensor::zeros({1, 4}, Device::CUDA);
    auto ga = Tensor::zeros({1, 4}, Device::CUDA);
    auto gs = Tensor::empty({1, 4}, Device::CUDA);
    launch_depth_distortion_loss(s1.ptr<float>(), s2.ptr<float>(), alpha.ptr<float>(), gd.ptr<float>(), gs.ptr<float>(), ga.ptr<float>(), 4, 1, 4.f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g = gs.cpu().contiguous();
    EXPECT_EQ(g.ptr<float>()[0], 0.f) << "a single thin layer has zero variance";
    EXPECT_GT(g.ptr<float>()[1], 0.f) << "a stack on a surface must be penalized";
    EXPECT_GT(g.ptr<float>()[2], 0.f) << "smooth saturation keeps gradient nonzero even at 1 m separation";
    EXPECT_LT(g.ptr<float>()[2], g.ptr<float>()[1]) << "saturation tapers the slope at large separation";
    EXPECT_EQ(g.ptr<float>()[3], 0.f) << "a transparent pixel has no surface to thin";

    // Target-depth discontinuities mask distortion around edges.
    auto target = Tensor::from_vector({0.3f, 0.3f, 0.3f, 0.5f}, {1, 4}, Device::CUDA);
    gd.zero_();
    ga.zero_();
    launch_depth_distortion_loss(
        s1.ptr<float>(), s2.ptr<float>(), alpha.ptr<float>(), gd.ptr<float>(), gs.ptr<float>(), ga.ptr<float>(),
        4, 1, 4.f, nullptr, nullptr, nullptr, nullptr, 0.f, target.ptr<float>(), 10.f, 0.f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g_edge = gs.cpu().contiguous();
    EXPECT_GT(g_edge.ptr<float>()[1], 0.f) << "interior pixel with smooth target depth stays active";
    EXPECT_EQ(g_edge.ptr<float>()[2], 0.f) << "neighboring >3.5% target depth jump must mask distortion";
}

TEST_F(GsplatRasterizerTest, MedianDepthAndMeanMedianGradientsMatchFiniteDifferences) {
    using lfs::training::kernels::launch_depth_distortion_loss;
    auto camera = make_camera(96, 64);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    constexpr float near_depth = 3.0f;
    constexpr float far_depth = 3.4f;
    // logit = -0.2 => sigmoid = 0.4502: T drops below 0.5 at the second (far) splat.
    constexpr float logit = -0.2f;

    const auto mean_median_loss_at = [&](const float a, const float b) {
        auto model = make_stacked_splats(a, b, logit);
        auto r = gsplat_rasterize_forward(camera, *model, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(r.has_value());
        EXPECT_TRUE(r->first.median_depth.is_valid());
        AdamConfig config;
        config.initial_capacity = 2;
        AdamOptimizer optimizer(*model, config);
        optimizer.allocate_gradients(2);
        gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image), Tensor::zeros_like(r->first.alpha), *model, optimizer);

        const auto s1 = r->first.depth.cpu().contiguous();
        const auto alpha = r->first.alpha.cpu().contiguous();
        const auto med = r->first.median_depth.cpu().contiguous();
        const double eps = double(lfs::training::kernels::kDepthDistortionMeanMedianEpsilon);
        double sum = 0.0;
        for (size_t i = 0; i < alpha.numel(); ++i) {
            const double av = alpha.ptr<float>()[i];
            const double s1v = s1.ptr<float>()[i];
            const double mv = med.ptr<float>()[i];
            if (av <= lfs::training::kernels::kDepthDistortionMinAlpha || s1v <= 0.0 || mv <= 1.0e-4)
                continue;
            const double e = s1v / av;
            if (e <= lfs::training::kernels::kDepthDistortionMinExpectedDepth)
                continue;
            const double u = std::log(e) - std::log(mv);
            sum += std::sqrt(u * u + eps * eps) - eps;
        }
        return sum / static_cast<double>(alpha.numel());
    };

    auto run_bwd = [&](const bool force_dual) {
        auto splat = make_stacked_splats(near_depth, far_depth, logit);
        auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(r.has_value());
        if (force_dual) {
            r->second.conics_ptr = nullptr;
        }
        auto depth = r->first.depth.squeeze(0).contiguous();
        auto depth_sq = r->first.depth_sq.squeeze(0).contiguous();
        auto alpha = r->first.alpha.squeeze(0).contiguous();
        auto median = r->first.median_depth.squeeze(0).contiguous();
        auto grad_depth = Tensor::zeros(depth.shape(), Device::CUDA);
        auto grad_alpha = Tensor::zeros(depth.shape(), Device::CUDA);
        auto grad_depth_sq = Tensor::empty(depth.shape(), Device::CUDA);
        auto grad_median = Tensor::zeros(depth.shape(), Device::CUDA);
        launch_depth_distortion_loss(
            depth.ptr<float>(), depth_sq.ptr<float>(), alpha.ptr<float>(),
            grad_depth.ptr<float>(), grad_depth_sq.ptr<float>(), grad_alpha.ptr<float>(),
            96, 64, 0.f, nullptr, nullptr, median.ptr<float>(), grad_median.ptr<float>(), 1.f);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        AdamConfig config;
        config.initial_capacity = 2;
        AdamOptimizer optimizer(*splat, config);
        optimizer.allocate_gradients(2);
        gsplat_rasterize_backward(
            r->second, Tensor::zeros_like(r->first.image), grad_alpha, *splat, optimizer,
            {}, {}, {}, grad_depth, {}, 0.f, {}, {}, grad_depth_sq, -1, grad_median);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return optimizer.get_grad(ParamType::Means).cpu().contiguous();
    };

    const auto splat_means = run_bwd(false);
    const auto dual_means = run_bwd(true);
    constexpr float step = 0.002f;
    const double near_num = (mean_median_loss_at(near_depth + step, far_depth) - mean_median_loss_at(near_depth - step, far_depth)) / (2.0 * step);
    const double far_num = (mean_median_loss_at(near_depth, far_depth + step) - mean_median_loss_at(near_depth, far_depth - step)) / (2.0 * step);

    EXPECT_NEAR(splat_means.ptr<float>()[2], near_num, 0.1 * std::abs(near_num));
    EXPECT_NEAR(splat_means.ptr<float>()[5], far_num, 0.1 * std::abs(far_num));
    EXPECT_NEAR(dual_means.ptr<float>()[2], splat_means.ptr<float>()[2], 1e-4f);
    EXPECT_NEAR(dual_means.ptr<float>()[5], splat_means.ptr<float>()[5], 1e-4f);
    // Moving near closer (or far farther) increases |log(mean) - log(median)|.
    EXPECT_LT(splat_means.ptr<float>()[2], 0.f);
    EXPECT_GT(splat_means.ptr<float>()[5], 0.f);
}

TEST_F(GsplatRasterizerTest, LogTransmittanceMedianDepthGradientsMatchFiniteDifferences) {
    auto camera = make_camera(96, 64);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    constexpr int kCenterPix = 32 * 96 + 48;

    // 1-splat case: T_0=1.0 crosses 0.5 at first splat -> median == d_0, zero opacity grad.
    {
        auto make_one = [&](float z, float logit) {
            auto means = Tensor::from_vector({0.f, 0.f, z - 3.f}, {1, 3}, Device::CUDA);
            auto rots = Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            return std::make_unique<SplatData>(
                0, means, Tensor::full({1, 1, 3}, 0.5f, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
                Tensor::from_vector({std::log(0.05f), std::log(0.05f), std::log(0.001f)}, {1, 3}, Device::CUDA),
                rots, Tensor::full({1}, logit, Device::CUDA), 1.f);
        };
        auto run_one = [&](bool force_dual) {
            auto splat = make_one(3.1f, 1.0f);
            auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
            EXPECT_TRUE(r.has_value());
            if (force_dual)
                r->second.conics_ptr = nullptr;
            std::vector<float> gm1_host(64 * 96, 0.f);
            gm1_host[kCenterPix] = 1.0f;
            auto grad_med = Tensor::from_vector(gm1_host, {64, 96}, Device::CUDA);
            AdamConfig config;
            config.initial_capacity = 1;
            AdamOptimizer optimizer(*splat, config);
            optimizer.allocate_gradients(1);
            gsplat_rasterize_backward(
                r->second, Tensor::zeros_like(r->first.image), Tensor::zeros_like(r->first.alpha),
                *splat, optimizer, {}, {}, {}, {}, {}, 0.f, {}, {}, {}, -1, grad_med);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::pair{optimizer.get_grad(ParamType::Means).cpu().contiguous(),
                             optimizer.get_grad(ParamType::Opacity).cpu().contiguous()};
        };
        const auto [gm_s, go_s] = run_one(false);
        const auto [gm_d, go_d] = run_one(true);
        EXPECT_NEAR(gm_s.ptr<float>()[2], 1.0f, 2e-3f);
        EXPECT_NEAR(gm_d.ptr<float>()[2], 1.0f, 2e-3f);
        EXPECT_NEAR(go_s.ptr<float>()[0], 0.0f, 1e-5f);
        EXPECT_NEAR(go_d.ptr<float>()[0], 0.0f, 1e-5f);
    }

    // 3-splat case: sigmoid(-0.9) ~ 0.289 -> T0=1, T1=0.711, T2=0.5055, T3=0.3594 < 0.5.
    // Splat 0 is strictly upstream, splat 1 is prev_depth, splat 2 is med_id.
    constexpr std::array<float, 3> kDepths = {2.6f, 3.0f, 3.5f};
    constexpr float kLogit = -0.9f;
    auto make_three = [&](std::array<float, 3> dz, std::array<float, 3> dl) {
        auto means = Tensor::from_vector(
            {0.f, 0.f, dz[0] - 3.f, 0.f, 0.f, dz[1] - 3.f, 0.f, 0.f, dz[2] - 3.f}, {3, 3}, Device::CUDA);
        auto rots = Tensor::from_vector(
            {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f}, {3, 4}, Device::CUDA);
        auto scales = Tensor::from_vector(
            {std::log(0.05f), std::log(0.05f), std::log(0.001f),
             std::log(0.05f), std::log(0.05f), std::log(0.001f),
             std::log(0.05f), std::log(0.05f), std::log(0.001f)},
            {3, 3}, Device::CUDA);
        auto opacs = Tensor::from_vector({dl[0], dl[1], dl[2]}, {3}, Device::CUDA);
        return std::make_unique<SplatData>(
            0, means, Tensor::full({3, 1, 3}, 0.5f, Device::CUDA), Tensor::zeros({3, 0, 3}, Device::CUDA),
            scales, rots, opacs, 1.f);
    };
    auto eval_med_center = [&](std::array<float, 3> dz, std::array<float, 3> dl) {
        auto splat = make_three(dz, dl);
        auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(r.has_value());
        AdamConfig cfg;
        cfg.initial_capacity = 3;
        AdamOptimizer opt(*splat, cfg);
        opt.allocate_gradients(3);
        gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image), Tensor::zeros_like(r->first.alpha), *splat, opt);
        return static_cast<double>(r->first.median_depth.cpu().contiguous().ptr<float>()[kCenterPix]);
    };
    auto run_three = [&](bool force_dual) {
        auto splat = make_three(kDepths, {kLogit, kLogit, kLogit});
        auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(r.has_value());
        if (force_dual)
            r->second.conics_ptr = nullptr;
        auto grad_med = Tensor::zeros({64, 96}, Device::CUDA);
        Tensor::from_vector({1.0f}, {1}, Device::CUDA);
        std::vector<float> gm_host(64 * 96, 0.f);
        gm_host[kCenterPix] = 1.0f;
        grad_med = Tensor::from_vector(gm_host, {64, 96}, Device::CUDA);
        AdamConfig cfg;
        cfg.initial_capacity = 3;
        AdamOptimizer opt(*splat, cfg);
        opt.allocate_gradients(3);
        gsplat_rasterize_backward(
            r->second, Tensor::zeros_like(r->first.image), Tensor::zeros_like(r->first.alpha),
            *splat, opt, {}, {}, {}, {}, {}, 0.f, {}, {}, {}, -1, grad_med);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::pair{opt.get_grad(ParamType::Means).cpu().contiguous(),
                         opt.get_grad(ParamType::Opacity).cpu().contiguous()};
    };

    const auto [gm_s, go_s] = run_three(false);
    const auto [gm_d, go_d] = run_three(true);
    constexpr float eps_z = 2e-3f;
    constexpr float eps_o = 5e-3f;
    for (int i = 0; i < 3; ++i) {
        auto dp = kDepths, dm = kDepths;
        dp[i] += eps_z;
        dm[i] -= eps_z;
        const double fd_z = (eval_med_center(dp, {kLogit, kLogit, kLogit}) - eval_med_center(dm, {kLogit, kLogit, kLogit})) / (2.0 * eps_z);
        EXPECT_NEAR(gm_s.ptr<float>()[3 * i + 2], fd_z, std::max(1e-4, 2e-3 * std::abs(fd_z))) << "splat z " << i;
        EXPECT_NEAR(gm_d.ptr<float>()[3 * i + 2], fd_z, std::max(1e-4, 2e-3 * std::abs(fd_z))) << "dual z " << i;

        std::array<float, 3> lp{kLogit, kLogit, kLogit}, lm{kLogit, kLogit, kLogit};
        lp[i] += eps_o;
        lm[i] -= eps_o;
        const double fd_o = (eval_med_center(kDepths, lp) - eval_med_center(kDepths, lm)) / (2.0 * eps_o);
        EXPECT_NEAR(go_s.ptr<float>()[i], fd_o, std::max(2e-4, 2e-3 * std::abs(fd_o))) << "splat opac " << i;
        EXPECT_NEAR(go_d.ptr<float>()[i], fd_o, std::max(2e-4, 2e-3 * std::abs(fd_o))) << "dual opac " << i;
    }
    EXPECT_LT(go_s.ptr<float>()[0], 0.0f) << "upstream opacity must get negative grad";
    EXPECT_LT(go_s.ptr<float>()[1], 0.0f) << "prev opacity must get negative grad";
    EXPECT_LT(go_s.ptr<float>()[2], 0.0f) << "crossing opacity must get negative grad";
}

TEST_F(GsplatRasterizerTest, FreeSpaceOpacityGradientsMatchFiniteDifferences) {
    auto camera = make_camera(96, 64);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    constexpr float floater_z = 2.0f;
    constexpr float surface_z = 3.0f;
    constexpr float fs_limit = 2.8f;
    constexpr float fs_weight = 1.0f;

    auto run_free_space = [&](const float floater_logit, const bool force_dual) {
        auto splat = make_stacked_splats(floater_z, surface_z, floater_logit);
        auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(r.has_value());
        if (force_dual) {
            r->second.conics_ptr = nullptr;
        }
        auto lim = Tensor::full({64, 96}, fs_limit, Device::CUDA);
        auto w = Tensor::full({64, 96}, fs_weight / float(96 * 64), Device::CUDA);
        AdamConfig config;
        config.initial_capacity = 2;
        AdamOptimizer optimizer(*splat, config);
        optimizer.allocate_gradients(2);
        gsplat_rasterize_backward(
            r->second, Tensor::zeros_like(r->first.image), Tensor::zeros_like(r->first.alpha),
            *splat, optimizer, {}, {}, {}, {}, {}, 0.f, {}, {}, {}, -1, {}, lim, w);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return optimizer.get_grad(ParamType::Opacity).cpu().contiguous();
    };

    // Analytical vs FD for non-saturated floater (logit = 0 => sigmoid = 0.5):
    // L_fs(logit) = sum_{pix} (opac(logit) * vis_pix) * (fs_weight / Npix).
    const auto splat_opac_0 = run_free_space(0.0f, false);
    const auto dual_opac_0 = run_free_space(0.0f, true);
    EXPECT_GT(splat_opac_0.ptr<float>()[0], 0.f) << "floater inside free space must get positive opacity grad";
    EXPECT_EQ(splat_opac_0.ptr<float>()[1], 0.f) << "surface beyond free_space_limit must get zero grad";
    EXPECT_NEAR(dual_opac_0.ptr<float>()[0], splat_opac_0.ptr<float>()[0], 1e-5f);
    EXPECT_EQ(dual_opac_0.ptr<float>()[1], 0.f);

    // Check against finite differences using an independent forward pass with splat 0 alone.
    auto single_vis_sum = [&](const float logit) {
        auto one = make_single_splat({0.f, 0.f, floater_z - 3.f}, {std::log(0.05f), std::log(0.05f), std::log(0.001f)}, {1.f, 0.f, 0.f, 0.f});
        EXPECT_EQ(cudaMemcpy(one.opacity_raw().ptr<float>(), &logit, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        auto out = gsplat_rasterize(camera, one, bg, 1.f, false, GsplatRenderMode::RGB, true);
        const auto a = out.alpha.cpu().contiguous();
        double sum = 0.0;
        for (size_t i = 0; i < a.numel(); ++i)
            sum += a.ptr<float>()[i];
        return sum * double(fs_weight) / double(96 * 64);
    };
    constexpr float dl = 0.01f;
    const double fd_opac = (single_vis_sum(dl) - single_vis_sum(-dl)) / (2.0 * dl);
    EXPECT_NEAR(splat_opac_0.ptr<float>()[0], fd_opac, 0.05 * std::abs(fd_opac) + 1e-6);

    // Saturated floater (logit = 10 => opac * vis > 0.999) must still receive suppression gradient.
    const auto splat_sat = run_free_space(10.0f, false);
    const auto dual_sat = run_free_space(10.0f, true);
    EXPECT_GT(splat_sat.ptr<float>()[0], 0.f);
    EXPECT_NEAR(dual_sat.ptr<float>()[0], splat_sat.ptr<float>()[0], 1e-7f);
}

TEST_F(GsplatRasterizerTest, MetricDepthLossDeadbandHuberAndEdges) {
    using lfs::training::kernels::DepthAnchor;
    using lfs::training::kernels::depth_loss_partial_count;
    using lfs::training::kernels::launch_build_free_space_map;
    using lfs::training::kernels::launch_metric_depth_loss;

    constexpr int W = 16, H = 16;
    DepthAnchor anchor{};
    anchor.valid = true;
    anchor.metric_exact = true;
    anchor.model = 1;
    anchor.scale = 10.0f;
    anchor.shift = 0.0f;

    std::vector<float> target_h(W * H, 0.30f); // 3.0 m
    for (int y = 0; y < H; ++y)
        for (int x = 10; x < W; ++x)
            target_h[y * W + x] = 0.50f; // 5.0 m step at x=10

    auto target = Tensor::from_vector(target_h, {H, W}, Device::CUDA);
    auto alpha = Tensor::full({H, W}, 0.95f, Device::CUDA);
    auto grad_d = Tensor::empty({H, W}, Device::CUDA);
    auto grad_a = Tensor::empty({H, W}, Device::CUDA);
    auto grad_m = Tensor::empty({H, W}, Device::CUDA);
    auto loss_out = Tensor::zeros({1}, Device::CUDA);
    auto partials = Tensor::empty({depth_loss_partial_count(W * H)}, Device::CUDA);

    // 1) Deadband: e = 3.01 m / 5.02 m (within max(1.5cm, 0.8%*d) deadband) => zero gradient everywhere.
    std::vector<float> med_db_h(W * H, 3.01f);
    std::vector<float> depth_db_h(W * H, 3.01f * 0.95f);
    for (int y = 0; y < H; ++y) {
        for (int x = 10; x < W; ++x) {
            med_db_h[y * W + x] = 5.02f;
            depth_db_h[y * W + x] = 5.02f * 0.95f;
        }
    }
    auto depth_db = Tensor::from_vector(depth_db_h, {H, W}, Device::CUDA);
    auto med_db = Tensor::from_vector(med_db_h, {H, W}, Device::CUDA);
    launch_metric_depth_loss(
        depth_db.ptr<float>(), alpha.ptr<float>(), med_db.ptr<float>(), target.ptr<float>(),
        grad_d.ptr<float>(), grad_a.ptr<float>(), grad_m.ptr<float>(), loss_out.ptr<float>(),
        partials.ptr<float>(), W, H, 1.f, 1.f, 0.f, 0.f, &anchor);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_FLOAT_EQ(loss_out.cpu().ptr<float>()[0], 0.f);
    EXPECT_FLOAT_EQ(grad_d.cpu().ptr<float>()[5 * W + 5], 0.f);
    EXPECT_FLOAT_EQ(grad_m.cpu().ptr<float>()[5 * W + 5], 0.f);

    // 2) Outside deadband (e = 3.50 m, med = 3.50 m): nonzero gradient in interior, zero at edge x=9.
    auto depth_hi = Tensor::full({H, W}, 3.50f * 0.95f, Device::CUDA);
    auto med_hi = Tensor::full({H, W}, 3.50f, Device::CUDA);
    launch_metric_depth_loss(
        depth_hi.ptr<float>(), alpha.ptr<float>(), med_hi.ptr<float>(), target.ptr<float>(),
        grad_d.ptr<float>(), grad_a.ptr<float>(), grad_m.ptr<float>(), loss_out.ptr<float>(),
        partials.ptr<float>(), W, H, 1.f, 1.f, 1.f, 0.f, &anchor);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gd_h = grad_d.cpu().to_vector();
    const auto gm_h = grad_m.cpu().to_vector();
    EXPECT_GT(gd_h[5 * W + 5], 0.f);
    EXPECT_GT(gm_h[5 * W + 5], 0.f);
    EXPECT_FLOAT_EQ(gd_h[5 * W + 9], 0.f) << "depth edge pixel x=9 must not be pulled";
    EXPECT_FLOAT_EQ(gm_h[5 * W + 9], 0.f) << "depth edge pixel x=9 must not be pulled on median";

    // 3) Free-space map: 5x5 local min masks border [0,1] and drops near step; interior gets 3.0 - max(0.10, 0.06*3)=2.82 m.
    auto fs_lim = Tensor::empty({H, W}, Device::CUDA);
    auto fs_w = Tensor::empty({H, W}, Device::CUDA);
    launch_build_free_space_map(target.ptr<float>(), W, H, 10.f, 0.f, 1.f, fs_lim.ptr<float>(), fs_w.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim_h = fs_lim.cpu().to_vector();
    EXPECT_FLOAT_EQ(lim_h[0], 0.f);
    EXPECT_NEAR(lim_h[5 * W + 5], 2.82f, 1e-4f);
    EXPECT_NEAR(lim_h[5 * W + 12], 4.70f, 1e-4f);

    // 4) Free-space map clamped by rendered median_depth so closer solid surfaces are not eroded.
    std::vector<float> med_fs_h(W * H, 0.0f);
    med_fs_h[5 * W + 5] = 2.5f;  // closer solid surface (< 3.0 m prior)
    med_fs_h[5 * W + 12] = 0.0f; // pure haze (no median surface)
    med_fs_h[6 * W + 5] = 3.8f;  // farther than 3.0 m prior
    auto med_fs = Tensor::from_vector(med_fs_h, {H, W}, Device::CUDA);
    launch_build_free_space_map(
        target.ptr<float>(), W, H, 10.f, 0.f, 1.f,
        fs_lim.ptr<float>(), fs_w.ptr<float>(), nullptr, nullptr, nullptr, med_fs.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim_clamped_h = fs_lim.cpu().to_vector();
    EXPECT_NEAR(lim_clamped_h[5 * W + 5], 2.35f, 1e-4f);
    EXPECT_NEAR(lim_clamped_h[5 * W + 12], 4.70f, 1e-4f);
    EXPECT_NEAR(lim_clamped_h[6 * W + 5], 2.82f, 1e-4f);
}

TEST_F(GsplatRasterizerTest, ExpectedRadialDepthBehindCameraHasCorrectGradients) {
    for (const auto model : {lfs::core::CameraModelType::EQUIRECTANGULAR, lfs::core::CameraModelType::FISHEYE, lfs::core::CameraModelType::THIN_PRISM_FISHEYE}) {
        SCOPED_TRACE(static_cast<int>(model));
        constexpr size_t w = 64, h = 48;
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        Camera camera(R, Tensor::zeros({3}, Device::CUDA), 16, 16, 32, 24, {}, {},
                      model, "rear", "", {}, w, h, 0);
        auto splat = make_visible_splat(1);
        const float pos[3] = {3.f, .2f, -.4f};
        ASSERT_EQ(cudaMemcpy(splat->means().ptr<float>(), pos, sizeof(pos), cudaMemcpyHostToDevice), cudaSuccess);
        const float rot[4] = {1.f, .1f, -.15f, .05f};
        ASSERT_EQ(cudaMemcpy(splat->rotation_raw().ptr<float>(), rot, sizeof(rot), cudaMemcpyHostToDevice), cudaSuccess);
        const float scales[3] = {-.3f, -.5f, -1.5f};
        ASSERT_EQ(cudaMemcpy(splat->scaling_raw().ptr<float>(), scales, sizeof(scales), cudaMemcpyHostToDevice), cudaSuccess);

        auto rays_gpu = Tensor::empty({h, w, 3}, Device::CUDA);
        const bool equi = model == lfs::core::CameraModelType::EQUIRECTANGULAR;
        auto K_ray = Tensor::from_vector(
            {equi ? float(w) : 16.f, 0.f, equi ? 0.f : 32.f,
             0.f, equi ? float(h) : 16.f, equi ? 0.f : 24.f,
             0.f, 0.f, 1.f},
            {9}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(
            rays_gpu.ptr<float>(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
            K_ray.ptr<float>(), static_cast<::CameraModelType>(model),
            nullptr, nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto rays_cpu = rays_gpu.cpu();
        const glm::vec3 mean_w{pos[0], pos[1], pos[2]};
        const glm::quat q_norm = glm::normalize(glm::quat{rot[0], rot[1], rot[2], rot[3]});
        const glm::vec3 scl{std::exp(scales[0]), std::exp(scales[1]), std::exp(scales[2])};
        const glm::mat3 R_splat = glm::mat3_cast(q_norm);
        const glm::mat3 S_inv{
            1.f / scl.x, 0.f, 0.f,
            0.f, 1.f / scl.y, 0.f,
            0.f, 0.f, 1.f / scl.z};
        const glm::mat3 M_t = S_inv * glm::transpose(R_splat);
        const glm::vec3 gro = M_t * (-mean_w);

        auto bg = Tensor::full({3}, .7f, Device::CUDA);
        constexpr float kFlattenWeight = 0.6f;
        for (const auto mode : {GsplatRenderMode::ED, GsplatRenderMode::RGB_ED}) {
            AdamConfig cfg;
            cfg.initial_capacity = 1;
            AdamOptimizer opt(*splat, cfg);
            opt.allocate_gradients(1);
            auto r = gsplat_rasterize_forward(camera, *splat, bg, 0, 0, 0, 0, 1.f, false, mode, true);
            ASSERT_TRUE(r.has_value());
            auto alpha = r->first.alpha.cpu(), depth = r->first.depth.cpu();
            std::vector<float> weights(w * h, 0.f);
            int count = 0;
            for (size_t i = 0; i < weights.size(); ++i)
                if (alpha.ptr<float>()[i] > .2f) {
                    weights[i] = 1.f;
                    ++count;
                    const glm::vec3 rd{
                        rays_cpu.ptr<float>()[3 * i + 0],
                        rays_cpu.ptr<float>()[3 * i + 1],
                        rays_cpu.ptr<float>()[3 * i + 2]};
                    const glm::vec3 grd = M_t * rd;
                    const float t_hit = -glm::dot(grd, gro) / glm::dot(grd, grd);
                    EXPECT_NEAR(depth.ptr<float>()[i], t_hit > 0.f ? t_hit : 0.f, 2e-5f);
                }
            if (count <= 10) {
                release_ctx_arena(r->second);
                FAIL() << "Insufficient rear-hemisphere coverage: " << count;
            }
            for (auto& weight : weights)
                weight /= count;
            auto gd = Tensor::from_vector(weights, {h, w}, Device::CUDA);
            gsplat_rasterize_backward(r->second, {}, {}, *splat, opt, {}, {}, {}, gd, {}, kFlattenWeight);
            auto gm = opt.get_grad(ParamType::Means).cpu();
            auto gq = opt.get_grad(ParamType::Rotation).cpu();
            auto go = opt.get_grad(ParamType::Opacity).cpu();
            auto gs = opt.get_grad(ParamType::Scaling).cpu();
            EXPECT_NEAR(go.ptr<float>()[0], 0.f, 1e-5f);

            auto objective = [&](const bool include_flatten) {
                auto out = gsplat_rasterize(camera, *splat, bg, 1.f, false, mode, true);
                auto d = out.depth.cpu();
                double sum = 0.0;
                for (size_t i = 0; i < weights.size(); ++i)
                    sum += weights[i] * d.ptr<float>()[i];
                if (include_flatten) {
                    auto s_cpu = splat->scaling_raw().cpu();
                    sum += kFlattenWeight * std::exp(s_cpu.ptr<float>()[2]);
                }
                return sum;
            };
            auto check = [&](Tensor& param, const Tensor& grad, const bool include_flatten) {
                auto host = param.cpu();
                for (size_t j = 0; j < param.numel(); ++j) {
                    const float original = host.ptr<float>()[j], eps = 1e-3f;
                    float v = original + eps;
                    ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                    const double plus = objective(include_flatten);
                    v = original - eps;
                    ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                    const double minus = objective(include_flatten);
                    ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &original, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                    const double numeric = (plus - minus) / (2.0 * eps);
                    EXPECT_NEAR(grad.ptr<float>()[j], numeric, 2e-4 + 0.03 * std::abs(numeric)) << "component " << j;
                }
            };
            check(splat->means(), gm, false);
            check(splat->rotation_raw(), gq, false);
            check(splat->scaling_raw(), gs, true);
        }
    }
}

TEST_F(GsplatRasterizerTest, FlatTiltedDiskDepthNormalMatchesPlaneNormal) {
    // 1. Giant 35-degree tilted flat disk: per-pixel ray depth must match plane normal (no spherical-cap bias),
    // and saturated center pixel (opac*vis > 0.999) must still pass depth gradients to means/rotation/scales.
    constexpr size_t w = 64, h = 64;
    auto R_cam = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
    auto T_cam = Tensor::from_vector({0.f, 0.f, 2.f}, {3}, Device::CUDA);
    // Shift principal point to (32.5, 32.5) so pixel (32, 32) center lies directly on optical axis (grayDist == 0).
    Camera camera(R_cam, T_cam, 45.f, 45.f, 32.5f, 32.5f,
                  Tensor::zeros({4}, Device::CPU), Tensor::zeros({4}, Device::CPU),
                  lfs::core::CameraModelType::FISHEYE, "tilted_disk", "", {}, w, h, 0);

    const float half_angle = 0.5f * (35.0f * 3.14159265f / 180.0f);
    auto means = Tensor::from_vector({0.f, 0.f, 0.f}, {1, 3}, Device::CUDA);
    auto rot = Tensor::from_vector({std::cos(half_angle), 0.f, std::sin(half_angle), 0.f}, {1, 4}, Device::CUDA);
    auto scales = Tensor::from_vector({0.0f, 0.0f, std::log(0.001f)}, {1, 3}, Device::CUDA);
    auto sh0 = Tensor::full({1, 1, 3}, 0.5f, Device::CUDA);
    auto shN = Tensor::zeros({1, 0, 3}, Device::CUDA);
    auto opac = Tensor::full({1}, 12.0f, Device::CUDA); // center opac*vis > 0.999
    SplatData disk(0, means, sh0, shN, scales, rot, opac, 1.f);
    auto bg = Tensor::zeros({3}, Device::CUDA);

    auto r = gsplat_rasterize_forward(camera, disk, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(r.has_value()) << r.error();

    const size_t center_idx = 32 * w + 32;
    ASSERT_GT(r->first.alpha.cpu().ptr<float>()[center_idx], 0.9989f);

    // Check normal consistency loss is near zero across the whole tilted disk.
    auto gn = Tensor::zeros(r->first.normal.shape(), Device::CUDA);
    auto gd_nc = Tensor::zeros({h, w}, Device::CUDA);
    auto ga_nc = Tensor::zeros({h, w}, Device::CUDA);
    auto nc_loss = Tensor::zeros({1}, Device::CUDA);
    auto nc_partials = Tensor::empty({lfs::training::kernels::normal_consistency_partial_count(w * h)}, Device::CUDA);
    lfs::training::kernels::launch_normal_consistency_loss(
        r->first.normal.ptr<float>(),
        r->first.depth.squeeze(0).contiguous().ptr<float>(),
        r->first.alpha.squeeze(0).contiguous().ptr<float>(),
        gn.ptr<float>(), gd_nc.ptr<float>(), ga_nc.ptr<float>(),
        nc_loss.ptr<float>(), nc_partials.ptr<float>(),
        static_cast<int>(w), static_cast<int>(h),
        camera.focal_x(), camera.focal_y(), camera.center_x(), camera.center_y(),
        1.0f, nullptr, nullptr, r->second.camera_rays.ptr<float>(), false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_LT(nc_loss.cpu().ptr<float>()[0], 2e-3f)
        << "per-pixel ray depth must eliminate spherical-cap normal consistency bias on flat disks";

    // Now test depth gradients ONLY on the saturated center pixel (32, 32).
    std::vector<float> center_mask(w * h, 0.f);
    center_mask[center_idx] = 1.f;
    auto gd_sat = Tensor::from_vector(center_mask, {h, w}, Device::CUDA);
    AdamConfig cfg;
    cfg.initial_capacity = 1;
    AdamOptimizer opt(disk, cfg);
    opt.allocate_gradients(1);
    gsplat_rasterize_backward(r->second, Tensor::zeros_like(r->first.image),
                              Tensor::zeros_like(r->first.alpha), disk, opt, {}, {}, {}, gd_sat);
    const auto gm = opt.get_grad(ParamType::Means).cpu();
    const auto gq = opt.get_grad(ParamType::Rotation).cpu();
    const auto gs = opt.get_grad(ParamType::Scaling).cpu();
    // Center pixel hits optical axis, moving disk along x shifts ray intersection depth by -tan(35 deg) -> |gm[0]| > 0.5.
    EXPECT_GT(std::abs(gm.ptr<float>()[0]), 0.5f) << "saturated center pixel must still backprop ray depth to means";

    // Shift center pixel off-axis slightly to ensure rotation/scale gradients are also non-trivial and verified by finite diff.
    std::vector<float> off_mask(w * h, 0.f);
    off_mask[center_idx] = 1.f;
    off_mask[(32 + 4) * w + (32 + 5)] = 1.f;
    auto r2 = gsplat_rasterize_forward(camera, disk, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(r2.has_value());
    opt.zero_grad(0);
    auto gd_mix = Tensor::from_vector(off_mask, {h, w}, Device::CUDA);
    gsplat_rasterize_backward(r2->second, Tensor::zeros_like(r2->first.image),
                              Tensor::zeros_like(r2->first.alpha), disk, opt, {}, {}, {}, gd_mix);
    const auto gm2 = opt.get_grad(ParamType::Means).cpu();
    const auto gq2 = opt.get_grad(ParamType::Rotation).cpu();
    const auto gs2 = opt.get_grad(ParamType::Scaling).cpu();
    auto objective = [&]() {
        auto out = gsplat_rasterize(camera, disk, bg, 1.f, false, GsplatRenderMode::RGB_D_N, true);
        const auto d = out.depth.cpu();
        return static_cast<double>(d.ptr<float>()[center_idx]) +
               static_cast<double>(d.ptr<float>()[(32 + 4) * w + (32 + 5)]);
    };
    auto check_param = [&](Tensor& param, const Tensor& grad) {
        auto host = param.cpu();
        for (size_t j = 0; j < param.numel(); ++j) {
            const float original = host.ptr<float>()[j], eps = 1e-3f;
            float v = original + eps;
            ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double plus = objective();
            v = original - eps;
            ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &v, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double minus = objective();
            ASSERT_EQ(cudaMemcpy(param.ptr<float>() + j, &original, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const double numeric = (plus - minus) / (2.0 * eps);
            EXPECT_NEAR(grad.ptr<float>()[j], numeric, 5e-4 + 0.03 * std::abs(numeric)) << "component " << j;
        }
    };
    check_param(disk.means(), gm2);
    check_param(disk.rotation_raw(), gq2);
    check_param(disk.scaling_raw(), gs2);

    // 2. Two overlapping coplanar tilted disks: distortion loss must be ~0 (no false radial depth spread).
    const float angle_rad = 35.0f * 3.14159265f / 180.0f;
    const float dx = 0.25f * std::cos(angle_rad);
    const float dz = -0.25f * std::sin(angle_rad); // lies along local X axis of Y-rotated disk
    auto coplanar_means = Tensor::from_vector({-dx, 0.f, -dz, dx, 0.f, dz}, {2, 3}, Device::CUDA);
    auto coplanar_rot = Tensor::from_vector(
        {std::cos(half_angle), 0.f, std::sin(half_angle), 0.f,
         std::cos(half_angle), 0.f, std::sin(half_angle), 0.f},
        {2, 4}, Device::CUDA);
    auto coplanar_scales = Tensor::from_vector(
        {0.0f, 0.0f, std::log(0.001f), 0.0f, 0.0f, std::log(0.001f)}, {2, 3}, Device::CUDA);
    SplatData coplanar(
        0, coplanar_means, Tensor::full({2, 1, 3}, 0.5f, Device::CUDA),
        Tensor::zeros({2, 0, 3}, Device::CUDA), coplanar_scales, coplanar_rot,
        Tensor::full({2}, 1.5f, Device::CUDA), 1.f);
    auto out_coplanar = gsplat_rasterize(camera, coplanar, bg, 1.f, false, GsplatRenderMode::RGB_D_N, true);
    EXPECT_LT(depth_distortion_value(out_coplanar), 1e-3f)
        << "coplanar overlapping flat disks must not suffer false radial depth distortion";
}

namespace {

    struct GutQuantGuard {
        GutQuantGuard() { sh_value::set_sh_value_quant_enabled_for_testing(true); }
        ~GutQuantGuard() { sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
    };

    std::vector<uint8_t> gut_tensor_bytes(const Tensor& tensor) {
        const auto host = tensor.cpu().contiguous();
        const auto* data = static_cast<const uint8_t*>(host.data_ptr());
        return {data, data + host.bytes()};
    }

    // Fisheye distortion with the pinhole fixture's focal length, so the
    // millimetre-sized SH fixture covers pixels of a single 16x16 tile.
    Camera make_narrow_fisheye_camera(int w, int h) {
        auto R = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
        auto T = Tensor::from_vector({0.f, 0.f, 3.f}, {3}, Device::CUDA);
        auto radial = Tensor::from_vector(
            {0.03556234340872849f, 0.007709264733622488f,
             0.0006652110074087792f, -0.0003144582282973898f},
            {4}, Device::CPU);
        return Camera(
            R, T,
            500.f, 500.f,
            static_cast<float>(w) * 0.5f, static_cast<float>(h) * 0.5f,
            radial, Tensor(),
            lfs::core::CameraModelType::FISHEYE,
            "test_narrow_fisheye",
            "",
            std::filesystem::path{},
            w, h,
            0);
    }

    SplatData make_sh_storage_fixture(size_t n, int degree) {
        const size_t rest = sh_rest_coefficients_for_degree(degree);
        std::vector<float> means(n * 3), rotation(n * 4, 0.f), sh(n * rest * 3);
        std::vector<float> opacity(n, -100.f);
        for (size_t i = 0; i < n; ++i) {
            means[3 * i] = (static_cast<float>(i % 17) - 8.f) * 0.001f;
            means[3 * i + 1] = (static_cast<float>(i % 13) - 6.f) * 0.001f;
            rotation[4 * i] = 1.f;
            for (size_t j = 0; j < rest * 3; ++j)
                sh[i * rest * 3 + j] = (static_cast<float>((i * 7 + j * 11) % 43) - 21.f) *
                                       (0.003f + 0.001f * static_cast<float>(i / 256));
        }
        opacity[0] = 2.f;
        opacity[256] = 1.f;
        return SplatData(degree,
                         Tensor::from_vector(means, {n, 3}, Device::CUDA),
                         Tensor::full({n, 1, 3}, 0.3f, Device::CUDA),
                         Tensor::from_vector(sh, {n, rest, 3}, Device::CUDA),
                         Tensor::full({n, 3}, -4.f, Device::CUDA),
                         Tensor::from_vector(rotation, {n, 4}, Device::CUDA),
                         Tensor::from_vector(opacity, {n, 1}, Device::CUDA), 1.f);
    }

    SplatData decoded_sh_reference(const SplatData& quantized) {
        auto reference = quantized.clone();
        reference.shN() = Tensor::zeros(
            {sh_swizzled_float_count(quantized.size(), quantized.max_sh_coeffs_rest())}, Device::CUDA);
        sh_value::decode_shN_u16_to_float4(
            reinterpret_cast<const uint16_t*>(quantized.shN().data_ptr()),
            quantized.shN_value_bounds().ptr<float>(), reference.shN().ptr<float>(),
            quantized.size(), quantized.max_sh_coeffs_rest());
        reference.shN_value_bounds() = {};
        return reference;
    }

} // namespace

TEST(GsplatRasterizerQuantTest, DecodedFp32AndQ16AreBitwiseEqualAcrossBandsAndWarmup) {
    GutQuantGuard guard;
    constexpr size_t n = 257;
    for (const int layout_degree : {1, 2, 3}) {
        auto seed = make_sh_storage_fixture(n, layout_degree);
        ASSERT_TRUE(sh_value::apply_shN_value_quant(seed));
        auto decoded = decoded_sh_reference(seed);
        for (bool fisheye : {false, true}) {
            auto camera = fisheye ? make_narrow_fisheye_camera(16, 16) : make_camera(16, 16);
            auto bg = Tensor::full({3}, 0.2f, Device::CUDA);
            for (int active_degree = 0; active_degree <= layout_degree; ++active_degree) {
                for (const int iteration : {999, 1000, 1001}) {
                    SCOPED_TRACE(::testing::Message() << layout_degree << '/' << active_degree
                                                      << " fisheye=" << fisheye << " iteration=" << iteration);
                    Tensor reference_image, reference_alpha, reference_grad, reference_moments, reference_bounds;
                    for (int arm = 0; arm < 2; ++arm) {
                        auto model = arm ? seed.clone() : decoded.clone();
                        model.set_active_sh_degree(active_degree);
                        AdamConfig cfg;
                        cfg.initial_capacity = n + 256;
                        AdamOptimizer opt(model, cfg);
                        opt.allocate_gradients();
                        auto result = gsplat_rasterize_forward(
                            camera, model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
                        ASSERT_TRUE(result.has_value()) << result.error();
                        ASSERT_GT(result->second.n_isects, 0);
                        EXPECT_GT(result->first.alpha.max().item<float>(), 0.f);
                        if (!arm) {
                            reference_image = result->first.image.clone();
                            reference_alpha = result->first.alpha.clone();
                        } else {
                            EXPECT_EQ(gut_tensor_bytes(result->first.image), gut_tensor_bytes(reference_image));
                            EXPECT_EQ(gut_tensor_bytes(result->first.alpha), gut_tensor_bytes(reference_alpha));
                            EXPECT_EQ(result->second.shN.data_ptr(), model.shN().data_ptr());
                            EXPECT_EQ(result->second.shN.dtype(), DataType::Float16);
                        }
                        auto grad_image = Tensor::full(result->first.image.shape(), 0.7f, Device::CUDA);
                        auto grad_alpha = Tensor::full(result->first.alpha.shape(), 0.3f, Device::CUDA);
                        gsplat_rasterize_backward(result->second, grad_image, grad_alpha, model, opt, Tensor{});
                        auto& grad = opt.get_grad(ParamType::ShN);
                        if (!arm) {
                            reference_grad = grad.clone();
                        } else {
                            // Color gradients are summed with atomics across warps, so the
                            // arms differ only in rounding; step both from one gradient.
                            const float scale = reference_grad.abs().max().item<float>();
                            EXPECT_LE((grad - reference_grad).abs().max().item<float>(), 1e-5f * scale);
                            grad.copy_from(reference_grad);
                        }
                        const auto params_before = gut_tensor_bytes(model.shN());
                        opt.step(iteration);
                        const auto* state = opt.get_state(ParamType::ShN);
                        ASSERT_NE(state, nullptr);
                        EXPECT_EQ(state->step_count, active_degree > 0 && iteration > 1000 ? 1 : 0);
                        if (iteration <= 1000 || active_degree == 0)
                            EXPECT_EQ(gut_tensor_bytes(model.shN()), params_before);
                        if (!arm) {
                            reference_moments = state->exp_avg.clone();
                            reference_bounds = state->joint_bounds.clone();
                        } else {
                            EXPECT_EQ(gut_tensor_bytes(state->exp_avg), gut_tensor_bytes(reference_moments));
                            EXPECT_EQ(gut_tensor_bytes(state->joint_bounds), gut_tensor_bytes(reference_bounds));
                        }
                    }
                }
            }
        }
    }
}

TEST(GsplatRasterizerQuantTest, ShBackwardWithoutDirectionGradNeedsNoCoefficientStorage) {
    GutQuantGuard guard;
    constexpr size_t n = 257;
    auto model = make_sh_storage_fixture(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    auto reference = decoded_sh_reference(model);
    auto dirs = Tensor::full({n, 3}, 0.3f, Device::CUDA);
    auto v_colors = Tensor::full({n, 3}, 0.7f, Device::CUDA);
    for (uint32_t degree = 0; degree <= 3; ++degree) {
        auto expected = Tensor::zeros({n, 16, 3}, Device::CUDA);
        auto actual = Tensor::zeros_like(expected);
        auto without_values = Tensor::zeros_like(expected);
        auto expected_dirs = Tensor::zeros({n, 3}, Device::CUDA);
        auto actual_dirs = Tensor::zeros_like(expected_dirs);
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), reference.sh0().ptr<float>(), reference.shN().ptr<float>(),
            nullptr, v_colors.ptr<float>(), n, true, expected.ptr<float>(), expected_dirs.ptr<float>());
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), model.sh0().ptr<float>(),
            reinterpret_cast<const float*>(model.shN().data_ptr()), nullptr, v_colors.ptr<float>(), n,
            true, actual.ptr<float>(), actual_dirs.ptr<float>(), 3, nullptr, model.shN_value_bounds().ptr<float>());
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), nullptr, nullptr, nullptr, v_colors.ptr<float>(), n,
            false, without_values.ptr<float>(), nullptr);
        EXPECT_EQ(gut_tensor_bytes(actual), gut_tensor_bytes(expected));
        EXPECT_EQ(gut_tensor_bytes(without_values), gut_tensor_bytes(expected));
        EXPECT_LT(max_abs_diff_tensors(actual_dirs, expected_dirs), 1e-6f);
    }
}

// The training backward adds SH gradients straight into the optimizer's sh0
// and swizzled shN gradients; it must match the canonical [N, K, 3] output.
TEST(GsplatRasterizerQuantTest, ShBackwardAddsIntoSwizzledGradients) {
    GutQuantGuard guard;
    constexpr size_t n = 257;
    constexpr float kPrior = 0.25f;
    auto model = make_sh_storage_fixture(n, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    const auto reference = decoded_sh_reference(model);
    auto dirs = Tensor::full({n, 3}, 0.3f, Device::CUDA);
    auto v_colors = Tensor::full({n, 3}, 0.7f, Device::CUDA);
    for (uint32_t degree = 0; degree <= 3; ++degree) {
        SCOPED_TRACE(degree);
        auto canonical = Tensor::zeros({n, 16, 3}, Device::CUDA);
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), reference.sh0().ptr<float>(), reference.shN().ptr<float>(),
            nullptr, v_colors.ptr<float>(), n, false, canonical.ptr<float>(), nullptr);

        auto sh0_grad = Tensor::full({n, 1, 3}, kPrior, Device::CUDA);
        auto shN_grad = Tensor::full({sh_swizzled_float_count(n, kShMaxCoeffsRest)}, kPrior, Device::CUDA);
        const gsplat_lfs::ShGradientTarget target{
            .sh0 = sh0_grad.ptr<float>(),
            .shN = shN_grad.ptr<float>(),
            .shN_slots = sh_float4_slots_for_rest(kShMaxCoeffsRest),
        };
        gsplat_lfs::spherical_harmonics_swizzled_bwd(
            16, degree, 3, dirs.ptr<float>(), model.sh0().ptr<float>(),
            reinterpret_cast<const float*>(model.shN().data_ptr()), nullptr, v_colors.ptr<float>(), n,
            false, nullptr, nullptr, 3, nullptr, model.shN_value_bounds().ptr<float>(), target);

        const auto expected = canonical.cpu().to_vector();
        const auto sh0 = sh0_grad.cpu().to_vector();
        const auto shN = shN_grad.cpu().to_vector();
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t c = 0; c < 3; ++c) {
                ASSERT_FLOAT_EQ(sh0[i * 3 + c], kPrior + expected[i * 48 + c]);
                for (uint32_t k = 1; k < 16; ++k) {
                    const uint32_t offset = (k - 1) * 3 + c;
                    const size_t at = size_t{sh_swizzled_index(i, offset / 4)} * 4 + offset % 4;
                    ASSERT_FLOAT_EQ(shN[at], kPrior + expected[i * 48 + k * 3 + c]) << "i=" << i << " k=" << k;
                }
            }
        }
    }
}

TEST(GsplatRasterizerQuantTest, FirstQ16AndSteadyForwardsAllocateNoDecodedShTensor) {
    GutQuantGuard guard;
    ASSERT_TRUE(release_gsplat_rasterizer_thread_local_caches());
    auto model = make_sh_storage_fixture(4097, 3);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    auto reference = decoded_sh_reference(model);
    model.set_active_sh_degree(3);
    reference.set_active_sh_degree(3);
    auto camera = make_camera(16, 16);
    auto bg = Tensor::zeros({3}, Device::CUDA);
    for (int i = 0; i < 5; ++i) {
        auto result = gsplat_rasterize_forward(
            camera, reference, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        release_ctx_arena(result->second);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Tensor::trim_memory_pool();
    for (int i = 0; i < 30; ++i) {
        const auto before = alloc_counter::snapshot();
        auto result = gsplat_rasterize_forward(
            camera, model, bg, 0, 0, 0, 0, 1.f, false, GsplatRenderMode::RGB, true);
        ASSERT_TRUE(result.has_value()) << result.error();
        ASSERT_GT(result->second.n_isects, 0);
        EXPECT_EQ(result->second.shN.data_ptr(), model.shN().data_ptr());
        EXPECT_EQ(result->second.shN.dtype(), DataType::Float16);
        release_ctx_arena(result->second);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(alloc_counter::delta_since(before), 0u) << "q16 forward " << i;
    }
}

TEST(RasterizerBackgroundImage, RejectsBackgroundOfAnotherSize) {
    // The blend reads a background image with the strides of the rendered region; a background made at
    // another size (for example the camera's full resolution while training renders a downscaled image)
    // must be refused instead of mixing up pixels and colour planes.
    constexpr int width = 32;
    constexpr int height = 24;
    auto camera = make_camera(width, height);
    auto model = make_visible_splat(4);
    auto background = Tensor::zeros({3}, Device::CUDA);
    const auto wrong = Tensor::full({size_t{3}, size_t{height * 2}, size_t{width * 2}}, 0.5f, Device::CUDA);
    const auto right = Tensor::full({size_t{3}, size_t{height}, size_t{width}}, 0.5f, Device::CUDA);

    auto rejected = fast_rasterize_forward(camera, *model, background, 0, 0, 0, 0, false, wrong);
    ASSERT_FALSE(rejected.has_value());
    EXPECT_EQ(rejected.error().code(), lfs::ErrorCode::InvalidArgument);

    auto accepted = fast_rasterize_forward(camera, *model, background, 0, 0, 0, 0, false, right);
    ASSERT_TRUE(accepted.has_value()) << lfs::format_for_developer(accepted.error());
    accepted->second.release_forward_context();

    for (const bool use_gut : {false, true}) {
        try {
            (void)gsplat_rasterize_forward(
                camera, *model, background, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, use_gut, wrong);
            FAIL() << "gsplat accepted a background of another size (gut=" << use_gut << ")";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string_view(error.what()).find("does not match"), std::string_view::npos);
        }
        auto ok = gsplat_rasterize_forward(
            camera, *model, background, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, use_gut, right);
        ASSERT_TRUE(ok.has_value()) << ok.error();
        release_ctx_arena(ok->second);
    }
}

TEST(GsplatRasterizerEdgeScores, DualBackwardEdgeScoresMatchSplatBackward) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    constexpr int width = 64;
    constexpr int height = 64;
    constexpr int count = 64;
    auto camera = make_camera(width, height);
    const auto edge_map = Tensor::full({height, width}, 0.75f, Device::CUDA);
    auto background = Tensor::zeros({3}, Device::CUDA);

    auto run = [&](const bool force_dual) {
        auto model = make_visible_splat(count);
        AdamConfig cfg;
        cfg.lr = 1e-3f;
        cfg.initial_capacity = count;
        AdamOptimizer optimizer(*model, cfg);
        optimizer.allocate_gradients(count);
        auto scores = Tensor::zeros({count}, Device::CUDA);
        auto result = gsplat_rasterize_forward(
            camera, *model, background, 0, 0, 0, 0, 1.0f, false, GsplatRenderMode::RGB, true);
        EXPECT_TRUE(result.has_value());
        auto output = std::move(result->first);
        auto ctx = std::move(result->second);
        if (force_dual) {
            ctx.conics_ptr = nullptr;
        }
        gsplat_rasterize_backward(
            ctx, Tensor::ones_like(output.image), Tensor::zeros_like(output.alpha),
            *model, optimizer, Tensor{}, edge_map, scores);
        return scores.cpu();
    };

    const auto splat_scores = run(false);
    const auto dual_scores = run(true);
    bool any_nonzero = false;
    for (int i = 0; i < count; ++i) {
        const float s = splat_scores.ptr<float>()[i];
        const float d = dual_scores.ptr<float>()[i];
        any_nonzero |= s > 1e-3f;
        EXPECT_NEAR(d, s, std::max(1e-4f, 1e-5f * std::abs(s))) << "splat=" << i;
    }
    EXPECT_TRUE(any_nonzero);
}

TEST_F(GsplatRasterizerTest, ReleaseThreadLocalCachesClearsTileSubMasks) {
    constexpr int width = 64;
    constexpr int height = 64;
    auto camera = make_camera(width, height);
    auto model = make_visible_splat(16);
    auto background = Tensor::zeros({3}, Device::CUDA);
    auto pixel_weights = Tensor::ones({height, width}, Device::CUDA);

    auto result = gsplat_rasterize_forward(
        camera, *model, background, 0, 0, 0, 0, 1.0f, false,
        GsplatRenderMode::RGB, true, Tensor{}, pixel_weights);
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_TRUE(result->second.tile_sub_masks.is_valid());
    release_ctx_arena(result->second);
    EXPECT_TRUE(release_gsplat_rasterizer_thread_local_caches());
}

TEST_F(GsplatRasterizerTest, VisibilityCompactionMixedVisibleMatchesDenseAndZeroesCulled) {
    constexpr size_t n = 2048;
    constexpr int w = 96;
    constexpr int h = 64;
    constexpr int sh_degree = 3;
    constexpr int rest = 15;
    constexpr int sb_lobes = 2;
    auto camera = make_camera(w, h);
    auto bg = Tensor::full({3}, 0.25f, Device::CUDA);

    auto make_mixed_visibility_model = [&]() {
        std::vector<float> means(n * 3);
        std::vector<float> sh0(n * 3);
        std::vector<float> shN(n * rest * 3);
        std::vector<float> scaling(n * 3);
        std::vector<float> rotation(n * 4, 0.0f);
        std::vector<float> opacity(n);
        std::vector<float> sb(n * sb_lobes * 6);
        uint32_t s = 0x13572468u;
        auto rnd = [&]() {
            s = s * 1664525u + 1013904223u;
            return static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
        };
        for (size_t i = 0; i < n; ++i) {
            const size_t kind = i % 4;
            if (kind == 0) {
                means[i * 3 + 0] = (rnd() - 0.5f) * 0.25f;
                means[i * 3 + 1] = (rnd() - 0.5f) * 0.16f;
                means[i * 3 + 2] = (rnd() - 0.5f) * 0.4f;
                opacity[i] = 1.0f + rnd();
            } else if (kind == 1) {
                // Behind camera (camera T.z = 3 => p_cam.z < 0).
                means[i * 3 + 0] = (rnd() - 0.5f) * 0.2f;
                means[i * 3 + 1] = (rnd() - 0.5f) * 0.2f;
                means[i * 3 + 2] = -5.0f - rnd();
                opacity[i] = 1.5f;
            } else if (kind == 2) {
                // Off-screen frustum.
                means[i * 3 + 0] = 20.0f + rnd();
                means[i * 3 + 1] = 20.0f + rnd();
                means[i * 3 + 2] = 0.0f;
                opacity[i] = 1.5f;
            } else {
                // Below opacity threshold (< 1/255).
                means[i * 3 + 0] = (rnd() - 0.5f) * 0.2f;
                means[i * 3 + 1] = (rnd() - 0.5f) * 0.2f;
                means[i * 3 + 2] = 0.0f;
                opacity[i] = -10.0f;
            }
            for (int c = 0; c < 3; ++c) {
                sh0[i * 3 + c] = 0.15f + 0.5f * rnd();
                scaling[i * 3 + c] = -3.4f + 0.5f * rnd();
            }
            for (int k = 0; k < rest * 3; ++k) {
                shN[i * rest * 3 + k] = (rnd() - 0.5f) * 0.1f;
            }
            rotation[i * 4 + 0] = 1.0f;
            rotation[i * 4 + 1] = (rnd() - 0.5f) * 0.2f;
            rotation[i * 4 + 2] = (rnd() - 0.5f) * 0.2f;
            rotation[i * 4 + 3] = (rnd() - 0.5f) * 0.2f;
            for (int l = 0; l < sb_lobes; ++l) {
                const size_t base = (i * sb_lobes + l) * 6;
                sb[base + 0] = -0.3f + 0.4f * rnd();
                sb[base + 1] = -0.3f + 0.4f * rnd();
                sb[base + 2] = -0.3f + 0.4f * rnd();
                sb[base + 3] = 0.5f + 2.0f * rnd(); // theta
                sb[base + 4] = 0.2f + 1.5f * rnd(); // phi
                sb[base + 5] = 1.0f + 2.0f * rnd(); // beta
            }
        }
        auto model = std::make_unique<SplatData>(
            sh_degree,
            Tensor::from_vector(means, {n, size_t{3}}, Device::CUDA),
            Tensor::from_vector(sh0, {n, size_t{1}, size_t{3}}, Device::CUDA),
            Tensor::from_vector(shN, {n, size_t{rest}, size_t{3}}, Device::CUDA),
            Tensor::from_vector(scaling, {n, size_t{3}}, Device::CUDA),
            Tensor::from_vector(rotation, {n, size_t{4}}, Device::CUDA),
            Tensor::from_vector(opacity, {n}, Device::CUDA),
            1.0f);
        model->init_spherical_beta(sb_lobes, 0.5f);
        model->sb_params_raw() = Tensor::from_vector(sb, {n, size_t{sb_lobes * 6}}, Device::CUDA);
        return model;
    };

    auto slice_rows = [](const Tensor& t, const std::vector<int32_t>& ids) {
        const auto cpu = t.cpu();
        const size_t row_elems = cpu.numel() / static_cast<size_t>(t.shape()[0]);
        std::vector<float> out(ids.size() * row_elems);
        const float* src = cpu.ptr<float>();
        for (size_t vid = 0; vid < ids.size(); ++vid) {
            std::memcpy(out.data() + vid * row_elems,
                        src + static_cast<size_t>(ids[vid]) * row_elems,
                        row_elems * sizeof(float));
        }
        auto shape = t.shape();
        std::vector<size_t> dims;
        for (size_t d = 0; d < t.ndim(); ++d)
            dims.push_back(d == 0 ? ids.size() : static_cast<size_t>(shape[d]));
        return Tensor::from_vector(out, TensorShape(dims), Device::CUDA);
    };

    auto build_subset_model = [&](const SplatData& full, const std::vector<int32_t>& ids) {
        auto sub = std::make_unique<SplatData>(
            sh_degree,
            slice_rows(full.means(), ids),
            slice_rows(full.sh0(), ids),
            slice_rows(full.shN_canonical(), ids),
            slice_rows(full.scaling_raw(), ids),
            slice_rows(full.rotation_raw(), ids),
            slice_rows(full.opacity_raw(), ids),
            1.0f);
        sub->init_spherical_beta(sb_lobes, 0.5f);
        sub->sb_params_raw() = slice_rows(full.sb_params_raw(), ids);
        return sub;
    };

    // 1. Compacted full-model forward + unfused backward.
    auto full_model = make_mixed_visibility_model();
    full_model->_max_screen_share = Tensor::zeros({n}, Device::CUDA);
    AdamConfig cfg;
    cfg.lr = 1e-2f;
    cfg.sh_warmup = false;
    cfg.initial_capacity = n;
    AdamOptimizer full_opt(*full_model, cfg);
    full_opt.allocate_gradients(n);
    full_opt.set_collect_projected_screen_share(true);

    auto fwd_res = gsplat_rasterize_forward(
        camera, *full_model, bg, 0, 0, 0, 0, 1.0f, /*mip_filter=*/true,
        GsplatRenderMode::RGB_D_N, /*use_gut=*/true, Tensor{}, Tensor{}, nullptr, 0, /*enable_sb=*/true);
    ASSERT_TRUE(fwd_res.has_value()) << fwd_res.error();
    auto full_out = std::move(fwd_res->first);
    auto full_ctx = std::move(fwd_res->second);

    ASSERT_NE(full_ctx.vis_gids_ptr, nullptr);
    ASSERT_GT(full_ctx.nnz, 0u);
    ASSERT_LT(full_ctx.nnz, n);

    std::vector<int32_t> vis_gids(full_ctx.nnz);
    ASSERT_EQ(cudaMemcpy(vis_gids.data(), full_ctx.vis_gids_ptr,
                         full_ctx.nnz * sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<bool> is_visible(n, false);
    for (size_t i = 0; i < vis_gids.size(); ++i) {
        ASSERT_GE(vis_gids[i], 0);
        ASSERT_LT(static_cast<size_t>(vis_gids[i]), n);
        if (i > 0)
            EXPECT_GT(vis_gids[i], vis_gids[i - 1]);
        is_visible[static_cast<size_t>(vis_gids[i])] = true;
    }

    // Verify mip compensation scatter writes visible rows and leaves culled rows at sentinel.
    constexpr float kSentinelComp = -7.0f;
    auto full_comp = Tensor::full({n}, kSentinelComp, Device::CUDA);
    kernels::capture_gut_mip_compensation(
        full_ctx.radii_ptr, full_ctx.compensations_ptr, full_comp.ptr<float>(),
        full_ctx.nnz, full_ctx.stream, full_ctx.vis_gids_ptr);

    (void)begin_gsplat_loss_phase(full_ctx);
    auto grad_img = Tensor::ones_like(full_out.image);
    auto grad_alpha = Tensor::zeros_like(full_out.alpha);
    auto grad_depth = Tensor::ones_like(full_out.depth);
    auto grad_normal = Tensor::ones_like(full_out.normal);
    auto grad_depth_sq = Tensor::ones_like(full_out.depth_sq);
    gsplat_rasterize_backward(
        full_ctx, grad_img, grad_alpha, *full_model, full_opt,
        Tensor{}, Tensor{}, Tensor{}, grad_depth, grad_normal, 0.0f,
        {}, Tensor{}, grad_depth_sq, -1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // 2. Dense subset-only reference model containing strictly the surviving splats.
    auto sub_model = build_subset_model(*full_model, vis_gids);
    const size_t nnz = vis_gids.size();
    sub_model->_max_screen_share = Tensor::zeros({nnz}, Device::CUDA);
    AdamConfig sub_cfg = cfg;
    sub_cfg.initial_capacity = nnz;
    AdamOptimizer sub_opt(*sub_model, sub_cfg);
    sub_opt.allocate_gradients(nnz);
    sub_opt.set_collect_projected_screen_share(true);

    auto sub_res = gsplat_rasterize_forward(
        camera, *sub_model, bg, 0, 0, 0, 0, 1.0f, /*mip_filter=*/true,
        GsplatRenderMode::RGB_D_N, /*use_gut=*/true, Tensor{}, Tensor{}, nullptr, 0, /*enable_sb=*/true);
    ASSERT_TRUE(sub_res.has_value()) << sub_res.error();
    auto sub_out = std::move(sub_res->first);
    auto sub_ctx = std::move(sub_res->second);

    EXPECT_LE(max_abs_diff_tensors(full_out.image, sub_out.image), 1e-5f);
    EXPECT_LE(max_abs_diff_tensors(full_out.depth, sub_out.depth), 1e-5f);
    EXPECT_LE(max_abs_diff_tensors(full_out.normal, sub_out.normal), 1e-5f);
    EXPECT_LE(max_abs_diff_tensors(full_out.depth_sq, sub_out.depth_sq), 1e-5f);
    EXPECT_LE(max_abs_diff_tensors(full_out.alpha, sub_out.alpha), 1e-5f);

    auto sub_comp = Tensor::full({nnz}, kSentinelComp, Device::CUDA);
    kernels::capture_gut_mip_compensation(
        sub_ctx.radii_ptr, sub_ctx.compensations_ptr, sub_comp.ptr<float>(),
        sub_ctx.nnz, sub_ctx.stream, sub_ctx.vis_gids_ptr);

    (void)begin_gsplat_loss_phase(sub_ctx);
    gsplat_rasterize_backward(
        sub_ctx, grad_img, grad_alpha, *sub_model, sub_opt,
        Tensor{}, Tensor{}, Tensor{}, grad_depth, grad_normal, 0.0f,
        {}, Tensor{}, grad_depth_sq, -1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Check culled rows are identically zero and visible rows match the subset-only run.
    auto check_grad_parity = [&](const Tensor& full_t, const Tensor& sub_t, const char* label) {
        const auto fc = full_t.cpu();
        const auto sc = sub_t.cpu();
        const size_t stride = fc.numel() / n;
        ASSERT_EQ(sc.numel(), nnz * stride);
        const float* fp = fc.ptr<float>();
        const float* sp = sc.ptr<float>();
        for (size_t gid = 0; gid < n; ++gid) {
            if (!is_visible[gid]) {
                for (size_t k = 0; k < stride; ++k) {
                    EXPECT_EQ(fp[gid * stride + k], 0.0f) << label << " culled gid=" << gid << " k=" << k;
                }
            }
        }
        for (size_t vid = 0; vid < nnz; ++vid) {
            const size_t gid = static_cast<size_t>(vis_gids[vid]);
            for (size_t k = 0; k < stride; ++k) {
                const float fval = fp[gid * stride + k];
                const float sval = sp[vid * stride + k];
                ASSERT_TRUE(std::isfinite(fval)) << label << " vid=" << vid;
                const float tol = std::max(1e-4f, 1e-3f * std::abs(sval));
                EXPECT_NEAR(fval, sval, tol) << label << " vid=" << vid << " k=" << k;
            }
        }
    };
    auto unswizzle_shN = [&](const Tensor& swizzled, const size_t count) {
        auto canonical = Tensor::empty({count, size_t{rest}, size_t{3}}, Device::CUDA, DataType::Float32);
        lfs::core::undo_reorder_sh_from_swizzled(
            swizzled.ptr<float>(), canonical.ptr<float>(), count, static_cast<uint32_t>(rest));
        return canonical;
    };
    check_grad_parity(full_opt.get_grad(ParamType::Means), sub_opt.get_grad(ParamType::Means), "Means");
    check_grad_parity(full_opt.get_grad(ParamType::Scaling), sub_opt.get_grad(ParamType::Scaling), "Scaling");
    check_grad_parity(full_opt.get_grad(ParamType::Rotation), sub_opt.get_grad(ParamType::Rotation), "Rotation");
    check_grad_parity(full_opt.get_grad(ParamType::Opacity), sub_opt.get_grad(ParamType::Opacity), "Opacity");
    check_grad_parity(full_opt.get_grad(ParamType::Sh0), sub_opt.get_grad(ParamType::Sh0), "Sh0");
    check_grad_parity(
        unswizzle_shN(full_opt.get_grad(ParamType::ShN), n),
        unswizzle_shN(sub_opt.get_grad(ParamType::ShN), nnz),
        "ShN");
    check_grad_parity(full_opt.get_grad(ParamType::SbParams), sub_opt.get_grad(ParamType::SbParams), "SbParams");
    check_grad_parity(full_model->_max_screen_share, sub_model->_max_screen_share, "MaxScreenShare");

    const auto full_comp_cpu = full_comp.cpu();
    const auto sub_comp_cpu = sub_comp.cpu();
    for (size_t gid = 0; gid < n; ++gid) {
        if (!is_visible[gid]) {
            EXPECT_EQ(full_comp_cpu.ptr<float>()[gid], kSentinelComp) << "culled comp gid=" << gid;
        }
    }
    for (size_t vid = 0; vid < nnz; ++vid) {
        const size_t gid = static_cast<size_t>(vis_gids[vid]);
        EXPECT_NEAR(full_comp_cpu.ptr<float>()[gid], sub_comp_cpu.ptr<float>()[vid], 1e-6f);
    }

    // 3. Fused Sh0/ShN/SbParams GUT Adam parity + zero change on culled splats.
    auto fused_full = make_mixed_visibility_model();
    auto full_sh0_before = fused_full->sh0().clone();
    auto full_shN_before = fused_full->shN_canonical().clone();
    auto full_sb_before = fused_full->sb_params_raw().clone();
    AdamOptimizer fused_full_opt(*fused_full, cfg);
    fused_full_opt.allocate_gradients(n);
    fused_full_opt.set_gut_sh0_fusion(true, 0.0f, 1.0f);
    fused_full_opt.set_sb_constraints(1, 0.5f, 0.0f);
    ASSERT_TRUE(fused_full_opt.can_fuse_gut_sh0(1));
    ASSERT_TRUE(fused_full_opt.can_fuse_gut_shN(1));
    ASSERT_TRUE(fused_full_opt.can_fuse_gut_sb(1));

    auto fused_sub = build_subset_model(*fused_full, vis_gids);
    AdamOptimizer fused_sub_opt(*fused_sub, sub_cfg);
    fused_sub_opt.allocate_gradients(nnz);
    fused_sub_opt.set_gut_sh0_fusion(true, 0.0f, 1.0f);
    fused_sub_opt.set_sb_constraints(1, 0.5f, 0.0f);

    auto f_full = gsplat_rasterize_forward(
        camera, *fused_full, bg, 0, 0, 0, 0, 1.0f, true,
        GsplatRenderMode::RGB_D_N, true, Tensor{}, Tensor{}, nullptr, 0, true);
    ASSERT_TRUE(f_full.has_value()) << f_full.error();
    (void)begin_gsplat_loss_phase(f_full->second);
    gsplat_rasterize_backward(
        f_full->second, grad_img, grad_alpha, *fused_full, fused_full_opt,
        Tensor{}, Tensor{}, Tensor{}, grad_depth, grad_normal, 0.0f,
        {}, Tensor::zeros({n}, Device::CUDA), grad_depth_sq, /*fuse_shN_iteration=*/1);

    auto f_sub = gsplat_rasterize_forward(
        camera, *fused_sub, bg, 0, 0, 0, 0, 1.0f, true,
        GsplatRenderMode::RGB_D_N, true, Tensor{}, Tensor{}, nullptr, 0, true);
    ASSERT_TRUE(f_sub.has_value()) << f_sub.error();
    (void)begin_gsplat_loss_phase(f_sub->second);
    gsplat_rasterize_backward(
        f_sub->second, grad_img, grad_alpha, *fused_sub, fused_sub_opt,
        Tensor{}, Tensor{}, Tensor{}, grad_depth, grad_normal, 0.0f,
        {}, Tensor::zeros({nnz}, Device::CUDA), grad_depth_sq, /*fuse_shN_iteration=*/1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    auto check_fused_param = [&](const Tensor& full_after, const Tensor& full_before,
                                 const Tensor& sub_after, const char* label) {
        const auto fa = full_after.cpu();
        const auto fb = full_before.cpu();
        const auto sa = sub_after.cpu();
        const size_t stride = fa.numel() / n;
        ASSERT_EQ(sa.numel(), nnz * stride);
        const float* fap = fa.ptr<float>();
        const float* fbp = fb.ptr<float>();
        const float* sap = sa.ptr<float>();
        for (size_t gid = 0; gid < n; ++gid) {
            if (!is_visible[gid]) {
                for (size_t k = 0; k < stride; ++k) {
                    EXPECT_EQ(fap[gid * stride + k], fbp[gid * stride + k])
                        << label << " culled mutated gid=" << gid << " k=" << k;
                }
            }
        }
        for (size_t vid = 0; vid < nnz; ++vid) {
            const size_t gid = static_cast<size_t>(vis_gids[vid]);
            for (size_t k = 0; k < stride; ++k) {
                EXPECT_NEAR(fap[gid * stride + k], sap[vid * stride + k], 5e-4f)
                    << label << " fused mismatch vid=" << vid << " k=" << k;
            }
        }
    };
    check_fused_param(fused_full->sh0(), full_sh0_before, fused_sub->sh0(), "FusedSh0");
    check_fused_param(fused_full->shN_canonical(), full_shN_before, fused_sub->shN_canonical(), "FusedShN");
    check_fused_param(fused_full->sb_params_raw(), full_sb_before, fused_sub->sb_params_raw(), "FusedSb");
}

TEST_F(GsplatRasterizerTest, VisibilityCompactionEmptyViewBackwardClean) {
    constexpr size_t n = 128;
    constexpr int w = 64;
    constexpr int h = 64;
    constexpr int sh_degree = 3;
    constexpr int rest = 15;
    constexpr int sb_lobes = 2;
    auto camera = make_camera(w, h);
    auto bg = Tensor::full({3}, 0.4f, Device::CUDA);

    auto make_behind_model = [&]() {
        std::vector<float> means(n * 3, 0.0f);
        std::vector<float> rot(n * 4, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            means[i * 3 + 2] = -10.0f; // Behind camera at T.z = 3
            rot[i * 4 + 0] = 1.0f;
        }
        auto model = std::make_unique<SplatData>(
            sh_degree,
            Tensor::from_vector(means, {n, size_t{3}}, Device::CUDA),
            Tensor::full({n, size_t{1}, size_t{3}}, 0.25f, Device::CUDA),
            Tensor::full({n, size_t{rest}, size_t{3}}, 0.05f, Device::CUDA),
            Tensor::full({n, size_t{3}}, -2.0f, Device::CUDA),
            Tensor::from_vector(rot, {n, size_t{4}}, Device::CUDA),
            Tensor::full({n}, 1.0f, Device::CUDA),
            1.0f);
        model->init_spherical_beta(sb_lobes, 0.5f);
        return model;
    };

    AdamConfig cfg;
    cfg.lr = 1e-2f;
    cfg.sh_warmup = false;
    cfg.initial_capacity = n;

    // 1. Unfused empty view.
    {
        auto model = make_behind_model();
        model->_max_screen_share = Tensor::zeros({n}, Device::CUDA);
        AdamOptimizer opt(*model, cfg);
        opt.allocate_gradients(n);
        opt.set_collect_projected_screen_share(true);

        auto fwd = gsplat_rasterize_forward(
            camera, *model, bg, 0, 0, 0, 0, 1.0f, true,
            GsplatRenderMode::RGB_D_N, true, Tensor{}, Tensor{}, nullptr, 0, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        EXPECT_NE(fwd->second.vis_gids_ptr, nullptr);
        EXPECT_EQ(fwd->second.nnz, 0u);
        EXPECT_EQ(fwd->second.n_isects, 0);
        EXPECT_NEAR(fwd->first.alpha.max().item<float>(), 0.0f, 1e-6f);
        EXPECT_NEAR(max_abs_diff_tensors(fwd->first.image, bg.unsqueeze(1).unsqueeze(2).expand({3, h, w})), 0.0f, 1e-5f);

        auto comp = Tensor::full({n}, 0.5f, Device::CUDA);
        kernels::capture_gut_mip_compensation(
            fwd->second.radii_ptr, fwd->second.compensations_ptr, comp.ptr<float>(),
            fwd->second.nnz, fwd->second.stream, fwd->second.vis_gids_ptr);

        (void)begin_gsplat_loss_phase(fwd->second);
        gsplat_rasterize_backward(
            fwd->second, Tensor::ones_like(fwd->first.image), Tensor::zeros_like(fwd->first.alpha),
            *model, opt, Tensor{}, Tensor{}, Tensor{}, Tensor::ones_like(fwd->first.depth),
            Tensor::ones_like(fwd->first.normal), 0.0f, {}, Tensor{},
            Tensor::ones_like(fwd->first.depth_sq), -1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(comp.min().item<float>(), 0.5f);
        EXPECT_EQ(comp.max().item<float>(), 0.5f);
        EXPECT_EQ(model->_max_screen_share.max().item<float>(), 0.0f);
        EXPECT_EQ(opt.get_grad(ParamType::Means).abs().max().item<float>(), 0.0f);
        EXPECT_EQ(opt.get_grad(ParamType::Sh0).abs().max().item<float>(), 0.0f);
    }

    // 2. Fused empty view (nnz == 0) must still execute cleanly without CUDA errors.
    {
        auto model = make_behind_model();
        AdamOptimizer opt(*model, cfg);
        opt.allocate_gradients(n);
        opt.set_gut_sh0_fusion(true, 0.0f, 1.0f);
        opt.set_sb_constraints(1, 0.5f, 0.0f);

        auto fwd = gsplat_rasterize_forward(
            camera, *model, bg, 0, 0, 0, 0, 1.0f, true,
            GsplatRenderMode::RGB_D_N, true, Tensor{}, Tensor{}, nullptr, 0, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();
        EXPECT_EQ(fwd->second.nnz, 0u);
        (void)begin_gsplat_loss_phase(fwd->second);
        gsplat_rasterize_backward(
            fwd->second, Tensor::ones_like(fwd->first.image), Tensor::zeros_like(fwd->first.alpha),
            *model, opt, Tensor{}, Tensor{}, Tensor{}, Tensor::ones_like(fwd->first.depth),
            Tensor::ones_like(fwd->first.normal), 0.0f, {}, Tensor::zeros({n}, Device::CUDA),
            Tensor::ones_like(fwd->first.depth_sq), /*fuse_shN_iteration=*/1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
}
