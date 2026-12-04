/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/argument_parser.hpp"
#include "core/contiguous_streambuf.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor.hpp"
#include "core/tensor_serialization_sink.hpp"
#include "io/exporter.hpp"
#include "io/formats/ply.hpp"
#include "lfs/kernels/gut_regularization.cuh"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/SphericalBeta.h"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <numbers>
#include <sstream>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

namespace {

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    SplatData make_test_splat(int n, int sb_lobes, float min_beta = 0.0f) {
        auto means = Tensor::zeros({static_cast<size_t>(n), 3}, Device::CUDA);
        auto sh0 = Tensor::full({static_cast<size_t>(n), 1, 3}, 0.25f, Device::CUDA);
        auto shN = Tensor::zeros({static_cast<size_t>(n), 0, 3}, Device::CUDA);
        auto scaling = Tensor::full({static_cast<size_t>(n), 3}, -2.0f, Device::CUDA);
        auto rotation = Tensor::zeros({static_cast<size_t>(n), 4}, Device::CUDA);
        rotation.slice(1, 0, 1).fill_(1.0f);
        auto opacity = Tensor::zeros({static_cast<size_t>(n), 1}, Device::CUDA);
        SplatData model(0, std::move(means), std::move(sh0), std::move(shN),
                        std::move(scaling), std::move(rotation), std::move(opacity), 1.0f);
        if (sb_lobes > 0) {
            model.init_spherical_beta(sb_lobes, min_beta);
        }
        return model;
    }

    double eval_sb_scalar_loss_host(
        const std::vector<float>& dirs,
        const std::vector<float>& sb,
        const std::vector<float>& weights,
        int sb_lobes) {
        constexpr double beta_sp = static_cast<double>(gsplat_lfs::kSbSoftplusBeta);
        const auto sp = [&](double x) {
            const double z = x * beta_sp;
            return z > 20.0 ? x : std::log1p(std::exp(z)) / beta_sp;
        };
        const double dx = dirs[0], dy = dirs[1], dz = dirs[2];
        const double inv_len = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
        const double vx = dx * inv_len;
        const double vy = dy * inv_len;
        const double vz = dz * inv_len;

        double color[3] = {0.0, 0.0, 0.0};
        for (int l = 0; l < sb_lobes; ++l) {
            const int off = l * 6;
            const double theta = sb[off + 3];
            const double phi = sb[off + 4];
            const double ax = std::sin(theta) * std::cos(phi);
            const double ay = std::sin(theta) * std::sin(phi);
            const double az = std::cos(theta);
            const double cs = vx * ax + vy * ay + vz * az;
            if (cs <= 1e-7) {
                continue;
            }
            const double b_clamped = std::clamp(static_cast<double>(sb[off + 5]), -4.0, 4.0);
            const double exp_v = 4.0 * std::exp(b_clamped);
            const double w = std::pow(cs, exp_v);
            color[0] += sp(sb[off + 0]) * w;
            color[1] += sp(sb[off + 1]) * w;
            color[2] += sp(sb[off + 2]) * w;
        }
        return weights[0] * color[0] + weights[1] * color[1] + weights[2] * color[2];
    }

} // namespace

TEST(SphericalBetaParamsTest, ValidationJsonAndBilateralGridDisable) {
    auto p = param::OptimizationParameters::mrnf_defaults();
    EXPECT_FLOAT_EQ(p.sb_color_reg, 0.03f);
    EXPECT_EQ(p.sb_lobes, 0);
    EXPECT_EQ(p.sb_start_iter, 1500);
    EXPECT_FLOAT_EQ(p.sb_min_beta, 0.0f);
    EXPECT_FALSE(p.sb_strip_on_export);

    p.sb_lobes = 2;
    p.sb_params_lr = 0.001f;
    p.sb_color_reg = 0.03f;
    p.sb_min_beta = 0.2f;
    p.sb_start_iter = 1500;
    p.sb_strip_on_export = true;
    p.use_exposure_correction = true;
    p.exposure_correction_grid_start_iter = -1;
    EXPECT_TRUE(p.validate().empty());
    EXPECT_FALSE(p.bilateral_grid_active());

    const auto j = p.to_json();
    const auto p2 = param::OptimizationParameters::from_json(j);
    EXPECT_EQ(p2.sb_lobes, 2);
    EXPECT_FLOAT_EQ(p2.sb_params_lr, 0.001f);
    EXPECT_FLOAT_EQ(p2.sb_color_reg, 0.03f);
    EXPECT_FLOAT_EQ(p2.sb_min_beta, 0.2f);
    EXPECT_EQ(p2.sb_start_iter, 1500);
    EXPECT_TRUE(p2.sb_strip_on_export);
    EXPECT_EQ(p2.exposure_correction_grid_start_iter, -1);

    p.sb_lobes = 9;
    EXPECT_FALSE(p.validate().empty());
    p.sb_lobes = 2;
    p.exposure_correction_grid_start_iter = -2;
    EXPECT_FALSE(p.validate().empty());
}

TEST(SphericalBetaSplatTest, InitSerializePlyChannelMajorAndStrip) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    auto model = make_test_splat(16, 2, 0.25f);
    ASSERT_TRUE(model.has_spherical_beta());
    EXPECT_EQ(model.get_sb_lobes(), 2);

    const auto sb_host = model.sb_params_raw().cpu().to_vector();
    ASSERT_EQ(sb_host.size(), 16u * 12u);
    for (int i = 0; i < 16; ++i) {
        for (int l = 0; l < 2; ++l) {
            const int off = i * 12 + l * 6;
            EXPECT_FLOAT_EQ(sb_host[off + 0], -0.5f);
            EXPECT_FLOAT_EQ(sb_host[off + 1], -0.5f);
            EXPECT_FLOAT_EQ(sb_host[off + 2], -0.5f);
            EXPECT_GE(sb_host[off + 3], 0.0f);
            EXPECT_LE(sb_host[off + 3], std::numbers::pi_v<float>);
            EXPECT_GE(sb_host[off + 4], 0.0f);
            EXPECT_LE(sb_host[off + 4], 2.0f * std::numbers::pi_v<float>);
            EXPECT_FLOAT_EQ(sb_host[off + 5], 0.25f);
        }
    }

    std::stringstream ss;
    model.serialize(ss);
    SplatData reloaded;
    reloaded.deserialize(ss);
    ASSERT_TRUE(reloaded.has_spherical_beta());
    EXPECT_EQ(reloaded.get_sb_lobes(), 2);
    EXPECT_EQ(reloaded.sb_params_raw().cpu().to_vector(), sb_host);

    const auto temp_dir = std::filesystem::temp_directory_path();
    const auto ply_path = temp_dir / "lfs_sb_roundtrip_test.ply";
    const auto stripped_path = temp_dir / "lfs_sb_stripped_test.ply";
    std::filesystem::remove(ply_path);
    std::filesystem::remove(stripped_path);

    // Put distinct marker values to verify channel-major PLY roundtrip.
    std::vector<float> custom_sb(16 * 12, 0.0f);
    for (int i = 0; i < 16; ++i) {
        for (int l = 0; l < 2; ++l) {
            for (int c = 0; c < 6; ++c) {
                custom_sb[i * 12 + l * 6 + c] = 0.1f * static_cast<float>(l + 1) + 0.01f * static_cast<float>(c + 1);
            }
        }
    }
    model.set_sb_params(Tensor::from_vector(custom_sb, {16, 12}, Device::CUDA), 2);
    const auto attrs = lfs::io::get_ply_attribute_names(model);
    EXPECT_NE(std::find(attrs.begin(), attrs.end(), "sb_params_0"), attrs.end());
    EXPECT_NE(std::find(attrs.begin(), attrs.end(), "sb_params_11"), attrs.end());

    ASSERT_TRUE(lfs::io::save_ply(model, {.output_path = ply_path, .binary = true}).has_value());
    auto loaded_ply = lfs::io::load_ply(ply_path);
    ASSERT_TRUE(loaded_ply.has_value());
    ASSERT_TRUE(loaded_ply->value.has_spherical_beta());
    EXPECT_EQ(loaded_ply->value.get_sb_lobes(), 2);
    const auto loaded_sb = loaded_ply->value.sb_params_raw().cpu().to_vector();
    ASSERT_EQ(loaded_sb.size(), custom_sb.size());
    for (size_t k = 0; k < custom_sb.size(); ++k) {
        EXPECT_NEAR(loaded_sb[k], custom_sb[k], 1e-6f);
    }

    auto stripped = model.clone();
    stripped.clear_spherical_beta();
    EXPECT_FALSE(stripped.has_spherical_beta());
    ASSERT_TRUE(lfs::io::save_ply(stripped, {.output_path = stripped_path, .binary = true}).has_value());
    auto loaded_stripped = lfs::io::load_ply(stripped_path);
    ASSERT_TRUE(loaded_stripped.has_value());
    EXPECT_FALSE(loaded_stripped->value.has_spherical_beta());

    std::filesystem::remove(ply_path);
    std::filesystem::remove(stripped_path);
}

TEST(SphericalBetaSplatTest, TransformRotatesLobeAxis) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    auto model = make_test_splat(1, 1);
    // Single lobe pointing +X (theta = pi/2, phi = 0)
    const float hpi = std::numbers::pi_v<float> * 0.5f;
    std::vector<float> init_row = {0.2f, 0.3f, 0.4f, hpi, 0.0f, 0.5f};
    model.set_sb_params(Tensor::from_vector(init_row, {1, 6}, Device::CUDA), 1);

    const glm::mat4 rot_z90 = glm::rotate(glm::mat4(1.0f), hpi, glm::vec3(0.0f, 0.0f, 1.0f));
    transform(model, rot_z90);
    const auto rotated = model.sb_params_raw().cpu().to_vector();
    // +X rotated +90 deg around +Z points +Y (theta = pi/2, phi = pi/2)
    EXPECT_NEAR(rotated[3], hpi, 1e-5f);
    EXPECT_NEAR(rotated[4], hpi, 1e-5f);
    EXPECT_FLOAT_EQ(rotated[0], 0.2f);
    EXPECT_FLOAT_EQ(rotated[5], 0.5f);
}

TEST(SphericalBetaKernelTest, ForwardAndBackwardMatchFiniteDifferences) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    constexpr uint32_t sb_lobes = 2;
    const std::vector<float> dirs_h = {0.45f, -0.35f, 0.82f};
    const std::vector<float> sb_h = {
        -0.2f, 0.3f, 0.1f, 0.85f, 1.25f, 0.15f,
        0.1f, -0.4f, 0.5f, 1.10f, 2.40f, 0.80f};
    const std::vector<float> weights_h = {0.7f, -0.4f, 1.1f};

    auto dirs = Tensor::from_vector(dirs_h, {1, 1, 3}, Device::CUDA);
    auto sb = Tensor::from_vector(sb_h, {1, sb_lobes * 6}, Device::CUDA);
    auto colors = Tensor::zeros({1, 1, 3}, Device::CUDA);
    auto v_colors = Tensor::from_vector(weights_h, {1, 1, 3}, Device::CUDA);
    auto v_sb = Tensor::zeros({1, sb_lobes * 6}, Device::CUDA);
    auto v_means = Tensor::zeros({1, 3}, Device::CUDA);

    gsplat_lfs::launch_spherical_beta_add_fwd_kernel(
        dirs.ptr<float>(), sb.ptr<float>(), nullptr, sb_lobes, 1, 1, 3, colors.ptr<float>());
    gsplat_lfs::launch_spherical_beta_bwd_kernel(
        dirs.ptr<float>(), sb.ptr<float>(), v_colors.ptr<float>(),
        sb_lobes, 1, 1, 3, v_sb.ptr<float>(), v_means.ptr<float>());
    cudaDeviceSynchronize();

    const auto c_out = colors.cpu().to_vector();
    const double dot_out = weights_h[0] * c_out[0] + weights_h[1] * c_out[1] + weights_h[2] * c_out[2];
    const double dot_ref = eval_sb_scalar_loss_host(dirs_h, sb_h, weights_h, sb_lobes);
    EXPECT_NEAR(dot_out, dot_ref, 1e-5);

    const auto grad_sb = v_sb.cpu().to_vector();
    const auto grad_m = v_means.cpu().to_vector();
    constexpr double eps = 1e-4;
    for (size_t k = 0; k < sb_h.size(); ++k) {
        auto p_plus = sb_h;
        auto p_minus = sb_h;
        p_plus[k] += static_cast<float>(eps);
        p_minus[k] -= static_cast<float>(eps);
        const double fd = (eval_sb_scalar_loss_host(dirs_h, p_plus, weights_h, sb_lobes) -
                           eval_sb_scalar_loss_host(dirs_h, p_minus, weights_h, sb_lobes)) /
                          (2.0 * eps);
        EXPECT_NEAR(grad_sb[k], fd, 5e-3) << "sb param index " << k;
    }
    for (size_t k = 0; k < 3; ++k) {
        auto d_plus = dirs_h;
        auto d_minus = dirs_h;
        d_plus[k] += static_cast<float>(eps);
        d_minus[k] -= static_cast<float>(eps);
        const double fd = (eval_sb_scalar_loss_host(d_plus, sb_h, weights_h, sb_lobes) -
                           eval_sb_scalar_loss_host(d_minus, sb_h, weights_h, sb_lobes)) /
                          (2.0 * eps);
        EXPECT_NEAR(grad_m[k], fd, 5e-3) << "mean dir axis " << k;
    }
}

TEST(SphericalBetaKernelTest, DelayedOptimizerStartRegularizationAndBetaClamp) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    auto model = make_test_splat(4, 1, 0.5f);
    AdamConfig cfg;
    cfg.param_lrs["means"] = 0.0f;
    cfg.param_lrs["sh0"] = 0.0f;
    cfg.param_lrs["scaling"] = 0.0f;
    cfg.param_lrs["rotation"] = 0.0f;
    cfg.param_lrs["opacity"] = 0.0f;
    cfg.param_lrs["sb_params"] = 0.05f;
    AdamOptimizer opt(model, cfg);
    opt.allocate_gradients();
    opt.set_sb_constraints(10, 0.5f, 0.2f);

    const auto before = model.sb_params_raw().cpu().to_vector();

    // Before sb_start_iter (iter = 5), gradients on sb_params must not step parameters.
    auto& sb_grad = opt.get_grad(ParamType::SbParams);
    sb_grad.fill_(10.0f);
    opt.step(5);
    opt.zero_grad(5);
    cudaDeviceSynchronize();
    EXPECT_EQ(model.sb_params_raw().cpu().to_vector(), before);

    // Zero image grad + decoupled visible-only color decay (blend_peak = [1, 0, 1, 0])
    // shrinks visible splat raw RGB from 0.2 -> < 0.2 while leaving invisible splat untouched,
    // floors raw RGB at -0.75f, and clamps beta >= 0.5f.
    auto sb_host = before;
    sb_host[0] = 0.5f;      // visible splat 0 r -> shrinks cleanly
    sb_host[1] = -2.0f;     // visible splat 0 g -> floored at -0.75f
    sb_host[5] = 0.1f;      // beta below min_beta -> clamped to 0.5f
    sb_host[6] = 0.5f;      // invisible splat 1 r -> untouched by color decay
    model.sb_params_raw().copy_from(Tensor::from_vector(sb_host, {4, 6}, Device::CUDA));

    auto blend_peak = Tensor::from_vector(std::vector<float>{1.0f, 0.0f, 1.0f, 0.0f}, {4}, Device::CUDA);
    opt.set_gut_regularization(GutRegularizationConfig{.blend_peak = blend_peak.ptr<float>()});
    auto& sb_grad2 = opt.get_grad(ParamType::SbParams);
    sb_grad2.fill_(0.0f);
    opt.step(10);
    cudaDeviceSynchronize();
    const auto after = model.sb_params_raw().cpu().to_vector();
    EXPECT_LT(after[0], 0.5f);
    EXPECT_GT(after[0], 0.45f);
    EXPECT_FLOAT_EQ(after[1], -0.75f);
    EXPECT_GE(after[5], 0.5f);
    EXPECT_FLOAT_EQ(after[6], 0.5f);
}

TEST(SphericalBetaSplatTest, ExportableStorageRebindPreservesSbInCudaDirect) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    auto storage_res = SplatExportableStorage::create(32, /*sh_degree=*/0);
    ASSERT_TRUE(storage_res.has_value()) << storage_res.error();
    const auto& storage = *storage_res;
    auto alloc = storage.make_allocator();

    auto direct_sb = alloc(TensorShape({16, 12}), 32, DataType::Float32, "SplatData.sb_params");
    EXPECT_TRUE(direct_sb.is_valid());
    EXPECT_FALSE(direct_sb.is_external_storage());
    EXPECT_GE(direct_sb.capacity(), 32u);

    auto model = make_test_splat(16, 2, 0.25f);
    const auto expected_sb = model.sb_params_raw().cpu().to_vector();

    auto rebound = storage.rebindSplatData(model, alloc);
    ASSERT_TRUE(rebound.has_value()) << rebound.error();
    EXPECT_TRUE(model.has_spherical_beta());
    EXPECT_EQ(model.get_sb_lobes(), 2);
    EXPECT_TRUE(model.means_raw().is_external_storage());
    EXPECT_FALSE(model.sb_params_raw().is_external_storage());
    EXPECT_GE(model.sb_params_raw().capacity(), 32u);
    EXPECT_EQ(model.sb_params_raw().cpu().to_vector(), expected_sb);

    // Regression: mutating Means before SbParams (random_choose / add_new_params)
    // must keep has_spherical_beta() and row counts synchronized.
    random_choose(model, 8);
    EXPECT_EQ(model.size(), 8);
    EXPECT_TRUE(model.has_spherical_beta());
    EXPECT_EQ(model.sb_params_raw().size(0), 8u);

    auto grown_model = make_test_splat(8, 2, 0.0f);
    AdamConfig cfg;
    cfg.initial_capacity = 32;
    AdamOptimizer opt(grown_model, cfg);
    opt.allocate_gradients(32);
    opt.add_new_params(ParamType::Means, Tensor::zeros({4, 3}, Device::CUDA), true);
    opt.add_new_params(ParamType::SbParams,
                       SplatData::make_spherical_beta_rows(4, 2, 100u, 0.0f).cuda(), true);
    EXPECT_EQ(grown_model.size(), 12);
    EXPECT_TRUE(grown_model.has_spherical_beta());
    EXPECT_EQ(grown_model.sb_params_raw().size(0), 12u);
}

namespace {

    class TestSpanStreambuf final : public ContiguousStreambuf {
    public:
        explicit TestSpanStreambuf(const std::string& data)
            : data_(reinterpret_cast<const std::byte*>(data.data()), data.size()) {
            char* const begin = const_cast<char*>(data.data());
            setg(begin, begin, begin + data.size());
        }

        [[nodiscard]] std::span<const std::byte> remaining_bytes() const noexcept override {
            const auto offset = static_cast<size_t>(gptr() - eback());
            return data_.subspan(offset);
        }

    protected:
        pos_type seekoff(const off_type off, const std::ios_base::seekdir dir,
                         const std::ios_base::openmode which) override {
            if ((which & std::ios_base::in) == 0) {
                return pos_type(off_type(-1));
            }
            char* base = eback();
            char* end = egptr();
            char* target = nullptr;
            if (dir == std::ios_base::beg) {
                target = base + off;
            } else if (dir == std::ios_base::cur) {
                target = gptr() + off;
            } else if (dir == std::ios_base::end) {
                target = end + off;
            }
            if (!target || target < base || target > end) {
                return pos_type(off_type(-1));
            }
            setg(base, target, end);
            return pos_type(target - base);
        }

        pos_type seekpos(const pos_type sp, const std::ios_base::openmode which) override {
            return seekoff(off_type(sp), std::ios_base::beg, which);
        }

    private:
        std::span<const std::byte> data_;
    };

    struct RecordedTensorWrite {
        const void* ptr = nullptr;
        Device device = Device::CPU;
        TensorShape shape;
        uint64_t payload_bytes = 0;
    };

    class RecordingTensorSink final : public TensorSerializationSink {
    public:
        std::vector<RecordedTensorWrite> writes;

        void write_tensor_payload(
            std::ostream& destination,
            const Tensor& source,
            const Tensor* /*auxiliary_source*/,
            const TensorSerializationDescriptor& descriptor) override {
            const uint64_t bytes = descriptor.payload_bytes();
            writes.push_back(RecordedTensorWrite{
                .ptr = source.data_ptr(),
                .device = source.device(),
                .shape = source.shape(),
                .payload_bytes = bytes,
            });
            std::vector<char> zeros(static_cast<size_t>(bytes), '\0');
            if (!zeros.empty()) {
                destination.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
            }
        }
    };

} // namespace

TEST(SphericalBetaSplatTest, DeserializeWithAllocatorAndContiguousSpanPreservesSb) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    auto model = make_test_splat(16, 2, 0.25f);
    const auto expected_sb = model.sb_params_raw().cpu().to_vector();

    std::stringstream ss;
    model.serialize(ss);
    const std::string serialized = ss.str();

    auto storage_res = SplatExportableStorage::create(16, /*sh_degree=*/0);
    ASSERT_TRUE(storage_res.has_value()) << storage_res.error();
    auto alloc = storage_res->make_allocator();

    // CPU stream path (host tensor has capacity() == 0).
    {
        std::stringstream in_stream(serialized);
        SplatData reloaded;
        reloaded.deserialize(in_stream, alloc);
        ASSERT_TRUE(reloaded.has_spherical_beta());
        EXPECT_EQ(reloaded.get_sb_lobes(), 2);
        EXPECT_TRUE(reloaded.means_raw().is_external_storage());
        EXPECT_FALSE(reloaded.sb_params_raw().is_external_storage());
        EXPECT_EQ(reloaded.sb_params_raw().cpu().to_vector(), expected_sb);
    }

    // ContiguousStreambuf span-to-CUDA path (.licht CKPT hydration, cuda tensor capacity() == 0).
    {
        TestSpanStreambuf span_buf(serialized);
        std::istream in_stream(&span_buf);
        SplatData reloaded;
        reloaded.deserialize(in_stream, alloc);
        ASSERT_TRUE(reloaded.has_spherical_beta());
        EXPECT_EQ(reloaded.get_sb_lobes(), 2);
        EXPECT_TRUE(reloaded.means_raw().is_external_storage());
        EXPECT_FALSE(reloaded.sb_params_raw().is_external_storage());
        EXPECT_EQ(reloaded.sb_params_raw().cpu().to_vector(), expected_sb);
    }
}

TEST(SphericalBetaSplatTest, SerializeUnderSinkKeepsStableDevicePointers) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    auto model = make_test_splat(16, 2, 0.25f);

    const auto capture = [&](std::vector<RecordedTensorWrite>& out) {
        std::ostringstream os(std::ios::binary);
        RecordingTensorSink sink;
        TensorSerializationSinkScope scope(sink);
        model.serialize(os);
        out = std::move(sink.writes);
    };

    std::vector<RecordedTensorWrite> pass1;
    std::vector<RecordedTensorWrite> pass2;
    capture(pass1);
    capture(pass2);

    ASSERT_EQ(pass1.size(), 6u);
    ASSERT_EQ(pass2.size(), pass1.size());
    for (size_t i = 0; i < pass1.size(); ++i) {
        EXPECT_EQ(pass1[i].ptr, pass2[i].ptr) << "tensor index " << i;
        EXPECT_EQ(pass1[i].device, Device::CUDA) << "tensor index " << i;
        EXPECT_EQ(pass2[i].device, Device::CUDA) << "tensor index " << i;
        EXPECT_EQ(pass1[i].shape, pass2[i].shape) << "tensor index " << i;
        EXPECT_EQ(pass1[i].payload_bytes, pass2[i].payload_bytes) << "tensor index " << i;
    }
    EXPECT_EQ(pass1.back().ptr, model.sb_params_raw().data_ptr());
    EXPECT_EQ(pass1.back().shape, TensorShape({16, 12}));
}

TEST(SphericalBetaSplatTest, FixedGeometryTrainsSbParamsAndResetsSbStartIter) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    auto opt_params = lfs::core::param::OptimizationParameters::mrnf_defaults();
    EXPECT_GT(opt_params.sb_start_iter, 0);
    opt_params.freeze_all_but_colors();
    EXPECT_EQ(opt_params.sb_start_iter, 0);

    auto model = make_test_splat(8, 2, 0.25f);
    const auto means_before = model.means().cpu().to_vector();
    const auto opacity_before = model.opacity_raw().cpu().to_vector();
    const auto sb_before = model.sb_params_raw().cpu().to_vector();

    AdamConfig cfg;
    cfg.fixed_geometry = true;
    cfg.lr = 1e-2f;
    cfg.param_lrs["means"] = 1e-2;
    cfg.param_lrs["opacity"] = 1e-2;
    cfg.param_lrs["sh0"] = 1e-2;
    cfg.param_lrs["sb_params"] = 1e-2;

    AdamOptimizer optimizer(model, cfg);
    optimizer.set_sb_constraints(0, 0.25f, 0.0f);
    optimizer.allocate_gradients(8);

    // Fixed geometry keeps geometry states unallocated while SbParams allocates Adam moments.
    EXPECT_EQ(optimizer.get_state(ParamType::Means), nullptr);
    EXPECT_EQ(optimizer.get_state(ParamType::Opacity), nullptr);
    ASSERT_NE(optimizer.get_state(ParamType::SbParams), nullptr);

    optimizer.get_grad(ParamType::Means).fill_(1.0f);
    optimizer.get_grad(ParamType::Opacity).fill_(1.0f);
    optimizer.get_grad(ParamType::Sh0).fill_(0.0f);
    optimizer.get_grad(ParamType::SbParams).fill_(0.5f);

    optimizer.step(1, false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(optimizer.get_step_count(ParamType::Means), 0);
    EXPECT_EQ(optimizer.get_step_count(ParamType::Opacity), 0);
    EXPECT_EQ(optimizer.get_step_count(ParamType::SbParams), 1);
    EXPECT_EQ(model.means().cpu().to_vector(), means_before);
    EXPECT_EQ(model.opacity_raw().cpu().to_vector(), opacity_before);
    EXPECT_NE(model.sb_params_raw().cpu().to_vector(), sb_before);
}

TEST(SphericalBetaSplatTest, FusedSbJointAdamMatchesUnfusedAndAllocatesNoGrad) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    constexpr int n = 512;
    constexpr int sb_lobes = 2;
    constexpr int stride = 4;
    constexpr float min_beta = 0.25f;
    constexpr float color_reg = 0.01f;

    auto init_sb = [&](SplatData& m) {
        std::vector<float> h(static_cast<size_t>(n) * sb_lobes * 6);
        for (int i = 0; i < n; ++i) {
            for (int l = 0; l < sb_lobes; ++l) {
                const size_t off = (static_cast<size_t>(i) * sb_lobes + l) * 6;
                h[off + 0] = -0.3f + 0.02f * static_cast<float>((i + l) % 13);
                h[off + 1] = 0.1f + 0.015f * static_cast<float>((i * 3 + l) % 11);
                h[off + 2] = 0.2f - 0.01f * static_cast<float>((i * 5 + l) % 7);
                h[off + 3] = 0.4f + 0.1f * static_cast<float>(l);
                h[off + 4] = -0.8f + 0.2f * static_cast<float>(i % 5);
                h[off + 5] = 0.5f + 0.25f * static_cast<float>((i + l) % 4);
            }
        }
        auto t = Tensor::from_vector(h, {static_cast<size_t>(n), static_cast<size_t>(sb_lobes * 6)}, Device::CUDA);
        ASSERT_EQ(cudaMemcpy(m.sb_params_raw().data_ptr(), t.data_ptr(), h.size() * sizeof(float), cudaMemcpyDeviceToDevice),
                  cudaSuccess);
    };

    auto ref_model = make_test_splat(n, sb_lobes, min_beta);
    auto fused_model = make_test_splat(n, sb_lobes, min_beta);
    init_sb(ref_model);
    init_sb(fused_model);

    std::vector<float> vc_h(static_cast<size_t>(n) * stride, 0.0f);
    std::vector<float> dirs_h(static_cast<size_t>(n) * 3, 0.0f);
    std::vector<float> bp_h(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        dirs_h[i * 3 + 0] = 0.3f + 0.1f * std::sin(static_cast<float>(i) * 0.17f);
        dirs_h[i * 3 + 1] = -0.2f + 0.15f * std::cos(static_cast<float>(i) * 0.23f);
        dirs_h[i * 3 + 2] = 0.9f;
        const bool visible = (i % 4 != 0);
        bp_h[i] = visible ? 0.5f : 0.0f;
        if (visible) {
            vc_h[i * stride + 0] = 0.05f * std::sin(static_cast<float>(i) * 0.31f);
            vc_h[i * stride + 1] = -0.04f * std::cos(static_cast<float>(i) * 0.19f);
            vc_h[i * stride + 2] = 0.03f * std::sin(static_cast<float>(i) * 0.11f + 0.5f);
            vc_h[i * stride + 3] = 0.123f; // depth channel should be ignored
        }
    }
    const auto v_colors = Tensor::from_vector(vc_h, {static_cast<size_t>(n), stride}, Device::CUDA);
    const auto dirs = Tensor::from_vector(dirs_h, {static_cast<size_t>(n), 3}, Device::CUDA);
    const auto blend_peak = Tensor::from_vector(bp_h, {static_cast<size_t>(n)}, Device::CUDA);
    auto v_means_ref = Tensor::zeros({static_cast<size_t>(n), 3}, Device::CUDA);
    auto v_means_fused = Tensor::zeros({static_cast<size_t>(n), 3}, Device::CUDA);

    AdamConfig cfg;
    cfg.lr = 1e-2f;
    cfg.param_lrs["sb_params"] = 1e-2;

    AdamOptimizer ref_opt(ref_model, cfg);
    AdamOptimizer fused_opt(fused_model, cfg);
    ref_opt.set_sb_constraints(0, min_beta, color_reg);
    fused_opt.set_sb_constraints(0, min_beta, color_reg);

    auto& ref_sb_grad = ref_opt.get_grad(ParamType::SbParams);
    ref_sb_grad.zero_();
    gsplat_lfs::launch_spherical_beta_bwd_kernel(
        dirs.ptr<float>(),
        ref_model.sb_params_raw().ptr<float>(),
        v_colors.ptr<float>(),
        static_cast<uint32_t>(sb_lobes),
        1u,
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(stride),
        ref_sb_grad.ptr<float>(),
        v_means_ref.ptr<float>(),
        nullptr);
    ref_opt.set_gut_regularization(GutRegularizationConfig{.blend_peak = blend_peak.ptr<float>()});
    ref_opt.step(1, false);

    ASSERT_TRUE(fused_opt.step_gut_fused_sb(
        1, v_colors.ptr<float>(), dirs.ptr<float>(),
        v_means_fused.ptr<float>(), stride, blend_peak.ptr<float>(), nullptr));
    fused_opt.step(1, false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto* fused_state = fused_opt.get_state(ParamType::SbParams);
    ASSERT_NE(fused_state, nullptr);
    EXPECT_FALSE(fused_state->grad.is_valid());
    EXPECT_EQ(fused_state->joint_bits, 8);
    EXPECT_EQ(fused_opt.get_step_count(ParamType::SbParams), 1);

    const auto ref_sb_h = ref_model.sb_params_raw().cpu().to_vector();
    const auto fused_sb_h = fused_model.sb_params_raw().cpu().to_vector();
    ASSERT_EQ(ref_sb_h.size(), fused_sb_h.size());
    for (size_t i = 0; i < ref_sb_h.size(); ++i) {
        EXPECT_NEAR(fused_sb_h[i], ref_sb_h[i], 1e-4f) << "sb idx=" << i;
    }

    const auto vm_ref_h = v_means_ref.cpu().to_vector();
    const auto vm_fused_h = v_means_fused.cpu().to_vector();
    ASSERT_EQ(vm_ref_h.size(), vm_fused_h.size());
    for (size_t i = 0; i < vm_ref_h.size(); ++i) {
        EXPECT_NEAR(vm_fused_h[i], vm_ref_h[i], 1e-5f) << "v_means idx=" << i;
    }
}

TEST(SphericalBetaSplatTest, FusedSbLazySkipAndFlushMatchesDense) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    constexpr int n = 512; // 2 blocks of 256
    constexpr int sb_lobes = 2;
    constexpr float min_beta = 0.25f;

    auto dense_model = make_test_splat(n, sb_lobes, min_beta);
    auto lazy_model = make_test_splat(n, sb_lobes, min_beta);
    {
        const auto init = dense_model.sb_params_raw().cpu();
        const auto t = init.cuda();
        ASSERT_EQ(cudaMemcpy(lazy_model.sb_params_raw().data_ptr(), t.data_ptr(),
                             init.bytes(), cudaMemcpyDeviceToDevice),
                  cudaSuccess);
    }

    std::vector<float> dirs_h(static_cast<size_t>(n) * 3);
    std::vector<float> vc_all_h(static_cast<size_t>(n) * 3);
    std::vector<float> vc_block0_h(static_cast<size_t>(n) * 3, 0.0f);
    for (int i = 0; i < n; ++i) {
        dirs_h[i * 3 + 0] = 0.2f * std::sin(static_cast<float>(i) * 0.1f);
        dirs_h[i * 3 + 1] = 0.2f * std::cos(static_cast<float>(i) * 0.1f);
        dirs_h[i * 3 + 2] = 0.96f;
        const float r = 0.04f * std::sin(static_cast<float>(i) * 0.21f + 0.3f);
        const float g = -0.03f * std::cos(static_cast<float>(i) * 0.17f + 0.1f);
        const float b = 0.025f * std::sin(static_cast<float>(i) * 0.13f + 0.7f);
        vc_all_h[i * 3 + 0] = r;
        vc_all_h[i * 3 + 1] = g;
        vc_all_h[i * 3 + 2] = b;
        if (i < 256) {
            vc_block0_h[i * 3 + 0] = r;
            vc_block0_h[i * 3 + 1] = g;
            vc_block0_h[i * 3 + 2] = b;
        }
    }
    const auto dirs = Tensor::from_vector(dirs_h, {static_cast<size_t>(n), 3}, Device::CUDA);
    const auto vc_all = Tensor::from_vector(vc_all_h, {static_cast<size_t>(n), 3}, Device::CUDA);
    const auto vc_block0 = Tensor::from_vector(vc_block0_h, {static_cast<size_t>(n), 3}, Device::CUDA);
    const auto blend_peak = Tensor::full({static_cast<size_t>(n)}, 1.0f, Device::CUDA);

    AdamConfig cfg;
    cfg.lr = 1e-3f;
    cfg.param_lrs["sb_params"] = 1e-3;
    AdamOptimizer dense_opt(dense_model, cfg);
    AdamOptimizer lazy_opt(lazy_model, cfg);
    dense_opt.set_sb_constraints(0, min_beta, 0.0f);
    lazy_opt.set_sb_constraints(0, min_beta, 0.0f);

    auto run_dense_step = [&](const int iter, const Tensor& vc) {
        auto& g = dense_opt.get_grad(ParamType::SbParams);
        g.zero_();
        gsplat_lfs::launch_spherical_beta_bwd_kernel(
            dirs.ptr<float>(),
            dense_model.sb_params_raw().ptr<float>(),
            vc.ptr<float>(),
            static_cast<uint32_t>(sb_lobes),
            1u,
            static_cast<uint32_t>(n),
            3u,
            g.ptr<float>(),
            nullptr,
            nullptr);
        dense_opt.step(iter, false); // blend_peak == nullptr => dense update every block
    };

    for (int iter = 1; iter <= 101; ++iter) {
        run_dense_step(iter, vc_all);
        ASSERT_TRUE(lazy_opt.step_gut_fused_sb(
            iter, vc_all.ptr<float>(), dirs.ptr<float>(),
            nullptr, 3, blend_peak.ptr<float>(), nullptr));
        lazy_opt.step(iter, false);
    }
    for (int iter = 102; iter <= 106; ++iter) {
        run_dense_step(iter, vc_block0);
        ASSERT_TRUE(lazy_opt.step_gut_fused_sb(
            iter, vc_block0.ptr<float>(), dirs.ptr<float>(),
            nullptr, 3, blend_peak.ptr<float>(), nullptr));
        lazy_opt.step(iter, false);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto* sb_state = lazy_opt.get_state(ParamType::SbParams);
    ASSERT_NE(sb_state, nullptr);
    ASSERT_TRUE(sb_state->lazy_step.is_valid());
    {
        const auto ls_before = sb_state->lazy_step.cpu();
        const int32_t* p = ls_before.ptr<int32_t>();
        EXPECT_EQ(p[0], 106);
        EXPECT_EQ(p[1], 101);
    }

    lazy_opt.flush_lazy_steps();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    {
        const auto ls_after = sb_state->lazy_step.cpu();
        const int32_t* p = ls_after.ptr<int32_t>();
        EXPECT_EQ(p[0], 106);
        EXPECT_EQ(p[1], 106);
    }

    const auto dense_h = dense_model.sb_params_raw().cpu().to_vector();
    const auto lazy_h = lazy_model.sb_params_raw().cpu().to_vector();
    ASSERT_EQ(dense_h.size(), lazy_h.size());
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < dense_h.size(); ++i) {
        ASSERT_TRUE(std::isfinite(lazy_h[i])) << "idx=" << i;
        max_abs_diff = std::max(max_abs_diff, std::abs(lazy_h[i] - dense_h[i]));
    }
    EXPECT_LT(max_abs_diff, 5e-4f) << "max_abs_diff=" << max_abs_diff;
}

TEST(SphericalBetaSplatTest, SbParams8BitAndLegacy16BitCheckpointRoundTrip) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    constexpr int n = 64;
    constexpr int sb_lobes = 2;
    constexpr float min_beta = 0.25f;

    auto model8 = make_test_splat(n, sb_lobes, min_beta);
    AdamConfig cfg;
    cfg.lr = 1e-2f;
    cfg.param_lrs["sb_params"] = 1e-2;
    AdamOptimizer opt8(model8, cfg);
    opt8.set_sb_constraints(0, min_beta, 0.0f);

    const auto vc = Tensor::full({static_cast<size_t>(n), 3}, 0.05f, Device::CUDA);
    const auto dirs = Tensor::full({static_cast<size_t>(n), 3}, 0.5f, Device::CUDA);
    ASSERT_TRUE(opt8.step_gut_fused_sb(1, vc.ptr<float>(), dirs.ptr<float>(), nullptr, 3, nullptr, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::stringstream ss8;
    opt8.serialize(ss8);
    AdamOptimizer reloaded8(model8, cfg);
    reloaded8.set_sb_constraints(0, min_beta, 0.0f);
    reloaded8.deserialize(ss8);
    const auto* st8 = reloaded8.get_state(ParamType::SbParams);
    ASSERT_NE(st8, nullptr);
    EXPECT_EQ(st8->joint_bits, 8);
    EXPECT_EQ(st8->exp_avg.shape(), TensorShape({static_cast<size_t>(n), static_cast<size_t>(sb_lobes * 6 * 2)}));
    EXPECT_TRUE(reloaded8.step_gut_fused_sb(2, vc.ptr<float>(), dirs.ptr<float>(), nullptr, 3, nullptr, nullptr));

    // Legacy 16-bit SbParams checkpoint round-trip.
    auto model16 = make_test_splat(n, sb_lobes, min_beta);
    AdamOptimizer opt16(model16, cfg);
    opt16.set_sb_constraints(0, min_beta, 0.0f);
    ASSERT_TRUE(opt16.step_gut_fused_sb(1, vc.ptr<float>(), dirs.ptr<float>(), nullptr, 3, nullptr, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    auto* st16_mut = opt16.get_state_mutable(ParamType::SbParams);
    ASSERT_NE(st16_mut, nullptr);
    st16_mut->joint_bits = 16;
    st16_mut->exp_avg = Tensor::zeros(
        {static_cast<size_t>(n), static_cast<size_t>(sb_lobes * 6 * 4)},
        Device::CUDA, DataType::UInt8);
    st16_mut->joint_bounds.zero_();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::stringstream ss16;
    opt16.serialize(ss16);
    AdamOptimizer reloaded16(model16, cfg);
    reloaded16.set_sb_constraints(0, min_beta, 0.0f);
    reloaded16.deserialize(ss16);
    const auto* st16 = reloaded16.get_state(ParamType::SbParams);
    ASSERT_NE(st16, nullptr);
    EXPECT_EQ(st16->joint_bits, 16);
    EXPECT_EQ(st16->exp_avg.shape(), TensorShape({static_cast<size_t>(n), static_cast<size_t>(sb_lobes * 6 * 4)}));

    EXPECT_TRUE(reloaded16.step_gut_fused_sb(2, vc.ptr<float>(), dirs.ptr<float>(), nullptr, 3, nullptr, nullptr));
    reloaded16.get_grad(ParamType::SbParams).fill_(0.1f);
    reloaded16.step(3, false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(reloaded16.get_step_count(ParamType::SbParams), 3);
}

TEST(SphericalBetaSplatTest, FusedSbStepInitializesAfterEmptyPlaceholderState) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    constexpr int n = 64;
    constexpr int cap = 128;
    constexpr int sb_lobes = 2;
    constexpr float min_beta = 0.25f;

    // Construct splat WITHOUT SB first, allocate_gradients puts an empty placeholder in states_["sb_params"].
    auto model = make_test_splat(n, /*sb_lobes=*/0);
    AdamConfig cfg;
    cfg.lr = 1e-2f;
    cfg.param_lrs["sb_params"] = 1e-2;
    cfg.initial_capacity = cap;
    AdamOptimizer opt(model, cfg);
    opt.allocate_gradients(cap);

    const auto* placeholder = opt.get_state(ParamType::SbParams);
    ASSERT_NE(placeholder, nullptr);
    EXPECT_FALSE(placeholder->exp_avg.is_valid());

    // Now initialize Spherical Beta and run fused SB step directly without pre-calling get_grad.
    model.init_spherical_beta(sb_lobes, min_beta);
    opt.set_sb_constraints(1, min_beta, 0.0f);
    ASSERT_TRUE(opt.can_fuse_gut_sb(1));

    const auto sb_before = model.sb_params_raw().cpu().to_vector();
    const auto vc = Tensor::full({static_cast<size_t>(n), 3}, 0.05f, Device::CUDA);
    const auto dirs = Tensor::full({static_cast<size_t>(n), 3}, 0.5f, Device::CUDA);
    ASSERT_TRUE(opt.step_gut_fused_sb(1, vc.ptr<float>(), dirs.ptr<float>(), nullptr, 3, nullptr, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto* st = opt.get_state(ParamType::SbParams);
    ASSERT_NE(st, nullptr);
    EXPECT_TRUE(st->is_joint());
    EXPECT_EQ(st->joint_bits, 8);
    ASSERT_TRUE(st->exp_avg.is_valid());
    EXPECT_EQ(st->exp_avg.shape(), TensorShape({static_cast<size_t>(n), static_cast<size_t>(sb_lobes * 6 * 2)}));
    EXPECT_FALSE(st->grad.is_valid());

    const auto sb_after = model.sb_params_raw().cpu().to_vector();
    bool any_changed = false;
    for (size_t i = 0; i < sb_before.size(); ++i) {
        if (std::abs(sb_after[i] - sb_before[i]) > 1e-6f) {
            any_changed = true;
            break;
        }
    }
    EXPECT_TRUE(any_changed);

    // Also verify ensure_lazy_step_capacity shrinks & resets stale step_count on compaction.
    Tensor lazy_step;
    ensure_lazy_step_capacity(lazy_step, 512, 1024, Device::CUDA, 10, /*reset_all=*/true);
    EXPECT_EQ(lazy_step.shape(), TensorShape({size_t{2}}));
    ensure_lazy_step_capacity(lazy_step, 128, 1024, Device::CUDA, 42, /*reset_all=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(lazy_step.shape(), TensorShape({size_t{1}}));
    EXPECT_EQ(lazy_step.cpu().ptr<int32_t>()[0], 42);
}
