/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "normal_bilateral_grid.cuh"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"

#include <cmath>

namespace lfs::training::kernels {
    namespace {

        constexpr int kBlockSize = 256;

        __device__ __forceinline__ void trilinear_sample_w(
            const float* __restrict__ grid,
            const int x0, const int x1, const float fx,
            const int y0, const int y1, const float fy,
            const int z0, const int z1, const float fz,
            const int X, const int Y, const int Z,
            float3& w_out) {
            const int plane = Z * Y * X;
            const int y0x0 = y0 * X + x0;
            const int y0x1 = y0 * X + x1;
            const int y1x0 = y1 * X + x0;
            const int y1x1 = y1 * X + x1;
            const int z0_off = z0 * Y * X;
            const int z1_off = z1 * Y * X;

            float vals[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float* g = grid + c * plane;
                const float v000 = g[z0_off + y0x0];
                const float v001 = g[z0_off + y0x1];
                const float v010 = g[z0_off + y1x0];
                const float v011 = g[z0_off + y1x1];
                const float v100 = g[z1_off + y0x0];
                const float v101 = g[z1_off + y0x1];
                const float v110 = g[z1_off + y1x0];
                const float v111 = g[z1_off + y1x1];

                const float c00 = v000 * (1.0f - fx) + v001 * fx;
                const float c01 = v010 * (1.0f - fx) + v011 * fx;
                const float c10 = v100 * (1.0f - fx) + v101 * fx;
                const float c11 = v110 * (1.0f - fx) + v111 * fx;
                const float c0 = c00 * (1.0f - fy) + c01 * fy;
                const float c1 = c10 * (1.0f - fy) + c11 * fy;
                vals[c] = c0 * (1.0f - fz) + c1 * fz;
            }
            w_out = make_float3(vals[0], vals[1], vals[2]);
        }

        __device__ __forceinline__ void grid_coords_from_pixel(
            const int hi, const int wi,
            const int H, const int W,
            const float nz,
            const int X, const int Y, const int Z,
            int& x0, int& x1, float& fx,
            int& y0, int& y1, float& fy,
            int& z0, int& z1, float& fz) {
            const float x = W > 1 ? static_cast<float>(wi) / static_cast<float>(W - 1) * static_cast<float>(X - 1) : 0.0f;
            const float y = H > 1 ? static_cast<float>(hi) / static_cast<float>(H - 1) * static_cast<float>(Y - 1) : 0.0f;
            const float nz_clamped = fminf(1.0f, fmaxf(-1.0f, nz));
            const float z = (1.0f - nz_clamped) * 0.5f * static_cast<float>(Z - 1);

            x0 = static_cast<int>(floorf(x));
            y0 = static_cast<int>(floorf(y));
            z0 = static_cast<int>(floorf(z));
            x0 = min(max(x0, 0), X - 1);
            y0 = min(max(y0, 0), Y - 1);
            z0 = min(max(z0, 0), Z - 1);
            x1 = min(x0 + 1, X - 1);
            y1 = min(y0 + 1, Y - 1);
            z1 = min(z0 + 1, Z - 1);
            fx = x - static_cast<float>(x0);
            fy = y - static_cast<float>(y0);
            fz = z - static_cast<float>(z0);
        }

        __device__ __forceinline__ float3 cross_f3(const float3& a, const float3& b) {
            return make_float3(
                a.y * b.z - a.z * b.y,
                a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x);
        }

        __device__ __forceinline__ float dot_f3(const float3& a, const float3& b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }

        __global__ void normal_bilateral_grid_forward_kernel(
            const float* __restrict__ grid,
            const float* __restrict__ normal_in,
            float* __restrict__ normal_out,
            const int H, const int W,
            const int X, const int Y, const int Z) {
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int hw = H * W;
            if (idx >= hw)
                return;

            const float nx = normal_in[idx];
            const float ny = normal_in[hw + idx];
            const float nz = normal_in[2 * hw + idx];
            const float norm2 = nx * nx + ny * ny + nz * nz;
            if (!isfinite(norm2) || norm2 < 0.25f) {
                normal_out[idx] = 0.0f;
                normal_out[hw + idx] = 0.0f;
                normal_out[2 * hw + idx] = 0.0f;
                return;
            }

            const int hi = idx / W;
            const int wi = idx % W;
            int x0, x1, y0, y1, z0, z1;
            float fx, fy, fz;
            grid_coords_from_pixel(hi, wi, H, W, nz, X, Y, Z, x0, x1, fx, y0, y1, fy, z0, z1, fz);

            float3 w;
            trilinear_sample_w(grid, x0, x1, fx, y0, y1, fy, z0, z1, fz, X, Y, Z, w);

            const float3 n = make_float3(nx, ny, nz);
            const float theta2 = dot_f3(w, w);
            const float wn = dot_f3(w, n);
            const float3 k1 = cross_f3(w, n);
            const float3 k2 = make_float3(
                wn * w.x - theta2 * n.x,
                wn * w.y - theta2 * n.y,
                wn * w.z - theta2 * n.z);

            float A, B;
            if (theta2 > 1.0e-8f) {
                const float theta = sqrtf(theta2);
                A = sinf(theta) / theta;
                B = (1.0f - cosf(theta)) / theta2;
            } else {
                const float t4 = theta2 * theta2;
                A = 1.0f - theta2 / 6.0f + t4 / 120.0f;
                B = 0.5f - theta2 / 24.0f + t4 / 720.0f;
            }

            normal_out[idx] = n.x + A * k1.x + B * k2.x;
            normal_out[hw + idx] = n.y + A * k1.y + B * k2.y;
            normal_out[2 * hw + idx] = n.z + A * k1.z + B * k2.z;
        }

        __global__ void normal_bilateral_grid_backward_kernel(
            const float* __restrict__ grid,
            const float* __restrict__ normal_in,
            const float* __restrict__ grad_out,
            float* __restrict__ grad_grid,
            const int H, const int W,
            const int X, const int Y, const int Z) {
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int hw = H * W;
            if (idx >= hw)
                return;

            const float nx = normal_in[idx];
            const float ny = normal_in[hw + idx];
            const float nz = normal_in[2 * hw + idx];
            const float norm2 = nx * nx + ny * ny + nz * nz;
            if (!isfinite(norm2) || norm2 < 0.25f)
                return;

            const float gx = grad_out[idx];
            const float gy = grad_out[hw + idx];
            const float gz = grad_out[2 * hw + idx];
            if ((gx == 0.0f && gy == 0.0f && gz == 0.0f) || !isfinite(gx + gy + gz))
                return;

            const int hi = idx / W;
            const int wi = idx % W;
            int x0, x1, y0, y1, z0, z1;
            float fx, fy, fz;
            grid_coords_from_pixel(hi, wi, H, W, nz, X, Y, Z, x0, x1, fx, y0, y1, fy, z0, z1, fz);

            float3 w;
            trilinear_sample_w(grid, x0, x1, fx, y0, y1, fy, z0, z1, fz, X, Y, Z, w);

            const float3 n = make_float3(nx, ny, nz);
            const float3 g = make_float3(gx, gy, gz);
            const float theta2 = dot_f3(w, w);
            const float wn = dot_f3(w, n);
            const float gw = dot_f3(g, w);
            const float gn = dot_f3(g, n);
            const float3 k1 = cross_f3(w, n);
            const float3 k2 = make_float3(
                wn * w.x - theta2 * n.x,
                wn * w.y - theta2 * n.y,
                wn * w.z - theta2 * n.z);

            float A, B, A_p, B_p;
            if (theta2 > 1.0e-8f) {
                const float theta = sqrtf(theta2);
                const float s = sinf(theta);
                const float c = cosf(theta);
                A = s / theta;
                B = (1.0f - c) / theta2;
                A_p = (theta * c - s) / (2.0f * theta2 * theta);
                B_p = (theta * s - 2.0f * (1.0f - c)) / (2.0f * theta2 * theta2);
            } else {
                const float t4 = theta2 * theta2;
                A = 1.0f - theta2 / 6.0f + t4 / 120.0f;
                B = 0.5f - theta2 / 24.0f + t4 / 720.0f;
                A_p = -1.0f / 6.0f + theta2 / 60.0f - t4 / 1680.0f;
                B_p = -1.0f / 24.0f + theta2 / 360.0f - t4 / 13440.0f;
            }

            const float s1 = dot_f3(g, k1);
            const float s2 = dot_f3(g, k2);
            const float c_w = 2.0f * (s1 * A_p + s2 * B_p);
            const float3 ng = cross_f3(n, g);
            const float3 grad_w = make_float3(
                c_w * w.x + A * ng.x + B * (wn * g.x + gw * n.x - 2.0f * gn * w.x),
                c_w * w.y + A * ng.y + B * (wn * g.y + gw * n.y - 2.0f * gn * w.y),
                c_w * w.z + A * ng.z + B * (wn * g.z + gw * n.z - 2.0f * gn * w.z));

            const float omfx = 1.0f - fx;
            const float omfy = 1.0f - fy;
            const float omfz = 1.0f - fz;
            const int ys[2] = {y0, y1};
            const int xs[2] = {x0, x1};
            const int zs[2] = {z0, z1};
            const float wys[2] = {omfy, fy};
            const float wxs[2] = {omfx, fx};
            const float wzs[2] = {omfz, fz};
            const int plane = Z * Y * X;
            const float gw_arr[3] = {grad_w.x, grad_w.y, grad_w.z};

#pragma unroll
            for (int iz = 0; iz < 2; ++iz) {
                const int z_off = zs[iz] * Y * X;
#pragma unroll
                for (int iy = 0; iy < 2; ++iy) {
                    const int zy_off = z_off + ys[iy] * X;
                    const float wzy = wzs[iz] * wys[iy];
#pragma unroll
                    for (int ix = 0; ix < 2; ++ix) {
                        const float wt = wzy * wxs[ix];
                        if (wt == 0.0f)
                            continue;
                        const int v_idx = zy_off + xs[ix];
                        atomicAdd(&grad_grid[0 * plane + v_idx], wt * gw_arr[0]);
                        atomicAdd(&grad_grid[1 * plane + v_idx], wt * gw_arr[1]);
                        atomicAdd(&grad_grid[2 * plane + v_idx], wt * gw_arr[2]);
                    }
                }
            }
        }

        __global__ void normal_bilateral_grid_tv_adagrad_step_kernel(
            float* __restrict__ grid,
            float* __restrict__ adagrad_accum,
            float* __restrict__ grad_grid,
            const float lr,
            const float tv_weight,
            const float max_angle_rad,
            const int X, const int Y, const int Z) {
            const int v_idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int plane = Z * Y * X;
            if (v_idx >= plane)
                return;

            const int z = v_idx / (Y * X);
            const int rem = v_idx % (Y * X);
            const int y = rem / X;
            const int x = rem % X;

            const float sx = (X > 1) ? tv_weight / static_cast<float>((X - 1) * Y * Z) : 0.0f;
            const float sy = (Y > 1) ? tv_weight / static_cast<float>(X * (Y - 1) * Z) : 0.0f;
            const float sz = (Z > 1) ? tv_weight / static_cast<float>(X * Y * (Z - 1)) : 0.0f;

            float w_new[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int base = c * plane;
                const float w_cur = grid[base + v_idx];
                float g = grad_grid[base + v_idx];
                if (tv_weight > 0.0f) {
                    if (x > 0)
                        g += sx * (w_cur - grid[base + v_idx - 1]);
                    if (x + 1 < X)
                        g += sx * (w_cur - grid[base + v_idx + 1]);
                    if (y > 0)
                        g += sy * (w_cur - grid[base + v_idx - X]);
                    if (y + 1 < Y)
                        g += sy * (w_cur - grid[base + v_idx + X]);
                    if (z > 0)
                        g += sz * (w_cur - grid[base + v_idx - Y * X]);
                    if (z + 1 < Z)
                        g += sz * (w_cur - grid[base + v_idx + Y * X]);
                }
                const float accum = adagrad_accum[base + v_idx] + g * g;
                adagrad_accum[base + v_idx] = accum;
                w_new[c] = w_cur - lr * g / (sqrtf(accum) + 1.0e-8f);
                grad_grid[base + v_idx] = 0.0f;
            }

            if (max_angle_rad > 0.0f) {
                const float norm2 = w_new[0] * w_new[0] + w_new[1] * w_new[1] + w_new[2] * w_new[2];
                const float max2 = max_angle_rad * max_angle_rad;
                if (norm2 > max2) {
                    const float scale = max_angle_rad / sqrtf(norm2);
                    w_new[0] *= scale;
                    w_new[1] *= scale;
                    w_new[2] *= scale;
                }
            }

#pragma unroll
            for (int c = 0; c < 3; ++c) {
                grid[c * plane + v_idx] = w_new[c];
            }
        }

    } // namespace

    void launch_normal_bilateral_grid_forward(
        const float* grid,
        const float* normal_in,
        float* normal_out,
        const int height,
        const int width,
        const int grid_x,
        const int grid_y,
        const int grid_z,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int hw = height * width;
        if (hw <= 0)
            return;
        const int blocks = (hw + kBlockSize - 1) / kBlockSize;
        normal_bilateral_grid_forward_kernel<<<blocks, kBlockSize, 0, stream>>>(
            grid, normal_in, normal_out, height, width, grid_x, grid_y, grid_z);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_bilateral_grid.forward");
    }

    void launch_normal_bilateral_grid_backward(
        const float* grid,
        const float* normal_in,
        const float* grad_out,
        float* grad_grid,
        const int height,
        const int width,
        const int grid_x,
        const int grid_y,
        const int grid_z,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int hw = height * width;
        if (hw <= 0)
            return;
        const int blocks = (hw + kBlockSize - 1) / kBlockSize;
        normal_bilateral_grid_backward_kernel<<<blocks, kBlockSize, 0, stream>>>(
            grid, normal_in, grad_out, grad_grid, height, width, grid_x, grid_y, grid_z);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_bilateral_grid.backward");
    }

    void launch_normal_bilateral_grid_tv_adagrad_step(
        float* grid,
        float* adagrad_accum,
        float* grad_grid,
        const float lr,
        const float tv_weight,
        const float max_angle_rad,
        const int grid_x,
        const int grid_y,
        const int grid_z,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int plane = grid_x * grid_y * grid_z;
        if (plane <= 0)
            return;
        const int blocks = (plane + kBlockSize - 1) / kBlockSize;
        normal_bilateral_grid_tv_adagrad_step_kernel<<<blocks, kBlockSize, 0, stream>>>(
            grid, adagrad_accum, grad_grid, lr, tv_weight, max_angle_rad, grid_x, grid_y, grid_z);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_bilateral_grid.step");
    }

} // namespace lfs::training::kernels
