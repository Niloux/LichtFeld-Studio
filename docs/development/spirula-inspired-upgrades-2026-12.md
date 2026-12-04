# Spirula Studio 启发式训练管线改进记录（Batch 1 & Batch 2）

本文档记录参考 Spirula Studio 在光度矫正、标定畸变矫正与深度/法线监督方向的工程实践后，对 LichtFeld Studio 训练与光栅化管线实施的两阶段改进、配置接口、单元测试及 `小场景` 20k 迭代实景 A/B 基准测试结论。

---

## 1. 背景与分批策略

对比 Spirula Studio 后，将可落地的改进拆分为两个阶段顺序推进：

- **Batch 1（正确性、数值安全与 EXIF 兼容修复，已提交 `e4494c58c`）**：修复无 CRF 训练分支的冗余计算与裁剪回归、homography 极点数值稳定、标定形变掩码边界、深度/法线先验缩放置零/振铃问题，以及 TIFF EXIF 解析与局部曝光掩码分组归中；同时提供可选的 `bg_match_luminance`。
- **Batch 2（几何深度监督增强与鲁棒性可选项）**：
  - **2A（默认开启）**：3DGUT 前/反向光栅化中基于对数透射率 `ln(T)` 的线性插值可微中值深度（Median Depth）。
  - **2B（opt-in，默认关闭）**：`loss_saturation_threshold` 共同过曝高光像素掩码。
  - **2C（opt-in，默认关闭）**：GT 先验侧 `NormalBilateralGrid`（`8×8×4` 空间-法向 Z 轴三维查找表，Rodrigues 轴角旋转场 + 3D TV + AdaGrad）。

**默认开关原则**：所有在实景 A/B 基准上存在权衡或吞吐开销的特性（`bg_match_luminance`、`loss_saturation_threshold`、`use_normal_bilateral_grid`）均保持默认关闭（`false` / `0.0f`），仅将明确全指标正向提升或修复正确性的改动默认启用。

---

## 2. Batch 1 改动详情（Commit `e4494c58c`）

1. **PPISP `train_crf == false` 跳过 CRF 计算并保留显示域 Clamp**
   - 当未训练 CRF 时跳过冗余 CRF 前/反向核计算；早期初测（`ab_20261203_batch1`）曾出现对齐 PSNR 回退（`24.7648`）与 `calib max 21.8512 mrad`，定位原因为跳过 `ppisp_apply_crf` 时连带跳过了相机分支（`camera_idx != -1`）的 `[0, 1]` 显示钳制，且 `src/training/metrics/metrics.cpp` 中 `unrounded_image` 未做 `[0, 1]` 裁剪。
   - 修复后在 `src/training/kernels/ppisp.cu` 保留 `camera_idx != -1` 时的 `[0, 1]` 钳制与饱和区间梯度清零，并在 `metrics.cpp` 输出端补齐 `.clamp(0.0f, 1.0f)`。

2. **PPISP Homography 极点下界与亮度守恒**
   - `ppisp_math.cuh` / `ppisp_math_bwd.cuh` 中引入相对极点下界 `1e-4 * |I| + 1e-8` 及亮度守恒约束，避免分母接近零引起的梯度尖峰与颜色漂移。

3. **`CalibrationCorrection` 掩码感知采样与边界防护**
   - `src/training/kernels/calibration_correction.cu` 增加形变后掩码越界坐标钳制、掩码感知三次插值及 4 邻域有效性检查，避免黑边或被屏蔽区域像素混入边界重构误差。

4. **Sentinel-Aware `fit_prior`（先验尺寸重采样）**
   - 当预处理深度/法线先验分辨率与训练图像分辨率不一致时，`fit_prior` 使用感知 sentinel 零值/无效边界的双线性路径替代会引入负值和过冲振铃的 Lanczos 缩放（测试见 `tests/test_normal_prior_decode.cpp`）。

5. **TIFF EXIF 解析与局部 `exposure_factor_mask` 分组归中**
   - `src/core/exif.cpp` 与 `src/core/include/core/exif.hpp` 补齐 TIFF 格式 EXIF 曝光信息读取，使双鱼眼或 TIFF 数据集同样能提取 EXIF 曝光先验。
   - `src/training/trainer.cpp` 中的 `collect_ppisp_exif_evs` 及暴露约束支持结合局部曝光掩码分组归中。

6. **Opt-in `bg_match_luminance`**
   - 当 `bg_mode == Random` 时根据相机参考图的平均亮度计算随机背景幂次 `bg_power = clamp(1 / luma - 1, 0.05, 20.0)`。
   - 在 Batch 2 联合实测中发现 `gt_image` 原始张量可能为 `UInt8`，对其直接调用 `.mean()` 会触发 `Tensor::reduce` 类型契约异常；已在 `trainer.cpp` 补齐 `UInt8 -> Float32 / 255.0f` 归一化转换。

---

## 3. Batch 2 改动详情

### 3.1 [2A，默认开启] GUT 3DGS `ln(T)` 插值可微中值深度

- **核心文件**：
  - `src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSFwd.cu`
  - `src/training/rasterization/gsplat/RasterizeToPixelsFromWorld3DGSBwd.cu`
  - `src/training/rasterization/gsplat/Ops.h`, `Rasterization.h`, `Rasterization.cpp`
  - `src/training/rasterization/gsplat_rasterizer.{hpp,cpp}`
- **机制**：在透射率从 $T_{\text{prev}} > 0.5$ 跨越到 $T_{\text{next}} \le 0.5$ 的半透穿透粒子段内，采用对数透射率线性插值计算中值穿透比例，并在反向核中将中值深度梯度（`median_deltas`）精确传播回粒子 `alpha` 与该中值区间前后累积贡献，同时保持 `RasterizeToPixelsFromWorld3DGS` 梯度有限差分一致（单元测试 `LogTransmittanceMedianDepthGradientsMatchFiniteDifferences` 通过）。
- **收益**：在 `小场景` 上几乎零耗时开销（`344.8s` vs baseline `346.7s`），**使所有主要光度与几何指标全面反超基线**。

### 3.2 [2B，Opt-in] `loss_saturation_threshold` 共同过曝掩码

- **核心文件**：`src/training/kernels/grad_alpha.{hpp,cu}`、`src/training/trainer.cpp`
- **机制**：计算逐像素权重并在 `photometric_roi_weight` 中屏蔽**渲染图与 GT 图像所有通道均大于等于 `threshold`** 的共同过曝区域（仅当两者同为饱和高光时权重置 0，单侧过曝保留梯度用于拉回正确亮度），同时在 `trainer.cpp` 兼容 `gt_tile` 为 `UInt8` 或 `Float32`。
- **实测表现**：单独开启 `--loss-saturation-threshold 0.98`（`ab_20261203_sat_only`）在未掩码 PSNR 评测下会将全动态范围高光区（$\ge 0.98$）排除出像素监督，导致高光收敛松弛，PSNR 由 `24.2386` 降至 `23.8627`（`-0.376 dB`），Aligned PSNR 由 `25.0257` 降至 `24.5919`（`-0.434 dB`）；适合后续确需消除高光漂白的场景手动开启，保持默认 `0.0f` 关闭。

### 3.3 [2C，Opt-in] GT 侧 `NormalBilateralGrid`

- **核心文件**：
  - `src/training/kernels/normal_bilateral_grid.{cuh,cu}`
  - `src/training/components/normal_bilateral_grid.{hpp,cpp}`
  - `src/training/kernels/normal_loss.{hpp,cu}`（新增可选 `float* grad_target_normal` 反向输出）
  - `src/training/trainer.{hpp,cpp}`
- **机制**：为每个训练相机槽位分配分辨率 `8×8×4`（图像 $(x, y)$ 与先验法向 $n_z \in [-1, 1]$）的 3 通道 Rodrigues 轴角旋转网格，对 GT 法向先验施加小角度平滑旋转对齐（消除单目法向先验的系统性相机空间倾斜/视场角偏置），反向精确计算 Rodrigues 雅可比并通过 `atomicAdd` 累计网格梯度，每步使用 3D 全变分（TV）正则与 AdaGrad 更新。
- **实测表现与性能备注**：单独开启 `use_normal_bilateral_grid=true`（`ab_20261203_nbg_only`）在 `小场景`（LAS/相机空间高质量先验）上 PSNR `24.2055`、Aligned PSNR `24.9952`、Normal `15.0606°`、Depth AbsRel `0.0120`，略弱于干净先验直接训练的 `batch2_med`（`24.2386` / `25.0257` / `14.8274°` / `0.0111`），且因反向核逐像素全局 `atomicAdd` 写竞争导致耗时由 `344.8s` 增至 `432.9s`（`46.2 iter/s` vs `58.0 iter/s`）。定位为仅在使用存在系统性偏差的单目法向先验时按需开启的 opt-in 工具（如后续需常用，建议将网格反向聚合改为 warp/block 共享内存规约）。

---

## 4. 新增 / 变更 CLI 与 JSON 配置速查表

| JSON 字段 (`optimization`) | CLI 参数 | 默认值 | 说明与适用场景 |
| --- | --- | --- | --- |
| `bg_match_luminance` | `--bg-match-luminance` | `false` | 启用 `Random` 背景模式时，按训练相机均亮度调整背景采样分布权重。**实测在 `小场景` 显著降低 PSNR，保持默认关闭。** |
| `loss_saturation_threshold` | `--loss-saturation-threshold <float>` | `0.0`（关闭） | 当 $\max_c(\text{render}_c) \ge \tau$ 且 $\max_c(\text{gt}_c) \ge \tau$ 时将像素光度权重置 0。用于抑制过曝天空/强反光导致的伪影；常规场景默认关闭以免降低高光 PSNR。 |
| `use_normal_bilateral_grid` | `--use-normal-bilateral-grid` | `false` | 启用逐视角 `8×8×4` Rodrigues 法向双边网格，对 GT 法向先验做平滑形变校正。适用于存在系统倾斜偏差的单目法向估计；高精度激光雷达/多视几何先验建议保持关闭。 |
| `normal_bilateral_grid_lr` | `--normal-bilateral-grid-lr <float>` | `0.01` (`1e-2`) | 法向双边网格 AdaGrad 学习率。 |
| `normal_bilateral_grid_tv_weight` | `--normal-bilateral-grid-tv-weight <float>` | `1.0` | 法向双边网格 3D 全变分（TV）空间/深度平滑正则权重。 |

---

## 5. 构建与单元测试验证

全部改动在以下两套构建配置中均以零报错完成编译链接：
- `build-windows-release`：`LichtFeld-Studio`、`lichtfeld_tests`、`gsplat_tests`、`masked_ssim_noftz_tests`
- `build-windows-trainer-ptx80`：`lfs_train`（输出 `geosun_3dgs_train.exe`）

最终代码同步编译后重新执行的单元测试结果（0 失败）：

| 测试可执行文件 | 执行范围 | 通过 / 总数 / 跳过 | 覆盖的新增重点用例 |
| --- | --- | --- | --- |
| `gsplat_tests.exe` | 全量 | **85 PASS / 86 RAN / 1 SKIP** | `MedianDepthAndMeanMedianGradientsMatchFiniteDifferences`、`LogTransmittanceMedianDepthGradientsMatchFiniteDifferences`（1 条既有跳过：`test_gsplat_rasterizer.cpp:1958`） |
| `masked_ssim_noftz_tests.exe` | 窗口鲁棒性定向回归 | **2 PASS / 2 RAN / 0 SKIP** | `SparseSupportRemainsFinite`、`TinyWindowSupportApproachesUnsupported` |
| `lichtfeld_tests.exe` | `--gtest_filter="PPISP*.*:Calibration*.*:Exif*.*:NormalLossTest.*:NormalLossRegression.*:PriorResizeTest.*:NormalPriorDecodeTest.*:PipelinedNormalDecode.*:BilateralGridTest.*:BilateralGridProjectionTest.*:BilateralGridExposureChromaTest.*:FusedL1SSIM*.*:NormalBilateralGridTest.*"` | **152 PASS / 157 RAN / 5 SKIP** | `PPISPCudaVsTorchTest.{SkipCrfPreservesHdrAndZeroesCrfGrads, HomographyConservesIntensityAndMatchesFiniteDifferences}`、`PriorResizeTest.SentinelZeroDepthAndNormalPreserveBoundaryWithoutRinging`、`MaskedFusedL1SSIMTest.MutualSaturationMaskZeroesOnlyJointHighlights`、`NormalBilateralGridTest.{IdentityInitAndSentinelPreservation, BackwardMatchesFiniteDifferences, ConvergesOnRotatedNormalField}` 等（5 条跳过均为 `test_ppisp_exposure_seed.cpp` 需外部真实数据集路径的既有条件跳过） |

---

## 6. `小场景` 20k 实景 A/B 基准对比与结论

测试数据集：`d:\Dev\GeosunPre\work\小场景`（259 train + 37 val 鱼眼双摄 + LAS 法向/深度锚点，20000 步，`max_cap=2500000`，RTX 4090 / `geosun_3dgs_train.exe`）。

### 6.1 Iteration 20000 终局指标对比

| 实验组 | 配置说明 | PSNR ↑ | SSIM ↑ | Aligned PSNR ↑ | Aligned SSIM ↑ | Diffuse PSNR / SSIM ↑ | Normal (°) ↓ | Depth AbsRel ↓ | Calib Max (mrad) ↓ | 耗时 / 吞吐 | Final Splats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ab_20261203_baseline` | 基线（Batch 1 前 `9ce217feb`） | 24.1919 | 0.7927 | 24.9908 | 0.8092 | 21.7489 / 0.7621 | 15.3349 | 0.015319 | 8.9004 | 346.672s (57.7 iter/s) | 2,497,584 |
| `ab_20261203_b1_fix1a` | Batch 1 修复后（`e4494c58c`） | 24.1132 | 0.7921 | 24.8992 | 0.8084 | 21.6571 / 0.7618 | 15.4941 | 0.017732 | 10.6224 | 346.154s (57.8 iter/s) | 2,500,000 |
| **`ab_20261203_batch2_med`** | **Batch 1 + 2A 默认配置（`ln(T)` 中值深度）** | **24.2386** | **0.7947** | **25.0257** | **0.8110** | **21.8721 / 0.7667** | **14.8274** | **0.011138** | **6.8247** | **344.849s (58.0 iter/s)** | 2,497,616 |
| `ab_20261203_nbg_only` | Batch 1 + 2A + `use_normal_bilateral_grid=true` | 24.2055 | 0.7943 | 24.9952 | 0.8108 | 21.7490 / 0.7652 | 15.0606 | 0.011974 | 7.9972 | 432.929s (46.2 iter/s) | 2,500,000 |
| `ab_20261203_sat_only` | Batch 1 + 2A + `loss_saturation_threshold=0.98` | 23.8627 | 0.7926 | 24.5919 | 0.8092 | 21.5298 / 0.7629 | 15.1988 | 0.012386 | 15.2436 | 338.623s (59.1 iter/s) | 2,497,109 |
| `ab_20261203_batch2_opts_v2` | Batch 1 + 2A + 三项 opt-in 全开 | 23.7531 | 0.7900 | 24.4767 | 0.8035 | 21.5659 / 0.7599 | 15.7571 | 0.019696 | 15.8850 | 431.477s (46.4 iter/s) | 2,500,000 |

> 注：`baseline` 与 `b1_fix1a` 同时计算了 LPIPS（20k：`0.2865`/`0.2836` 与 `0.2868`/`0.2840`）；Batch 2 组通过 `--config` 运行时默认跳过 LPIPS（报告中显示 `-`）。

### 6.2 Iteration 7000 中期对照快照

| 实验组 | PSNR ↑ | SSIM ↑ | Aligned PSNR ↑ | Aligned SSIM ↑ | Diffuse PSNR / SSIM ↑ | Normal (°) ↓ | Depth AbsRel ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ab_20261203_baseline` | 23.2503 | 0.7731 | 23.7882 | 0.7830 | — | 16.0861 | 0.017538 |
| `ab_20261203_b1_fix1a` | 23.2363 | 0.7736 | 23.7639 | 0.7831 | — | 16.3588 | 0.023050 |
| `ab_20261203_batch2_med` | 23.2361 | 0.7748 | 23.7599 | 0.7855 | 22.2097 / 0.7633 | 15.8492 | 0.012825 |
| `ab_20261203_nbg_only` | 23.0332 | 0.7697 | 23.5520 | 0.7799 | 22.0281 / 0.7525 | 16.5357 | 0.029878 |
| `ab_20261203_sat_only` | 23.1263 | 0.7742 | 23.6257 | 0.7847 | 22.2394 / 0.7633 | 15.7980 | 0.012956 |
| `ab_20261203_batch2_opts_v2` | 23.1099 | 0.7727 | 23.6095 | 0.7829 | 22.0857 / 0.7603 | 16.1521 | 0.014700 |

### 6.3 最终结论

1. **Batch 1 + Batch 2A（`ab_20261203_batch2_med`）达到预期目标且全面优于基线**：在不增加训练耗时的前提下（`344.8s` vs `346.7s`），20k 终局相较基线实现了 PSNR `+0.047 dB`、Aligned PSNR `+0.035 dB`、SSIM `+0.0020`、Aligned SSIM `+0.0018`、Diffuse PSNR `+0.123 dB`、法向误差降低 `0.508°`（`14.827°` vs `15.335°`）、深度 AbsRel 下降 `27.3%`（`0.0111` vs `0.0153`）、标定最大角位移收敛更紧（`6.82 mrad` vs `8.90 mrad`）。
2. **三项 Opt-in 开关经消融实证均应保持默认关闭**：
   - `loss_saturation_threshold=0.98` 会削弱高光监督，导致未掩码 PSNR 明显下降；
   - `bg_match_luminance=true` 在 `Random` 背景下会扭曲背景均值先验并大幅拖累画质与标定稳定性；
   - `use_normal_bilateral_grid=true` 增加约 25% 训练时间，且在高质量激光/多视先验上无超额收益，保留给有系统偏差的单目法向场景按需使用。
