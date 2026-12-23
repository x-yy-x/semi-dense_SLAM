#pragma once

#include <cstdint>

#include "sdslam/mapping/depth_observation.h"

namespace sdslam {

struct DepthFilterOptions {
    double rho_min = 0.05;
    double rho_max = 5.0;
    double min_sigma = 1e-6;
    double convergence_sigma = 0.01;
    double initial_alpha = 2.0; // Beta 内点概率先验。
    double initial_beta = 2.0;
    double convergence_inlier_probability = 0.6;
    double invalidation_inlier_probability = 0.1;
    unsigned int min_inlier_observations = 5;
    unsigned int min_observations_before_invalidation = 10;
};

struct DepthFilterState {
    double rho = 0.0;
    double sigma = 0.0; // 对外始终返回标准差，内部使用方差。
    double alpha = 0.0;
    double beta = 0.0;
    double inlier_probability = 0.0;
    std::uint64_t observations = 0;
    std::uint64_t inlier_observations = 0;
    // 与 DepthMap 一致：0 无效/未初始化，1 收敛，2 未收敛。
    unsigned char valid = 0;
};

enum class DepthFilterUpdateStatus {
    kUpdated,
    kNotInitialized,
    kInactive,
    kInvalidObservation,
    kDuplicateOrOutOfOrder,
    kNumericalFailure,
};

struct DepthFilterUpdateResult {
    DepthFilterUpdateStatus status = DepthFilterUpdateStatus::kNotInitialized;
    double inlier_weight = 0.0; // 本次观测属于高斯分支的后验概率。
};

// 一个参考像素的独立滤波器；不是线程安全容器，不持有共享 Keyframe。
// Gaussian/Uniform 混合似然 + Gaussian/Beta 近似后验，以矩匹配融合。
class DepthFilter {
public:
    // 参数非法时抛出 std::invalid_argument，避免静默回退到不同概率模型。
    explicit DepthFilter(const DepthFilterOptions& options = DepthFilterOptions{});

    // 初始化/显式重置，成功后 valid=2；非法先验返回 false 且不改变原状态。
    bool initialize(double rho, double sigma);

    // 更换参考相机后的坐标传播，不是新观测：保留 Beta、计数与去重序号。
    // 不允许把未收敛先验提升为收敛；范围外或非法输入不改变原状态。
    bool reanchor(double rho, double sigma);

    // 已收敛深度在后续多帧持续匹配失败后重新打开为未收敛状态，
    // 放大概率以重新进行宽区间极线搜索；不改均值与 Beta 计数。
    bool reopen(double sigma);

    // 仅融合成功且位于 rho 区间内的观测。id 是同一参考种子的单调帧序号；
    // 重复/乱序 id、非法观测不会改变任何状态。几何失败/不可见时无需调用。
    // 独立 id 不保证统计独立性，调用方还需避免重复图像及强相关观测。
    DepthFilterUpdateResult update(const DepthObservation& observation,
                                  std::uint64_t observation_id);

    // 返回值快照；valid=0 的状态不可发布为有效深度。
    DepthFilterState state() const;

private:
    DepthFilterOptions options_;
    double mean_ = 0.0;
    double variance_ = 0.0;
    double alpha_ = 0.0;
    double beta_ = 0.0;
    std::uint64_t observations_ = 0;
    std::uint64_t inlier_observations_ = 0;
    std::uint64_t last_observation_id_ = 0;
    unsigned char valid_ = 0;
    bool initialized_ = false;
};

}  // namespace sdslam
