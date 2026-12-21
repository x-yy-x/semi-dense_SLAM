#pragma once

#include <cstddef>

#include "sdslam/core/camera.h"
#include "sdslam/core/geometry.h"

namespace sdslam {

enum class DepthPropagationStatus {
    kSuccess,
    kInvalidInput,
    kUncertain,
    kBehindCamera,
    kOutOfBounds,
    kNumericalFailure,
};

struct DepthPropagationOptions {
    double min_depth = 1e-6;            // 当前局部长度单位。
    double min_sigma = 1e-6;            // 目标逆深度标准差下限。
    double process_sigma = 0.0;         // 目标逆深度的额外标准差，不代表已知位姿协方差。
    double convergence_sigma = 0.01;
    double max_relative_sigma = 0.5;
    double support_sigmas = 3.0;        // 此置信区间不得跨越 rho=0 或相机平面。
    double max_linearization_error = 0.25;
    double compatibility_sigmas = 2.0;
    double max_surface_relative_difference = 0.02; // 同一表面候选还需满足此相对 rho 差。
};

struct ProjectedDepth {
    DepthPropagationStatus status = DepthPropagationStatus::kInvalidInput;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero(); // 目标图像的连续坐标。
    double rho = 0.0;
    double sigma = 0.0; // 标准差。
    unsigned char valid = 0;
};

// 在已知 reference->target Sim(3) 下转换单个像素及逆深度分布。
// 仅接收 valid=1/2；未知或跨越几何奇点的假设拒绝传播。valid=2 不会被提升为 1。
// 线性化仅传播 rho 的不确定度，假定像素与位姿固定；不改变输入。
ProjectedDepth projectDepth(
    const Eigen::Vector2d& pixel_reference, double rho, double sigma, unsigned char valid,
    const CameraIntrinsics& camera_reference, const CameraIntrinsics& camera_target,
    const Sim3& reference_to_target,
    const DepthPropagationOptions& options = DepthPropagationOptions{});

struct DepthPropagationStats {
    std::size_t input_candidates = 0;
    std::size_t rejected = 0;
    std::size_t out_of_view = 0;
    std::size_t projected = 0;
    std::size_t output_pixels = 0;
    std::size_t compatible_collisions = 0;
    std::size_t occluded = 0;
};

struct DepthPropagationResult {
    DepthPropagationStatus status = DepthPropagationStatus::kInvalidInput;
    DepthMap depth;
    // CV_32SC2，记录所选源像素 (u,v)；空洞为 (-1,-1)，供后续迁移私有状态。
    cv::Mat source_pixels;
    DepthPropagationStats stats;
};

// 输出独立分配的目标深度图。最近像素投影，冲突先选近表面，再保留该表面中
// 标准差最小的候选；不把相邻源像素当成独立观测作高斯融合。
// 空洞 rho/sigma/valid 均为 0。最近像素离散化不保持精确的横向三维坐标；
// 精确连续投影可用 projectDepth，后续 Mapper 需要对新关键帧重新观测。
DepthPropagationResult propagateDepth(
    const DepthMap& reference, const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_target, const Sim3& reference_to_target,
    const DepthPropagationOptions& options = DepthPropagationOptions{});

}  // namespace sdslam
