#pragma once

#include "sdslam/mapping/triangulation.h"

namespace sdslam {

enum class DepthObservationStatus {
    kSuccess,
    kInvalidInput,
    kGeometryRejected,
    kUnobservable,
    kNonlinearUncertainty,
};

struct DepthObservationOptions {
    double sigma_pixel = 1.0;              // 当前匹配点沿极线的像素标准差。
    double min_sigma_rho = 1e-6;           // 逆深度标准差下限，不是方差。
    double max_relative_sigma = 0.5;       // sigma_rho / rho 上限。
    double max_linearization_error = 0.25; // ±1 sigma 扰动相对一阶预测的最大偏差。
    TriangulationOptions geometry;
};

struct DepthObservation {
    DepthObservationStatus status = DepthObservationStatus::kInvalidInput;
    TriangulationStatus geometry_status = TriangulationStatus::kInvalidInput;
    // 仅成功时有效，单位分别为参考局部长度的倒数及其标准差。
    double rho = 0.0;
    double sigma = 0.0;
};

// 输入成功匹配的像素、对应有效 K 和参考->当前 Sim(3)。
// 假设参考像素与位姿固定，只有当前像素沿极线方向存在 sigma_pixel 噪声。
// 由投影对 rho 的导数传播标准差，并用 ±sigma_pixel 的三角化验证线性近似。
// 不包含位姿协方差、参考像素定位噪声或遮挡模型；失败不产生可融合的观测。
DepthObservation estimateDepthObservation(
    const Eigen::Vector2d& pixel_reference,
    const Eigen::Vector2d& pixel_current,
    const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_current,
    const Sim3& reference_to_current,
    const DepthObservationOptions& options = DepthObservationOptions{});

}  // namespace sdslam
