#pragma once

#include "sdslam/core/camera.h"
#include "sdslam/core/geometry.h"

namespace sdslam {

enum class TriangulationStatus {
    kSuccess,
    kInvalidInput,
    kOutOfBounds,
    kInsufficientBaseline,
    kInsufficientParallax,
    kBehindCamera,
    kReprojectionError,
    kNumericalFailure,
};

struct TriangulationOptions {
    // 基线和最小深度使用目标/各自相机的局部长度单位，不假定为米。
    double min_baseline = 1e-6;
    double min_depth = 1e-6;
    double min_parallax_radians = 1e-3;
    double max_reprojection_error_pixels = 1.0;
};

struct TriangulationResult {
    TriangulationStatus status = TriangulationStatus::kInvalidInput;
    // 仅成功时有效；失败时保持零，调用者必须先检查 status。
    Eigen::Vector3d point_reference = Eigen::Vector3d::Zero();
    Eigen::Vector3d point_current = Eigen::Vector3d::Zero();
    double depth_reference = 0.0;
    double depth_current = 0.0;
    double rho_reference = 0.0;
    double parallax_radians = 0.0;
    double reprojection_error_pixels = 0.0;
};

// 输入：两帧已去畸变像素及各自的有效针孔内参（畸变系数必须为零）。
// reference_to_current 把参考局部点变到当前局部系：p_c = s R p_r + t。
// 可由 relativeSim3(sim3FromSE3(ref.T_wc, ref.scale),
//                    sim3FromSE3(cur.T_wc, cur.scale)) 构造。
// 输出：双精度两射线最小二乘三角化，rho = 1/Z，Z 不是射线距离。
// 不估计位姿/像素不确定度、不判定滤波收敛，也不修改任何关键帧。
TriangulationResult triangulate(
    const Eigen::Vector2d& pixel_reference,
    const Eigen::Vector2d& pixel_current,
    const CameraIntrinsics& camera_reference,
    const CameraIntrinsics& camera_current,
    const Sim3& reference_to_current,
    const TriangulationOptions& options = TriangulationOptions{});

}  // namespace sdslam
