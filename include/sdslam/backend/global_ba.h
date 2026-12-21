#pragma once

#include <optional>
#include <vector>

#include "sdslam/backend/backend.h"
#include "sdslam/core/camera.h"
#include "sdslam/core/config.h"
#include "sdslam/core/types.h"

namespace sdslam {

struct BAObservation {
    int keyframe = -1;
    int point = -1;
    Eigen::Vector2d uv = Eigen::Vector2d::Zero();
    // 观测帧与地标宿主帧的尺度比：q_observation = scale * q_host。
    double point_scale = 1.0;
};

// 全局 BA 的输入：关键帧位姿、世界系 ORB 地标、图像观测。
// poses 为“归一化世界系 -> 相机”的刚体位姿，points 为归一化世界坐标；
// 单目绝对尺度由固定第一帧和第一个点确定。
struct BAProblem {
    std::vector<SE3> poses;
    std::vector<Eigen::Vector3d> points;
    std::vector<BAObservation> observations;
};

// 运行全局 BA；数据不足或规模超过兜底实现上限时返回 nullopt。
// 默认使用 Eigen 稀疏 LM；定义 SDSLAM_WITH_CERES 时改用 Ceres。
// 成功时原地更新 problem->poses / points，并返回统计量。
std::optional<BAStats> runGlobalBA(BAProblem* problem,
                                   const BackendParams& params,
                                   const CameraIntrinsics& intrinsics);

}  // namespace sdslam
