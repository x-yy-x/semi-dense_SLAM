#pragma once

#include <optional>
#include <vector>

#include <opencv2/features2d.hpp>

#include "sdslam/backend/backend.h"
#include "sdslam/core/camera.h"
#include "sdslam/core/config.h"

namespace sdslam {

// ORB 地点识别 + Sim(3) 估计。
// 只依赖关键帧里的图像、ORB 描述子和半稠密深度，不感知前端。
class OrbLoopDetector {
public:
    OrbLoopDetector(const CameraIntrinsics& intrinsics,
                     const BackendParams& params);

    // 如果关键帧还没有 ORB 特征，就在金字塔第 0 层提取。
    void extract(Keyframe& keyframe) const;

    // 在历史关键帧中检索闭环；没有可靠闭环返回 nullopt。
    std::optional<LoopEdge> detect(
        const Keyframe& query,
        const std::vector<KeyframePtr>& history) const;

    // RANSAC + Umeyama 估计把 source 变换到 target 的 Sim(3)。
    static std::optional<Sim3> estimateSim3(
        const std::vector<Eigen::Vector3d>& source,
        const std::vector<Eigen::Vector3d>& target,
        double inlier_threshold,
        int min_inliers,
        int max_iterations = 200);

private:
    CameraIntrinsics intrinsics_;
    BackendParams params_;
    cv::Ptr<cv::ORB> orb_;
};

}  // namespace sdslam
