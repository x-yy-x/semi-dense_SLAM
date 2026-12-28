#pragma once

#include "sdslam/core/types.h"
#include "sdslam/frontend/preprocessor.h"

namespace sdslam {

// 前端跟踪接口。实现者只依赖 core 的类型，不感知建图与后端。
// 输入：当前帧、参考关键帧（含深度图）、先验位姿（常数速度模型）。
// 输出：优化后的 T_wc 与统计量；失败返回 false。
class Tracker {
public:
    virtual ~Tracker() = default;
    virtual bool track(const Frame& frame,
                       const Keyframe& reference,
                       const SE3& prior,
                       SE3* pose,
                       TrackStats* stats) = 0;
};

// 输入去畸变内参及前端配置。参考帧首层为原分辨率灰度图，rho 为逆深度。
class DirectTracker final : public Tracker {
public:
    DirectTracker(const cv::Mat& rectified_K, const std::string& config_path);
    // 失败时不改写 pose，统计量反映最后一次细层对齐结果。
    bool track(const Frame& frame, const Keyframe& reference, const SE3& prior,
               SE3* pose, TrackStats* stats) override;
    // 建图种子的像素与预处理选点不一定重合。
    bool trackMapped(const Frame&, const Keyframe&, const SE3&, SE3*, TrackStats*);
    bool multiviewEnabled() const { return epipolar_weight_ > 0; }
private:
    bool align(const Frame&, const Keyframe&, const SE3&, SE3*, TrackStats*, bool);
    cv::Mat K_;
    Preprocessor processor_;
    // pixel_noise_ 是灰度观测噪声标准差；motion_weight_ 控制是否叠加 LSD-SLAM
    // 的深度不确定度随运动放大项。
    double huber_, lambda_, max_error_, min_inliers_, min_visible_, pixel_noise_;
    bool motion_weight_ = false;
    double epipolar_weight_ = 0.0;
    int iterations_, min_points_;
};

// 骨架阶段的占位实现：直接返回先验位姿，用于打通端到端数据流。
class MockTracker : public Tracker {
public:
    bool track(const Frame& frame,
               const Keyframe& reference,
               const SE3& prior,
               SE3* pose,
               TrackStats* stats) override;
};

}  // namespace sdslam
