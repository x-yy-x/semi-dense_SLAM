#pragma once

#include "sdslam/core/types.h"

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
