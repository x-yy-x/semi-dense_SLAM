#pragma once

#include <mutex>
#include <vector>

#include "sdslam/backend/backend.h"
#include "sdslam/backend/orb_loop_detector.h"
#include "sdslam/backend/pose_graph.h"
#include "sdslam/core/config.h"

namespace sdslam {

// 回环后端的默认实现：ORB 地点识别 + Sim(3) 位姿图。
// 全局 BA 由 global_ba 模块提供，默认 Eigen 兜底，可选切换 Ceres。
class OrbBackend : public Backend {
public:
    OrbBackend(const CameraIntrinsics& intrinsics, const BackendParams& params);

    void addKeyframe(const KeyframePtr& keyframe) override;
    std::optional<LoopEdge> detectLoop(const Keyframe& keyframe) override;
    void optimize() override;
    bool lastOptimizationApplied() const override;
    std::optional<BAStats> globalBundleAdjustment() override;

    std::vector<LoopEdge> loopEdges() const;
    Sim3PoseGraph::Result lastOptimization() const;
    size_t keyframeCount() const;

private:
    static Sim3 sim3Of(const Keyframe& keyframe);
    static void applyPose(const Sim3& pose, Keyframe* keyframe);

    CameraIntrinsics intrinsics_;
    BackendParams params_;
    OrbLoopDetector detector_;

    mutable std::mutex mutex_;
    std::vector<KeyframePtr> keyframes_;
    std::vector<Sim3PoseGraph::Edge> vo_edges_;
    std::vector<LoopEdge> loop_edges_;
    Sim3PoseGraph::Result last_result_;
    size_t accepted_loops_ = 0;
    bool last_applied_ = false;
    std::optional<BAStats> depth_ba_;
};

}  // namespace sdslam
