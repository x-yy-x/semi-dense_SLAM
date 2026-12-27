#pragma once

#include <optional>

#include "sdslam/core/geometry.h"
#include "sdslam/core/types.h"

namespace sdslam {

// 一条闭环约束：from 关键帧观测到 to 关键帧，相对位姿为 T_from_to。
struct LoopEdge {
    int from = -1;
    int to = -1;
    Sim3 T_from_to;
    double chi2 = 0.0;
};

// 全局 BA 的统计量，用于日志和实验对比。
struct BAStats {
    int keyframes = 0;
    int points = 0;
    int observations = 0;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    bool applied = true;  // 轨迹与半稠密地图允许写回此次 BA 的位姿。
};

// 后端接口：地点识别 + Sim(3) 位姿图 + 全局 BA。实现者只依赖 core 的类型，
// 关键帧通过 shared_ptr 与 Map 共享，优化结果直接写回 Keyframe。
class Backend {
public:
    virtual ~Backend() = default;

    virtual void addKeyframe(const KeyframePtr& keyframe) = 0;

    // 返回闭环约束；没有可靠闭环时返回 nullopt。
    virtual std::optional<LoopEdge> detectLoop(const Keyframe& keyframe) = 0;

    // 优化 Sim(3) 位姿图，并更新关键帧位姿与尺度。
    virtual void optimize() = 0;
    // 有写回门限的后端可报告试算被拒绝，避免触发后续 BA 或修正轨迹。
    virtual bool lastOptimizationApplied() const { return true; }

    // 回环收敛后离线运行：优化关键帧位姿与 ORB 地标。
    // 未启用或数据不足时返回 nullopt。
    virtual std::optional<BAStats> globalBundleAdjustment() = 0;
};

// 骨架阶段的占位实现：不产生任何闭环，便于 app 在无后端时也能跑通。
class MockBackend : public Backend {
public:
    void addKeyframe(const KeyframePtr& keyframe) override { (void)keyframe; }
    std::optional<LoopEdge> detectLoop(const Keyframe& keyframe) override {
        (void)keyframe;
        return std::nullopt;
    }
    void optimize() override {}
    std::optional<BAStats> globalBundleAdjustment() override {
        return std::nullopt;
    }
};

}  // namespace sdslam
