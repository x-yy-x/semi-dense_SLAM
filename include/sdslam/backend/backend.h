#pragma once

#include <optional>

#include "sdslam/core/types.h"

namespace sdslam {

// 单目尺度不可观，回环与尺度校正统一用相似变换 Sim(3)。
struct Sim3 {
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    double scale = 1.0;
};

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
};

// 后端接口：地点识别 + Sim(3) 位姿图 + 全局 BA。实现者只依赖 core 的类型，
// 不读图像以外的模块内部数据；位姿优化完成后由 app 写回 Map。
class Backend {
public:
    virtual ~Backend() = default;

    virtual void addKeyframe(const KeyframePtr& keyframe) = 0;

    // 返回闭环约束；没有可靠闭环时返回 nullopt。
    virtual std::optional<LoopEdge> detectLoop(const Keyframe& keyframe) = 0;

    // 优化 Sim(3) 位姿图，结果由调用方写回 Map。
    virtual void optimize() = 0;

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
