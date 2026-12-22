#pragma once

#include "sdslam/core/geometry.h"
#include "sdslam/core/types.h"

namespace sdslam {

// 建图接口。实现者只依赖 core 的类型与当前位姿，不感知前端内部。
// initialize：首帧初始化，返回初始关键帧；默认实现生成常数深度关键帧。
// process：关键帧判定 + 深度初始化/更新；满足条件时返回新的关键帧。
// update：非关键帧，用当前帧更新参考关键帧的深度滤波。
class Mapper {
public:
    virtual ~Mapper() = default;

    // 首帧调用一次；真实 Mapper 可覆盖以初始化候选点和深度先验。
    virtual KeyframePtr initialize(const Frame& frame, const SE3& pose);

    virtual KeyframePtr process(const Frame& frame,
                                const SE3& pose,
                                const Keyframe& reference) = 0;
    virtual void update(const Frame& frame, const SE3& pose) = 0;

    // 回环修正后关键帧尺度可能不再是 1，系统用 Sim3 入口把当前尺度传给建图器。
    // 默认实现退化为 SE3 版本，兼容只实现 SE3 的 Mapper。
    virtual void update(const Frame& frame, const Sim3& pose) {
        update(frame, se3FromSim3(pose));
    }
    virtual KeyframePtr process(const Frame& frame,
                                const Sim3& pose,
                                const Keyframe& reference) {
        return process(frame, se3FromSim3(pose), reference);
    }
};

// 骨架阶段的占位实现：每 every_n 帧生成一个常数深度的关键帧。
class MockMapper : public Mapper {
public:
    explicit MockMapper(int every_n = 10) : every_n_(every_n) {}

    KeyframePtr process(const Frame& frame,
                        const SE3& pose,
                        const Keyframe& reference) override;
    void update(const Frame& frame, const SE3& pose) override;

private:
    int every_n_ = 10;
    int frame_count_ = 0;
};

// 生成一张固定逆深度的深度图，供骨架与单元测试使用。
DepthMap makeConstantDepth(int width, int height, float rho, float sigma);

}  // namespace sdslam
