#pragma once

#include <mutex>
#include <vector>

#include "sdslam/core/types.h"

namespace sdslam {

// 线程安全的关键帧仓库。跟踪线程读参考关键帧，建图线程写关键帧，
// 可选的后端线程在回环成功后更新位姿，统一通过该接口访问。
class Map {
public:
    void setReference(const KeyframePtr& keyframe);
    KeyframePtr reference() const;

    // 返回分配的关键帧编号。
    int addKeyframe(const KeyframePtr& keyframe);
    std::vector<KeyframePtr> keyframes() const;
    KeyframePtr keyframe(int id) const;
    size_t size() const;

    void updatePose(int id, const SE3& T_wc);

private:
    mutable std::mutex mutex_;
    KeyframePtr reference_;
    std::vector<KeyframePtr> keyframes_;
};

}  // namespace sdslam
