#pragma once

#include "sdslam/frontend/tracker.h"

namespace sdslam {

// 仅供固定深度的 MockMapper 使用。短基线降低视差造成的误差，
// 临时参考帧不写入地图。换成真实 Mapper 后直接使用 DirectTracker。
class FixedDepthTracker final : public Tracker {
public:
    FixedDepthTracker(const cv::Mat& K, const std::string& path) : direct_(K, path), K_(K) {}

    bool usedFlow() const { return flow_; }

    bool track(const Frame& frame, const Keyframe& reference,
               const SE3& prior, SE3* pose, TrackStats* stats) override {
        // 新关键帧可能经过后端修正，优先采用其位姿和尺度。
        const bool use_last = !last_.pyramid.empty() && reference.id == reference_id_;
        const auto& target = use_last ? last_ : reference;
        flow_ = false;
        if (!pose || target.pyramid.empty() || target.depth.empty() ||
            target.depth.valid.empty() || target.pyramid.front().size()!=frame.gray.size() ||
            target.depth.rho.size()!=frame.gray.size() || target.depth.valid.size()!=frame.gray.size())
            return false;
        if (!direct_.track(frame, target, prior, pose, stats)) {
            if (!trackFlow(frame, target, pose, stats)) {
                // 单帧失败后先尝试跨帧跟踪。连续失败则以当前图像重新起段，
                // 保留最后位姿作为局部坐标原点，缺失区间仍标为 LOST。
                if (lost_) {
                    reference_id_ = reference.id;
                    last_.T_wc = target.T_wc;
                    last_.pyramid = {frame.gray};
                    last_.depth = reference.depth;
                    last_.scale = reference.scale;
                }
                lost_ = true;
                return false;
            }
            flow_ = true;
        }
        lost_ = false;
        reference_id_ = reference.id;
        last_.pyramid = {frame.gray};
        last_.T_wc = *pose;
        last_.depth = reference.depth;
        last_.scale = reference.scale;
        return true;
    }

private:
    // 固定深度下视差会导致直接法失败。用双向光流筛选对应点，
    // 再通过几何内点估计相对位姿，不把失败的光度估计写入轨迹。
    bool trackFlow(const Frame& frame, const Keyframe& target,
                   SE3* pose, TrackStats* stats) const;

    DirectTracker direct_;
    cv::Mat K_;
    bool lost_ = false;
    bool flow_ = false;
    Keyframe last_;
    int reference_id_ = -1;
};

}  // namespace sdslam
