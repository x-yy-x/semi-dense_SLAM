#pragma once

#include "sdslam/frontend/tracker.h"


namespace sdslam {

// 相邻帧用单位平面估计短基线运动。开启反馈时再用真实地图对齐。
class FixedDepthTracker final : public Tracker {
public:
    FixedDepthTracker(const cv::Mat& K, const std::string& path, bool feedback = false)
        : direct_(K, path), K_(K), feedback_(feedback) {}

    bool usedMap() const { return mapped_; }
    double correction() const { return correction_; }
    bool usedFlow() const { return flow_; }

    bool track(const Frame& frame, const Keyframe& reference,
               const SE3& prior, SE3* pose, TrackStats* stats) override {
        // 新关键帧可能经过后端修正，优先采用其位姿和尺度。
        const bool use_last = !last_.pyramid.empty() && reference.id == reference_id_;
        mapped_ = false;
        correction_ = 0;
        if (feedback_ && !use_last) {
            if (plane_.empty())
                // sigma=0 表示它是单位深度几何先验而非带不确定性的地图深度。
                plane_ = {frame.gray.cols, frame.gray.rows,
                          cv::Mat::ones(frame.gray.size(), CV_32F),
                          cv::Mat::zeros(frame.gray.size(), CV_32F),
                          cv::Mat::ones(frame.gray.size(), CV_8U)};
            last_.pyramid = {reference.pyramid.front()};
            last_.depth = plane_;
            last_.T_wc = reference.T_wc;
            last_.scale = reference.scale;
        }
        const auto& target = (feedback_ || use_last) ? last_ : reference;
        flow_ = false;
        if (!pose || target.pyramid.empty() || target.depth.empty() ||
            target.depth.valid.empty() || target.pyramid.front().size()!=frame.gray.size() ||
            target.depth.rho.size()!=frame.gray.size() || target.depth.valid.size()!=frame.gray.size())
            return false;
        // 快速转向的弱纹理区域可能得到低残差但不合理的单位平面运动。
        auto plausible = [&] {
            const SE3 step = target.T_wc.inverse()*(*pose);
            return step.translation().norm() < 0.15 * target.scale &&
                   Eigen::AngleAxisd(step.rotation()).angle() < 0.25;
        };

        int converged_depth = 0;
        if (feedback_ && !reference.depth.valid.empty() &&
            reference.depth.valid.type() == CV_8U) {
            converged_depth = cv::countNonZero(reference.depth.valid == 1);
        }

        // 参考关键帧真实深度足够时，按论文思路优先直接对齐参考帧深度图，
        // 并使用逆深度不确定性加权；失败时再回退单位平面帧间跟踪/光流。
        bool used_map_primary = false;
        if (feedback_ && converged_depth >= 300) {
            SE3 map_pose;
            TrackStats map_stats;
            if (direct_.trackMapped(frame, reference, prior, &map_pose,
                                    &map_stats)) {
                const SE3 step = last_.T_wc.inverse() * map_pose;
                if (step.translation().norm() < 0.15 * target.scale &&
                    Eigen::AngleAxisd(step.rotation()).angle() < 0.25) {
                    correction_ = step.translation().norm();
                    mapped_ = true;
                    flow_ = false;
                    *pose = map_pose;
                    if (stats) *stats = map_stats;
                    used_map_primary = true;
                }
            }
        }

        if (!used_map_primary &&
            (!direct_.track(frame, target, prior, pose, stats) ||
             (feedback_ && !plausible()))) {
            if (!trackFlow(frame, target, pose, stats) ||
                (feedback_ && !plausible())) {
                // 单帧失败后先尝试跨帧跟踪。连续失败则以当前图像重新起段，
                // 保留最后位姿作为局部坐标原点，缺失区间仍标为 LOST。
                if (lost_ && !feedback_) {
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
        if (feedback_ && !used_map_primary) {
            // 只有收敛深度足够多时才用地图深度纠偏；少量点无法约束 6DoF，
            // 原地环视时会在每帧给出虚假平移并累积成很远的轨迹漂移。
            if (converged_depth >= 300) {
                SE3 aligned;
                TrackStats map_stats;
                // 地图在本次跟踪成功后才更新，禁止使用当前帧自身产生的深度。
                if (direct_.trackMapped(frame, reference, *pose, &aligned,
                                       &map_stats)) {
                    const SE3 delta = pose->inverse() * aligned;
                    const double translation = delta.translation().norm();
                    const double angle =
                        Eigen::AngleAxisd(delta.rotation()).angle();
                    // 单位深度下拒绝与相邻帧估计明显冲突的局部极小值。
                    if (translation < 0.03 * reference.scale && angle < 0.03) {
                        correction_ = translation;
                        mapped_ = true;
                        flow_ = false;
                        *pose = aligned;
                        if (stats) *stats = map_stats;
                    }
                }
            }
        }
        lost_ = false;
        reference_id_ = reference.id;
        last_.pyramid = {frame.gray};
        last_.T_wc = *pose;
        last_.depth = feedback_ ? plane_ : reference.depth;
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
    DepthMap plane_;
    bool feedback_, mapped_ = false;
    double correction_ = 0;
    bool lost_ = false;
    bool flow_ = false;
    Keyframe last_;
    int reference_id_ = -1;
};

}  // namespace sdslam
