#pragma once

#include "sdslam/frontend/tracker.h"


namespace sdslam {

// 相邻帧用单位平面估计短基线运动。开启反馈时再用真实地图对齐。
class FixedDepthTracker final : public Tracker {
public:
    FixedDepthTracker(const cv::Mat& K, const std::string& path, bool feedback = false,
                      bool rotation_fallback = true)
        : direct_(K, path), feedback_(feedback), rotation_fallback_(rotation_fallback) {
        K.convertTo(K_, CV_64F);
    }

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
        TrackStats scratch;
        if (!stats) stats = &scratch;
        *stats = {};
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
        bool rejected_motion = false;
        // 仅对联合跟踪启用相邻帧核验，通用直接法保留原先的回退逻辑。
        const bool verify = direct_.multiviewEnabled() && converged_depth >= 300;
        if (feedback_ && converged_depth >= 300) {
            SE3 map_pose;
            TrackStats map_stats;
            if (direct_.trackMapped(frame, reference, prior, &map_pose,
                                    &map_stats)) {
                const SE3 step = last_.T_wc.inverse() * map_pose;
                const bool bounded = step.translation().norm() < 0.15 * target.scale &&
                                     Eigen::AngleAxisd(step.rotation()).angle() < 0.25;
                rejected_motion = verify && (!bounded || !consistentMotion(frame, reference, map_pose));
                if (bounded && !rejected_motion) {
                    correction_ = step.translation().norm();
                    mapped_ = true;
                    flow_ = false;
                    *pose = map_pose;
                    if (stats) *stats = map_stats;
                    used_map_primary = true;
                }
            }
        }

        if (!used_map_primary) {
            // 可疑的地图步长可能来自错误速度外推，从上一帧重新估计短基线运动。
            const SE3& seed = rejected_motion ? target.T_wc : prior;
            const bool plane_ok = direct_.track(frame, target, seed, pose, stats) &&
                                  (!feedback_ || plausible()) &&
                                  (!verify || consistentMotion(frame, reference, *pose));
            const double plane_angle = plane_ok
                ? Eigen::AngleAxisd(target.T_wc.linear().transpose() * pose->linear()).angle()
                : 0.0;
            // 只在六自由度回退失败或明显转向时试旋转模型，避免正常平移时增加光流耗时。
            const bool try_rotation = feedback_ && rotation_fallback_ &&
                                      (!plane_ok || plane_angle > 0.025);
            if (!plane_ok || try_rotation) {
                SE3 flow_pose;
                TrackStats flow_stats;
                const bool flow_ok = trackFlow(frame, target, &flow_pose, &flow_stats,
                                               try_rotation, plane_ok);
                if (flow_ok && flow_stats.rotation_only) {
                    *pose = flow_pose;
                    *stats = flow_stats;
                    remember(frame, reference, *pose);
                    return true;
                }
                if (!plane_ok) {
                    if (flow_ok) {
                        *pose = flow_pose;
                        *stats = flow_stats;
                    }
                    if (!flow_ok || (feedback_ && !plausible())) {
                        // 跟丢后仍保留上一可信图像；不把失败位姿写入地图。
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
            }
        }
        if (feedback_ && !used_map_primary && !rejected_motion) {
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
                    if (translation < 0.03 * reference.scale && angle < 0.03 &&
                        (!verify || consistentMotion(frame, reference, aligned))) {
                        correction_ = translation;
                        mapped_ = true;
                        flow_ = false;
                        *pose = aligned;
                        if (stats) *stats = map_stats;
                    }
                }
            }
        }
        remember(frame, reference, *pose);
        return true;
    }

private:
    void remember(const Frame& frame, const Keyframe& reference, const SE3& pose) {
        lost_ = false;
        reference_id_ = reference.id;
        last_.pyramid = {frame.gray};
        last_.T_wc = pose;
        last_.depth = feedback_ ? plane_ : reference.depth;
        last_.scale = reference.scale;
    }
    bool consistentMotion(const Frame&, const Keyframe&, const SE3&) const;
    bool trackRotation(const std::vector<cv::Point2f>& source,
                       const std::vector<cv::Point2f>& current, cv::Size size,
                       const Keyframe&, SE3*, TrackStats*) const;

    // 固定深度下视差会导致直接法失败。用双向光流筛选对应点，
    // 再通过几何内点估计相对位姿，不把失败的光度估计写入轨迹。
    bool trackFlow(const Frame& frame, const Keyframe& target,
                   SE3* pose, TrackStats* stats, bool try_rotation, bool rotation_only) const;

    DirectTracker direct_;
    cv::Mat K_;
    DepthMap plane_;
    bool feedback_, rotation_fallback_, mapped_ = false;
    double correction_ = 0;
    bool lost_ = false;
    bool flow_ = false;
    Keyframe last_;
    int reference_id_ = -1;
};

}  // namespace sdslam
